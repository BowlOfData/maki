"""Background tasks for ``maki serve``: ``POST /tasks`` runs a task off the request, ``GET /tasks/{id}`` reports it.

They exist for tool approval. A task whose tool call waits for a person cannot hold an HTTP request open
for minutes (clients and reverse proxies time out), so on a server with a store-backed
:class:`~maki.tool_approval.ToolApproval` the task runs here, the caller polls, and a person answers through
``GET /approvals`` and ``POST /approvals/{id}``. :class:`~maki.distributed.proxy.AgentProxy` switches to this
by itself when ``/info`` says ``"approvals": true``.

Jobs run one at a time on a single worker thread (the agent runs one task at a time anyway). A pending approval
lists the job running at the time as its ``task_id``; a ``/loop`` iteration on the same agent can be the one
waiting instead. Jobs and their results live in memory: a restart loses them.
"""
import contextvars
import logging
import queue
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from ..exceptions import (MakiAPIError, MakiError, MakiNetworkError, MakiTimeoutError, MakiTokenLimitError,
                          MakiValidationError, PrivateDataError)
from ..middleware import InterceptorBlocked, InterceptorError
from ..trace import trace_context

logger = logging.getLogger(__name__)

TASK_ID_PATTERN = re.compile(r"[0-9a-f]{32}")
APPROVAL_ID_PATTERN = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,199}")  # no leading dot: never ".."
MAX_NOTE_CHARS = 2000


class TaskQueueFull(Exception):
    """Too many tasks are waiting; the caller should retry later (503)."""


class NoSuchApproval(Exception):
    """No pending approval with that id (404)."""


def classify_task_error(exc: BaseException) -> Tuple[int, str]:
    """The HTTP status and the caller-safe message for a task that raised *exc*.

    Client errors echo the message (it describes the caller's own request, or the operator's policy);
    everything else gets a generic text, so internal URLs and paths never reach a remote caller.
    """
    if isinstance(exc, (MakiValidationError, ValueError)):
        return 400, str(exc)
    if isinstance(exc, PrivateDataError):
        return 403, "The agent holds private data and has no local model for it"
    if isinstance(exc, InterceptorBlocked):
        return 403, str(exc)
    if isinstance(exc, InterceptorError):
        return 500, "An interceptor failed; the request was not processed"
    if isinstance(exc, MakiTimeoutError):
        return 504, "Agent backend timed out"
    if isinstance(exc, MakiNetworkError):
        return 502, "Agent backend unavailable"
    if isinstance(exc, MakiTokenLimitError):
        return 422, str(exc)  # 4xx: a client must not retry it
    if isinstance(exc, MakiAPIError):
        return 400, "Agent backend rejected the request"
    if isinstance(exc, MakiError):
        return 500, "Internal agent error"
    return 500, "Internal server error"


@dataclass
class TaskJob:
    task_id: str
    task: str
    context: Optional[dict]
    use_plugins: bool
    trace_id: str
    parent_span: Optional[str]
    status: str = "queued"          # queued | running | done | failed
    result: Optional[str] = None
    error: Optional[Dict[str, Any]] = None
    created: float = field(default_factory=time.time)
    started: Optional[float] = None
    finished: Optional[float] = None


class TaskJobs:
    """The queue and worker behind ``/tasks``, and the bridge to the approval store behind ``/approvals``."""

    def __init__(self, agent: Any, approval: Any = None, max_queued: int = 32, retention_seconds: float = 3600.0,
                 max_kept: int = 1000):
        self.agent = agent
        self.approval = approval    # a ToolApproval with a store, or None
        self.retention_seconds = retention_seconds
        self.max_kept = max_kept
        self._queue: "queue.Queue[Tuple[TaskJob, contextvars.Context]]" = queue.Queue(maxsize=max_queued)
        self._jobs: Dict[str, TaskJob] = {}
        self._lock = threading.Lock()
        self._worker: Optional[threading.Thread] = None
        self._current: Optional[str] = None

    # -- tasks ------------------------------------------------------------

    def submit(self, task: str, context: Optional[dict], use_plugins: bool, trace_id: str,
               parent_span: Optional[str] = None) -> TaskJob:
        job = TaskJob(uuid.uuid4().hex, task, context, use_plugins, trace_id, parent_span)
        with self._lock:
            self._prune()
            try:
                self._queue.put_nowait((job, contextvars.copy_context()))
            except queue.Full:
                raise TaskQueueFull(f"{self._queue.maxsize} tasks are already waiting") from None
            self._jobs[job.task_id] = job
            if self._worker is None or not self._worker.is_alive():
                self._worker = threading.Thread(target=self._work, name="maki-task-jobs", daemon=True)
                self._worker.start()
        return job

    def view(self, task_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            job = self._jobs.get(task_id)
            if job is None:
                return None
            out: Dict[str, Any] = {"task_id": job.task_id, "status": job.status, "trace_id": job.trace_id,
                                   "created": job.created, "started": job.started, "finished": job.finished}
            current = self._current == task_id
        if job.status == "done":
            out["result"] = job.result
        elif job.status == "failed":
            out["error"] = job.error
        elif current and self.approval is not None:
            out["approvals"] = self.pending_approvals()
        return out

    def _work(self) -> None:
        while True:
            job, ctx = self._queue.get()
            try:
                ctx.run(self._run, job)
            except BaseException:  # never let the worker die: the next job must still run
                logger.exception("task job %s crashed", job.task_id)
            finally:
                self._queue.task_done()

    def _run(self, job: TaskJob) -> None:
        with self._lock:
            job.status, job.started, self._current = "running", time.time(), job.task_id
        try:
            with trace_context(job.trace_id, job.parent_span):
                result = self.agent.execute_task(job.task, job.context, job.use_plugins)
        except BaseException as exc:
            status, detail = classify_task_error(exc)
            log = logger.warning if status < 500 else logger.error
            log("[trace=%s] task %s failed (%s): %s", job.trace_id, job.task_id, status, exc,
                exc_info=status >= 500)
            with self._lock:
                job.status, job.error, job.finished, self._current = "failed", {"status": status, "detail": detail}, \
                    time.time(), None
            if not isinstance(exc, Exception):
                raise
            return
        with self._lock:
            job.status, job.result, job.finished, self._current = "done", result, time.time(), None

    def _prune(self) -> None:
        """Forget finished jobs older than the retention time, and the oldest ones beyond ``max_kept``."""
        now = time.time()
        finished = sorted((j for j in self._jobs.values() if j.finished is not None), key=lambda j: j.finished or 0)
        for j in finished:
            if now - (j.finished or now) > self.retention_seconds or len(self._jobs) > self.max_kept:
                del self._jobs[j.task_id]

    # -- approvals ----------------------------------------------------------

    def _namespace(self) -> str:
        return self.approval.namespace or f"tools-{self.agent.name}"

    def pending_approvals(self) -> List[Dict[str, Any]]:
        if self.approval is None:
            return []
        with self._lock:
            current = self._current
        return [{"id": rec.task, "summary": rec.summary, "requested_at": rec.requested_at, "task_id": current}
                for rec in sorted(self.approval.store.list_pending(self._namespace()), key=lambda r: r.requested_at)]

    def answer(self, approval_id: str, approve: bool, note: str = "", by: str = "http") -> Dict[str, Any]:
        try:  # through the interceptor: atomic with the waiting call, so a late answer is refused, not lost
            record = self.approval.answer(self.agent.name, approval_id, approve, note=note, by=by)
        except KeyError:
            raise NoSuchApproval(approval_id) from None
        return {"id": record.task, "status": record.status}
