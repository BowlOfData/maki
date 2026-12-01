"""Tool approval over HTTP: /tasks, /approvals, the YAML section, `maki serve` safety, and AgentProxy."""

import argparse
import os
import tempfile
import threading
import time
import unittest
from unittest.mock import MagicMock, patch

pytest = __import__("pytest")
pytest.importorskip("fastapi", reason="fastapi not installed")
from fastapi.testclient import TestClient  # noqa: E402

from maki.agents import Agent  # noqa: E402
from maki.agents.approvals import InMemoryApprovalStore  # noqa: E402
from maki.distributed.proxy import AgentProxy  # noqa: E402
from maki.distributed.server import create_app  # noqa: E402
from maki.distributed.task_jobs import TaskJobs, TaskQueueFull, classify_task_error  # noqa: E402
from maki.exceptions import (MakiAPIError, MakiError, MakiNetworkError, MakiTimeoutError,  # noqa: E402
                             MakiValidationError)
from maki.middleware import Block, Interceptor, InterceptorBlocked, InterceptorError  # noqa: E402
from maki.objects import LLMResponse, ToolCall  # noqa: E402
from maki.tool_approval import ToolApproval  # noqa: E402

from .test_agent_proxy import _make_connector  # noqa: E402


def _r(content, calls=None):
    r = LLMResponse(content=content, model="t", prompt_tokens=0, completion_tokens=0,
                    total_tokens=0, elapsed_seconds=0.0)
    r.tool_calls = calls
    return r


class Notes:
    ALLOWED_METHODS = ["save", "read"]
    DANGEROUS_METHODS = ["save"]

    def __init__(self):
        self.saved = []

    def save(self, text: str = "") -> str:
        self.saved.append(text)
        return "saved"

    def read(self) -> str:
        return "notes"


SAVE = ToolCall("c1", "notes__save", {"text": "milk"})


def make_agent(script, approval=True, timeout=30, extra=()):
    backend = MagicMock()
    backend.supports_native_tools = True
    backend.supports_typed_messages = True
    backend.sent = []
    steps = list(script)

    def chat_turn(messages, tools, system=None, **kw):
        backend.sent.append([m.to_dict() for m in messages])
        step = steps.pop(0)
        if isinstance(step, BaseException):
            raise step
        return step
    backend.chat_turn.side_effect = chat_turn
    backend.chat.return_value = _r("plain")
    middleware = list(extra)
    if approval:
        middleware.append(ToolApproval(store=InMemoryApprovalStore(), timeout=timeout, poll_interval=0.01))
    agent = Agent("notes-agent", backend, allow_dangerous_tools=True, middleware=middleware)
    agent.plugins["notes"] = Notes()
    return agent


def wait_for(fn, seconds=10):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        value = fn()
        if value:
            return value
        time.sleep(0.01)
    raise AssertionError("timed out waiting")


class TestEndpoints(unittest.TestCase):

    def client(self, agent, api_key=None):
        return TestClient(create_app(agent, api_key=api_key), raise_server_exceptions=True)

    def run_until(self, client, task_id, statuses=("done", "failed")):
        return wait_for(lambda: (v := client.get(f"/tasks/{task_id}").json())["status"] in statuses and v)

    def test_approve_over_http(self):
        agent = make_agent([_r("", [SAVE]), _r("saved it")])
        client = self.client(agent)
        self.assertTrue(client.get("/info").json()["approvals"])
        r = client.post("/tasks", json={"task": "save milk", "use_plugins": True}, headers={"X-Maki-Trace-Id": "t-1"})
        self.assertEqual(r.status_code, 202)
        task_id = r.json()["task_id"]
        self.assertEqual(r.json()["trace_id"], "t-1")
        view = wait_for(lambda: (v := client.get(f"/tasks/{task_id}").json()).get("approvals") and v)
        self.assertEqual(view["status"], "running")
        pending = view["approvals"][0]
        self.assertEqual(pending["task_id"], task_id)
        self.assertIn('notes__save({"text": "milk"})', pending["summary"])
        self.assertEqual(client.get("/approvals").json()["approvals"][0]["id"], pending["id"])
        answer = client.post(f"/approvals/{pending['id']}", json={"approve": True})
        self.assertEqual(answer.json(), {"id": pending["id"], "status": "approved"})
        done = self.run_until(client, task_id)
        self.assertEqual((done["status"], done["result"]), ("done", "saved it"))
        self.assertEqual(agent.plugins["notes"].saved, ["milk"])
        self.assertEqual(client.get("/approvals").json()["approvals"], [])
        self.assertEqual(client.post(f"/approvals/{pending['id']}", json={"approve": True}).status_code, 404)

    def test_refuse_over_http_and_the_note_reaches_the_model(self):
        agent = make_agent([_r("", [SAVE]), _r("could not save")])
        client = self.client(agent)
        task_id = client.post("/tasks", json={"task": "save", "use_plugins": True}).json()["task_id"]
        pending = wait_for(lambda: client.get("/approvals").json()["approvals"])[0]
        client.post(f"/approvals/{pending['id']}", json={"approve": False, "note": "read-only today"})
        done = self.run_until(client, task_id)
        self.assertEqual(done["result"], "could not save")
        self.assertEqual(agent.plugins["notes"].saved, [])
        tool_result = [m for m in agent.maki.sent[-1] if m["role"] == "tool"][-1]["content"]
        self.assertIn("read-only today", tool_result)

    def test_no_answer_times_out_and_the_task_still_finishes(self):
        agent = make_agent([_r("", [SAVE]), _r("gave up")], timeout=0.1)
        client = self.client(agent)
        task_id = client.post("/tasks", json={"task": "save", "use_plugins": True}).json()["task_id"]
        self.assertEqual(self.run_until(client, task_id)["result"], "gave up")
        self.assertEqual(agent.plugins["notes"].saved, [])

    def test_execute_and_stream_send_callers_to_tasks(self):
        client = self.client(make_agent([]))
        for path in ("/execute", "/stream"):
            r = client.post(path, json={"task": "x"})
            self.assertEqual(r.status_code, 409, path)
            self.assertIn("/tasks", r.json()["detail"])

    def test_tasks_work_without_approvals_and_approvals_are_404(self):
        agent = make_agent([_r("hello")], approval=False)
        client = self.client(agent)
        self.assertFalse(client.get("/info").json()["approvals"])
        self.assertEqual(client.post("/execute", json={"task": "x", "use_plugins": True}).json()["result"], "hello")
        task_id = client.post("/tasks", json={"task": "x"}).json()["task_id"]
        self.assertEqual(self.run_until(client, task_id)["result"], "plain")
        self.assertEqual(client.get("/approvals").status_code, 404)
        self.assertEqual(client.post("/approvals/x", json={"approve": True}).status_code, 404)

    def test_failed_tasks_report_a_safe_error(self):
        class Stop(Interceptor):
            def before_model(self, agent, messages):
                return Block("not today")
        agent = make_agent([MakiNetworkError("http://internal-host:9/secret")])
        client = self.client(agent)
        task_id = client.post("/tasks", json={"task": "x", "use_plugins": True}).json()["task_id"]
        failed = self.run_until(client, task_id)
        self.assertEqual(failed["error"], {"status": 502, "detail": "Agent backend unavailable"})
        self.assertNotIn("internal-host", str(failed))
        blocked = make_agent([], extra=[Stop()])
        client = self.client(blocked)
        task_id = client.post("/tasks", json={"task": "x", "use_plugins": True}).json()["task_id"]
        self.assertEqual(self.run_until(client, task_id)["error"]["status"], 403)
        self.assertIn("not today", self.run_until(client, task_id)["error"]["detail"])

    def test_bad_requests(self):
        client = self.client(make_agent([]))
        self.assertEqual(client.get("/tasks/" + "0" * 32).status_code, 404)
        self.assertEqual(client.get("/tasks/not-an-id").status_code, 404)
        self.assertEqual(client.post("/tasks", json={"task": "  "}).status_code, 422)
        self.assertEqual(client.post("/approvals/" + "x" * 300, json={"approve": True}).status_code, 404)
        self.assertEqual(client.post("/approvals/a b", json={"approve": True}).status_code, 404)
        self.assertEqual(client.post("/approvals/nothing", json={"approve": True}).status_code, 404)
        self.assertEqual(client.post("/approvals/x", json={"approve": True, "note": "n" * 2001}).status_code, 422)
        self.assertEqual(client.post("/approvals/x", json={"approve": True, "by": "me"}).status_code, 422)

    def test_endpoints_need_the_key(self):
        client = self.client(make_agent([]), api_key="k")
        for method, path in (("post", "/tasks"), ("get", "/tasks/" + "0" * 32), ("get", "/approvals"),
                             ("post", "/approvals/x")):
            r = getattr(client, method)(path, json={"task": "x", "approve": True}) if method == "post" \
                else client.get(path)
            self.assertEqual(r.status_code, 401, path)

    def test_a_changed_call_cannot_be_approved_with_an_old_listing(self):
        agent = make_agent([_r("", [SAVE]), _r("ok")])
        client = self.client(agent)
        task_id = client.post("/tasks", json={"task": "x", "use_plugins": True}).json()["task_id"]
        pending = wait_for(lambda: client.get("/approvals").json()["approvals"])[0]
        store = client.app.state.task_jobs.approval.store
        with patch.object(store, "approve", side_effect=ValueError("changed")):
            self.assertEqual(client.post(f"/approvals/{pending['id']}", json={"approve": True}).status_code, 409)
        client.post(f"/approvals/{pending['id']}", json={"approve": False})
        self.run_until(client, task_id)


class TestTaskJobs(unittest.TestCase):

    def test_queue_full(self):
        gate = threading.Event()
        agent = MagicMock()
        agent.execute_task.side_effect = lambda *a: gate.wait(5) and "ok"
        jobs = TaskJobs(agent, max_queued=1)
        jobs.submit("a", None, False, "t")
        wait_for(lambda: jobs.view(next(iter(jobs._jobs)))["status"] == "running")
        jobs.submit("b", None, False, "t")
        with self.assertRaises(TaskQueueFull):
            jobs.submit("c", None, False, "t")
        gate.set()

    def test_a_crashing_job_does_not_stop_the_next(self):
        agent = MagicMock()
        agent.execute_task.side_effect = [RuntimeError("boom"), "second"]
        jobs = TaskJobs(agent)
        first = jobs.submit("a", None, False, "t")
        second = jobs.submit("b", None, False, "t")
        wait_for(lambda: jobs.view(second.task_id)["status"] == "done")
        self.assertEqual(jobs.view(first.task_id)["error"], {"status": 500, "detail": "Internal server error"})
        self.assertEqual(jobs.view(second.task_id)["result"], "second")

    def test_finished_jobs_are_pruned(self):
        agent = MagicMock()
        agent.execute_task.return_value = "ok"
        jobs = TaskJobs(agent, retention_seconds=0.01, max_kept=1000)
        old = jobs.submit("a", None, False, "t")
        wait_for(lambda: jobs.view(old.task_id)["status"] == "done")
        time.sleep(0.05)
        jobs.submit("b", None, False, "t")
        self.assertIsNone(jobs.view(old.task_id))
        capped = TaskJobs(agent, max_kept=2)
        ids = []
        for i in range(4):
            job = capped.submit(str(i), None, False, "t")
            ids.append(job.task_id)
            wait_for(lambda j=job: capped.view(j.task_id)["status"] == "done")
        self.assertLessEqual(len(capped._jobs), 3)
        self.assertIsNone(capped.view(ids[0]))

    def test_recent_and_unfinished_jobs_are_kept(self):
        gate = threading.Event()
        agent = MagicMock()
        agent.execute_task.side_effect = ["quick"]
        jobs = TaskJobs(agent)
        first = jobs.submit("a", None, False, "t")
        wait_for(lambda: jobs.view(first.task_id)["status"] == "done")
        agent.execute_task.side_effect = lambda *a: gate.wait(5) and "slow"
        running = jobs.submit("b", None, False, "t")
        wait_for(lambda: jobs.view(running.task_id)["status"] == "running")
        jobs.max_kept = 0
        jobs.submit("c", None, False, "t")   # prunes: the finished job goes, the running and queued ones stay
        self.assertIsNone(jobs.view(first.task_id))
        self.assertEqual(jobs.view(running.task_id)["status"], "running")
        gate.set()
        kept = TaskJobs(MagicMock(**{"execute_task.return_value": "ok"}))
        done = kept.submit("a", None, False, "t")
        wait_for(lambda: kept.view(done.task_id)["status"] == "done")
        kept.submit("b", None, False, "t")
        self.assertEqual(kept.view(done.task_id)["result"], "ok")  # an hour's retention: still there

    def test_approvals_show_only_on_the_running_task(self):
        approval = ToolApproval(store=InMemoryApprovalStore(), timeout=30, poll_interval=0.01)
        gate = threading.Event()
        agent = MagicMock()
        agent.name = "a"
        agent.execute_task.side_effect = lambda *a: gate.wait(5) and "ok"
        jobs = TaskJobs(agent, approval)
        running = jobs.submit("a", None, False, "t")
        queued = jobs.submit("b", None, False, "t")
        wait_for(lambda: jobs.view(running.task_id)["status"] == "running")
        approval.store.check("tools-a", "x__y-1", "k", "x__y()")
        self.assertEqual([p["task_id"] for p in jobs.view(running.task_id)["approvals"]], [running.task_id])
        self.assertNotIn("approvals", jobs.view(queued.task_id))
        gate.set()
        no_approval = TaskJobs(MagicMock(**{"execute_task.side_effect": lambda *a: gate.wait(5) and "ok"}))
        job = no_approval.submit("a", None, False, "t")
        self.assertNotIn("approvals", no_approval.view(job.task_id))
        self.assertEqual(no_approval.pending_approvals(), [])

    def test_a_job_interrupted_by_a_base_exception_is_marked_failed_and_the_worker_goes_on(self):
        agent = MagicMock()
        agent.execute_task.side_effect = [KeyboardInterrupt(), "next"]
        jobs = TaskJobs(agent)
        first = jobs.submit("a", None, False, "t")
        second = jobs.submit("b", None, False, "t")
        wait_for(lambda: jobs.view(second.task_id)["status"] == "done")
        self.assertEqual(jobs.view(first.task_id)["status"], "failed")

    def test_trace_id_reaches_the_task(self):
        from maki.trace import _inherited
        seen = []
        agent = MagicMock()
        agent.execute_task.side_effect = lambda *a: seen.append(_inherited.get()) or "ok"
        jobs = TaskJobs(agent)
        job = jobs.submit("a", None, False, "trace-xyz")
        wait_for(lambda: jobs.view(job.task_id)["status"] == "done")
        self.assertEqual(seen[0][0], "trace-xyz")

    def test_error_classification(self):
        secret = "http://10.0.0.9/internal?x=1"
        cases = [(MakiValidationError("bad"), 400, "bad"), (ValueError("v"), 400, "v"),
                 (InterceptorBlocked("policy"), 403, "policy"),
                 (InterceptorError(secret), 500, "An interceptor failed; the request was not processed"),
                 (MakiTimeoutError(secret), 504, "Agent backend timed out"),
                 (MakiNetworkError(secret), 502, "Agent backend unavailable"),
                 (MakiAPIError(secret), 400, "Agent backend rejected the request"),
                 (MakiError(secret), 500, "Internal agent error"), (RuntimeError(secret), 500, "Internal server error")]
        for exc, status, detail in cases:
            self.assertEqual(classify_task_error(exc), (status, detail), type(exc).__name__)


class TestYamlAndServe(unittest.TestCase):

    def setUp(self):
        pytest.importorskip("yaml", reason="PyYAML not installed")
        self._paths = []
        self.addCleanup(lambda: [os.unlink(p) for p in self._paths])

    def load(self, body):
        from maki.distributed.config_loader import load_server_config
        f = tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False, encoding="utf-8")
        f.write("name: a\n" + body)
        f.close()
        self._paths.append(f.name)
        with patch("maki.distributed.config_loader._build_backend", return_value=MagicMock()):
            return load_server_config(f.name)

    def test_section_builds_an_approval_last(self):
        cfg = self.load("middleware:\n  - redact\napprovals:\n  tools: ['file_writer__*']\n  timeout: 30\n")
        approval = cfg.agent.middleware[-1]
        self.assertIsInstance(approval, ToolApproval)
        self.assertEqual((approval.tools, approval.timeout), (["file_writer__*"], 30.0))
        self.assertIsInstance(approval.store, InMemoryApprovalStore)
        self.assertIsInstance(self.load("allow_dangerous_tools: true\napprovals: true\n").agent.middleware[-1], ToolApproval)
        self.assertEqual(self.load("approvals: false\n").agent.middleware, [])
        self.assertEqual(self.load("allow_dangerous_tools: true\napprovals: {}\n").agent.middleware[-1].timeout, 600.0)

    def test_bad_sections(self):
        for body in ("approvals: 5\n", "approvals:\n  nope: 1\n", "approvals:\n  tools: ['*']\n  timeout: 0\n",
                     "approvals:\n  tools: [1]\n"):
            with self.assertRaises(ValueError, msg=body) as ctx:
                self.load(body)
            self.assertIn("approvals", str(ctx.exception))

    def test_default_tools_without_dangerous_tools_is_refused(self):
        with self.assertRaises(ValueError) as ctx:
            self.load("approvals: true\n")
        self.assertIn("allow_dangerous_tools", str(ctx.exception))
        self.assertIsInstance(self.load("approvals:\n  tools: ['*']\n").agent.middleware[-1], ToolApproval)

    def test_serve_refuses_open_approvals(self):
        from maki.__main__ import _refuse_open_loops
        cfg = self.load("allow_dangerous_tools: true\napprovals: true\n")
        args = argparse.Namespace(api_key=None, host="0.0.0.0")
        with self.assertRaises(SystemExit):
            _refuse_open_loops(args, cfg)
        _refuse_open_loops(argparse.Namespace(api_key="k", host="0.0.0.0"), cfg)
        _refuse_open_loops(argparse.Namespace(api_key=None, host="127.0.0.1"), cfg)
        _refuse_open_loops(argparse.Namespace(api_key=None, host="0.0.0.0"), self.load("approvals: false\n"))


class TestApproverKey(unittest.TestCase):
    """With an approver key, the key that submits tasks cannot approve their tool calls."""

    TASK, APPROVER = "task-key", "approver-key"

    def bearer(self, key):
        return {"Authorization": f"Bearer {key}"}

    def client(self, agent, **kw):
        return TestClient(create_app(agent, **kw), raise_server_exceptions=True)

    def test_only_the_approver_key_opens_approvals(self):
        agent = make_agent([_r("", [SAVE]), _r("saved it")])
        client = self.client(agent, api_key=self.TASK, approver_key=self.APPROVER)
        task_id = client.post("/tasks", json={"task": "save milk", "use_plugins": True},
                              headers=self.bearer(self.TASK)).json()["task_id"]
        self.assertEqual(client.get("/approvals", headers=self.bearer(self.TASK)).status_code, 401)
        self.assertEqual(client.get("/approvals").status_code, 401)
        pending = wait_for(lambda: client.get("/approvals", headers=self.bearer(self.APPROVER)).json()["approvals"])
        refused = client.post(f"/approvals/{pending[0]['id']}", json={"approve": True}, headers=self.bearer(self.TASK))
        self.assertEqual(refused.status_code, 401)
        self.assertEqual(agent.plugins["notes"].saved, [])  # the caller's own approval did nothing
        ok = client.post(f"/approvals/{pending[0]['id']}", json={"approve": True}, headers=self.bearer(self.APPROVER))
        self.assertEqual(ok.json()["status"], "approved")
        done = wait_for(lambda: (v := client.get(f"/tasks/{task_id}", headers=self.bearer(self.TASK)).json())
                        ["status"] == "done" and v)
        self.assertEqual(done["result"], "saved it")
        self.assertEqual(agent.plugins["notes"].saved, ["milk"])

    def test_the_approver_key_does_not_run_tasks(self):
        client = self.client(make_agent([_r("x")]), api_key=self.TASK, approver_key=self.APPROVER)
        self.assertEqual(client.post("/tasks", json={"task": "x"}, headers=self.bearer(self.APPROVER)).status_code, 401)
        self.assertEqual(client.get("/info", headers=self.bearer(self.APPROVER)).status_code, 401)

    def test_without_an_approver_key_the_api_key_still_approves(self):
        client = self.client(make_agent([_r("x")]), api_key=self.TASK)
        self.assertEqual(client.get("/approvals", headers=self.bearer(self.TASK)).status_code, 200)

    def test_create_app_refuses_a_reused_or_empty_key(self):
        agent = make_agent([_r("x")])
        with self.assertRaises(ValueError):
            create_app(agent, api_key="same", approver_key="same")
        with self.assertRaises(ValueError):
            create_app(agent, approver_key="")
        create_app(agent, approver_key=self.APPROVER)  # loopback-style: no task key, approvers still need theirs

    def test_proxy_sends_the_approver_key_only_to_approvals(self):
        agent = make_agent([_r("", [SAVE]), _r("saved")])
        app = create_app(agent, api_key=self.TASK, approver_key=self.APPROVER)
        with patch("maki.distributed.proxy.Connector", return_value=_make_connector(app)):
            caller = AgentProxy(endpoint="http://fake-host:8100", api_key=self.TASK)
            approver = AgentProxy(endpoint="http://fake-host:8100", api_key=self.TASK, approver_key=self.APPROVER)
        caller.poll_interval = 0.01
        with self.assertRaises(MakiAPIError):
            caller.list_approvals()

        def approve_later():
            pending = wait_for(lambda: approver.list_approvals())
            approver.answer_approval(pending[0]["id"], True)
        threading.Thread(target=approve_later, daemon=True).start()
        self.assertEqual(caller.execute_task("save milk", use_plugins=True), "saved")


class TestServeApproverKey(unittest.TestCase):

    def setUp(self):
        pytest.importorskip("yaml", reason="PyYAML not installed")

    def cfg(self, approvals=True, judge=False, gate_loops=False):
        from maki.distributed.loop_jobs import LoopCaps
        agent = make_agent([_r("x")], approval=approvals)
        return argparse.Namespace(agent=agent, judge=MagicMock() if judge else None,
                                  loop_caps=LoopCaps(require_approval=gate_loops))

    def check(self, cfg, **kw):
        import contextlib
        import io
        from maki.__main__ import _check_approver_key
        args = argparse.Namespace(**{"api_key": "task", "approver_key": None, "host": "0.0.0.0", **kw})
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            _check_approver_key(args, cfg)
        return err.getvalue()

    def test_off_loopback_needs_an_approver_key(self):
        with self.assertRaises(SystemExit):
            self.check(self.cfg())
        self.assertEqual(self.check(self.cfg(), approver_key="approver"), "")

    def test_reusing_the_api_key_is_refused(self):
        with self.assertRaises(SystemExit):
            self.check(self.cfg(), approver_key="task")
        with self.assertRaises(SystemExit):
            self.check(self.cfg(), approver_key="task", host="127.0.0.1")

    def test_loopback_without_one_warns(self):
        self.assertIn("can also approve", self.check(self.cfg(), host="127.0.0.1"))

    def test_a_key_without_approvals_warns_and_is_unused(self):
        self.assertIn("not used", self.check(self.cfg(approvals=False), approver_key="approver"))
        self.assertEqual(self.check(self.cfg(approvals=False)), "")

    def test_loop_servers_keep_starting_without_one_but_are_warned(self):
        # Loops predate the approver key: an existing judge: deployment must still start off-loopback.
        warning = self.check(self.cfg(approvals=False, judge=True))
        self.assertIn("loop iterations", warning)
        self.assertNotIn("tool calls", warning)
        self.assertIn("tool calls and loop iterations", self.check(self.cfg(judge=True), host="127.0.0.1"))
        self.assertEqual(self.check(self.cfg(approvals=False, judge=True), approver_key="approver"), "")
        with self.assertRaises(SystemExit):
            self.check(self.cfg(approvals=False, judge=True), approver_key="task")

    def test_an_operator_gate_on_loops_needs_an_approver_key_off_loopback(self):
        with self.assertRaises(SystemExit):
            self.check(self.cfg(approvals=False, judge=True, gate_loops=True))
        self.assertEqual(self.check(self.cfg(approvals=False, judge=True, gate_loops=True), approver_key="a"), "")
        self.assertIn("loop iterations", self.check(self.cfg(approvals=False, judge=True, gate_loops=True),
                                                    host="127.0.0.1"))

    def test_key_comes_from_the_environment(self):
        from maki.__main__ import _resolve_api_key
        args = argparse.Namespace(api_key=None, approver_key=None)
        with patch.dict(os.environ, {"MAKI_API_KEY": "t", "MAKI_APPROVER_KEY": "a"}):
            _resolve_api_key(args)
        self.assertEqual((args.api_key, args.approver_key), ("t", "a"))


class TestProxyLoopApproval(unittest.TestCase):
    def test_approve_loop_sends_the_approver_key_and_needs_no_task_key(self):
        sent = []
        proxy = AgentProxy(endpoint="http://fake-host:8100", approver_key="approver-key")

        class Http:
            def post(self, url, json=None, headers=None):
                sent.append((url, headers))
                return MagicMock(json=lambda: {"id": "loop-0123456789ab", "pending_approval": None})
        proxy._http = Http()
        proxy.approve_loop("loop-0123456789ab", True)
        url, headers = sent[0]
        self.assertTrue(url.endswith("/loop/loop-0123456789ab/approval"))
        self.assertEqual(headers["Authorization"], "Bearer approver-key")
        self.assertFalse(proxy._connected)  # no /info call: an approver may hold no task key


class TestProxy(unittest.TestCase):

    def proxy(self, agent):
        app = create_app(agent)
        with patch("maki.distributed.proxy.Connector", return_value=_make_connector(app)):
            proxy = AgentProxy(endpoint="http://fake-host:8100")
        proxy.poll_interval = 0.01
        return proxy, app

    def test_execute_task_waits_for_an_approval_given_through_the_proxy(self):
        agent = make_agent([_r("", [SAVE]), _r("saved")])
        proxy, _ = self.proxy(agent)
        approver = self.proxy(agent)[0]  # a second client, sharing nothing but the server
        approver._http = proxy._http

        def approve_later():
            pending = wait_for(lambda: proxy.list_approvals())
            approver.answer_approval(pending[0]["id"], True)
        threading.Thread(target=approve_later, daemon=True).start()
        self.assertEqual(proxy.execute_task("save milk", use_plugins=True), "saved")
        self.assertTrue(proxy.approvals)
        self.assertEqual(agent.plugins["notes"].saved, ["milk"])

    def test_answer_approval_refuses_an_id_that_is_not_one(self):
        proxy, _ = self.proxy(make_agent([_r("x")]))
        for bad in ("..", "../loop/x", "a/b", "", "a b", "x" * 201):
            with self.assertRaises(ValueError):
                proxy.answer_approval(bad, True)

    def test_remote_failure_raises_the_matching_error(self):
        proxy, _ = self.proxy(make_agent([MakiTimeoutError("slow")]))
        with self.assertRaises(MakiTimeoutError):
            proxy.execute_task("x", use_plugins=True)

        class Stop(Interceptor):
            def before_model(self, agent, messages):
                return Block("no")
        proxy, _ = self.proxy(make_agent([], extra=[Stop()]))
        with self.assertRaises(MakiAPIError):
            proxy.execute_task("x", use_plugins=True)

    def test_polling_survives_short_outages_and_never_resubmits(self):
        agent = make_agent([_r("done")], approval=True)
        proxy, app = self.proxy(agent)
        real_get = proxy._get
        outages = iter([MakiNetworkError("blip"), MakiTimeoutError("slow")])

        def flaky(path, *a, **k):
            if path.startswith("/tasks/"):
                err = next(outages, None)
                if err:
                    raise err
            return real_get(path, *a, **k)
        proxy._get = flaky
        self.assertEqual(proxy.execute_task("x"), "plain")

        proxy._get = lambda path, *a, **k: (_ for _ in ()).throw(MakiNetworkError("down")) \
            if path.startswith("/tasks/") else real_get(path, *a, **k)
        proxy.poll_retries = 2
        submitted = []
        real_post = proxy._post
        proxy._post = lambda path, *a, **k: submitted.append(path) or real_post(path, *a, **k)
        with self.assertRaises(MakiAPIError) as ctx:  # not retryable: a retry would run the task twice
            proxy.execute_task_with_retry("again", max_retries=3, retry_delay=0)
        self.assertIn("lost contact", str(ctx.exception))
        self.assertEqual(submitted, ["/tasks"])

    def test_a_server_without_approvals_still_uses_execute(self):
        agent = make_agent([_r("direct")], approval=False)
        proxy, app = self.proxy(agent)
        self.assertEqual(proxy.execute_task("x", use_plugins=True), "direct")
        self.assertFalse(proxy.approvals)
        self.assertEqual(app.state.task_jobs._jobs, {})


if __name__ == "__main__":
    unittest.main()
