"""Per-call tool approval: a person says yes or no before a tool call runs.

:class:`ToolApproval` is an interceptor (see :mod:`maki.middleware`). It holds the calls it covers until a
decision arrives, from one of two sources:

* ``ask=``: a function called with ``(agent, call)`` that returns ``True`` (run it), ``False`` (refuse)
  or a string (refuse, with that note for the model). :func:`ask_on_console` asks in the terminal.
* ``store=``: an :class:`~maki.agents.approvals.ApprovalStore`. The call is written as a pending request and
  the run waits (up to ``timeout`` seconds) for someone to answer it, for example from another terminal with
  ``maki approvals list`` / ``maki approvals approve NS TASK`` when the store is a ``LocalApprovalStore``.

A refusal, a timeout or a broken ``ask`` function blocks the call: the model is told why and not to retry it,
and the task goes on. Every approval is for one call: the next call, even an identical one, asks again.

By default only the methods a plugin lists in ``DANGEROUS_METHODS`` need approval (``tools=None``); pass glob
patterns (``["file_writer__*"]``, or ``["*"]`` for every tool) to choose. Approval adds a person on top of the
agent's own checks: a dangerous method still needs ``Agent(allow_dangerous_tools=True)`` to run at all.

    agent = Agent("writer", backend, allow_dangerous_tools=True,
                  middleware=[ToolApproval(ask=ask_on_console)])
"""
import fnmatch
import hashlib
import json
import re
import sys
import threading
import time
from typing import Any, Callable, List, Optional, Sequence, Union

from .connector import redact
from .middleware import Block, Interceptor
from .objects import ToolCall, clip_text

AskResult = Union[bool, str]

_CONSOLE_LOCK = threading.Lock()   # parallel tool calls must not interleave their questions
# Generous on purpose: an approver should see the whole call. A longer one is clipped in the middle, with a marker
# that says how much is hidden.
_SUMMARY_CHARS = 20000
# What could make a call look like another one on a terminal or in a web page: control characters (C0, DEL, C1,
# which includes the one-byte terminal escape), line separators, and invisible or text-direction characters.
_DECEPTIVE = re.compile(r"[\x00-\x1f\x7f-\x9f\u200b-\u200f\u2028-\u202e\u2060-\u2069\ufeff]")


def call_key(call: ToolCall) -> str:
    """A stable hash of what a call would do (name and arguments): an approval is bound to it."""
    payload = json.dumps({"name": call.name, "args": call.args}, sort_keys=True, default=str, ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def describe_call(call: ToolCall, limit: int = _SUMMARY_CHARS) -> str:
    """``plugin__method({"arg": ...})``, clipped, for a person to read. Characters that could disguise the call
    (terminal escapes, text-direction overrides, invisible ones) are shown as ``\\uNNNN`` instead of acted on."""
    text = f"{call.name}({json.dumps(call.args, default=str, ensure_ascii=False)})"
    text = _DECEPTIVE.sub(lambda m: "\\u%04x" % ord(m.group()), text)
    return clip_text(text, limit) or call.name


def ask_on_console(agent: Any, call: ToolCall, *, input_fn: Callable[[str], str] = input,
                   out: Any = None, interactive: Optional[bool] = None) -> AskResult:
    """Ask in the terminal. ``y``/``yes`` runs the call; Enter or ``n`` refuses; any other text refuses with that
    text as the reason. Without a terminal (a service, a pipe) it refuses: nobody is there to say yes."""
    out = out or sys.stderr
    if interactive is None:
        interactive = bool(getattr(sys.stdin, "isatty", lambda: False)())
    if not interactive:
        return "no one is at a terminal to approve it"
    name = getattr(agent, "name", "agent")
    with _CONSOLE_LOCK:
        print(f"\n[{name}] wants to run: {describe_call(call)}", file=out)
        try:
            answer = input_fn("Allow? [y/N, or type a reason to refuse]: ").strip()
        except EOFError:
            return "no one is at a terminal to approve it"
    if answer.lower() in ("y", "yes"):
        return True
    if answer.lower() in ("", "n", "no"):
        return False
    return answer


class ToolApproval(Interceptor):
    """Holds tool calls until a person approves them. See the module docstring.

    Args:
        ask: ``(agent, call) -> True | False | str``. Exclusive with *store*.
        store: an ``ApprovalStore`` someone answers (another process, a UI). Exclusive with *ask*.
        tools: glob patterns of ``plugin__method`` names that need approval; ``None`` (default) means the
            methods a plugin marks as dangerous.
        timeout: seconds to wait for a decision in *store* before refusing (default 300).
        poll_interval: seconds between looks at *store* (default 1).
        namespace: the store's workflow id for this agent's requests; default ``tools-<agent name>``.
    """
    name = "tool_approval"

    def __init__(self, ask: Optional[Callable[[Any, ToolCall], AskResult]] = None, store: Any = None, *,
                 tools: Optional[Sequence[str]] = None, timeout: float = 300.0, poll_interval: float = 1.0,
                 namespace: Optional[str] = None):
        from .agents.approvals import ApprovalStore
        if (ask is None) == (store is None):
            raise ValueError("ToolApproval needs exactly one of ask= or store=")
        if ask is not None and not callable(ask):
            raise ValueError("ask must be a function (agent, call) -> True | False | str")
        if store is not None and not isinstance(store, ApprovalStore):
            raise ValueError("store must be an ApprovalStore")
        if tools is not None:
            if isinstance(tools, str):
                tools = [tools]
            if not all(isinstance(t, str) and t for t in tools):
                raise ValueError("tools must be a list of non-empty name patterns")
        for value, what in ((timeout, "timeout"), (poll_interval, "poll_interval")):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
                raise ValueError(f"{what} must be a positive number of seconds")
        if namespace is not None and (not isinstance(namespace, str) or not namespace):
            raise ValueError("namespace must be a non-empty string")
        self.ask = ask
        self.store = store
        self.tools: Optional[List[str]] = list(tools) if tools is not None else None
        self.timeout = float(timeout)
        self.poll_interval = float(poll_interval)
        self.namespace = namespace
        self._lock = threading.Lock()   # one decision is used by one call, also with parallel tool calls

    def needs_approval(self, agent: Any, call: ToolCall) -> bool:
        if self.tools is not None:
            return any(fnmatch.fnmatchcase(call.name, pattern) for pattern in self.tools)
        plugin_name, _, method = call.name.partition("__")
        plugin = (getattr(agent, "plugins", None) or {}).get(plugin_name)
        dangerous = getattr(plugin, "DANGEROUS_METHODS", None)
        return isinstance(dangerous, (list, set, tuple, frozenset)) and method in dangerous

    @staticmethod
    def _agent_would_refuse(agent: Any, call: ToolCall) -> bool:
        """True when the agent's own checks will refuse the call anyway (unknown plugin, method not allowed,
        dangerous without ``allow_dangerous_tools``, bad arguments): then nobody is asked for nothing."""
        validate = getattr(agent, "_validate_plugin_call", None)
        plugins = getattr(agent, "plugins", None)
        if not callable(validate) or not isinstance(plugins, dict):
            return False
        plugin_name, _, method = call.name.partition("__")
        plugin = plugins.get(plugin_name)
        if plugin is None or validate(plugin, plugin_name, method, call.args):
            return True
        try:  # the argument check the agent runs right before the call
            from .agents.tool_schema import coerce_args
            _, problem = coerce_args(getattr(plugin, method), call.args)
        except Exception:
            return False  # unsure: ask
        return bool(problem)

    def before_tool(self, agent: Any, call: ToolCall) -> Optional[Block]:
        if not self.needs_approval(agent, call) or self._agent_would_refuse(agent, call):
            return None
        if self.ask is not None:
            return self._from_ask(agent, call)
        return self._from_store(agent, call)

    def _from_ask(self, agent: Any, call: ToolCall) -> Optional[Block]:
        answer = self.ask(agent, call)  # type: ignore[misc]
        if answer is True:
            return None
        if answer is False:
            return Block("a person refused this call")
        if isinstance(answer, str):
            return Block(f"a person refused this call: {answer.strip() or 'no reason given'}")
        raise TypeError(f"ask returned {type(answer).__name__}; it must return True, False or a string")

    def _from_store(self, agent: Any, call: ToolCall) -> Optional[Block]:
        from .agents.approvals import ApprovalDecision, ApprovalStore
        store = self.store
        assert isinstance(store, ApprovalStore)
        namespace = self.namespace or f"tools-{getattr(agent, 'name', 'agent')}"
        key = call_key(call)
        task = f"{call.name}-{key[:12]}"  # URL-safe: it is the id of /approvals/{id}
        summary = redact(describe_call(call))  # an approver needs the content, not credentials in URLs
        deadline = time.monotonic() + self.timeout
        with self._lock:
            # Only a decision on a request that is open while this call waits counts. A decision already on file
            # (a late answer to a call that timed out, say) belongs to an earlier call: drop it and ask again.
            stale = store.get(namespace, task)
            if stale is not None and stale.status != "pending":
                store.forget(namespace, task)
        while True:
            with self._lock:
                # The look and, on timeout, the removal happen under one lock, which answer() takes too: an answer
                # either lands before (and counts) or finds no request (and is told so), never in between.
                decision = store.check(namespace, task, key, summary)
                if decision is not ApprovalDecision.PENDING:
                    record = store.get(namespace, task)
                    store.forget(namespace, task)  # this decision is spent: the next call asks again
                    note = (record.note if record else "").strip()
                    if decision is ApprovalDecision.APPROVED:
                        return None
                    return Block("a person refused this call" + (f": {note}" if note else ""))
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    store.forget(namespace, task)  # nobody answered: the request goes, the call is refused
                    return Block(f"no one approved it within {self.timeout:g} seconds")
            time.sleep(min(self.poll_interval, remaining))

    def answer(self, agent_name: str, task: str, approve: bool, *, note: str = "", by: str = "user") -> Any:
        """Decide a pending request of this interceptor's store, atomically with the waiting call's own looks.
        Raises ``KeyError`` when no such request is pending (answered already, timed out, never made) and
        ``ValueError`` when it changed since it was shown. Returns the updated record."""
        store = self.store
        if store is None:
            raise ValueError("answer() needs a store-backed ToolApproval")
        namespace = self.namespace or f"tools-{agent_name}"
        with self._lock:
            record = store.get(namespace, task)
            if record is None or record.status != "pending":
                raise KeyError(task)
            if approve:
                return store.approve(namespace, task, key=record.key, by=by, note=note)
            return store.reject(namespace, task, key=record.key, by=by, note=note)


# ----------------------------------------------------------------------
# maki approvals list | approve | reject
# ----------------------------------------------------------------------

def add_cli_arguments(parser: Any) -> None:
    sub = parser.add_subparsers(dest="approvals_command", metavar="<action>")
    listing = sub.add_parser("list", help="pending requests")
    listing.add_argument("namespace", nargs="?", help="only this namespace (e.g. tools-<agent name>)")
    listing.add_argument("--dir", default="~/.maki/approvals", help="the LocalApprovalStore folder")
    for action in ("approve", "reject"):
        p = sub.add_parser(action, help=f"{action} a pending request")
        p.add_argument("--dir", default="~/.maki/approvals", help="the LocalApprovalStore folder")
        p.add_argument("namespace")
        p.add_argument("task")
        p.add_argument("--note", default="", help="a reason, passed to the model on a refusal")
        p.add_argument("--by", default="cli", help="who decided (recorded)")
        if action == "approve":
            p.add_argument("--ttl", type=float, default=None, help="seconds the approval stays valid")


def run_cli(args: Any, out: Any = None) -> int:
    from .agents.approvals import LocalApprovalStore
    from .trace import _printable
    out = out or sys.stdout
    command = getattr(args, "approvals_command", None)
    if command not in ("list", "approve", "reject"):
        print("usage: maki approvals {list,approve,reject} ...", file=sys.stderr)
        return 2
    store = LocalApprovalStore(args.dir)
    if command == "list":
        pending = store.list_pending(args.namespace)
        if not pending:
            print("no pending requests", file=out)
        for rec in sorted(pending, key=lambda r: r.requested_at):
            age = max(0, int(time.time() - rec.requested_at))
            print(_printable(f"{rec.workflow_id}  {rec.task}  {age}s ago  {rec.summary}"), file=out)
        return 0
    try:
        record = store.get(args.namespace, args.task)
        if record is None or record.status != "pending":
            print(f"Error: no pending request {args.namespace} {args.task}", file=sys.stderr)
            return 1
        if command == "approve":
            store.approve(args.namespace, args.task, key=record.key, by=args.by, ttl_seconds=args.ttl, note=args.note)
        else:
            store.reject(args.namespace, args.task, key=record.key, by=args.by, note=args.note)
    except (KeyError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(f"{'approved' if command == 'approve' else 'rejected'} {args.namespace} {args.task}", file=out)
    return 0
