"""Per-call tool approval: ask=, store= (with timeout), the console asker and the `maki approvals` CLI."""

import io
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

from maki.agents import Agent
from maki.agents.approvals import InMemoryApprovalStore, LocalApprovalStore
from maki.agents.tool_policy import ToolPolicy
from maki.objects import LLMResponse, ToolCall
from maki.tool_approval import ToolApproval, ask_on_console, call_key, describe_call, run_cli


def _r(content, calls=None):
    r = LLMResponse(content=content, model="t", prompt_tokens=0, completion_tokens=0,
                    total_tokens=0, elapsed_seconds=0.0)
    r.tool_calls = calls
    return r


class Plugin:
    ALLOWED_METHODS = ["read", "write"]
    DANGEROUS_METHODS = ["write"]

    def __init__(self):
        self.calls = []

    def read(self, path: str = "") -> str:
        self.calls.append(("read", path))
        return "content"

    def write(self, path: str = "", text: str = "") -> str:
        self.calls.append(("write", path, text))
        return "written"


def typed_backend(script):
    backend = MagicMock()
    backend.supports_native_tools = True
    backend.supports_typed_messages = True
    backend.sent = []
    steps = list(script)

    def chat_turn(messages, tools, system=None, **kw):
        backend.sent.append([m.to_dict() for m in messages])
        return steps.pop(0)
    backend.chat_turn.side_effect = chat_turn
    return backend


WRITE = ToolCall("c1", "p__write", {"path": "a.txt", "text": "hi"})
READ = ToolCall("c2", "p__read", {"path": "a.txt"})


def agent_with(script, approval, plugin=None, dangerous=True, **kw):
    agent = Agent("writer", typed_backend(script), allow_dangerous_tools=dangerous, middleware=[approval], **kw)
    agent.plugins["p"] = plugin or Plugin()
    return agent


def last_tool_result(agent):
    return [m for m in agent.maki.sent[-1] if m["role"] == "tool"][-1]["content"]


class TestAsk(unittest.TestCase):

    def test_approved_call_runs(self):
        asked = []
        plugin = Plugin()
        agent = agent_with([_r("", [WRITE]), _r("done")],
                           ToolApproval(ask=lambda a, c: asked.append(c.name) or True), plugin)
        self.assertEqual(agent.execute_task("t", use_plugins=True), "done")
        self.assertEqual(asked, ["p__write"])
        self.assertEqual(plugin.calls, [("write", "a.txt", "hi")])

    def test_refused_call_is_not_run_and_the_model_hears_why(self):
        for answer, expected in ((False, "a person refused this call."), ("wrong folder", "refused this call: wrong folder"),
                                 ("   ", "no reason given")):
            plugin = Plugin()
            agent = agent_with([_r("", [WRITE]), _r("ok")], ToolApproval(ask=lambda a, c, x=answer: x), plugin)
            agent.execute_task("t", use_plugins=True)
            self.assertEqual(plugin.calls, [])
            self.assertIn(expected, last_tool_result(agent))
            self.assertIn("Do not repeat this call", last_tool_result(agent))

    def test_only_dangerous_methods_by_default(self):
        asked = []
        plugin = Plugin()
        agent = agent_with([_r("", [READ]), _r("ok")], ToolApproval(ask=lambda a, c: asked.append(1) or False), plugin)
        agent.execute_task("t", use_plugins=True)
        self.assertEqual(asked, [])
        self.assertEqual(plugin.calls, [("read", "a.txt")])

    def test_patterns_choose_the_tools(self):
        approval = ToolApproval(ask=lambda a, c: False, tools=["p__read"])
        plugin = Plugin()
        agent_with([_r("", [READ, WRITE]), _r("ok")], approval, plugin).execute_task("t", use_plugins=True)
        self.assertEqual(plugin.calls, [("write", "a.txt", "hi")])
        everything = ToolApproval(ask=lambda a, c: False, tools="*")
        plugin = Plugin()
        agent_with([_r("", [READ, WRITE]), _r("ok")], everything, plugin).execute_task("t", use_plugins=True)
        self.assertEqual(plugin.calls, [])

    def test_nobody_is_asked_for_a_call_the_agent_refuses_anyway(self):
        asked = []
        ask = ToolApproval(ask=lambda a, c: asked.append(c.name) or True, tools=["*"])
        calls = [WRITE, ToolCall("c3", "p__delete", {}), ToolCall("c4", "nope__x", {}),
                 ToolCall("c5", "p__read", {"path": "x", "bogus": 1})]
        plugin = Plugin()
        agent_with([_r("", calls), _r("ok")], ask, plugin, dangerous=False).execute_task("t", use_plugins=True)
        self.assertEqual(asked, [])  # write needs allow_dangerous_tools; delete/nope/bad args are refused by the agent
        self.assertEqual(plugin.calls, [])

    def test_a_broken_ask_blocks_the_call(self):
        for ask in (lambda a, c: 1 / 0, lambda a, c: None, lambda a, c: 1):
            plugin = Plugin()
            agent = agent_with([_r("", [WRITE]), _r("ok")], ToolApproval(ask=ask), plugin)
            agent.execute_task("t", use_plugins=True)
            self.assertEqual(plugin.calls, [])
            self.assertIn("tool_approval", last_tool_result(agent))

    def test_every_call_is_asked_even_identical_ones(self):
        answers = iter([True, False])
        plugin = Plugin()
        agent = agent_with([_r("", [WRITE]), _r("", [WRITE]), _r("ok")], ToolApproval(ask=lambda a, c: next(answers)),
                           plugin)
        agent.execute_task("t", use_plugins=True)
        self.assertEqual(plugin.calls, [("write", "a.txt", "hi")])

    def test_a_host_without_agent_checks_is_asked(self):
        asked = []
        approval = ToolApproval(ask=lambda a, c: asked.append(c.name) or False, tools=["*"])
        self.assertIsNotNone(approval.before_tool(SimpleNamespace(name="x"), WRITE))
        self.assertEqual(asked, ["p__write"])

    def test_when_the_argument_check_cannot_run_a_person_is_asked(self):
        class Ghost(Plugin):
            ALLOWED_METHODS = ["read", "write", "ghost"]
        asked = []
        agent = agent_with([_r("", [ToolCall("g", "p__ghost", {})]), _r("ok")],
                           ToolApproval(ask=lambda a, c: asked.append(c.name) or False, tools=["*"]), Ghost())
        agent.execute_task("t", use_plugins=True)
        self.assertEqual(asked, ["p__ghost"])

    def test_validation(self):
        for kwargs in ({}, {"ask": lambda a, c: True, "store": InMemoryApprovalStore()}, {"ask": "yes"},
                       {"store": object()}, {"ask": lambda a, c: True, "tools": [""]},
                       {"ask": lambda a, c: True, "timeout": 0}, {"ask": lambda a, c: True, "poll_interval": True},
                       {"ask": lambda a, c: True, "namespace": ""}):
            with self.assertRaises(ValueError, msg=kwargs):
                ToolApproval(**kwargs)


class TestStore(unittest.TestCase):

    def _answer_when_pending(self, store, decide, delay=0.05, namespace="tools-writer"):
        def worker():
            for _ in range(200):
                pending = store.list_pending(namespace)
                if pending:
                    decide(pending[0])
                    return
                time.sleep(delay)
        t = threading.Thread(target=worker, daemon=True)
        t.start()
        return t

    def test_waits_for_an_approval_from_elsewhere(self):
        store = InMemoryApprovalStore()
        plugin = Plugin()
        agent = agent_with([_r("", [WRITE]), _r("done")], ToolApproval(store=store, timeout=10, poll_interval=0.02), plugin)
        self._answer_when_pending(store, lambda rec: store.approve(rec.workflow_id, rec.task, key=rec.key))
        self.assertEqual(agent.execute_task("t", use_plugins=True), "done")
        self.assertEqual(plugin.calls, [("write", "a.txt", "hi")])
        self.assertEqual(store.list_pending(), [])

    def test_rejection_note_reaches_the_model(self):
        store = InMemoryApprovalStore()
        plugin = Plugin()
        agent = agent_with([_r("", [WRITE]), _r("ok")], ToolApproval(store=store, timeout=10, poll_interval=0.02), plugin)
        self._answer_when_pending(store, lambda rec: store.reject(rec.workflow_id, rec.task, note="use b.txt"))
        agent.execute_task("t", use_plugins=True)
        self.assertEqual(plugin.calls, [])
        self.assertIn("use b.txt", last_tool_result(agent))

    def test_timeout_refuses_and_closes_the_request(self):
        store = InMemoryApprovalStore()
        plugin = Plugin()
        agent = agent_with([_r("", [WRITE]), _r("ok")], ToolApproval(store=store, timeout=0.1, poll_interval=0.02),
                           plugin)
        started = time.monotonic()
        agent.execute_task("t", use_plugins=True)
        self.assertLess(time.monotonic() - started, 2)
        self.assertEqual(plugin.calls, [])
        self.assertIn("within 0.1 seconds", last_tool_result(agent))
        self.assertEqual(store.list_pending(), [])
        key = call_key(WRITE)
        self.assertIsNone(store.get("tools-writer", f"p__write-{key[:12]}"))  # nobody answered: the request is gone

    def test_answer_goes_through_the_lock_and_refuses_a_late_answer(self):
        store = InMemoryApprovalStore()
        approval = ToolApproval(store=store, timeout=10, poll_interval=0.02)
        plugin = Plugin()
        agent = agent_with([_r("", [WRITE]), _r("done")], approval, plugin)

        def decide(rec):
            self.assertEqual(approval.answer("writer", rec.task, True, by="tester").status, "approved")
            with self.assertRaises(KeyError):  # decided already: a second answer is refused
                approval.answer("writer", rec.task, False)
        self._answer_when_pending(store, decide)
        self.assertEqual(agent.execute_task("t", use_plugins=True), "done")
        self.assertEqual(plugin.calls, [("write", "a.txt", "hi")])
        # after the call the request is gone: a late answer is told so instead of being silently lost
        with self.assertRaises(KeyError):
            approval.answer("writer", f"p__write-{call_key(WRITE)[:12]}", True)
        with self.assertRaises(ValueError):
            ToolApproval(ask=lambda a, c: True).answer("writer", "x", True)

    def test_an_answer_racing_the_timeout_is_either_used_or_refused_never_lost(self):
        # The waiting call's last look runs past the deadline; an answer sent meanwhile must not be reported
        # as accepted while the call is refused.
        class SlowStore(InMemoryApprovalStore):
            slow = False

            def check(self, *a, **kw):
                decision = super().check(*a, **kw)
                if self.slow:
                    looking.set()
                    time.sleep(0.3)  # the deadline passes during this look
                return decision

        looking = threading.Event()
        store = SlowStore()
        approval = ToolApproval(store=store, timeout=0.2, poll_interval=0.5)
        plugin = Plugin()
        agent = agent_with([_r("", [WRITE]), _r("done")], approval, plugin)
        outcome = []

        def racer():
            looking.wait(10)
            task = f"p__write-{call_key(WRITE)[:12]}"
            try:
                outcome.append(approval.answer("writer", task, True).status)
            except KeyError:
                outcome.append("too late")
        store.slow = True
        threading.Thread(target=racer, daemon=True).start()
        agent.execute_task("t", use_plugins=True)
        deadline = time.monotonic() + 5
        while not outcome and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertEqual(outcome, ["too late"])
        self.assertEqual(plugin.calls, [])
        self.assertIn("within 0.2 seconds", last_tool_result(agent))

    def test_an_approval_is_used_once_and_spent_requests_are_removed(self):
        store = InMemoryApprovalStore()
        plugin = Plugin()
        approval = ToolApproval(store=store, timeout=0.3, poll_interval=0.01)
        self._answer_when_pending(store, lambda rec: store.approve(rec.workflow_id, rec.task, key=rec.key), delay=0.01)
        agent_with([_r("", [WRITE]), _r("", [WRITE]), _r("ok")], approval, plugin).execute_task("t", use_plugins=True)
        self.assertEqual(plugin.calls, [("write", "a.txt", "hi")])  # the second identical call waited and timed out
        self.assertEqual(store._records, {})                         # nothing piles up in the store

    def test_a_decision_already_on_file_is_not_reused(self):
        for decide in ("approve", "reject"):
            store = InMemoryApprovalStore()
            key = call_key(WRITE)
            task = f"p__write-{key[:12]}"
            store.check("tools-writer", task, key)  # an earlier call's request, answered after it gave up
            getattr(store, decide)("tools-writer", task, key=key)
            plugin = Plugin()
            agent = agent_with([_r("", [WRITE]), _r("ok")], ToolApproval(store=store, timeout=0.1, poll_interval=0.01),
                               plugin)
            agent.execute_task("t", use_plugins=True)
            self.assertEqual(plugin.calls, [], decide)
            self.assertIn("within 0.1 seconds", last_tool_result(agent), decide)  # it asked again, nobody answered

    def test_a_pending_request_from_before_is_reused(self):
        store = InMemoryApprovalStore()
        key = call_key(WRITE)
        task = f"p__write-{key[:12]}"
        store.check("tools-writer", task, key, "from a run that was killed")
        plugin = Plugin()
        approval = ToolApproval(store=store, timeout=5, poll_interval=0.01)
        looked = threading.Event()
        original_check = store.check
        store.check = lambda *a, **k: (looked.set(), original_check(*a, **k))[1]

        def answer_while_waiting():
            looked.wait(5)
            store.approve("tools-writer", task, key=key)
        threading.Thread(target=answer_while_waiting, daemon=True).start()
        agent_with([_r("", [WRITE]), _r("ok")], approval, plugin).execute_task("t", use_plugins=True)
        self.assertEqual(plugin.calls, [("write", "a.txt", "hi")])
        self.assertIsNone(store.get("tools-writer", task))

    def test_a_changed_call_needs_its_own_approval(self):
        self.assertNotEqual(call_key(WRITE), call_key(ToolCall("x", "p__write", {"path": "a.txt", "text": "HI"})))
        self.assertEqual(call_key(WRITE), call_key(ToolCall("other-id", "p__write", {"text": "hi", "path": "a.txt"})))

    def test_parallel_identical_calls_cannot_share_one_approval(self):
        store = InMemoryApprovalStore()
        plugin = Plugin()
        calls = [ToolCall(f"c{i}", "p__write", {"path": "a.txt", "text": "hi"}) for i in range(4)]
        approval = ToolApproval(store=store, tools=["p__write"], timeout=0.4, poll_interval=0.01)
        self._answer_when_pending(store, lambda rec: store.approve(rec.workflow_id, rec.task, key=rec.key), delay=0.01)
        agent = Agent("writer", typed_backend([_r("", calls), _r("ok")]), allow_dangerous_tools=True,
                      middleware=[approval], tool_policy=ToolPolicy(parallel=True))
        agent.plugins["p"] = plugin
        agent.execute_task("t", use_plugins=True)
        self.assertEqual(len(plugin.calls), 1)

    def test_summary_masks_credentials_in_urls(self):
        store = InMemoryApprovalStore()
        call = ToolCall("c", "p__write", {"path": "a.txt", "text": "see https://x.test/?api_key=SEKRET"})
        approval = ToolApproval(store=store, timeout=0.05, poll_interval=0.01)
        seen = []
        original = store.check
        store.check = lambda *a, **k: seen.append(a[3] if len(a) > 3 else k.get("summary")) or original(*a, **k)
        approval.before_tool(agent_with([], approval), call)
        self.assertNotIn("SEKRET", seen[0])
        self.assertIn("api_key=***", seen[0])

    def test_namespace(self):
        store = InMemoryApprovalStore()
        agent = agent_with([_r("", [WRITE]), _r("ok")],
                           ToolApproval(store=store, timeout=0.05, poll_interval=0.01, namespace="team"), Plugin())
        agent.execute_task("t", use_plugins=True)
        self.assertEqual(store.list_pending("team"), [])
        approval = ToolApproval(store=store, timeout=5, poll_interval=0.01, namespace="team")
        self._answer_when_pending(store, lambda rec: store.approve(rec.workflow_id, rec.task, key=rec.key),
                                  namespace="team")
        self.assertIsNone(approval.before_tool(agent, WRITE))


class TestForget(unittest.TestCase):

    def test_local_store_forgets_one_request_and_removes_an_empty_file(self):
        with tempfile.TemporaryDirectory() as folder:
            store = LocalApprovalStore(folder)
            store.check("ns", "a", "k1")
            store.check("ns", "b", "k2")
            store.forget("ns", "a")
            self.assertIsNone(store.get("ns", "a"))
            self.assertIsNotNone(store.get("ns", "b"))
            store.forget("ns", "missing")
            store.forget("ns", "b")
            self.assertEqual([f for f in os.listdir(folder) if f != ".lock"], [])  # the lock file stays
            store.forget("ns", "b")  # nothing left: no error

    def test_a_store_without_delete_marks_the_request_finished(self):
        from maki.agents.approvals import ApprovalStore

        class Minimal(InMemoryApprovalStore):
            forget = ApprovalStore.forget
        store = Minimal()
        store.check("ns", "a", "k")
        store.approve("ns", "a", key="k")
        store.forget("ns", "a")
        self.assertEqual(store.get("ns", "a").status, "forgotten")
        self.assertEqual(store.check("ns", "a", "k").value, "pending")  # a fresh request, not the old approval


_WRITER = """
import sys
from maki.agents.approvals import LocalApprovalStore
store = LocalApprovalStore(sys.argv[1])
for i in range(int(sys.argv[3])):
    store.check("shared", f"{sys.argv[2]}-{i}", "k", "s")
"""


class TestLocalStoreAcrossProcesses(unittest.TestCase):
    def test_concurrent_processes_lose_no_request(self):
        # The agent and `maki approvals` are separate processes writing the same workflow file. Each update is a
        # read-modify-write; without a lock both see the old file and one write drops the other's request.
        with tempfile.TemporaryDirectory() as d:
            env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
            procs = [subprocess.Popen([sys.executable, "-c", _WRITER, d, f"p{n}", "25"], env=env)
                     for n in range(4)]
            for proc in procs:
                self.assertEqual(proc.wait(timeout=120), 0)
            tasks = {r.task for r in LocalApprovalStore(d).list_pending("shared")}
            self.assertEqual(len(tasks), 100)

    def test_lock_file_is_not_read_as_a_workflow(self):
        with tempfile.TemporaryDirectory() as d:
            store = LocalApprovalStore(d)
            store.check("wf", "t", "k", "s")
            self.assertTrue(os.path.exists(os.path.join(d, ".lock")))
            self.assertEqual([r.task for r in store.list_pending()], ["t"])


class TestConsole(unittest.TestCase):

    def test_answers(self):
        agent = SimpleNamespace(name="writer")
        for typed, expected in (("y", True), ("YES", True), ("", False), ("n", False), ("not that file", "not that file")):
            out = io.StringIO()
            result = ask_on_console(agent, WRITE, input_fn=lambda prompt, t=typed: t, out=out, interactive=True)
            self.assertEqual(result, expected, typed)
            self.assertIn("[writer] wants to run: p__write(", out.getvalue())

    def test_without_a_terminal_on_stdin_it_refuses_without_prompting(self):
        from unittest.mock import patch
        prompted = []
        with patch("sys.stdin", io.StringIO("y\n")):
            result = ask_on_console(None, WRITE, input_fn=lambda p: prompted.append(p) or "y", out=io.StringIO())
        self.assertIsInstance(result, str)
        self.assertEqual(prompted, [])

    def test_no_terminal_refuses(self):
        self.assertIsInstance(ask_on_console(None, WRITE, interactive=False), str)

        def eof(prompt):
            raise EOFError
        self.assertIsInstance(ask_on_console(None, WRITE, input_fn=eof, out=io.StringIO(), interactive=True), str)

    def test_describe_shows_disguising_characters_instead_of_acting_on_them(self):
        call = ToolCall("", "p__write", {"path": "a.txt\u202etxt.exe", "text": "x\x9b2Ky\u2028z\u200b"})
        text = describe_call(call)
        for bad in ("\u202e", "\x9b", "\u2028", "\u200b"):
            self.assertNotIn(bad, text)
        for shown in ("\\u202e", "\\u009b", "\\u2028", "\\u200b"):
            self.assertIn(shown, text)
        self.assertIn("é", describe_call(ToolCall("", "p__write", {"text": "café"})))  # ordinary text stays

    def test_a_long_call_is_shown_whole_up_to_a_generous_limit(self):
        self.assertNotIn("omitted", describe_call(ToolCall("", "p__write", {"text": "x" * 15000})))
        self.assertIn("omitted", describe_call(ToolCall("", "p__write", {"text": "x" * 30000})))

    def test_describe_is_clipped(self):
        text = describe_call(ToolCall("", "p__write", {"text": "x" * 5000}), limit=100)
        self.assertLessEqual(len(text), 140)
        self.assertTrue(text.startswith("p__write("))


class TestCli(unittest.TestCase):

    def setUp(self):
        self._dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._dir.cleanup)
        self.store = LocalApprovalStore(self._dir.name)
        self.key = call_key(WRITE)
        self.task = f"p__write-{self.key[:12]}"
        self.store.check("tools-writer", self.task, self.key, describe_call(WRITE))

    def _run(self, *argv):
        import argparse
        from maki.tool_approval import add_cli_arguments
        parser = argparse.ArgumentParser()
        add_cli_arguments(parser)
        out = io.StringIO()
        args = [*argv, "--dir", self._dir.name] if argv else []
        code = run_cli(parser.parse_args(args), out=out)
        return code, out.getvalue()

    def test_list_approve_reject(self):
        code, text = self._run("list")
        self.assertEqual(code, 0)
        self.assertIn(self.task, text)
        self.assertIn("p__write(", text)
        code, text = self._run("approve", "tools-writer", self.task, "--note", "fine")
        self.assertEqual(code, 0)
        self.assertEqual(text.strip(), f"approved tools-writer {self.task}")
        self.assertEqual(self.store.get("tools-writer", self.task).status, "approved")
        self.assertEqual(self._run("list")[1].strip(), "no pending requests")
        code, _ = self._run("reject", "tools-writer", self.task)
        self.assertEqual(code, 1)  # no longer pending

    def test_reject_and_unknown(self):
        expected = (0, f"rejected tools-writer {self.task}\n")
        self.assertEqual(self._run("reject", "tools-writer", self.task, "--note", "no"), expected)
        self.assertEqual(self.store.get("tools-writer", self.task).note, "no")
        self.assertEqual(self._run("approve", "tools-writer", "nothing")[0], 1)
        self.assertEqual(self._run()[0], 2)

    def test_list_filters_by_namespace(self):
        self.assertEqual(self._run("list", "other")[1].strip(), "no pending requests")

    def test_an_answer_through_the_cli_reaches_a_waiting_agent(self):
        plugin = Plugin()
        store = LocalApprovalStore(self._dir.name)
        store.forget("tools-writer", self.task)
        agent = agent_with([_r("", [WRITE]), _r("done")], ToolApproval(store=store, timeout=10, poll_interval=0.02), plugin)

        def approve_later():
            for _ in range(200):
                if store.list_pending("tools-writer"):
                    self._run("approve", "tools-writer", self.task)
                    return
                time.sleep(0.02)
        threading.Thread(target=approve_later, daemon=True).start()
        self.assertEqual(agent.execute_task("t", use_plugins=True), "done")
        self.assertEqual(plugin.calls, [("write", "a.txt", "hi")])


if __name__ == "__main__":
    unittest.main()
