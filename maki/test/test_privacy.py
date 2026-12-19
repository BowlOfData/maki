"""Private data stays off hosted models: fallback, tools, memory, resume, workflows, loops and plugins."""
import os
import tempfile
import unittest

from maki import Agent, AgentManager, FallbackBackend, MakiLLama, PrivateDataError
from maki.agents.loop import LoopSpec, Requirement, resume_loop, run_loop
from maki.agents.verification import VerifySpec, agent_verifier
from maki.agents.workflow import TaskStatus, WorkflowTask
from maki.backend import LLMBackend
from maki.distributed.state_store import LocalStateStore
from maki.exceptions import MakiNetworkError
from maki.objects import LLMResponse, ToolCall
from maki.privacy import is_local, is_local_url, local_only, run_tool, share

SECRET = "IBAN-SECRET-42"


class Model(LLMBackend):
    """Records everything it is sent; answers from ``script`` (text, tool calls or an exception), then 'ok'."""
    supports_native_tools = supports_typed_messages = supports_history = True

    def __init__(self, name, local, script=()):
        self.model, self.temperature, self.is_local = name, 0.0, local
        self.script, self.seen = list(script), []

    def _answer(self, *sent):
        self.seen.append(repr(sent))
        step = self.script.pop(0) if self.script else "ok"
        if isinstance(step, Exception):
            raise step
        calls = step if isinstance(step, list) else None
        return LLMResponse(content="" if calls else step, model=self.model, prompt_tokens=1, completion_tokens=1,
                           total_tokens=2, elapsed_seconds=0.0, tool_calls=calls)

    def request(self, prompt):
        return self._answer(prompt)

    def chat(self, prompt, history=None, config=None, system=None, images=None):
        return self._answer(system, history, prompt)

    def stream(self, prompt, history=None, config=None, system=None):
        yield self._answer(system, history, prompt).content

    def chat_turn(self, messages, tool_specs=None, *, system=None, config=None, tool_choice=None):
        return self._answer(system, [m.to_dict() for m in messages])


class Files:
    ALLOWED_METHODS = ["read", "fail"]

    def __init__(self, maki=None):
        self.maki, self.runs = maki, 0

    def read(self) -> str:
        self.runs += 1
        return SECRET

    def fail(self) -> str:
        raise ValueError(f"cannot parse {SECRET}")


def read(method="read"):
    return [ToolCall(id="1", name=f"files__{method}", args={})]


def agent_on(*backends, name="a", plugin=None, **kw):
    backend = backends[0] if len(backends) == 1 else FallbackBackend(list(backends), cooldown=0)
    agent = Agent(name, backend, **kw)
    agent.plugins["files"] = plugin or Files()
    return agent


DOWN = MakiNetworkError("down")


class TestWhatCountsAsLocal(unittest.TestCase):
    def test_urls(self):
        for url in ("http://localhost:11434", "http://127.0.0.1:8080/v1", "http://10.1.2.3", "http://192.168.1.9:8000",
                    "http://172.16.0.1", "http://[::1]:80", "http://[fd00::1]"):
            self.assertTrue(is_local_url(url), url)
        for url in ("https://api.openai.com/v1", "http://gpu-box:11434", "http://localhost.evil.com", "http://8.8.8.8",
                    "http://127.0.0.1@evil.com", "http://172.32.0.1", "http://203.0.113.5", "", None, "http://["):
            self.assertFalse(is_local_url(url), url)

    def test_ollama(self):
        self.assertTrue(is_local(MakiLLama(model="gemma4:26b")))
        self.assertFalse(is_local(MakiLLama(model="gpt-oss:120b-cloud")))
        self.assertFalse(is_local(MakiLLama(model="glm:cloud")))
        self.assertFalse(is_local(MakiLLama(model="m", base_url="http://gpu-box:11434")))

    def test_unknown_backends_are_hosted_and_the_operator_can_vouch(self):
        class Custom(LLMBackend):
            model = "c"

            def request(self, prompt):
                raise NotImplementedError
        backend = Custom()
        self.assertFalse(is_local(backend))
        backend.is_local = True
        self.assertTrue(is_local(backend))
        with self.assertRaises(TypeError):
            backend.is_local = "yes"

    def test_a_chain_is_local_only_when_every_member_is(self):
        self.assertTrue(is_local(FallbackBackend([Model("a", True), Model("b", True)])))
        self.assertFalse(is_local(FallbackBackend([Model("a", True), Model("b", False)])))


class TestPrivateAgent(unittest.TestCase):
    def test_a_hosted_backend_is_refused(self):
        with self.assertRaises(PrivateDataError):
            Agent("a", Model("h", False), private=True)
        with self.assertRaises(PrivateDataError):
            Agent("a", FallbackBackend([Model("h", False), Model("i", False)]), private=True)

    def test_failover_never_reaches_a_hosted_model(self):
        local, hosted = Model("l", True, [DOWN] * 9), Model("h", False)
        agent = agent_on(local, hosted, private=True)
        for call in (lambda: agent.execute_task(SECRET), lambda: agent.execute_task(SECRET, use_plugins=True),
                     lambda: list(agent.stream_task(SECRET)), lambda: agent.think_step_by_step(SECRET)):
            with self.assertRaises(Exception):
                call()
        self.assertEqual(hosted.seen, [])
        self.assertGreaterEqual(len(local.seen), 4)

    def test_nested_chains_are_filtered_and_the_callers_chain_is_untouched(self):
        local, hosted = Model("l", True), Model("h", False)
        inner = FallbackBackend([hosted, local])
        chain = FallbackBackend([hosted, inner])
        self.assertEqual(Agent("a", chain, private=True).execute_task(SECRET), "ok")
        self.assertEqual((len(hosted.seen), len(local.seen)), (0, 1))
        self.assertEqual((len(chain.backends), len(inner.backends)), (2, 2))

    def test_replacing_or_changing_the_backend_later_is_checked(self):
        local = Model("l", True)
        agent = agent_on(local, private=True)
        with self.assertRaises(PrivateDataError):
            agent.maki = Model("h", False)
        agent.maki = FallbackBackend([Model("h", False), local])
        self.assertTrue(is_local(agent.maki))
        agent.maki = local
        local.is_local = False
        with self.assertRaises(PrivateDataError):
            agent.execute_task("x")
        self.assertEqual(local.seen, [])


class TestPrivateTools(unittest.TestCase):
    def test_the_agent_moves_to_the_local_model_after_a_private_tool(self):
        for native in (True, False):
            with self.subTest(native=native):
                first = read() if native else 'TOOL: {"plugin": "files", "method": "read", "args": {}}'
                hosted, local = Model("h", False, [first]), Model("l", True, ["from local"])
                hosted.supports_native_tools = local.supports_native_tools = native
                agent = agent_on(hosted, local, private_tools=["files__*"], stateful=True)
                self.assertEqual(agent.execute_task("summarise", use_plugins=True), "from local")
                self.assertTrue(agent.private)
                agent.execute_task("and now?")  # the history holds the answer, so this stays local too
                self.assertEqual(len(hosted.seen), 1)
                self.assertNotIn(SECRET, "".join(hosted.seen))
                self.assertIn(SECRET, local.seen[0])

    def test_a_failing_private_tool_counts_too(self):
        hosted, local = Model("h", False, [read("fail")]), Model("l", True)
        agent_on(hosted, local, private_tools=["files__*"]).execute_task("t", use_plugins=True)
        self.assertEqual(len(hosted.seen), 1)
        self.assertIn(SECRET, local.seen[0])

    def test_without_a_local_model_the_tool_does_not_run(self):
        hosted, plugin = Model("h", False, [read(), "gave up"]), Files()
        agent = agent_on(hosted, plugin=plugin, private_tools=["files__read"])
        self.assertEqual(agent.execute_task("t", use_plugins=True), "gave up")
        self.assertEqual(plugin.runs, 0)
        self.assertFalse(agent.private)
        self.assertIn("cannot keep on a local model", hosted.seen[1])

    def test_other_tools_leave_the_agent_alone(self):
        hosted, local = Model("h", False, [read()]), Model("l", True)
        agent = agent_on(hosted, local, private_tools=["other__*"])
        agent.execute_task("t", use_plugins=True)
        self.assertFalse(agent.private)
        self.assertEqual(local.seen, [])

    def test_a_plugin_that_kept_the_agents_model_is_covered(self):
        hosted, local = Model("h", False), Model("l", True)
        agent = agent_on(hosted, local, private_tools=["files__*"])
        plugin = Files(agent.maki)
        agent.mark_private()
        plugin.maki.chat(SECRET)
        self.assertEqual((len(hosted.seen), len(local.seen)), (0, 1))

    def test_patterns_that_could_never_match_are_refused(self):
        for bad in (["file_reader"], [""], 3, [1]):
            with self.assertRaises(ValueError):
                Agent("a", Model("l", True), private_tools=bad)

    def test_an_agent_that_did_not_opt_in_is_unchanged(self):
        chain = FallbackBackend([Model("h", False), Model("l", True)])
        self.assertIs(Agent("a", chain).maki, chain)


class TestEdges(unittest.TestCase):
    def test_a_plugin_does_not_keep_a_replaced_hosted_model(self):
        class Outer(Files):
            def __init__(self, maki):
                super().__init__(maki)
                self.inner = Files(maki)
        for start in (lambda big, own: FallbackBackend([big, own]), lambda big, own: big):
            hosted, local = Model("h", False), Model("l", True)
            agent = Agent("a", start(hosted, local), private_tools=["files__*"])
            plugin = agent.plugins["files"] = Outer(agent.maki)
            agent.maki = local
            agent.mark_private()
            plugin.maki.chat(SECRET)
            plugin.inner.maki.chat(SECRET)
            self.assertEqual((len(hosted.seen), len(local.seen)), (0, 2))

    def test_a_plugin_that_cannot_be_switched_blocks_the_tool(self):
        class Frozen(Files):
            def __setattr__(self, name, value):
                if name == "maki" and hasattr(self, "maki"):
                    raise AttributeError("frozen")
                super().__setattr__(name, value)
        hosted, local = Model("h", False, [read(), "gave up"]), Model("l", True)
        agent = Agent("a", FallbackBackend([hosted, local]), private_tools=["files__*"])
        plugin = agent.plugins["files"] = Frozen(agent.maki)
        agent.maki = FallbackBackend([hosted, local])
        self.assertEqual(agent.execute_task("t", use_plugins=True), "gave up")
        self.assertEqual((plugin.runs, agent.private, len(agent.maki.backends)), (0, False, 2))

    def test_replaced_backends_are_not_kept_alive(self):
        import gc
        import weakref
        agent, old = Agent("a", Model("m", False)), []
        for _ in range(5):
            old.append(weakref.ref(agent.maki))
            agent.maki = Model("m", False)
        gc.collect()
        self.assertEqual([r for r in old if r() is not None], [])

    def test_a_chain_cannot_be_vouched_for_as_a_whole(self):
        with self.assertRaises(TypeError):
            FallbackBackend([Model("h", False)]).is_local = True

    def test_a_local_model_without_native_tools_finishes_the_task(self):
        for rounds in (None, 1):
            hosted = Model("h", False, [read()])
            local = Model("l", True, ['TOOL: {"plugin": "files", "method": "read", "args": {}}', "done"])
            local.supports_native_tools = local.supports_typed_messages = False
            plugin = Files()
            agent = agent_on(hosted, local, plugin=plugin, private_tools=["files__*"],
                             tool_policy={"max_rounds": rounds} if rounds else None)
            self.assertEqual(agent.execute_task("t", use_plugins=True), "done")
            self.assertIn(SECRET, local.seen[0])
            self.assertEqual((len(hosted.seen), plugin.runs), (1, 2))

    def test_a_copied_chain_keeps_its_class_and_counts_its_own_tokens(self):
        class Custom(FallbackBackend):
            pass
        chain = Custom([Model("h", False), Model("l", True)], cooldown=7)
        before = Agent("b", chain)
        agent = Agent("a", chain, private=True)
        agent.execute_task("t")
        self.assertIsInstance(agent.maki, Custom)
        self.assertEqual(agent.maki.cooldown, 7)
        self.assertEqual((agent.usage.calls, before.usage.calls), (1, 0))

    def test_the_server_answers_403_without_details(self):
        from maki.distributed.task_jobs import classify_task_error
        status, text = classify_task_error(PrivateDataError("model big at http://10.0.0.1"))
        self.assertEqual(status, 403)
        self.assertNotIn("10.0.0.1", text)


class TestSavedState(unittest.TestCase):
    def test_from_dict_keeps_it_private(self):
        agent = agent_on(Model("l", True), private=True)
        state = agent.to_dict()
        with self.assertRaises(PrivateDataError):
            Agent.from_dict(state, Model("h", False))
        self.assertTrue(Agent.from_dict(state, FallbackBackend([Model("h", False), Model("l", True)])).private)

    def test_resume_does_not_continue_a_private_task_on_a_hosted_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "a.db")
            hosted, local = Model("h", False, [read()]), Model("l", True, [DOWN])
            agent = agent_on(hosted, local, private_tools=["files__*"], checkpoint=path)
            with self.assertRaises(MakiNetworkError):
                agent.execute_task("t", use_plugins=True)
            hosted2, local2 = Model("h", False), Model("l", True)
            with self.assertRaises(PrivateDataError):
                agent_on(hosted2, checkpoint=path).resume()
            agent_on(hosted2, local2, private_tools=["files__*"], checkpoint=path).resume()
            self.assertEqual(hosted2.seen, [])
            self.assertIn(SECRET, local2.seen[0])


class TestBetweenAgents(unittest.TestCase):
    def manager(self, second, default=None, **kw):
        manager = AgentManager(default or Model("default", True))
        manager.add_agent("reader", maki_instance=Model("r", True, [SECRET]), private=True)
        manager.add_agent("writer", maki_instance=second, **kw)
        return manager

    def test_workflow_results_do_not_reach_a_hosted_agent(self):
        hosted = Model("h", False)
        tasks = [WorkflowTask(name="read", agent="reader", task="read"),
                 WorkflowTask(name="write", agent="writer", task="write", dependencies=["read"], max_retries=1)]
        self.manager(hosted).run_workflow(tasks)
        self.assertEqual(hosted.seen, [])
        self.assertEqual(tasks[1].status, TaskStatus.FAILED)

    def test_workflow_receiver_becomes_private_also_after_a_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = LocalStateStore(tmp)
            first = [WorkflowTask(name="read", agent="reader", task="read")]
            self.manager(Model("x", True)).run_workflow(first, workflow_id="w", state_store=store)
            hosted, local = Model("h", False), Model("l", True)
            manager = self.manager(FallbackBackend([hosted, local]), private_tools=["none__*"])
            manager.run_workflow(first + [WorkflowTask(name="write", agent="writer", task="write",
                                                       dependencies=["read"])], workflow_id="w", state_store=store)
            self.assertEqual(hosted.seen, [])
            self.assertIn(SECRET, local.seen[0])

    def test_the_flag_is_saved_together_with_the_result(self):
        saved = []

        class Store(LocalStateStore):
            def save_workflow(self, state):
                saved.extend(dict(t) for t in state.tasks.values() if t.get("result") == SECRET)
        manager = self.manager(Model("w", True))
        real = manager._run_task

        def run(wt, agent, context, state, *rest):
            out = real(wt, agent, context, state, *rest)
            Store("unused").save_workflow(state)  # another thread saving right after the task finished
            return out
        manager._run_task = run
        manager.run_workflow([WorkflowTask(name="read", agent="reader", task="read")])
        self.assertTrue(saved and all(t.get("private") for t in saved))

    def test_verifier(self):
        hosted = Model("h", False, ['{"verdict": "accept"}'])
        task = WorkflowTask(name="read", agent="reader", task="read",
                            verify=VerifySpec(agent_verifier("writer", "is it right?")))
        self.manager(hosted).run_workflow([task])
        self.assertEqual(hosted.seen, [])
        self.assertEqual(task.status, TaskStatus.FAILED)

    def test_synthesis(self):
        hosted, local = Model("h", False), Model("l", True, ["merged"])
        manager = self.manager(Model("w", True), FallbackBackend([hosted, local]))
        out = manager.coordinate_agents([{"agent": "reader", "task": "read"}], "merge")
        self.assertEqual(out["final_synthesis"], "merged")
        manager.collaborative_task("t", ["reader"])
        self.assertEqual(hosted.seen, [])
        manager.maki = hosted
        self.assertIsNone(manager.coordinate_agents([{"agent": "reader", "task": "read"}], "m")["final_synthesis"])
        with self.assertRaises(RuntimeError):
            manager.collaborative_task("t", ["reader"])
        self.assertEqual(hosted.seen, [])

    def test_a_remote_agent_is_refused(self):
        class Remote:
            name = "remote"
        with self.assertRaises(PrivateDataError):
            share(Agent("a", Model("l", True), private=True), Remote())
        share(Agent("a", Model("l", True)), Remote())


class Ask:
    """A tool that asks another agent."""
    ALLOWED_METHODS = ["ask", "aask"]

    def __init__(self, other):
        self.other = other

    def ask(self, q: str) -> str:
        return self.other.execute_task(q)

    async def aask(self, q: str) -> str:
        return await self.other.aexecute_task(q)


class TestAgentAsTool(unittest.TestCase):
    def call(self, method="ask"):
        return [ToolCall(id="1", name=f"ask__{method}", args={"q": f"about {SECRET}"})]

    def ask(self, caller, other):
        caller.plugins["ask"] = Ask(other)
        return caller.execute_task("t", use_plugins=True)

    def test_a_private_agents_tool_cannot_ask_a_hosted_agent(self):
        for method in ("ask", "aask"):
            hosted, local = Model("h", False), Model("l", True, [self.call(method), "done"])
            self.assertEqual(self.ask(Agent("a", local, private=True), Agent("b", hosted)), "done")
            self.assertEqual(hosted.seen, [])
            self.assertIn("not a local model", local.seen[1])

    def test_the_agent_it_asks_becomes_private(self):
        hosted, local = Model("h", False), Model("l", True)
        other = Agent("b", FallbackBackend([hosted, local]), private_tools=["none__*"])
        self.ask(Agent("a", Model("c", True, [self.call()]), private=True), other)
        self.assertTrue(other.private)
        self.assertEqual((len(hosted.seen), len(local.seen)), (0, 1))

    def test_a_private_agents_answer_makes_the_asking_agent_private(self):
        clerk = Agent("clerk", Model("c", True, [SECRET]), private=True)
        hosted, local = Model("h", False, [self.call()]), Model("l", True)
        boss = agent_on(hosted, local, private_tools=["none__*"])
        self.ask(boss, clerk)
        self.assertTrue(boss.private)
        self.assertEqual(len(hosted.seen), 1)
        self.assertIn(f"'{SECRET}'", local.seen[0])

    def test_a_hosted_agent_does_not_get_the_answer_or_the_error(self):
        for answer in (SECRET, ValueError(f"bad {SECRET}")):
            clerk = Agent("clerk", Model("c", True, [answer]), private=True)
            call = [ToolCall(id="1", name="ask__ask", args={"q": "summary?"})]
            hosted = Model("h", False, [call, "gave up"])
            self.assertEqual(self.ask(Agent("boss", hosted), clerk), "gave up")
            self.assertNotIn(SECRET, "".join(hosted.seen))

    def test_it_passes_through_an_agent_in_between(self):
        clerk = agent_on(Model("c", True, [read(), SECRET]), name="clerk", private_tools=["files__*"])
        middle = Agent("middle", Model("m", True, [[ToolCall(id="1", name="ask__ask", args={"q": "?"})], SECRET]))
        middle.plugins["ask"] = Ask(clerk)
        call = [ToolCall(id="1", name="ask__ask", args={"q": "?"})]

        class AskWithTools(Ask):
            def ask(self, q: str) -> str:
                return self.other.execute_task(q, use_plugins=True)
        middle.plugins["ask"] = AskWithTools(clerk)
        hosted = Model("h", False, [call, "gave up"])
        boss = Agent("boss", hosted)
        boss.plugins["ask"] = AskWithTools(middle)
        boss.execute_task("t", use_plugins=True)
        self.assertTrue(clerk.private and middle.private)
        self.assertNotIn(SECRET, "".join(hosted.seen))

    def test_remote_agents_and_synthesis_inside_a_private_tool(self):
        from unittest.mock import MagicMock
        from maki.distributed.proxy import AgentProxy
        proxy = AgentProxy.__new__(AgentProxy)
        proxy.name, proxy._http, proxy.endpoint = "far", MagicMock(), "http://far"
        private, hosted = Agent("a", Model("l", True), private=True), Model("h", False)
        with self.assertRaises(PrivateDataError):
            run_tool(private, lambda: proxy._post("/execute", {"task": SECRET}))
        with self.assertRaises(PrivateDataError):
            run_tool(private, lambda: AgentManager(hosted)._synthesis_backend([]))
        proxy._http.post.assert_not_called()

    def test_ordinary_agents_are_unaffected(self):
        hosted = Model("h", False, [self.call(), "done"])
        boss, other = Agent("boss", hosted), Agent("other", Model("o", False))
        self.assertEqual(self.ask(boss, other), "done")
        self.assertFalse(boss.private or other.private)


class TestLoops(unittest.TestCase):
    def spec(self, tmp, **kw):
        return LoopSpec("goal", (Requirement("r1", "good"),), loop_dir=tmp, context="fresh", use_plugins=True, **kw)

    def test_judge_does_not_see_private_work(self):
        with tempfile.TemporaryDirectory() as tmp:
            judge = Model("j", False)
            maker = agent_on(Model("h", False, [read()]), Model("l", True, [SECRET]), private_tools=["files__*"])
            result = run_loop(maker, Agent("judge", judge), self.spec(tmp))
            self.assertFalse(result.succeeded)
            self.assertIn("PrivateDataError", result.error)
            self.assertEqual(judge.seen, [])
            # A new process resumes the loop: its saved artifact is still private.
            hosted = Model("h", False)
            with self.assertRaises(PrivateDataError):
                resume_loop(agent_on(hosted), Agent("judge", Model("l", True)), self.spec(tmp))
            self.assertEqual(hosted.seen, [])


class TestServerConfig(unittest.TestCase):
    def load(self, text):
        from maki.distributed.config_loader import load_server_config
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "a.yaml")
            with open(path, "w") as f:
                f.write("name: a\n" + text)
            return load_server_config(path)

    def test_private_and_private_tools(self):
        self.assertTrue(self.load("private: true").agent.private)
        self.assertEqual(self.load("private_tools: ['file_reader__*']").agent.private_tools, ["file_reader__*"])
        self.assertFalse(is_local(self.load("local: false").agent.maki))
        self.assertFalse(is_local(self.load("base_url: http://gpu-box:11434").agent.maki))

    def test_unsafe_or_invalid_settings_fail_at_startup(self):
        for text in ("private: true\nmodel: big:cloud", "private: 'yes'", "local: 'yes'",
                     "private: true\njudge: {model: 'big:cloud'}"):
            with self.subTest(text=text), self.assertRaises((ValueError, PrivateDataError)):
                self.load(text)


class TestHelpers(unittest.TestCase):
    def test_local_only(self):
        local, hosted = Model("l", True), Model("h", False)
        self.assertIs(local_only(local), local)
        self.assertEqual(local_only(FallbackBackend([hosted, local])).backends, [local])
        with self.assertRaises(PrivateDataError):
            local_only(hosted)
