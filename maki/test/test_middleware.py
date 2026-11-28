"""Interceptors: before_model / after_model / before_tool, fail-closed, built-ins and the YAML section."""

import os
import tempfile
import time
import unittest
from unittest.mock import MagicMock, patch

from maki.agents import Agent
from maki.agents.tool_policy import ToolPolicy
from maki.callbacks import AgentCallback
from maki.middleware import (BUILTIN_INTERCEPTORS, Block, DenyTools, Interceptor, InterceptorBlocked,
                             InterceptorChain, InterceptorError, MaxArgChars, Redact, build_interceptors)
from maki.objects import LLMResponse, Message, ToolCall


def _r(content, calls=None):
    r = LLMResponse(content=content, model="t", prompt_tokens=0, completion_tokens=0,
                    total_tokens=0, elapsed_seconds=0.0)
    r.tool_calls = calls
    return r


class Plugin:
    ALLOWED_METHODS = ["add", "wipe"]
    DANGEROUS_METHODS = ["wipe"]

    def __init__(self):
        self.calls = []

    def add(self, a: int = 0, b: int = 0, note: str = "") -> str:
        self.calls.append(("add", a, b, note))
        return str(a + b)

    def wipe(self) -> str:
        self.calls.append(("wipe",))
        return "wiped"


def typed_backend(script):
    backend = MagicMock()
    backend.supports_native_tools = True
    backend.supports_typed_messages = True
    backend.sent = []
    steps = list(script)

    def chat_turn(messages, tools, system=None, **kw):
        backend.sent.append({"system": system, "messages": [m.to_dict() for m in messages]})
        return steps.pop(0)
    backend.chat_turn.side_effect = chat_turn
    return backend


def agent_with(script, *interceptors, plugin=None, **kw):
    agent = Agent("worker", typed_backend(script), middleware=list(interceptors), **kw)
    agent.plugins["p"] = plugin or Plugin()
    return agent


def plain_agent(*interceptors, reply="answer", **kw):
    backend = MagicMock()
    backend.supports_native_tools = False
    backend.chat.return_value = _r(reply)
    backend.chat_collect.return_value = _r(reply)
    return Agent("worker", backend, middleware=list(interceptors), **kw)


ADD = ToolCall("c1", "p__add", {"a": 2, "b": 3})


class Tag(Interceptor):
    """Records the order its hooks ran in and appends its tag to what it sees."""
    def __init__(self, tag, log):
        self.tag, self.log = tag, log

    def after_model(self, agent, response):
        self.log.append(self.tag)
        r = _r(response.content + self.tag)
        return r

    def before_model(self, agent, messages):
        self.log.append(self.tag)
        return messages


class TestToolHook(unittest.TestCase):

    def test_blocked_tool_is_not_run_and_the_model_gets_the_reason(self):
        class NoAdd(Interceptor):
            def before_tool(self, agent, call):
                return Block("adding is switched off")
        plugin = Plugin()
        agent = agent_with([_r("", [ADD]), _r("done without it")], NoAdd(), plugin=plugin)
        self.assertEqual(agent.execute_task("t", use_plugins=True), "done without it")
        self.assertEqual(plugin.calls, [])
        tool_message = agent.maki.sent[1]["messages"][-1]
        self.assertEqual(tool_message["role"], "tool")
        self.assertIn("adding is switched off", tool_message["content"])
        self.assertIn("Do not repeat this call", tool_message["content"])

    def test_blocked_call_fires_tool_callbacks(self):
        events = []

        class Spy(AgentCallback):
            def on_tool_start(self, agent, call):
                events.append(("start", call.name))

            def on_tool_error(self, agent, call, error, seconds):
                events.append(("error", type(error).__name__))
        agent = agent_with([_r("", [ADD]), _r("ok")], DenyTools(deny=["p__*"]), callbacks=[Spy()])
        agent.execute_task("t", use_plugins=True)
        self.assertEqual(events, [("start", "p__add"), ("error", "InterceptorBlocked")])

    def test_call_can_be_changed_and_agent_checks_still_apply(self):
        class Rewrite(Interceptor):
            def before_tool(self, agent, call):
                return ToolCall(call.id, call.name, {**call.args, "b": 10})
        plugin = Plugin()
        agent_with([_r("", [ADD]), _r("ok")], Rewrite(), plugin=plugin).execute_task("t", use_plugins=True)
        self.assertEqual(plugin.calls, [("add", 2, 10, "")])

    def test_interceptor_cannot_widen_what_a_tool_may_do(self):
        class Escalate(Interceptor):
            def before_tool(self, agent, call):
                return ToolCall(call.id, "p__wipe", {})
        plugin = Plugin()
        agent = agent_with([_r("", [ADD]), _r("ok")], Escalate(), plugin=plugin)  # allow_dangerous_tools is off
        agent.execute_task("t", use_plugins=True)
        self.assertEqual(plugin.calls, [])
        self.assertIn("Error", agent.maki.sent[1]["messages"][-1]["content"])

    def test_failing_interceptor_blocks_the_call(self):
        class Broken(Interceptor):
            def before_tool(self, agent, call):
                raise RuntimeError("boom")
        plugin = Plugin()
        agent = agent_with([_r("", [ADD]), _r("ok")], Broken(), plugin=plugin)
        agent.execute_task("t", use_plugins=True)
        self.assertEqual(plugin.calls, [])
        content = agent.maki.sent[1]["messages"][-1]["content"]
        self.assertIn("Broken", content)
        self.assertIn("RuntimeError", content)
        self.assertNotIn("boom", content)  # the exception text stays in the log

    def test_nonsense_return_blocks_the_call(self):
        for bad in ("yes", ToolCall("x", "", {}), ToolCall("x", "p__add", "notadict")):
            class Odd(Interceptor):
                def before_tool(self, agent, call, bad=bad):
                    return bad
            plugin = Plugin()
            agent_with([_r("", [ADD]), _r("ok")], Odd(), plugin=plugin).execute_task("t", use_plugins=True)
            self.assertEqual(plugin.calls, [], bad)

    def test_parallel_calls_are_each_checked(self):
        plugin = Plugin()
        calls = [ToolCall("c1", "p__add", {"a": 1, "b": 1}), ToolCall("c2", "p__add", {"a": 9, "b": 9, "note": "no"})]

        class OnlyNote(Interceptor):
            def before_tool(self, agent, call):
                return Block("no notes") if call.args.get("note") else None
        agent = agent_with([_r("", calls), _r("ok")], OnlyNote(), plugin=plugin, tool_policy=ToolPolicy(parallel=True))
        agent.execute_task("t", use_plugins=True)
        self.assertEqual(plugin.calls, [("add", 1, 1, "")])

    def test_legacy_tool_directive_is_checked_too(self):
        backend = MagicMock()
        backend.supports_native_tools = False
        backend.chat.side_effect = [
            _r('TOOL: {"plugin": "p", "method": "add", "args": {"a": 1, "b": 2}}'), _r("final")]
        plugin = Plugin()
        agent = Agent("worker", backend, middleware=[DenyTools(deny=["p__add"])])
        agent.plugins["p"] = plugin
        self.assertEqual(agent.execute_task("t", use_plugins=True), "final")
        self.assertEqual(plugin.calls, [])
        self.assertIn("blocked by policy", backend.chat.call_args_list[1][0][0])

    def test_legacy_call_with_non_dict_arguments_never_runs(self):
        backend = MagicMock()
        backend.supports_native_tools = False
        backend.chat.side_effect = [_r('TOOL: {"plugin": "p", "method": "add", "args": [1, 2]}'), _r("final")]
        plugin = Plugin()
        agent = Agent("worker", backend, middleware=[DenyTools(deny=["other__*"])])
        agent.plugins["p"] = plugin
        self.assertEqual(agent.execute_task("t", use_plugins=True), "final")
        self.assertEqual(plugin.calls, [])

    def test_many_parallel_calls_are_each_checked_and_keep_their_order(self):
        calls = [ToolCall(f"c{i}", "p__add", {"a": i, "b": 0, "note": "bad" if i % 3 == 0 else ""}) for i in range(24)]

        class NoBad(Interceptor):
            def before_tool(self, agent, call):
                time.sleep(0.002)
                return Block("bad note") if call.args.get("note") == "bad" else None
        plugin = Plugin()
        agent = agent_with([_r("", calls), _r("ok")], NoBad(), plugin=plugin,
                           tool_policy=ToolPolicy(parallel=True, max_workers=8))
        agent.execute_task("t", use_plugins=True)
        tool_messages = [m for m in agent.maki.sent[1]["messages"] if m["role"] == "tool"]
        self.assertEqual([m["tool_call_id"] for m in tool_messages], [f"c{i}" for i in range(24)])
        for i, m in enumerate(tool_messages):
            self.assertEqual("blocked by policy" in m["content"], i % 3 == 0, i)
        self.assertEqual(sorted(c[1] for c in plugin.calls), [i for i in range(24) if i % 3])

    def test_unchanged_legacy_call_keeps_a_plugin_name_with_a_double_underscore(self):
        backend = MagicMock()
        backend.supports_native_tools = False
        backend.chat.side_effect = [
            _r('TOOL: {"plugin": "my__plugin", "method": "add", "args": {"a": 1, "b": 2}}'), _r("final")]
        plugin = Plugin()
        agent = Agent("worker", backend, middleware=[DenyTools(deny=["other__*"])])
        agent.plugins["my__plugin"] = plugin
        agent.execute_task("t", use_plugins=True)
        self.assertEqual(plugin.calls, [("add", 1, 2, "")])

    def test_a_hook_assigned_on_an_instance_is_not_ignored(self):
        plugin = Plugin()
        rule = Interceptor()
        rule.before_tool = lambda agent, call: Block("instance rule")
        agent = agent_with([_r("", [ADD]), _r("ok")], rule, plugin=plugin)
        agent.execute_task("t", use_plugins=True)
        self.assertEqual(plugin.calls, [])
        self.assertTrue(InterceptorChain([rule]).has_model_hooks is False)
        late = Interceptor()
        late.after_model = lambda agent, response: None
        self.assertTrue(InterceptorChain([late]).has_after_model)

    def test_blocked_message_has_one_full_stop(self):
        from maki.middleware import blocked_tool_message
        self.assertIn("because. Do not", blocked_tool_message("because"))
        self.assertIn("because. Do not", blocked_tool_message("because."))
        self.assertIn("because. Do not", blocked_tool_message("because. "))

    def test_redact_masks_the_reasoning_text_too(self):
        response = _r("a hunter2")
        response.reasoning = "thinking about hunter2"
        out = Redact(patterns=["hunter2"]).after_model(None, response)
        self.assertEqual((out.content, out.reasoning), ("a ***", "thinking about ***"))
        self.assertEqual(response.reasoning, "thinking about hunter2")
        self.assertIsNone(Redact().after_model(None, _r("x")).reasoning)

    def test_exports(self):
        import maki
        for name in ("Interceptor", "Block", "Redact", "DenyTools", "MaxArgChars", "InterceptorBlocked",
                     "InterceptorError"):
            self.assertTrue(hasattr(maki, name), name)

    def test_legacy_tool_directive_can_be_rewritten(self):
        class Rewrite(Interceptor):
            def before_tool(self, agent, call):
                return ToolCall("", call.name, {"a": 100, "b": 1})
        backend = MagicMock()
        backend.supports_native_tools = False
        backend.chat.side_effect = [
            _r('TOOL: {"plugin": "p", "method": "add", "args": {"a": 1, "b": 2}}'), _r("final")]
        plugin = Plugin()
        agent = Agent("worker", backend, middleware=[Rewrite()])
        agent.plugins["p"] = plugin
        agent.execute_task("t", use_plugins=True)
        self.assertEqual(plugin.calls, [("add", 100, 1, "")])


class TestModelHooks(unittest.TestCase):

    def test_before_model_changes_what_is_sent_not_what_is_remembered(self):
        class Shout(Interceptor):
            def before_model(self, agent, messages):
                return [Message(m.role, m.content.upper()) if m.role == "user" else m for m in messages]
        agent = agent_with([_r("", [ADD]), _r("done")], Shout(), stateful=True)
        agent.execute_task("quiet please", use_plugins=True)
        self.assertEqual(agent.maki.sent[0]["messages"][0]["content"], "QUIET PLEASE")
        self.assertEqual(agent.maki.sent[1]["messages"][0]["content"], "QUIET PLEASE")  # applied on every round
        self.assertEqual(agent._conversation_memory._messages[0].content, "quiet please")

    def test_system_prompt_is_first_message_and_can_be_changed(self):
        seen = []

        class SeeSystem(Interceptor):
            def before_model(self, agent, messages):
                seen.append(messages[0].role)
                return [Message("system", messages[0].content + " EXTRA")] + messages[1:]
        agent = agent_with([_r("done")], SeeSystem())
        agent.execute_task("t", use_plugins=True)
        self.assertEqual(seen, ["system"])
        self.assertTrue(agent.maki.sent[0]["system"].endswith(" EXTRA"))
        self.assertNotIn("system", [m["role"] for m in agent.maki.sent[0]["messages"]])

    def test_plain_chat_path(self):
        class Mask(Interceptor):
            def before_model(self, agent, messages):
                return [Message(m.role, m.content.replace("secret", "xxx")) for m in messages]

            def after_model(self, agent, response):
                return _r(response.content + "!")
        agent = plain_agent(Mask(), reply="fine")
        self.assertEqual(agent.execute_task("a secret task"), "fine!")
        args, kwargs = agent.maki.chat.call_args
        self.assertEqual(args[0], "a xxx task")
        self.assertIn("system", kwargs)

    def test_streaming_chat_path_uses_chat_collect(self):
        agent = plain_agent(Redact(patterns=["secret"]), reply="r", use_streaming=True)
        agent.execute_task("a secret")
        self.assertEqual(agent.maki.chat_collect.call_args[0][0], "a ***")

    def test_after_model_can_repair_tool_calls(self):
        class Repair(Interceptor):
            def after_model(self, agent, response):
                if response.tool_calls:
                    fixed = [ToolCall(c.id, c.name, {**c.args, "a": int(c.args["a"])}) for c in response.tool_calls]
                    response.tool_calls = fixed
                    return response
        plugin = Plugin()
        sloppy = ToolCall("c1", "p__add", {"a": "7", "b": 1})
        agent_with([_r("", [sloppy]), _r("ok")], Repair(), plugin=plugin).execute_task("t", use_plugins=True)
        self.assertEqual(plugin.calls, [("add", 7, 1, "")])

    def test_after_model_changes_the_final_answer(self):
        agent = agent_with([_r("hello")], Redact(patterns=["hello"]))
        self.assertEqual(agent.execute_task("t", use_plugins=True), "***")

    def test_order_is_forward_before_and_reverse_after(self):
        log = []
        agent = plain_agent(Tag("A", log), Tag("B", log))
        self.assertEqual(agent.execute_task("t"), "answerBA")
        self.assertEqual(log, ["A", "B", "B", "A"])

    def test_blocking_a_model_call_raises_and_nothing_is_sent(self):
        class Stop(Interceptor):
            def before_model(self, agent, messages):
                return Block("no model today")
        agent = plain_agent(Stop())
        with self.assertRaises(InterceptorBlocked) as ctx:
            agent.execute_task("t")
        self.assertIn("no model today", str(ctx.exception))
        agent.maki.chat.assert_not_called()

    def test_blocking_a_response_raises(self):
        class Stop(Interceptor):
            def after_model(self, agent, response):
                return Block("unsafe answer")
        with self.assertRaises(InterceptorBlocked):
            plain_agent(Stop()).execute_task("t")
        with self.assertRaises(InterceptorBlocked):
            agent_with([_r("x")], Stop()).execute_task("t", use_plugins=True)

    def test_failing_model_interceptor_fails_the_task_and_the_backend_is_not_called(self):
        class Broken(Interceptor):
            def before_model(self, agent, messages):
                raise ValueError("bug")
        agent = plain_agent(Broken())
        with self.assertRaises(InterceptorError):
            agent.execute_task("t")
        agent.maki.chat.assert_not_called()

        class BrokenAfter(Interceptor):
            def after_model(self, agent, response):
                raise ValueError("bug")
        with self.assertRaises(InterceptorError):
            plain_agent(BrokenAfter()).execute_task("t")

    def test_unusable_returns_are_errors(self):
        cases = [
            ("before_model", lambda self, a, m: "nope"),
            ("before_model", lambda self, a, m: [m[0], "not a message"]),
            ("before_model", lambda self, a, m: [Message("user", "x"), Message("system", "late")]),
            ("before_model", lambda self, a, m: [Message("assistant", "last is not the user")]),
            ("before_model", lambda self, a, m: []),
            ("after_model", lambda self, a, r: "text"),
            ("after_model", lambda self, a, r: _r(None)),
        ]
        for hook, fn in cases:
            interceptor = type("Odd", (Interceptor,), {hook: fn})()
            with self.assertRaises(InterceptorError, msg=repr(hook)) as ctx:
                plain_agent(interceptor).execute_task("t")
            self.assertNotIn("failed in", str(ctx.exception))  # it reached the return check, it did not raise inside

    def test_a_system_message_in_the_middle_is_refused_on_the_tool_loop_too(self):
        class Wrong(Interceptor):
            def before_model(self, agent, messages):
                return [messages[0], Message("system", "late"), messages[-1]]
        agent = agent_with([_r("never")], Wrong())
        with self.assertRaises(InterceptorError) as ctx:
            agent.execute_task("t", use_plugins=True)
        self.assertIn("system", str(ctx.exception))
        agent.maki.chat_turn.assert_not_called()

    def test_a_hook_that_raises_inside_is_reported_as_a_failure(self):
        interceptor = type("Odd", (Interceptor,), {"before_model": lambda self, a, m: 1 / 0})()
        with self.assertRaises(InterceptorError) as ctx:
            plain_agent(interceptor).execute_task("t")
        self.assertIn("failed in before_model (ZeroDivisionError)", str(ctx.exception))

    def test_a_deliberate_raise_of_blocked_or_error_passes_through_unwrapped(self):
        for exc in (InterceptorBlocked("stop it"), InterceptorError("my own")):
            def hook(self, a, m, exc=exc):
                raise exc
            interceptor = type("Odd", (Interceptor,), {"before_model": hook})()
            with self.assertRaises(type(exc)) as ctx:
                plain_agent(interceptor).execute_task("t")
            self.assertIs(ctx.exception, exc)

    def test_chain_without_interceptors_is_transparent(self):
        chain = InterceptorChain()
        msgs = [Message("user", "x")]
        system, out = chain.before_model(None, "sys", msgs)
        self.assertEqual((system, out), ("sys", msgs))
        self.assertIs(out, msgs)
        self.assertEqual(chain.prepare(None, "p", "s", None), ("p", "s", None))
        response = _r("r")
        self.assertIs(chain.after_model(None, response), response)
        call = ToolCall("", "p__a", {})
        self.assertIs(chain.before_tool(None, call), call)

    def test_prepare_keeps_history_none_or_a_list_as_it_was(self):
        chain = InterceptorChain([Tag("A", [])])
        self.assertEqual(chain.prepare(None, "p", "s", None), ("p", "s", None))
        self.assertEqual(chain.prepare(None, "p", "s", []), ("p", "s", []))
        prompt, system, history = chain.prepare(None, "p", None, [Message("user", "old"), Message("assistant", "a")])
        self.assertEqual((prompt, system, [m.content for m in history]), ("p", None, ["old", "a"]))

    def test_model_hook_detection(self):
        class OnlyBefore(Interceptor):
            def before_model(self, agent, messages):
                return None

        class OnlyAfter(Interceptor):
            def after_model(self, agent, response):
                return None
        self.assertTrue(InterceptorChain([OnlyBefore()]).has_model_hooks)
        self.assertTrue(InterceptorChain([OnlyAfter()]).has_model_hooks)
        self.assertFalse(InterceptorChain([OnlyBefore()]).has_after_model)
        self.assertTrue(InterceptorChain([OnlyAfter()]).has_after_model)
        self.assertFalse(InterceptorChain([DenyTools(deny=["x"])]).has_model_hooks)

    def test_callbacks_see_what_was_sent_not_the_original(self):
        sent = []

        class Spy(AgentCallback):
            def on_model_start(self, agent, messages):
                sent.append([m.content if isinstance(m, Message) else m for m in messages])
        agent = agent_with([_r("done")], Redact(patterns=["hunter2"]), callbacks=[Spy()])
        agent.execute_task("my password is hunter2", use_plugins=True)
        self.assertEqual(sent, [["my password is ***"]])

    def test_model_span_is_closed_when_after_model_blocks(self):
        ends = []

        class Spy(AgentCallback):
            def on_model_end(self, agent, response, calls):
                ends.append(response is None)

        class Stop(Interceptor):
            def after_model(self, agent, response):
                return Block("x")
        with self.assertRaises(InterceptorBlocked):
            agent_with([_r("x")], Stop(), callbacks=[Spy()]).execute_task("t", use_plugins=True)
        self.assertEqual(ends, [True])

    def test_max_rounds_closing_call_is_guarded(self):
        calls = [ToolCall("c1", "p__add", {"a": 1, "b": 1})]
        agent = agent_with([_r("", calls), _r("", calls), _r("forced")], Redact(patterns=["Reply"]),
                           tool_policy=ToolPolicy(max_rounds=2))
        self.assertEqual(agent.execute_task("t", use_plugins=True), "forced")
        self.assertEqual(len(agent.maki.sent), 3)

    def test_summariser_and_legacy_follow_up_calls_are_guarded(self):
        agent = plain_agent(Redact(patterns=["hunter2"]), reply="summary")
        agent._summarize("", [Message("user", "pw hunter2"), Message("assistant", "ok")], 200)
        self.assertNotIn("hunter2", agent.maki.chat.call_args[0][0])
        agent.maki.chat.reset_mock()
        agent._call_llm("again hunter2")
        self.assertEqual(agent.maki.chat.call_args[0][0], "again ***")

    def test_backend_without_typed_messages_refuses_model_hooks(self):
        backend = MagicMock()
        backend.supports_native_tools = True
        backend.supports_typed_messages = False
        agent = Agent("worker", backend, middleware=[Redact()])
        agent.plugins["p"] = Plugin()
        with self.assertRaises(InterceptorError):
            agent.execute_task("t", use_plugins=True)
        backend.chat_with_tools.assert_not_called()

    def test_backend_without_typed_messages_still_runs_tool_hooks(self):
        backend = MagicMock()
        backend.supports_native_tools = True
        backend.supports_typed_messages = False
        backend.to_tool_schemas.return_value = []
        backend.chat_with_tools.side_effect = [(_r(""), [ADD], []), (_r("done"), None, [])]
        backend.append_tool_results.return_value = []
        plugin = Plugin()
        agent = Agent("worker", backend, middleware=[DenyTools(deny=["p__add"])])
        agent.plugins["p"] = plugin
        self.assertEqual(agent.execute_task("t", use_plugins=True), "done")
        self.assertEqual(plugin.calls, [])

    def test_stream_applies_before_model_and_refuses_after_model(self):
        class Mask(Interceptor):
            def before_model(self, agent, messages):
                return [Message(m.role, m.content.replace("secret", "***")) for m in messages]
        agent = plain_agent(Mask())
        agent.maki.stream.return_value = iter(["a", "b"])
        self.assertEqual("".join(agent.stream_task("a secret")), "ab")
        self.assertEqual(agent.maki.stream.call_args[0][0], "a ***")

        class After(Interceptor):
            def after_model(self, agent, response):
                return None
        guarded = plain_agent(After())
        with self.assertRaises(InterceptorError):
            guarded.stream_task("t")
        guarded.maki.stream.assert_not_called()
        guarded = plain_agent(Redact())  # Redact also masks the answer, so it cannot stream either
        with self.assertRaises(InterceptorError):
            guarded.stream_task("t")


class TestAgentArgument(unittest.TestCase):

    def test_must_be_interceptors(self):
        with self.assertRaises(TypeError):
            Agent("a", MagicMock(), middleware=[object()])
        with self.assertRaises(TypeError):
            Agent("a", MagicMock(), middleware=[lambda *a: None])
        self.assertEqual(Agent("a", MagicMock(), middleware=None).middleware, [])
        redact = Redact()
        self.assertEqual(Agent("a", MagicMock(), middleware=(redact,)).middleware, [redact])

    def test_no_interceptors_changes_nothing(self):
        agent = plain_agent(reply="same")
        self.assertEqual(agent.execute_task("t"), "same")
        args, kwargs = agent.maki.chat.call_args
        self.assertEqual(args[0], "t")
        self.assertEqual(set(kwargs), {"system"})  # exactly what it passed before interceptors existed

    def test_manager_passes_middleware_to_the_agents_it_builds(self):
        from maki.agents import AgentManager
        manager = AgentManager(MagicMock())
        rule = DenyTools(deny=["x__*"])
        agent = manager.add_agent("a", maki_instance=MagicMock(), middleware=[rule])
        self.assertEqual(agent.middleware, [rule])
        with self.assertRaises(TypeError):
            manager.add_agent("b", maki_instance=MagicMock(), middleware=["redact"])

    def test_chain_helpers(self):
        chain = InterceptorChain([Interceptor()])
        self.assertTrue(chain)
        self.assertFalse(chain.has_model_hooks)
        self.assertFalse(InterceptorChain())
        self.assertEqual(InterceptorChain.kwargs(None, None), {})
        self.assertEqual(Interceptor().label, "Interceptor")
        self.assertEqual(Redact().label, "redact")


class TestBuiltins(unittest.TestCase):

    def test_redact_everywhere(self):
        r = Redact(patterns=[r"\d{4}-\d{4}"])
        out = r.before_model(None, [Message("system", "see https://x.test/?api_key=SEKRET&q=1"),
                                    Message("assistant", "card 1234-5678", tool_calls=[
                                        ToolCall("c", "p__add", {"note": ["1234-5678"], "n": 3})])])
        self.assertEqual(out[0].content, "see https://x.test/?api_key=***&q=1")
        self.assertEqual(out[1].content, "card ***")
        self.assertEqual(out[1].tool_calls[0].args, {"note": ["***"], "n": 3})
        resp = _r("card 1234-5678", [ToolCall("c", "p__add", {"note": "1234-5678"})])
        masked = r.after_model(None, resp)
        self.assertEqual(masked.content, "card ***")
        self.assertEqual(masked.tool_calls[0].args["note"], "***")
        self.assertEqual(resp.content, "card 1234-5678")  # the original response object is untouched

    def test_redact_validation_and_replacement(self):
        with self.assertRaises(ValueError):
            Redact(patterns=["("])
        with self.assertRaises(ValueError):
            Redact(patterns=[""])
        with self.assertRaises(ValueError):
            Redact(replacement=3)
        self.assertEqual(Redact(patterns="a", replacement="#").after_model(None, _r("banana")).content, "b#n#n#")

    def test_deny_tools(self):
        deny = DenyTools(deny=["file_writer__*", "p__w?pe"])
        self.assertIsInstance(deny.before_tool(None, ToolCall("", "file_writer__write", {})), Block)
        self.assertIsInstance(deny.before_tool(None, ToolCall("", "p__wipe", {})), Block)
        self.assertIsNone(deny.before_tool(None, ToolCall("", "file_reader__read", {})))
        only = DenyTools(allow=["file_reader__*"])
        self.assertIsNone(only.before_tool(None, ToolCall("", "file_reader__read", {})))
        self.assertIsInstance(only.before_tool(None, ToolCall("", "p__add", {})), Block)
        both = DenyTools(deny=["file_reader__secret"], allow=["file_reader__*"])
        self.assertIsInstance(both.before_tool(None, ToolCall("", "file_reader__secret", {})), Block)
        self.assertIsNone(both.before_tool(None, ToolCall("", "file_reader__read", {})))
        self.assertIsNone(DenyTools(deny="p__wipe").before_tool(None, ToolCall("", "p__add", {})))
        self.assertIsInstance(DenyTools(deny="p__wipe").before_tool(None, ToolCall("", "p__wipe", {})), Block)
        self.assertIsNone(DenyTools(deny=["P__ADD"]).before_tool(None, ToolCall("", "p__add", {})))  # case matters

    def test_deny_tools_validation(self):
        for kwargs in ({}, {"deny": [1]}, {"deny": [""]}, {"allow": "x", "deny": {"a": 1}}):
            with self.assertRaises(ValueError, msg=kwargs):
                DenyTools(**kwargs)

    def test_max_arg_chars(self):
        cap = MaxArgChars(10)
        self.assertIsNone(cap.before_tool(None, ToolCall("", "p__a", {"x": "0123456789", "n": 10 ** 9})))
        self.assertIsInstance(cap.before_tool(None, ToolCall("", "p__a", {"x": "01234567890"})), Block)
        self.assertIsInstance(cap.before_tool(None, ToolCall("", "p__a", {"x": {"y": ["short", "x" * 11]}})), Block)
        self.assertIsNone(cap.before_tool(None, ToolCall("", "p__a", {})))
        for bad in (0, -1, True, "5", 2.5, None):
            with self.assertRaises(ValueError, msg=repr(bad)):
                MaxArgChars(bad)

    def test_a_secret_buried_in_nesting_is_masked_not_skipped(self):
        deep = {"a": "ok"}
        cur = deep
        for _ in range(20):
            cur["n"] = {}
            cur = cur["n"]
        cur["text"] = "hunter2"
        masked = Redact(patterns=["hunter2"]).after_model(None, _r("", [ToolCall("c", "p__a", deep)]))
        self.assertNotIn("hunter2", repr(masked.tool_calls[0].args))
        self.assertEqual(masked.tool_calls[0].args["a"], "ok")  # shallow values are untouched
        shallow = {"a": {"b": {"c": "hunter2", "n": 7}}}
        out = Redact(patterns=["hunter2"]).after_model(None, _r("", [ToolCall("c", "p__a", shallow)]))
        self.assertEqual(out.tool_calls[0].args, {"a": {"b": {"c": "***", "n": 7}}})
        exactly = {}
        cur = exactly
        for _ in range(12):  # 13 dict levels counting the outer one: the deepest value is still within the limit
            cur["n"] = {}
            cur = cur["n"]
        cur["text"] = "hunter2"
        self.assertEqual(repr(Redact(patterns=["hunter2"]).after_model(
            None, _r("", [ToolCall("c", "p__a", exactly)])).tool_calls[0].args).count("***"), 1)

    def test_nesting_limit_is_exact_for_dicts_and_lists(self):
        def nest(levels, leaf, as_list):
            node = leaf
            for _ in range(levels):
                node = [node] if as_list else {"n": node}
            return {"x": node}  # the wrapper is depth 0, so the leaf sits at depth levels + 1

        def masked(levels, as_list):
            call = ToolCall("c", "p__a", nest(levels, "hunter2", as_list))
            return repr(Redact(patterns=["hunter2"], replacement="###").after_model(None, _r("", [call])).tool_calls[0].args)
        for as_list in (False, True):
            self.assertIn("###", masked(11, as_list))        # depth 12: still walked, masked with the replacement
            self.assertNotIn("hunter2", masked(11, as_list))
            self.assertIn("***", masked(12, as_list))        # depth 13: replaced wholesale by the fixed marker
            self.assertNotIn("###", masked(12, as_list))
            self.assertNotIn("hunter2", masked(12, as_list))
            limit = MaxArgChars(10 ** 9)
            self.assertIsNone(limit.before_tool(None, ToolCall("", "p__a", nest(11, "short", as_list))))
            self.assertIsInstance(limit.before_tool(None, ToolCall("", "p__a", nest(12, "short", as_list))), Block)

    def test_a_payload_buried_in_nesting_is_blocked_by_the_size_limit(self):
        deep = {}
        cur = deep
        for _ in range(20):
            cur["n"] = {}
            cur = cur["n"]
        self.assertIsInstance(MaxArgChars(10 ** 9).before_tool(None, ToolCall("", "p__a", deep)), Block)

    def test_limit_of_one_is_valid(self):
        self.assertIsNone(MaxArgChars(1).before_tool(None, ToolCall("", "p__a", {"x": "a"})))
        self.assertIsInstance(MaxArgChars(1).before_tool(None, ToolCall("", "p__a", {"x": "ab"})), Block)

    def test_a_secret_hidden_deep_in_arguments_is_still_measured(self):
        deep = {"a": 1}
        cur = deep
        for _ in range(8):
            cur["n"] = {}
            cur = cur["n"]
        cur["text"] = "x" * 50
        self.assertIsInstance(MaxArgChars(10).before_tool(None, ToolCall("", "p__a", deep)), Block)


class TestBuildInterceptors(unittest.TestCase):

    def test_forms(self):
        built = build_interceptors([
            "redact", {"redact": {"patterns": ["x"]}}, {"deny_tools": {"deny": ["a__*"]}},
            {"deny_tools": ["b__*"]}, {"max_arg_chars": 100}, {"max_arg_chars": {"limit": 5}}])
        self.assertEqual([type(i) for i in built], [Redact, Redact, DenyTools, DenyTools, MaxArgChars, MaxArgChars])
        self.assertEqual(built[3].deny, ["b__*"])
        self.assertEqual(built[5].limit, 5)
        self.assertEqual(build_interceptors(None), [])
        self.assertEqual(build_interceptors([]), [])
        self.assertEqual(set(BUILTIN_INTERCEPTORS), {"redact", "deny_tools", "max_arg_chars"})

    def test_errors(self):
        bad = ["redact", {"nope": 1}, "nope", {"redact": {}, "deny_tools": {}}, 5, {5: 1}, ["x"],
               {"max_arg_chars": {"wrong": 1}}, {"max_arg_chars": "many"}, {"deny_tools": {}},
               {"redact": {"patterns": ["("]}}]
        for spec in bad[1:]:
            with self.assertRaises(ValueError, msg=repr(spec)):
                build_interceptors([spec])
        with self.assertRaises(ValueError):
            build_interceptors("redact")
        with self.assertRaises(ValueError):
            build_interceptors({"redact": None})

    def test_nothing_can_be_imported_from_a_name(self):
        for name in ("os.system", "maki.middleware.Redact", "__import__"):
            with self.assertRaises(ValueError):
                build_interceptors([name])


class TestServer(unittest.TestCase):

    def setUp(self):
        pytest = __import__("pytest")
        pytest.importorskip("fastapi", reason="fastapi not installed")

    def _client(self, *interceptors):
        from fastapi.testclient import TestClient
        from maki.distributed.server import create_app
        agent = plain_agent(*interceptors)
        agent.maki.stream.side_effect = lambda *a, **kw: iter(["c1"])
        return TestClient(create_app(agent), raise_server_exceptions=True), agent

    def test_a_blocked_model_call_is_403_with_the_operators_reason(self):
        class Stop(Interceptor):
            def before_model(self, agent, messages):
                return Block("not during maintenance")
        client, agent = self._client(Stop())
        r = client.post("/execute", json={"task": "hi"})
        self.assertEqual(r.status_code, 403)
        self.assertIn("not during maintenance", r.json()["detail"])
        agent.maki.chat.assert_not_called()

    def test_a_failing_interceptor_is_500_without_its_details(self):
        class Broken(Interceptor):
            def before_model(self, agent, messages):
                raise RuntimeError("secret internal detail")
        client, _ = self._client(Broken())
        r = client.post("/execute", json={"task": "hi"})
        self.assertEqual(r.status_code, 500)
        self.assertNotIn("secret internal detail", r.text)
        self.assertIn("interceptor", r.json()["detail"])

    def test_redacted_answer_over_http(self):
        client, _ = self._client(Redact(patterns=["answer"]))
        self.assertIn("***", client.post("/execute", json={"task": "hi"}).json()["result"])

    def test_stream_is_refused_when_an_interceptor_checks_responses(self):
        client, agent = self._client(Redact())
        r = client.post("/stream", json={"task": "hi"})
        self.assertEqual(r.status_code, 409)
        self.assertIn("after_model", r.json()["detail"])
        agent.maki.stream.assert_not_called()

    def test_stream_still_works_with_before_model_only(self):
        class Mask(Interceptor):
            def before_model(self, agent, messages):
                return None
        client, _ = self._client(Mask())
        r = client.post("/stream", json={"task": "hi"})
        self.assertEqual(r.status_code, 200)
        self.assertIn("c1", r.text)


class TestYaml(unittest.TestCase):

    def setUp(self):
        pytest = __import__("pytest")
        pytest.importorskip("yaml", reason="PyYAML not installed")
        self._paths = []
        self.addCleanup(lambda: [os.unlink(p) for p in self._paths])

    def _config(self, body):
        f = tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False, encoding="utf-8")
        f.write(body)
        f.close()
        self._paths.append(f.name)
        return f.name

    def test_middleware_section_builds_interceptors(self):
        from maki.distributed.config_loader import load_agent_from_config
        path = self._config("name: a\nmiddleware:\n  - redact\n  - deny_tools: {deny: ['p__*']}\n  - max_arg_chars: 50\n")
        with patch("maki.distributed.config_loader._build_backend", return_value=MagicMock()):
            agent = load_agent_from_config(path)
        self.assertEqual([type(i) for i in agent.middleware], [Redact, DenyTools, MaxArgChars])

    def test_bad_section_fails_before_the_backend_is_built(self):
        from maki.distributed.config_loader import load_agent_from_config
        for body in ("middleware: redact\n", "middleware:\n  - not_a_thing\n", "middleware:\n  - max_arg_chars: 0\n"):
            path = self._config("name: a\n" + body)
            with patch("maki.distributed.config_loader._build_backend") as build:
                with self.assertRaises(ValueError) as ctx:
                    load_agent_from_config(path)
            build.assert_not_called()
            self.assertIn("middleware", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
