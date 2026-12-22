"""A model that spends its whole output limit without answering is an error, not an empty answer."""
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock

from maki import Agent, AgentManager
from maki.exceptions import MakiAPIError, MakiTokenLimitError
from maki.objects import LLMResponse
from maki.test.test_backend_conformance import AnthropicAdapter, LlamaCppAdapter, OllamaAdapter, OpenAIAdapter

SPEC = [{"name": "t", "description": "d", "parameters": {"type": "object", "properties": {}}}]


def agent_for(backend, **kwargs):
    return Agent("a", backend, role="r", instructions="i", **kwargs)


class TestBackendsSayWhyTheyStopped(unittest.TestCase):
    ADAPTERS = (OpenAIAdapter, LlamaCppAdapter, OllamaAdapter, AnthropicAdapter)

    def test_truncated_is_set_only_at_the_limit(self):
        for adapter_class in self.ADAPTERS:
            for truncated in (True, False):
                with self.subTest(adapter=adapter_class.__name__, truncated=truncated):
                    adapter = adapter_class(self)
                    backend = adapter.make()
                    adapter.script_text(backend, "half an ans", truncated=truncated)
                    reply = backend.chat("q")  # the backend itself never raises: the text may still be useful
                    self.assertIs(reply.truncated, truncated)
                    self.assertIs(LLMResponse.from_dict(reply.to_dict()).truncated, truncated)

    def test_an_agent_raises_on_every_backend(self):
        for adapter_class in self.ADAPTERS:
            with self.subTest(adapter=adapter_class.__name__):
                adapter = adapter_class(self)
                backend = adapter.make()
                adapter.script_text(backend, " \n", completion_tokens=1200, truncated=True)
                with self.assertRaisesRegex(MakiTokenLimitError, "1200 tokens.*max_tokens"):
                    agent_for(backend).execute_task("q")

    def test_saved_responses_without_the_field_still_load(self):
        data = LLMResponse("x", "m", 1, 1, 2, 0.1).to_dict()
        del data["truncated"]
        self.assertIs(LLMResponse.from_dict(data).truncated, False)


class TestStreamedReplies(unittest.TestCase):
    @staticmethod
    def openai_chunks(*parts):
        return [NS(model="m", usage=None, choices=[NS(delta=NS(content=c, reasoning_content=r), finish_reason=f)])
                for c, r, f in parts]

    def test_openai_style_streams(self):
        adapter = LlamaCppAdapter(self)
        backend = adapter.make()
        thinking = self.openai_chunks((None, "hmm", None), (None, None, "length"))
        backend._client.stream_chunks = thinking
        self.assertTrue(backend.chat_collect("q").truncated)
        backend._client.stream_chunks = thinking
        with self.assertRaises(MakiTokenLimitError):
            list(backend.stream("q"))
        backend._client.stream_chunks = thinking
        with self.assertRaises(MakiTokenLimitError):
            agent_for(backend, use_streaming=True).execute_task("q")
        backend._client.stream_chunks = self.openai_chunks(("half", None, None), (None, None, "length"))
        self.assertEqual(list(backend.stream("q")), ["half"])
        backend._client.stream_chunks = self.openai_chunks((None, None, "stop"))
        self.assertEqual(list(backend.stream("q")), [])

    def test_ollama_streams(self):
        import json

        from maki.test.test_backend_conformance import _OllamaResponse
        adapter = OllamaAdapter(self)
        backend = adapter.make()

        def script(content, reason):
            lines = [{"message": {"content": content}, "done": False},
                     {"message": {"content": ""}, "done": True, "done_reason": reason}]
            backend._session.queue.append(_OllamaResponse(lines=[json.dumps(line).encode() for line in lines]))
        script("", "length")
        self.assertTrue(backend.chat_collect("q").truncated)
        script("", "length")
        with self.assertRaises(MakiTokenLimitError):
            list(backend.stream("q"))
        script("half", "length")
        self.assertEqual(list(backend.stream("q")), ["half"])
        script("", "stop")
        self.assertEqual(list(backend.stream("q")), [])

    def test_anthropic_streams(self):
        backend = AnthropicAdapter(self).make()
        for texts, stop, raises in (([], "max_tokens", True), (["half"], "max_tokens", False), ([], "end_turn", False)):
            with self.subTest(texts=texts, stop=stop):
                backend._client.stream_texts, backend._client.stream_stop = texts, stop
                if raises:
                    with self.assertRaisesRegex(MakiTokenLimitError, "9 tokens"):
                        list(backend.stream("q"))
                else:
                    self.assertEqual(list(backend.stream("q")), texts)


class TestOllamaThinking(unittest.TestCase):
    """Ollama's thinking text stands in for a missing content; at the limit it is no answer for an agent."""

    def reply(self, reason, content=""):
        from maki.test.test_backend_conformance import _OllamaResponse
        backend = OllamaAdapter(self).make()
        data = OllamaAdapter._data({"role": "assistant", "content": content, "thinking": "2+2 is 4"}, 7, 50)
        backend._session.queue.append(_OllamaResponse(data | {"done_reason": reason}))
        return backend

    def test_an_agent_does_not_pass_unfinished_thinking_on(self):
        with self.assertRaisesRegex(MakiTokenLimitError, "50 tokens"):
            agent_for(self.reply("length")).execute_task("q")

    def test_a_finished_reply_that_only_holds_thinking_is_still_used(self):
        self.assertEqual(agent_for(self.reply("stop")).execute_task("q"), "2+2 is 4")

    def test_a_cut_answer_is_returned(self):
        self.assertEqual(agent_for(self.reply("length", "4 because")).execute_task("q"), "4 because")

    def test_the_backend_still_returns_the_thinking(self):
        reply = self.reply("length").chat("q")
        self.assertEqual((reply.content, reply.reasoning, reply.truncated), ("2+2 is 4", "2+2 is 4", True))


class TestAgents(unittest.TestCase):
    def setUp(self):
        self.adapter = LlamaCppAdapter(self)
        self.backend = self.adapter.make()

    def test_other_replies_are_returned_as_before(self):
        agent = agent_for(self.backend)
        self.adapter.script_text(self.backend, "half an ans", truncated=True)
        self.assertEqual(agent.execute_task("q"), "half an ans")
        self.adapter.script_text(self.backend, "")  # the model chose to say nothing
        self.assertEqual(agent.execute_task("q"), "")

    def test_nothing_is_remembered_and_nothing_is_retried(self):
        agent = agent_for(self.backend, stateful=True)
        self.adapter.script_text(self.backend, "", truncated=True)
        with self.assertRaises(MakiTokenLimitError):
            agent.execute_task_with_retry("q", max_retries=3, retry_delay=0)
        self.assertEqual(len(self.backend._client.calls), 1)
        self.assertEqual((len(agent.task_history), len(agent._conversation_memory)), (0, 0))

    def test_the_tool_loop_raises_too_also_in_its_closing_round(self):
        for rounds in (0, 1):
            with self.subTest(tool_rounds=rounds):
                adapter = LlamaCppAdapter(self)
                backend = adapter.make()
                agent = agent_for(backend, tool_policy={"max_rounds": 1})
                agent.load_plugin("file_reader")
                for _ in range(rounds):
                    adapter.script_tool_call(backend, "file_reader__get_file_info", {"file_path": "nope"})
                adapter.script_text(backend, "", truncated=True)
                with self.assertRaises(MakiTokenLimitError):
                    agent.execute_task("q", use_plugins=True)

    def test_a_synthesis_is_not_silently_empty(self):
        manager = AgentManager(self.backend)
        manager.add_agent("a", "r", "i")
        self.adapter.script_text(self.backend, "fine")
        self.adapter.script_text(self.backend, "", truncated=True)
        with self.assertRaisesRegex(RuntimeError, "output limit"):
            manager.collaborative_task("q", ["a"])

    def test_a_server_tells_the_client_and_does_not_invite_a_retry(self):
        from maki.distributed.task_jobs import classify_task_error
        status, detail = classify_task_error(MakiTokenLimitError(1200))
        self.assertEqual(status, 422)
        self.assertIn("1200 tokens", detail)
        self.assertIsInstance(MakiTokenLimitError(1200), MakiAPIError)  # never in the retryable branch

    def test_a_remote_stream_error_is_not_retryable(self):
        import json

        from maki.distributed.proxy import AgentProxy
        from maki.exceptions import MakiAPIError, MakiNetworkError

        def stream(**data):
            return list(AgentProxy._stream_chunks(Mock(iter_lines=lambda: [f"data: {json.dumps(data)}".encode()])))
        with self.assertRaises(MakiAPIError) as caught:
            stream(error="output limit", status=422)
        self.assertEqual(caught.exception.status_code, 422)
        self.assertIn("output limit", str(caught.exception))
        with self.assertRaises(MakiAPIError):
            stream(error="x", status=400)
        for other in ({}, {"status": "422"}, {"status": None}, {"status": 399}, {"status": 500}):  # an older or odd server
            with self.subTest(other=other), self.assertRaises(MakiNetworkError):
                stream(error="x", **other)

    def test_the_error_survives_a_copy(self):
        import copy
        import pickle
        error = MakiTokenLimitError(50)
        for clone in (pickle.loads(pickle.dumps(error)), copy.copy(error)):
            self.assertEqual((str(clone), clone.tokens), (str(error), 50))

    def test_a_server_stream_says_what_happened(self):
        from fastapi.testclient import TestClient

        from maki.distributed.server import create_app
        self.backend._client.stream_chunks = TestStreamedReplies.openai_chunks((None, "hmm", "length"))
        reply = TestClient(create_app(agent_for(self.backend))).post("/stream", json={"task": "q"})
        self.assertIn("output limit", reply.text)
        self.assertIn('"status": 422', reply.text)


if __name__ == "__main__":
    unittest.main()
