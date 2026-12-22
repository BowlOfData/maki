"""MakiLlamaCpp: replies constrained to JSON, and the model's thinking switched per backend or per call."""
import asyncio
import threading
import unittest

from maki import Agent
from maki.backend_factory import init_backend
from maki.objects import Message
from maki.test.test_backend_conformance import LlamaCppAdapter

SCHEMA = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}
SPEC = [{"name": "t", "description": "d", "parameters": {"type": "object", "properties": {}}}]


class Case(unittest.TestCase):
    def setUp(self):
        self.adapter = LlamaCppAdapter(self)

    def make(self, **kwargs):
        return self.adapter.make(**kwargs)

    def body(self, backend, call=None, client="_client"):
        """The llama.cpp-only part of the request that *call* sends (default: a plain chat)."""
        if call is None:
            self.adapter.script_text(backend, "{}")
            backend.chat("q")
        else:
            call()
        return getattr(backend, client).calls[-1]["extra_body"]


class TestRequests(Case):
    def test_nothing_is_sent_unless_asked(self):
        body = self.body(self.make())
        self.assertNotIn("response_format", body)
        self.assertNotIn("chat_template_kwargs", body)

    def test_backend_settings(self):
        body = self.body(self.make(think=False, json_format=True))
        self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual(body["response_format"], {"type": "json_object"})
        self.assertIn("top_k", body)  # the sampling parameters stay
        self.assertEqual(self.body(self.make(think=True))["chat_template_kwargs"], {"enable_thinking": True})

    def test_a_call_overrides_the_backend_and_only_for_itself(self):
        backend = self.make(think=True, json_format=True)
        self.adapter.script_text(backend, "{}")
        body = self.body(backend, lambda: backend.chat("q", response_format=SCHEMA, think=False))
        self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual(body["response_format"]["type"], "json_schema")
        self.assertEqual(body["response_format"]["json_schema"]["schema"], SCHEMA)
        after = self.body(backend)
        self.assertEqual(after["chat_template_kwargs"], {"enable_thinking": True})
        self.assertEqual(after["response_format"], {"type": "json_object"})

    def test_a_failed_call_leaves_nothing_behind(self):
        backend = self.make()
        self.adapter.script_error(backend, "client_error")
        with self.assertRaises(Exception):
            backend.chat("q", response_format="json", think=False)
        backend._client.error = None
        self.assertNotIn("response_format", self.body(backend))

    def test_every_way_to_chat(self):
        backend = self.make()
        self.adapter.script_stream(backend, ["{}"])
        self.adapter.script_async_text(backend, "{}")
        options = {"response_format": "json", "think": False}
        for call, client in ((lambda: backend.chat_collect("q", **options), "_client"),
                             (lambda: asyncio.run(backend.async_chat("q", **options)), "_async_client")):
            body = self.body(backend, call, client)
            self.assertEqual(body["response_format"], {"type": "json_object"})
            self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": False})
        backend = self.make(think=False, json_format=True)
        self.adapter.script_stream(backend, ["{}"])
        self.assertIn("response_format", self.body(backend, lambda: list(backend.stream("q"))))

    def test_tool_rounds_never_ask_for_json(self):
        # llama.cpp answers 400 to response_format together with tools
        backend = self.make(think=False, json_format=True)
        for tools in (SPEC, []):
            self.adapter.script_text(backend, "hi")
            body = self.body(backend, lambda: backend.chat_turn([Message("user", "q")], tools))
            self.assertNotIn("response_format", body)
            self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": False})

    def test_bad_formats_are_refused_before_anything_is_sent(self):
        backend = self.make()
        for bad in ("yaml", 3, ["x"]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                backend.chat("q", response_format=bad)
        self.assertEqual(backend._client.calls, [])

    def test_threads_do_not_see_each_others_options(self):
        backend, seen = self.make(), {}
        barrier = threading.Barrier(2)
        original = backend._client.chat.completions.create

        def create(**kwargs):
            barrier.wait(5)
            seen[threading.current_thread().name] = "response_format" in kwargs["extra_body"]
            return original(**kwargs)
        backend._client.chat.completions.create = create
        for _ in range(2):
            self.adapter.script_text(backend, "{}")
        threads = [threading.Thread(target=backend.chat, args=("q",), kwargs=options, name=name)
                   for name, options in (("json", {"response_format": "json"}), ("plain", {}))]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(seen, {"json": True, "plain": False})


class TestUses(Case):
    def test_generate_structured(self):
        from pydantic import BaseModel

        from maki.structured import generate_structured

        class Verdict(BaseModel):
            ok: bool
        backend = self.make()
        self.adapter.script_text(backend, "nope")
        self.adapter.script_text(backend, '{"ok": true}')
        result = generate_structured(backend, Verdict, "q")
        self.assertEqual((result.value.ok, result.attempts), (True, 2))
        self.assertEqual(backend._client.calls[-1]["extra_body"]["chat_template_kwargs"], {"enable_thinking": False})

    def test_generate_structured_says_when_the_output_limit_cut_the_reply(self):
        from pydantic import BaseModel

        from maki.structured import StructuredOutputError, generate_structured

        class Verdict(BaseModel):
            ok: bool
        backend = self.make()
        self.adapter.script_text(backend, "nope")
        self.adapter.script_text(backend, "", truncated=True)
        with self.assertRaises(StructuredOutputError) as caught:
            generate_structured(backend, Verdict, "q", max_retries=1)
        invalid, cut = caught.exception.errors
        self.assertIn("output limit", cut)
        self.assertIn("max_tokens", str(caught.exception))
        self.assertNotIn("output limit", invalid)

    def test_an_agent_and_its_usage_count_each_call_once(self):
        backend = self.make(think=False)
        agent = Agent("a", backend, role="r", instructions="i")
        agent.usage
        self.adapter.script_text(backend, "hi", prompt_tokens=7, completion_tokens=3)
        agent.execute_task("q")
        self.assertEqual((agent.usage.calls, agent.usage.total_tokens), (1, 10))

    def test_init_backend(self):
        backend = init_backend("llamacpp:m", think=False, json_format=True)
        self.assertEqual((backend.think, backend.json_format), (False, True))


if __name__ == "__main__":
    unittest.main()
