"""YAML ``judge:`` and ``loop:`` sections for maki serve."""
import os
import tempfile
import unittest

pytest = __import__("pytest")
pytest.importorskip("yaml", reason="PyYAML not installed")

from maki.distributed.config_loader import load_agent_from_config, load_server_config  # noqa: E402


class ServerConfigTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def load(self, body):
        path = os.path.join(self.tmp.name, "agent.yaml")
        with open(path, "w", encoding="utf-8") as f:
            f.write(body)
        return load_server_config(path)

    def test_no_judge_or_loop_section_means_loops_disabled_with_default_caps(self):
        cfg = self.load("name: a\n")
        self.assertIsNone(cfg.judge)
        self.assertEqual((cfg.loop_caps.max_iterations, cfg.loop_caps.max_seconds), (20, 3600.0))

    def test_judge_is_a_separate_stateless_reviewer_in_json_mode_without_thinking(self):
        cfg = self.load("name: a\nstateful: true\njudge:\n  model: gemma4:26b\n  temperature: 0\n")
        judge = cfg.judge
        self.assertEqual((judge.name, judge.role, judge.stateful), ("a-judge", "reviewer", False))
        self.assertIsNot(judge.maki, cfg.agent.maki)
        self.assertTrue(judge.maki.json_format)
        self.assertIs(judge.maki.think, False)
        self.assertEqual(judge.maki.model, "gemma4:26b")
        self.assertFalse(getattr(cfg.agent.maki, "json_format", False))  # only the judge gets JSON mode
        self.assertFalse(judge.plugins)

    def test_think_flag_reaches_the_ollama_backend_of_the_served_agent(self):
        self.assertIs(self.load("name: a\nthink: false\n").agent.maki.think, False)
        self.assertIsNone(self.load("name: a\n").agent.maki.think)

    def test_llamacpp_gets_the_same_judge_and_think_settings(self):
        cfg = self.load("name: a\nbackend: llamacpp\nmodel: m\nthink: false\n"
                        "judge:\n  backend: llamacpp\n  model: j\n")
        self.assertIs(cfg.agent.maki.think, False)
        self.assertFalse(cfg.agent.maki.json_format)
        self.assertEqual((cfg.judge.maki.think, cfg.judge.maki.json_format), (False, True))

    def test_max_tokens_reaches_the_agent_its_fallbacks_and_its_judge(self):
        cfg = self.load("name: a\nmax_tokens: 9000\n"
                        "fallback:\n  - ollama:b\n  - {backend: ollama, model: c, max_tokens: 50}\n"
                        "judge:\n  model: j\n  max_tokens: 700\n")
        self.assertEqual([b.config.max_tokens for b in cfg.agent.maki.backends], [9000, 9000, 50])
        self.assertEqual(cfg.judge.maki.config.max_tokens, 700)
        self.assertEqual(self.load("name: a\n").agent.maki.config.max_tokens, 2048)
        for bad in ("0", "lots", "1.5", "true", ""):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "max_tokens"):
                self.load(f"name: a\nmax_tokens: {bad}\n")

    def test_judge_with_plugins_or_unknown_keys_is_rejected(self):
        for body in ("name: a\njudge:\n  plugins: [file_writer]\n", "name: a\njudge:\n  allow_dangerous_tools: true\n",
                     "name: a\njudge: nope\n"):
            with self.assertRaises(ValueError, msg=body):
                self.load(body)

    def test_loop_caps(self):
        cfg = self.load("name: a\nloop:\n  max_iterations: 7\n  max_seconds: 90\n  loop_dir_base: ~/x-loops\n")
        self.assertEqual((cfg.loop_caps.max_iterations, cfg.loop_caps.max_seconds), (7, 90.0))
        self.assertEqual(cfg.loop_caps.loop_dir_base, os.path.expanduser("~/x-loops"))

    def test_require_approval(self):
        self.assertFalse(self.load("name: a\n").loop_caps.require_approval)
        self.assertTrue(self.load("name: a\nloop:\n  require_approval: true\n").loop_caps.require_approval)
        with self.assertRaises(ValueError):
            self.load("name: a\nloop:\n  require_approval: 'yes'\n")

    def test_retention_days(self):
        self.assertEqual(self.load("name: a\n").loop_caps.retention_days, 14.0)
        self.assertEqual(self.load("name: a\nloop:\n  retention_days: 2\n").loop_caps.retention_days, 2.0)
        self.assertIsNone(self.load("name: a\nloop:\n  retention_days: null\n").loop_caps.retention_days)

    def test_loop_cap_validation(self):
        for body in ("name: a\nloop:\n  retention_days: 0\n", "name: a\nloop:\n  max_iterations: 0\n",
                     "name: a\nloop:\n  max_seconds: -5\n", "name: a\nloop:\n  workers: 4\n", "name: a\nloop: 3\n"):
            with self.assertRaises(ValueError, msg=body):
                self.load(body)

    def test_existing_loader_still_ignores_the_new_sections(self):
        path = os.path.join(self.tmp.name, "agent.yaml")
        with open(path, "w", encoding="utf-8") as f:
            f.write("name: a\njudge:\n  model: x\n")
        self.assertEqual(load_agent_from_config(path).name, "a")


if __name__ == "__main__":
    unittest.main()
