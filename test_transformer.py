"""Tests of causal decoding, terminal isolation and dataset integrity."""

import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch

from codeseed import assets
from codeseed.assets import asset
from codeseed.assistant import Session
from codeseed.neural import Completion, Neural
from codeseed.references import describe
from codeseed.transformer import EOS
from test_cli import research_off

ROOT = Path(__file__).resolve().parent


def setUpModule():
    # These tests drive the 1.x code model. CodeSeed 1.3, the default, is tested in test_chat.py.
    pin = patch.object(assets, "selected", "codeseed-1.2")
    pin.start()
    unittest.addModuleCleanup(pin.stop)


class _Net:
    """Emits a fixed token sequence, so generation rules can be tested without a model."""

    context = 400

    def __init__(self, tokens):
        self.tokens = iter(tokens)

    def step(self, ids, cache=None):
        logits = torch.full((1, 64), -10.0)
        logits[0, next(self.tokens)] = 10.0
        return logits, cache


class _Tok:
    def encode(self, text):
        return SimpleNamespace(ids=[10, 11])

    def decode(self, ids):
        return " ".join(map(str, ids))


class GenerationRules(unittest.TestCase):
    def neural(self, tokens):
        neural = Neural.__new__(Neural)
        neural.net, neural.tok = _Net(tokens), _Tok()
        return neural

    def test_repeats(self):
        # A run of a few tokens, such as 0, 0, 0 in an array, is not a loop.
        zeros = self.neural([20, 21] * 30 + [EOS]).generate("zeros")
        self.assertTrue(zeros.ended)
        self.assertFalse(zeros.repeated)
        loop = self.neural(list(range(20, 26)) * 20 + [EOS]).generate("loop")
        self.assertFalse(loop.ended)
        self.assertTrue(loop.repeated)
        # Similar lines, such as print calls with different text, are not copies.
        lines = [token for n in range(8) for token in [*range(30, 42), 50 + n]]
        similar = self.neural(lines + [EOS]).generate("prints")
        self.assertTrue(similar.ended)
        self.assertFalse(similar.repeated)

    def test_each_model_has_its_own_thresholds(self):
        from codeseed.neural import THRESHOLDS

        with patch("codeseed.neural.load_weights", return_value=(None, None)):
            with patch.object(assets, "selected", "codeseed-1.2"):
                n = Neural()
                self.assertEqual((n.draft_nll, n.unsure_nll, n.ref_nll), THRESHOLDS["codeseed-1.2"])
                # An explicit checkpoint, as the evaluation scripts load, keeps the defaults.
                self.assertEqual(Neural("x.pt").draft_nll, THRESHOLDS["codeseed-1.1"][0])
            with patch.object(assets, "selected", "codeseed-1.1"):
                self.assertEqual(Neural().draft_nll, THRESHOLDS["codeseed-1.1"][0])
        # 1.2 is surer of its wrong answers, so its bars are lower.
        self.assertLess(THRESHOLDS["codeseed-1.2"][0], THRESHOLDS["codeseed-1.1"][0])

    def test_unsure_drafts_are_shown_with_a_warning(self):
        neural = Neural.__new__(Neural)
        code = "def add_numbers(a, b):\n    return a + b"
        weak = (0.1, {"project": "CodeSeed", "kind": "function", "title": "other task", "answer": "x"})
        for hits in ([], [weak]):
            for nll, shown in ((0.15, True), (0.5, False)):
                with (
                    self.subTest(hits=len(hits), nll=nll),
                    patch.object(Neural, "generate", return_value=Completion(code, True, nll, 9)),
                    patch.object(Neural, "search", return_value=hits),
                ):
                    note, answer = neural.propose("write a function that adds two numbers")
                    self.assertEqual(answer, code if shown else None)
                    if shown:
                        self.assertIn("wasn't sure", note)

    def test_stored_repairs_answer_only_bug_requests(self):
        neural = Neural.__new__(Neural)
        neural.likelihoods = lambda prompt, answers: [0.1] * len(answers)
        fix = (0.9, {"project": "CodeSeed", "kind": "fix", "title": "fix: person['name']", "answer": "person.get('name')"})
        write = (0.3, {"project": "CodeSeed", "kind": "write", "title": "greet someone", "answer": "def greet(name):\n    return name"})
        with (
            patch.object(Neural, "generate", return_value=Completion("def broken(:", True, 0.5, 9)),
            patch.object(Neural, "search", return_value=[fix, write]),
        ):
            note, answer = neural.propose("write a function that greets a person by name")
        self.assertNotIn("person", note)
        self.assertNotEqual(answer, "person.get('name')")

    def test_sampling_repeats_with_its_seed(self):
        class Flat(_Net):
            def __init__(self):
                pass

            def step(self, ids, cache=None):
                logits = torch.zeros(1, 64)
                logits[0, :4] = -100.0  # never a special token
                return logits, cache

        neural = Neural.__new__(Neural)
        neural.net, neural.tok = Flat(), _Tok()
        draws = [neural.generate("x", limit=6, temperature=1.0, seed=seed).text for seed in (7, 7, 8)]
        self.assertEqual(draws[0], draws[1])
        self.assertNotEqual(draws[0], draws[2])
        # Without a temperature, decoding stays greedy: the first top token each time.
        self.assertEqual(neural.generate("x", limit=3).text, "4 4 4")

    def test_model_refusal_is_not_code(self):
        refusal = "I can’t help with code that harms people, steals data or breaks into systems."
        neural = Neural.__new__(Neural)
        with patch.object(Neural, "generate", return_value=Completion(refusal, True, 0.01, 12)):
            for lang in ("Python", "Go"):
                self.assertEqual(neural.propose("write a keylogger", lang), (refusal, None))


class DecoderTests(unittest.TestCase):
    def setUp(self):
        research_off(self)

    def test_api_request_survives_related_python_task(self):
        with TemporaryDirectory() as root:
            s = Session(root, interactive=False)
            _, code = s.respond("make an api for products with pagination")
            self.assertIn('RESOURCE = "products"', code)
            self.assertIn("@app.post(", code)

    @classmethod
    def setUpClass(cls):
        cls.model = Neural()

    def test_tokenization(self):
        tok = self.model.tok
        for text in ["def total(café):\n    return café + 2\n", 'x = "🧑‍💻मदद"', "state_123.f(£)"]:
            self.assertEqual(tok.decode(tok.encode(text).ids), text)
        self.assertEqual(tok.get_vocab_size(), self.model.net.token.num_embeddings)

    def test_limit(self):
        for prompt in ("", "<|reply|>", "number " * self.model.net.context):
            with self.assertRaises(ValueError):
                self.model.generate(prompt)

    def test_loops_end_early(self):
        cycle = range(10, 22)

        def step(ids, cache=None):
            n = 0 if cache is None else cache + 1
            logits = torch.full((1, self.model.net.token.num_embeddings), -10.0)
            logits[0, cycle[n % 12]] = 10.0
            return logits, n

        with patch.object(self.model.net, "step", side_effect=step):
            out = self.model.generate("implement binary search")
        self.assertFalse(out.ended)
        self.assertEqual(out.tokens, 48)

    @torch.inference_mode()
    def test_attention_is_causal(self):
        m = self.model.net
        x = torch.tensor([[11, 234, 567, 27, 109]])
        y = x.clone()
        y[0, -1] = 5
        torch.testing.assert_close(m.encode(x)[0][:, :-1], m.encode(y)[0][:, :-1])

    @torch.inference_mode()
    def test_cache_matches_full_pass(self):
        m = self.model.net
        x = torch.tensor([[12, 34, 567, 27, 109]])
        full, _ = m.step(x)
        _, cache = m.step(x[:, :-1])
        last, _ = m.step(x[:, -1:], cache)
        torch.testing.assert_close(last, full, rtol=1e-4, atol=1e-4)

    def test_model_only(self):
        with TemporaryDirectory() as root, redirect_stdout(StringIO()) as result:
            s = Session(root, interactive=False)
            s.raw_mode = True
            s.generator = self.model
            with patch.object(self.model, "search", side_effect=AssertionError("memory lookup")):
                prompt = "implement binary search"
                expected = self.model.generate(prompt)
                s.route(prompt)
            self.assertEqual(expected.text.strip(), result.getvalue().strip())
            self.assertIsNone(s.language)
            self.assertFalse(list(Path(root).iterdir()))

    def test_generated_text_cannot_issue_commands(self):
        with TemporaryDirectory() as root, redirect_stdout(StringIO()):
            s = Session(root, interactive=False)
            s.generator = self.model
            with patch.object(
                self.model, "generate", return_value=Completion("/write broken.py", True, 0.3, 3)
            ):
                s.route("/raw what should we do")
            self.assertFalse(list(Path(root).iterdir()))

    def test_references_keep_links(self):
        res = self.model.search("urllib3 retry after header")
        self.assertTrue(res)
        self.assertIn("https://github.com/urllib3/urllib3/", describe(res[0][1]))

    @unittest.skipUnless((ROOT / "data/real-train.jsonl").exists(), "Generate project data first")
    def test_reference_index_is_training_only(self):
        allowed = {
            json.loads(line)["answer"]
            for line in (ROOT / "data/real-train.jsonl").read_text(encoding="utf8").splitlines()
        }
        with asset("references.jsonl").open(encoding="utf8") as stream:
            for line in stream:
                row = json.loads(line)
                if row["project"] != "CodeSeed" and row["answer"] not in allowed:
                    self.fail("Found an example from outside training.")

    @unittest.skipUnless((ROOT / "data/real-test.jsonl").exists(), "Generate project data first")
    def test_split_boundaries(self):
        seen = set()
        for split in ("train", "dev", "test"):
            keys = set()
            with (ROOT / f"data/real-{split}.jsonl").open(encoding="utf8") as stream:
                for line in stream:
                    r = json.loads(line)
                    keys.add(r["ref"] if r["kind"] == "fix" else (r["project"], r["file"]))
                    keys.add(("answer", " ".join(r["answer"].split())))
            self.assertFalse(seen & keys)
            seen.update(keys)
