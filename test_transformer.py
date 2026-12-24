"""Tests of causal decoding, terminal isolation and dataset integrity."""

import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from codeseed.assets import asset
from codeseed.assistant import Session
from codeseed.neural import Completion, Neural
from codeseed.references import describe

ROOT = Path(__file__).resolve().parent


class DecoderTests(unittest.TestCase):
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
