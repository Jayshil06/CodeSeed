"""Release safeguards that also run on a clean checkout without training data."""

import json
import subprocess
import unittest
from pathlib import Path
from unittest.mock import patch

from codeseed import __version__
from codeseed import assets
from codeseed.assets import asset
from training.memory import EXCLUDE

ROOT = Path(__file__).resolve().parent


class DistributionTests(unittest.TestCase):
    def test_public_version(self):
        self.assertRegex(__version__, r"^\d+\.\d+\.\d+$")

    def test_models_are_pinned_to_published_commits(self):

        for key, (_, _, revision) in assets.MODELS.items():
            with self.subTest(model=key):
                self.assertRegex(revision, r"^[0-9a-f]{40}$")
                self.assertNotEqual(revision, "0" * 40, "set the Hugging Face commit before a release")

    def test_npm_launcher_installs_this_version(self):
        # The launcher installs codeseed=={its own version} from PyPI, so the two must match.
        package = json.loads((ROOT / "npm/package.json").read_text(encoding="utf8"))
        self.assertEqual(package["version"], __version__)

    def test_filtered_examples_have_provenance(self):
        with patch.object(assets, "selected", "codeseed-1.2"), asset("references.jsonl").open(encoding="utf8") as stream:
            for n, line in enumerate(stream, 1):
                row = json.loads(line)
                if row["project"] == "CodeSeed":
                    continue
                self.assertRegex(row["url"], r"^https://github\.com/[\w.-]+/[\w.-]+$")
                self.assertRegex(row["ref"], r"^[a-f0-9]{40}$")
                text = "\n".join(row[k] for k in ("title", "file", "description", "answer"))
                if EXCLUDE.search(text):
                    self.fail(f"Inspect example at line {n}")

    @unittest.skipUnless((ROOT / ".git").exists(), "Git checkout required")
    def test_private_paths_are_ignored(self):
        paths = [
            ".env",
            ".env.production",
            "secrets.json",
            ".venv/pyvenv.cfg",
            "repos/upstream/HEAD",
            "models/trial/epoch1.pt",
            "codeseed/transformer.pt",
            "codeseed/bpe.json",
            "data/personal.jsonl",
            "workspace.sqlite3",
            "private.key",
            "screenshot.png",
            "__pycache__/cache.pyc",
            "debug.log",
            "credentials.json",
        ]
        result = subprocess.run(
            ["git", "check-ignore", "--no-index", "--", *paths],
            cwd=ROOT,
            text=True,
            capture_output=True,
            check=True,
        )
        self.assertEqual(paths, result.stdout.splitlines())
