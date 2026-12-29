"""The Kaggle notebook's stages: each runs once, in order, and every model folder is measured once."""

import contextlib
import io
import os
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

RUN = Path(__file__).resolve().parent / "training" / "kaggle" / "notebook" / "run.py"
TUNED = ["data/pretrain.bin", "run/transformer.pt", "tune2/transformer.pt"]


class NotebookTests(unittest.TestCase):
    def notebook(self, previous, gpu=True):
        """The scripts run.py starts, with their arguments, when the previous output holds these files."""
        with TemporaryDirectory() as folder:
            root = Path(folder).as_posix()
            for name in previous:
                path = Path(root, "input", "codeseed-1-train", name)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
            Path(root, "src").mkdir()
            # Kaggle's folders, moved into the temporary one
            source = RUN.read_text(encoding="utf8").replace('"/kaggle/', '"ROOT/')
            source = source.replace('"/tmp/code', '"ROOT/code')
            # Checked before the temporary folder goes in: on Linux it is under /tmp itself.
            self.assertNotRegex(source, r"[\"'](?:/kaggle|/tmp)\b")  # never touch the real folders
            source = source.replace('"ROOT/', f'"{root}/')
            ran = []

            def run(args, **options):
                ran.append([str(a).replace(root, "") for a in args[1:]])
                return subprocess.CompletedProcess(args, 0)

            with (
                mock.patch.dict(os.environ, CODESEED_SOURCE=root + "/src"),
                mock.patch("subprocess.run", run),
                mock.patch("shutil.which", return_value="nvidia-smi" if gpu else None),
                mock.patch("huggingface_hub.hf_hub_download", return_value=root + "/hub/references.db"),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                try:
                    exec(compile(source, str(RUN), "exec"), {"__name__": "__main__"})
                except SystemExit as exc:
                    self.assertEqual(exc.code, 0)
        return [args for args in ran if args[0].endswith(".py")]

    def test_codeseed_1_2_is_fine_tuned_from_1_1_with_the_pack(self):
        commands = self.notebook(TUNED)
        names = [args[0].rsplit("/", 1)[-1] for args in commands]
        # The published pack is downloaded, so pack.py doesn't run.
        self.assertEqual(names, ["prepare.py", "rag_data.py", "train.py"])
        train = commands[-1]
        self.assertEqual(train[train.index("--init") + 1], "/working/tune2/transformer.pt")
        self.assertEqual(train[train.index("--pairs") + 1], "rag2")
        # A session without a GPU builds the pack and the pairs, then stops before training.
        self.assertEqual([args[0] for args in self.notebook(TUNED, gpu=False)], [args[0] for args in commands[:2]])

    def test_each_model_folder_is_measured_once(self):
        trained = TUNED + ["pack/sources.json", "rag2/transformer.pt", "eval/tune2.json", "eval/tune2.jsonl"]
        # Results of an earlier fine-tune, rag1, don't count for rag2.
        commands = self.notebook(trained + ["eval/rag1.json"])
        self.assertEqual(len(commands), 1)
        evaluate = commands[0]
        self.assertTrue(evaluate[0].endswith("/kaggle/evaluate.py"))
        self.assertEqual(evaluate[evaluate.index("--name") + 1], "rag2")
        self.assertEqual(evaluate[evaluate.index("--model") + 1], "/working/rag2/transformer.pt")
        self.assertEqual(evaluate[evaluate.index("--baseline") + 1], "/working/eval/tune2.jsonl")
        self.assertEqual(self.notebook(trained + ["eval/rag2.json"]), [])


if __name__ == "__main__":
    unittest.main()
