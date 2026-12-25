"""Kaggle training windows: pair windows start at a [BOS], plain code windows anywhere."""

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "training" / "kaggle"))
from train import Windows  # noqa: E402

BOS, SEP, EOS = 1, 2, 3
CONTEXT = 8


class WindowTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        # Requests use tokens 10 and up, answers 100 and up, so the mask can be checked from the tokens.
        self.ids, mask = [], []
        for q, a in [(3, 2), (5, 4), (2, 6), (4, 1), (1, 3)] * 6:
            self.ids += [BOS, *range(10, 10 + q), SEP, *range(100, 100 + a), EOS]
            mask += [0] * (q + 1) + [1] * (a + 1) + [0]  # as data.write_pairs marks them
        self.path = Path(folder.name) / "pairs.bin"
        np.array(self.ids, dtype=np.uint16).tofile(self.path)
        self.mask = np.array(mask, dtype=np.uint8)

    def test_pair_windows_start_at_a_bos(self):
        self.mask.tofile(self.path.with_suffix(".mask"))
        windows = Windows(self.path, CONTEXT)
        fits = len(self.ids) - CONTEXT - 1
        self.assertEqual(list(windows.starts), [i for i, t in enumerate(self.ids[:fits]) if t == BOS])
        x, m = windows.sample(np.random.default_rng(0), 300)
        self.assertTrue((x[:, 0] == BOS).all())
        # The file repeats 5 examples, and windows start at each of them.
        self.assertEqual(len({tuple(row) for row in x.tolist()}), 5)
        # A position has a loss exactly when the next token is part of an answer or its [EOS].
        y = x[:, 1:]
        self.assertTrue((m.bool() == ((y >= 100) | (y == EOS))).all())

    def test_code_windows_start_anywhere(self):
        windows = Windows(self.path, CONTEXT)
        x, m = windows.sample(np.random.default_rng(0), 300)
        self.assertTrue((x[:, 0] != BOS).any())
        self.assertTrue((m == 1).all())


if __name__ == "__main__":
    unittest.main()
