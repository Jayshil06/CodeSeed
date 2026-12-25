"""The reference pack builder: provenance on every row, and no overlap with HumanEval or MBPP."""

import json
import sqlite3
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parent / "training" / "kaggle"))
import pack  # noqa: E402
from codeseed import tools  # noqa: E402
from codeseed.tools import Reference  # noqa: E402

# One task of each benchmark, shaped like their parquet rows.
HUMANEVAL = {
    "task_id": "HumanEval/3",
    "prompt": "def below_zero(operations):\n    \"\"\"You're given a list of deposit and withdrawal "
    "operations on a bank account that starts with zero balance. Your task is to detect if at any "
    'point the balance of account falls below zero."""\n',
    "canonical_solution": "    balance = 0\n    for op in operations:\n        balance += op\n"
    "        if balance < 0:\n            return True\n    return False\n",
    "test": "def check(candidate):\n    assert candidate([1, 2, -4, 5]) is True\n",
    "entry_point": "below_zero",
}
MBPP = {
    "task_id": 2,
    "text": "Write a function to find the shared elements from the given two lists.",
    "code": "def similar_elements(a, b):\n    return tuple(set(a) & set(b))",
    "test_list": ["assert set(similar_elements((3, 4, 5, 6), (5, 7, 4, 10))) == set((4, 5))"],
    "test_setup_code": "",
    "challenge_test_list": ["assert 1 2 3 4 5 6 7 8 9 10 11 12 13 14"],
}


def ref(title, code, language="Python", license="CC-BY-4.0", source="OpenCodeInstruct 1"):
    return Reference(title, code, language, source, license, "https://example.com/" + source)


class PackTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.out = Path(folder.name)

    def build(self, sources):
        summary = pack.build(self.out, sources, [HUMANEVAL, MBPP])
        self.assertEqual(json.loads((self.out / "sources.json").read_text(encoding="utf8")), summary)
        return summary

    def test_benchmark_overlaps_are_left_out(self):
        python = [
            ref("Reverse a string", "def reverse(s):\n    return s[::-1]"),
            # Copies 13 words of the HumanEval docstring
            ref(
                "Check a bank account. It is given a list of deposit and withdrawal operations on "
                "a bank account that starts with zero balance",
                "def f(x):\n    pass",
            ),
            # The MBPP test, word for word
            ref("Common items", "assert set(similar_elements((3, 4, 5, 6), (5, 7, 4, 10))) == set((4, 5))"),
            # The HumanEval solution with other names: too short for n-grams, caught by its name
            ref(
                "Running total check",
                "def below_zero(ops):\n    total = 0\n    for x in ops:\n        total += x\n"
                "        if total < 0:\n            return True\n    return False",
            ),
            ref("Shared items", "def similar_elements(x, y):\n    return tuple(set(x) & set(y))"),
            # The same name with different code is kept: names such as is_prime are common.
            ref("Lowest prefix", "def below_zero(xs):\n    import itertools\n    return min(itertools.accumulate(xs), default=0) < 0"),
            # Numbers alone don't count as an overlap.
            ref("Count up", "values = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]"),
            ref("Copyleft", "def g():\n    return 1", license="GPL-3.0"),
        ]
        other = [
            ref(
                "Returns the larger of two numbers",
                "function larger(a, b) {\n  return a > b ? a : b;\n}",
                "JavaScript",
                "MIT",
                "someone/project src/math.js",
            )
        ]
        summary = self.build([("Python rows", python), ("GitHub functions", other)])
        self.assertEqual(
            summary["sources"]["Python rows"],
            {"read": 8, "removed_ngram": 2, "removed_entry_point": 2, "stored": 3},
        )
        self.assertEqual(summary["sources"]["GitHub functions"], {"read": 1, "stored": 1})
        self.assertEqual(summary["rows"], 4)
        self.assertEqual(summary["languages"], {"JavaScript": 1, "Python": 3})
        self.assertEqual(summary["licenses"], {"CC-BY-4.0": 3, "MIT": 1})
        self.assertEqual(summary["decontamination"]["tasks"], 2)
        conn = sqlite3.connect(self.out / tools.PACK)
        self.addCleanup(conn.close)
        titles = {r.title for r in map(lambda i: pack.row(conn, i), range(1, 5))}
        self.assertEqual(titles, {"Reverse a string", "Lowest prefix", "Count up", "Returns the larger of two numbers"})
        # Every row keeps its source, license and link.
        js = tools.search(conn, "larger of two numbers", "JavaScript")[0]
        self.assertEqual(
            (js.source, js.license, js.url),
            ("someone/project src/math.js", "MIT", "https://example.com/someone/project src/math.js"),
        )
        ids = pack.ids(conn)
        self.assertEqual((len(ids["Python"]), len(ids["JavaScript"])), (3, 1))

    def test_long_titles_are_shortened(self):
        title = "Write a function that sorts a list of numbers. " * 20
        self.build([("rows", [ref(title, "def f(xs):\n    return sorted(xs)")])])
        conn = sqlite3.connect(self.out / tools.PACK)
        self.addCleanup(conn.close)
        stored = pack.row(conn, 1).title
        self.assertLessEqual(len(stored), pack.TITLE)
        self.assertTrue(stored.startswith("Write a function that sorts") and stored.endswith(" ..."))

    def test_codeseed_examples_keep_their_provenance(self):
        rows = self.out / "references.jsonl"
        lines = [
            {"kind": "write", "title": "reverse items", "description": "", "answer": "items[::-1]", "project": "CodeSeed"},
            {
                "kind": "source", "title": "make init", "description": "Create __init__.",
                "answer": "def _make_init():\n    return 1", "file": "src/attr/_make.py",
                "ref": "a" * 40, "line": 7, "project": "attrs", "url": "https://github.com/python-attrs/attrs",
            },
        ]
        rows.write_text("".join(json.dumps(r) + "\n" for r in lines), encoding="utf8")
        found = list(pack.projects(rows))
        self.assertEqual(
            [(r.source, r.license) for r in found],
            [("CodeSeed exercise", "MIT"), ("python-attrs/attrs src/attr/_make.py", "MIT")],
        )
        self.assertEqual(found[1].url, "https://github.com/python-attrs/attrs/blob/" + "a" * 40 + "/src/attr/_make.py#L7")


if __name__ == "__main__":
    unittest.main()
