"""The Kaggle evaluation: answers run only in the sandbox, and results are scored per setting."""

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent / "training" / "kaggle"))
import evaluate  # noqa: E402
from codeseed import tools  # noqa: E402
from codeseed.tools import Reference  # noqa: E402

# One task shaped like each benchmark's, after evaluate.tasks().
TASKS = [
    dict(
        bench="humaneval", task_id="HumanEval/0", request="Add two numbers.", entry_point="add",
        setup="import math\n", test="def check(candidate):\n    assert candidate(2, 3) == 5\n\ncheck(add)",
        canonical="def add(a, b):\n    return a + b\n",
    ),
    dict(
        bench="mbpp", task_id=1, request="Reverse a text.", entry_point="reverse_text", setup="",
        test="assert reverse_text('ab') == 'ba'", canonical="def reverse_text(s):\n    return s[::-1]\n",
    ),
]


class HarnessTests(unittest.TestCase):
    def test_canonical_and_wrong_answers(self):
        for task in TASKS:
            self.assertEqual(evaluate.check(task, task["canonical"]), ("pass", ""))
        status, reason = evaluate.check(TASKS[0], "def add(a, b):\n    return a - b")
        self.assertEqual(status, "fail")
        self.assertIn("AssertionError", reason)
        self.assertEqual(evaluate.check(TASKS[1], "def reverse_text(s):\n    return s +")[0], "syntax")
        self.assertEqual(evaluate.check(TASKS[1], "def flip(s):\n    return s[::-1]")[0], "no_entry")

    def test_dangerous_code_never_runs(self):
        for code in [
            "import os\ndef add(a, b):\n    return a + b",
            "from subprocess import run\ndef add(a, b):\n    return a + b",
            "def add(a, b):\n    open('x.txt', 'w').write('x')\n    return a + b",
            "def add(a, b):\n    return __import__('os').system('echo hi') or a + b",
            "def add(a, b):\n    return ().__class__.__base__.__subclasses__() and a + b",
        ]:
            with self.subTest(code=code):
                self.assertEqual(evaluate.check(TASKS[0], code)[0], "blocked")
        # MBPP's solutions use sys.maxsize, which is allowed.
        self.assertEqual(evaluate.check(TASKS[0], "import sys\ndef add(a, b):\n    return a + b + 0 * sys.maxsize")[0], "pass")

    def test_the_sandbox_blocks_writes_and_stops_loops(self):
        code, err = evaluate.run("f = open('x.txt', 'w')\n")
        self.assertNotEqual(code, 0)
        self.assertIn("HARNESS_BLOCKED open-for-write", err)
        self.assertEqual(evaluate.check(TASKS[0], "def add(a, b):\n    while True:\n        pass\nadd(1, 2)", 1)[0], "timeout")

    def test_answer_cleanup(self):
        self.assertEqual(evaluate.extract("Here:\n```python\nx = 1\n```\nDone"), "x = 1\n")
        self.assertEqual(evaluate.extract("x = 2"), "x = 2")
        code = "def f():\n    return 1\n\nif __name__ == '__main__':\n    print(f())\n"
        self.assertEqual(evaluate.drop_main_guard(code), "def f():\n    return 1\n\n")

    def test_paired_comparison(self):
        self.assertEqual(evaluate.mcnemar(0, 0), 1.0)
        self.assertEqual(evaluate.mcnemar(5, 0), 0.0625)
        self.assertEqual(evaluate.mcnemar(3, 1), 0.625)
        self.assertEqual(evaluate.compare({1, 2, 3}, {3, 4}), dict(gained=2, lost=1, net=1, p=1.0))


class Chars:
    """One token per character."""

    def encode(self, text):
        return SimpleNamespace(ids=[ord(c) % 1000 + 4 for c in text])


class Model:
    """Answers correctly only when the right example is in the prompt."""

    tok = Chars()

    def generate(self, prompt):
        if "return a + b" in prompt:
            text = "```python\ndef add(a, b):\n    return a + b\n```"
        elif "[::-1]" in prompt:
            text = "def reverse_text(s):\n    return s[::-1]"
        else:
            text = "def add(a, b):\n    return 0\n\ndef reverse_text(s):\n    return s"
        return SimpleNamespace(text=text, nll=0.1)


class MeasureTests(unittest.TestCase):
    def test_settings_and_summary(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "references.db"
            conn = tools.create_pack(path)
            refs = [Reference("Add two numbers", "def add(x, y):\n    return a + b", "Python", "pack 1", "MIT", "u")]
            refs += [Reference(f"Greet {i}", f"def greet_{i}(name):\n    return 'hi ' + name", "Python", f"pack {i}", "MIT", "u") for i in range(2, 40)]
            tools.add(conn, refs)
            rows = []
            for setting in evaluate.SETTINGS:
                rows += evaluate.measure(Model(), TASKS, conn, setting)
            lines = {(line["bench"], line["setting"]): line for s in evaluate.SETTINGS for line in evaluate.summarize("test", rows, s, rows)}
            conn.close()
        self.assertEqual(len(rows), 6)
        none, found = lines["humaneval", "none"], lines["humaneval", "pack"]
        self.assertEqual((none["passed"], none["with_references"]), (0, 0))
        self.assertEqual((found["passed"], found["with_references"]), (1, 1))
        self.assertEqual(found["vs_none"], dict(gained=1, lost=0, net=1, p=1.0))
        self.assertEqual(found["passed_by_similarity"][">0.8"], [1, 1])
        self.assertEqual(lines["mbpp", "pack"]["passed_by_similarity"]["no references"], [0, 1])
        pack_row = next(r for r in rows if r["setting"] == "pack" and r["bench"] == "humaneval")
        self.assertEqual(pack_row["references"], ["pack 1"])
        # Distractors are random but the same for every model.
        picked = [r["references"] for r in rows if r["setting"] == "distractors"]
        self.assertEqual([len(p) for p in picked], [2, 2])
        gate = evaluate.gate("test", list(lines.values()))
        self.assertFalse(gate["benchmarks_pass"])
        self.assertFalse(gate["gate"]["humaneval with the pack gains 5 or more"])


class BandTests(unittest.TestCase):
    def test_drafts_are_counted_by_surprisal_band(self):
        rows = [
            dict(setting="none", nll=0.03, status="pass"),
            dict(setting="none", nll=0.05, status="fail"),
            dict(setting="none", nll=0.055, status="pass"),
            dict(setting="none", nll=0.9, status="fail"),
            dict(setting="none", nll=None, status="too_long"),
            dict(setting="pack", nll=0.03, status="fail"),
        ]
        self.assertEqual(evaluate.bands(rows, "none"), [(0, 0.04, 1, 1), (0.04, 0.06, 1, 2), (0.30, None, 0, 1)])
        self.assertEqual(evaluate.bands(rows, "pack"), [(0, 0.04, 0, 1)])


class BestOfTests(unittest.TestCase):
    def test_greedy_unless_unusable_then_the_surest_usable_sample(self):
        from types import SimpleNamespace as Draft

        good = Draft(text="def f():\n    return 1", ended=True, nll=0.3, repeated=False)
        sure = Draft(text="def f():\n    return 2", ended=True, nll=0.1, repeated=False)
        broken = Draft(text="def f(:", ended=True, nll=0.05, repeated=False)
        cut = Draft(text="def f():\n    return", ended=False, nll=0.01, repeated=False)

        class Model:
            def __init__(self, greedy, samples):
                self.greedy, self.samples = greedy, samples

            def generate(self, prompt, temperature=0.0, seed=0):
                return self.samples[seed - 1] if temperature else self.greedy

        self.assertIs(evaluate.best_of(Model(good, [sure]), "p", 1, 0.7), good)
        self.assertIs(evaluate.best_of(Model(broken, [cut, good, sure]), "p", 3, 0.7), sure)
        self.assertIs(evaluate.best_of(Model(broken, [cut]), "p", 1, 0.7), broken)
        self.assertIs(evaluate.best_of(Model(broken, [good]), "p", 0, 0.7), broken)


if __name__ == "__main__":
    unittest.main()
