"""Unseen requests for familiar tasks. Compare Python structure without executing model output."""

import argparse
import ast
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from codeseed.assistant import Session
from codeseed.neural import Neural

CASES = [
    ("binary search", "Can you look up an element in a sorted list via binary search?"),
    ("two sum", "Given a target find the indices in an array for the two sum problem."),
    ("merge overlapping intervals", "Combine time intervals if they overlap, please."),
    (
        "check balanced parentheses",
        "Check whether all the parentheses and brackets are balanced for me.",
    ),
    ("calculate factorial", "Compute the factorial of a nonnegative integer recursively."),
    ("check if a number is prime", "Tell me whether an integer is a prime number."),
    ("find the median of a list", "How would I get the median from unsorted values?"),
    ("moving average", "Could you give me a moving average over the last few values?"),
    ("flatten a nested list", "I need to flatten deeply nested Python lists into one list."),
    (
        "remove duplicates from a list",
        "I'd like to remove duplicates in a list and keep the original order.",
    ),
    ("split a list into chunks", "Divide a list of rows into fixed size chunks."),
    ("word frequency counter", "Write Python to count the frequency of each word in a paragraph."),
    ("convert csv to json", "How can I turn a CSV file into a JSON string?"),
    ("load a json file", "Load a JSON document from a file for me."),
    ("transpose a matrix", "Please transpose the rows and columns of this matrix."),
    ("group anagrams", "Can you group the words that are anagrams of one another?"),
    (
        "IndexError on an empty list",
        "Accessing the final item of an empty list raises an IndexError, what should change?",
    ),
    (
        "mutable default argument",
        "Why does my default list argument remember entries between calls?",
    ),
    (
        "ZeroDivisionError on empty average",
        "Calculating the average gives me ZeroDivisionError when the list is empty.",
    ),
    ("sort returns None", "Why does assigning the result of list.sort give me None?"),
    (
        "dictionary changed size during iteration",
        "RuntimeError when my dictionary changes size during iteration. How to fix?",
    ),
    (
        "late binding lambda in loop",
        "All my lambdas capture the final loop variable, can you fix it?",
    ),
    ("matrix rows change together", "Editing one cell in a matrix changes all the rows too."),
    (
        "sqlite incorrect number of bindings",
        "How do I resolve the incorrect number of bindings error in sqlite?",
    ),
    (
        "fastapi returns 200 instead of 404",
        "My FastAPI route returns 200 for missing records. I expected a 404.",
    ),
    (
        "async coroutine was never awaited",
        "How do I fix the Python warning that my coroutine was never awaited?",
    ),
    (
        "recursion error in factorial",
        "My recursive factorial hits a RecursionError, how do I stop it?",
    ),
    (
        "remove items while iterating",
        "Removing items while iterating through my list skips some entries.",
    ),
    (
        "ValueError invalid literal for int",
        "Please handle ValueError for invalid literal when I convert text to int.",
    ),
    (
        "JSONDecodeError invalid json",
        "I get JSONDecodeError for an invalid JSON string. How do I catch this?",
    ),
]


def tree(s):
    try:
        if not s or not s.strip():
            return None
        return ast.dump(ast.parse(s))
    except (ValueError, SyntaxError, TypeError):
        return None


def benchmark(checkpoint, out, mode):
    rows = [
        json.loads(l) for l in (ROOT / "data/legacy.jsonl").read_text(encoding="utf8").splitlines()
    ]
    normal = lambda q: re.sub(r"\W+", " ", q.lower()).strip()
    trained = {normal(x["prompt"]) for x in rows}
    with (ROOT / "data/adaptation.jsonl").open(encoding="utf8") as f:
        trained.update(normal(json.loads(line)["prompt"]) for line in f)
    from train import pair, read

    trained.update(normal(pair(row)[0]) for row in read("real-train.jsonl"))
    refs = {x["prompt"]: x["answer"] for x in rows}
    if mode == "raw":
        net = Neural(checkpoint)
    else:
        session = Session(".", interactive=False)
    results = []
    for key, prompt in CASES:
        if normal(prompt) in trained:
            raise ValueError("Prompt duplicate")
        expected = refs[key]
        assert tree(expected)
        try:
            if mode == "raw":
                c = net.generate(prompt)
                note = f"nll={c.nll:.3f}; ended={c.ended}"
                code = c.text
            else:
                session.program = None
                session.pending_api = False
                note, code = session.respond(prompt)
        except (ValueError, KeyError) as e:
            note, code = str(e), None
        actual = tree(code)
        results.append(
            dict(
                prompt=prompt,
                task=key,
                expected=expected,
                code=code,
                note=note,
                parsed=actual is not None,
                match=actual == tree(expected),
            )
        )
    data = dict(
        mode=mode,
        total=len(results),
        parsed=sum(r["parsed"] for r in results),
        match=sum(r["match"] for r in results),
    )
    print(data)
    out.write_text(
        json.dumps({**data, "answers": results}, indent=2, ensure_ascii=False), encoding="utf8"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["raw", "cli"], default="raw")
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    benchmark(args.checkpoint, args.out, args.mode)
