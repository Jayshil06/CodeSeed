"""Generate noisy views of real source and corrections for the focused training pass."""

import ast
import builtins
import json
import random
import re
from collections import Counter
from difflib import SequenceMatcher

from train import ROOT, read


def function(r):
    code = r["answer"]
    if not 40 < len(code) < 380 or len(r["description"]) < 15:
        return False
    f = ast.parse(code).body[0]
    args = {n.arg for n in ast.walk(f) if isinstance(n, ast.arg)}
    if not args or args.intersection({"self", "cls"}) or f.name.startswith("_"):
        return False
    loads = {n.id for n in ast.walk(f) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
    assigned = {
        n.id for n in ast.walk(f) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
    }
    return len(loads - assigned - args - set(dir(builtins))) <= 1


def change(r):
    """Extract a single replacement, with its genuine commit subject as context."""
    a = r["description"].splitlines()
    b = r["answer"].splitlines()
    ops = [
        op for op in SequenceMatcher(None, a, b, autojunk=False).get_opcodes() if op[0] != "equal"
    ]
    if len(ops) != 1:
        return
    kind, i, j, k, l = ops[0]
    if kind != "replace" or j - i != 1 or l - k != 1:
        return
    old, new = a[i].strip(), b[k].strip()
    if not 12 < len(old) < 116 or not 12 < len(new) < 116 or old == new:
        return
    if old.startswith(("#", "import ", "from ", '"', "'")) or new.startswith("#"):
        return
    if len(r["title"].split()) < 5:
        return
    return old, new


def build():
    rng = random.Random(918)
    data = list(read("real-train.jsonl"))
    rng.shuffle(data)
    seen = set()
    stats = Counter()
    records = []

    def emit(q, a, kind, r=None):
        if q in seen:
            return
        seen.add(q)
        row = {"prompt": q, "answer": a, "kind": kind}
        if r:
            row.update(project=r["project"], file=r["file"], ref=r["ref"])
        records.append(row)
        stats[kind] += 1

    lead = [
        "Any idea how to",
        "I am trying to",
        "I was wondering how to",
        "Could someone help me",
        "In this program I need to",
        "For my app,",
        "Show how you would",
        "In python can we",
        "Would you please",
        "Give me some code to",
        "Is there a way to",
        "How would one",
        "My task is to",
        "Can u",
        "please help with",
        "I have to",
        "I would like to",
        "I need help with",
        "Here I need to",
        "Let us",
        "Can someone",
        "Help me",
        "We want to",
        "Could you please",
        "I would like you to",
        "My teammate wants to",
        "I am looking for a way to",
    ]
    tail = [
        " in this code",
        " for my script",
        " if possible",
        " in my project",
        " for this task",
        " please",
        " with python",
        " for an example",
        " with a short solution",
        " on my machine",
        " in this program",
        " for me",
        " now",
        " using a function",
        " in a python script",
        " with an example",
        "",
        "?",
        ".",
    ]

    def noisy(q):
        tokens = q.split()
        if "\n" not in q and len(tokens) > 3 and rng.random() < 0.55:
            where = rng.randrange(len(tokens))
            if rng.random() < 0.45:
                tokens.pop(where)
            else:
                tokens.insert(
                    where,
                    rng.choice(
                        [
                            "the",
                            "in",
                            "a",
                            "given",
                            "specified",
                            "input",
                            "my",
                            "some",
                            "individual",
                            "python",
                            "requested",
                            "new",
                            "current",
                            "existing",
                            "list",
                            "single",
                            "correctly",
                            "entire",
                            "original",
                            "result",
                            "properly",
                            "variable",
                            "elements",
                        ]
                    ),
                )
            q = " ".join(tokens)
        return rng.choice(lead) + " " + q + rng.choice(tail)

    for r in data:
        if r["kind"] == "source" and function(r):
            q = r["description"].split(". ")[0][:115].strip()
            for _ in range(13):
                emit(
                    noisy(rng.choice([q, r["title"], r["title"] + " " + q])),
                    r["answer"],
                    "source",
                    r,
                )
    fixes = 0
    for r in data:
        if r["kind"] != "fix" or fixes >= 240:
            continue
        pair = change(r)
        if not pair:
            continue
        before, after = pair
        title = re.sub(r"\s*\(?#\d+\)?$", "", r["title"])
        for _ in range(10):
            emit(noisy(title) + "\n" + before, after, "change", r)
        fixes += 1
    local = [r for r in read("legacy.jsonl") if r["group"] in ("function", "repair")]
    for r in rng.sample(local, min(5400, len(local))):
        emit(noisy(r["prompt"]), r["answer"], r["group"])
    target = ROOT / "data/adaptation.jsonl"
    with target.open("w", encoding="utf8") as f:
        for row in records:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(
        stats,
        fixes,
        "fixes",
        sum(1 for r in data if r["kind"] == "source" and function(r)),
        "functions",
    )


if __name__ == "__main__":
    build()
