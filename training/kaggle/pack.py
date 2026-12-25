"""Build the reference pack, references.db, that CodeSeed searches for examples. Runs on a Kaggle CPU.

Every row keeps its source, license and link. Rows that overlap HumanEval or MBPP are left out, so
results measured with references stay honest. Writes OUT/references.db, then OUT/sources.json with
the counts, last.
"""

import argparse
import ast
import difflib
import itertools
import json
import random
import re
import sys
import textwrap
import time
import warnings
import zlib
from collections import Counter
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

from huggingface_hub import HfFileSystem, hf_hub_download

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE)]
import data  # noqa: E402
import tune_data  # noqa: E402
from codeseed import assets, tools  # noqa: E402
from codeseed.tools import Reference  # noqa: E402

warnings.filterwarnings("ignore", category=SyntaxWarning)  # old escapes in parsed code
OPENCODE = "nvidia/OpenCodeInstruct"
SELFOSS = "bigcode/self-oss-instruct-sc2-exec-filter-50k"
# Exact commits, so a benchmark update can't change what is left out.
BENCHMARKS = {
    "openai/openai_humaneval": "7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544",
    "google-research-datasets/mbpp": "4bb6404fdc6cacfda99d4ac4205087b89d32030c",
}
SPDX = {
    "mit": "MIT",
    "apache-2.0": "Apache-2.0",
    "bsd-3-clause": "BSD-3-Clause",
    "bsd-2-clause": "BSD-2-Clause",
    "isc": "ISC",
    "cc0-1.0": "CC0-1.0",
    "unlicense": "Unlicense",
}
NGRAM = 13
RATIO = 0.5
TITLE = 300  # characters of a title kept in the pack
WORD = re.compile(r"\w+")
TOKEN = re.compile(r"\w+|[^\w\s]")
DEF = re.compile(r"\bdef\s+(\w+)\s*\(")


def opencode():
    """OpenCodeInstruct's Python answers that passed every test, in the order data.py read them.

    data.py put the first 300,000 into instruct.bin, so the later ones are new to CodeSeed 1.1.
    """
    import pyarrow.parquet as pq

    fs = HfFileSystem()
    url = "https://huggingface.co/datasets/" + OPENCODE
    for name in sorted(fs.glob(f"datasets/{OPENCODE}/data/*.parquet")):
        with fs.open(name, block_size=8 << 20) as f:
            table = pq.read_table(f, columns=["id", "input", "output", "average_test_score"])
        for r in table.to_pylist():
            code = data.answer_code(r["output"]) if r["average_test_score"] == 1.0 else None
            code, prompt = data.clean(code or ""), data.clean(r["input"].strip())
            if code and prompt:
                yield Reference(prompt, code, "Python", f"OpenCodeInstruct {r['id']}", "CC-BY-4.0", url)


def selfoss():
    """Every self-oss-instruct pair with a code answer, as data.py read them."""
    import pyarrow.parquet as pq

    path = hf_hub_download(SELFOSS, "data/train-00000-of-00001.parquet", repo_type="dataset")
    url = "https://huggingface.co/datasets/" + SELFOSS
    rows = pq.read_table(path, columns=["instruction", "response"]).to_pylist()
    for i, r in enumerate(rows):
        code = data.clean(data.answer_code(r["response"]) or "")
        prompt = data.clean(r["instruction"].strip())
        if code and prompt:
            yield Reference(prompt, code, "Python", f"self-oss-instruct row {i}", "ODC-By", url)


def projects(path):
    """The CodeSeed exercises and project excerpts in CodeSeed 1.1's example index."""
    with open(path, encoding="utf8") as f:
        for line in f:
            yield tools._example(json.loads(line))


def mine_shard(name):
    """Documented functions in the languages other than Python from one github-code-clean shard."""
    import pyarrow.parquet as pq

    found = []
    try:
        with HfFileSystem(skip_instance_cache=True).open(name, block_size=8 << 20) as f:
            parquet = pq.ParquetFile(f)
            for group in range(parquet.num_row_groups):
                columns = ["code", "repo_name", "path", "language", "license"]
                for r in parquet.read_row_group(group, columns=columns).to_pylist():
                    lang = tune_data.NAMES.get(r["language"].lower())
                    if lang in (None, "Python") or r["license"] not in data.LICENSES:
                        continue
                    code = data.clean(r["code"]) if len(r["code"]) <= 60_000 else None
                    if code is None:
                        continue
                    mined = list(tune_data.functions(code, lang))
                    if lang == "Shell":
                        mined += tune_data.script(code)
                    where = f"{r['repo_name']} {r['path']}"
                    url = "https://github.com/" + r["repo_name"]
                    found += [Reference(t, f, lang, where, SPDX[r["license"]], url) for t, f in mined]
    except (OSError, ValueError) as exc:
        # Network and file errors cost one of many shards, not the whole build.
        print(json.dumps(dict(shard=name, skipped=str(exc)[:200], kept=len(found))), flush=True)
    return found


def github(per_language, minutes, workers, report):
    """Up to per_language documented functions in each other language, with their repository and license."""
    shards = sorted(HfFileSystem().glob("datasets/codeparrot/github-code-clean/data/*.parquet"))
    random.Random(7).shuffle(shards)  # data.py's order
    others = set(tune_data.NAMES.values()) - {"Python"}
    counts, seen = Counter(), set()
    deadline = time.monotonic() + minutes * 60
    with Pool(workers) as pool:
        for n, found in enumerate(pool.imap(mine_shard, shards), 1):
            for ref in found:
                if counts[ref.language] < per_language and ref.code not in seen:
                    seen.add(ref.code)
                    counts[ref.language] += 1
                    yield ref
            report(shards=n, functions=dict(counts))
            if all(counts[lang] >= per_language for lang in others) or time.monotonic() > deadline:
                break


def benchmarks():
    """Every HumanEval task and all 974 MBPP tasks, with MBPP's sanitized rewrites, as dicts."""
    import pyarrow.parquet as pq
    from huggingface_hub import snapshot_download

    tasks = []
    for repo, revision in BENCHMARKS.items():
        folder = snapshot_download(
            repo, repo_type="dataset", revision=revision, allow_patterns="*.parquet"
        )
        for path in sorted(Path(folder).rglob("*.parquet")):
            tasks += pq.read_table(path).to_pylist()
    return tasks


def grams(text):
    """The text's 13-word n-grams, lowercased, with punctuation and spacing ignored."""
    words = WORD.findall(text.casefold())
    return zip(*(words[k:] for k in range(NGRAM)))


def bodies(code):
    """Each function's body without its docstring, as tokens of ast.unparse. Empty if the code doesn't parse."""
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError):
        return {}
    found = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            body = node.body[1:] if ast.get_docstring(node, clean=False) is not None else node.body
            found.setdefault(node.name, TOKEN.findall(ast.unparse(ast.Module(body, []))))
    return found


def contamination(tasks):
    """A check that returns why a reference overlaps a benchmark task, or None.

    "ngram" means it shares a 13-word n-gram, not only numbers, with a task's text, solution or
    tests. "entry_point" means it defines a function named like a task's solution with a difflib
    ratio of 0.5 or more to it, over the tokens of both bodies without docstrings. A name alone is
    too common to count: entry points include is_prime, unique and strlen.
    """
    seen, solutions = set(), {}
    for t in tasks:
        for value in t.values():
            for text in value if isinstance(value, list) else [value]:
                if isinstance(text, str):
                    # A run of numbers such as 1 2 3 ... 13 or a list of primes is common to many tasks.
                    seen.update(g for g in grams(text) if not all(w.isdigit() for w in g))
        code = t["prompt"] + t["canonical_solution"] if "canonical_solution" in t else t["code"]
        for name, body in bodies(code).items():
            solutions.setdefault(name, []).append(body)

    def check(ref):
        if not seen.isdisjoint(grams(ref.title + "\n" + ref.code)):
            return "ngram"
        if names := solutions.keys() & DEF.findall(ref.code):
            mine = bodies(ref.code)
            for name in names & mine.keys():
                for body in solutions[name]:
                    match = difflib.SequenceMatcher(None, mine[name], body, autojunk=False)
                    if match.real_quick_ratio() >= RATIO and match.quick_ratio() >= RATIO:
                        if match.ratio() >= RATIO:
                            return "entry_point"
        return None

    return check


def build(out, sources, tasks, report=lambda **info: None):
    """Store every source's references that pass the benchmark check. Returns the summary."""
    check = contamination(tasks)
    counts = {}
    conn = tools.create_pack(out / tools.PACK)
    try:
        for name, refs in sources:
            c = counts[name] = Counter()

            def kept(refs=refs, c=c):
                for ref in refs:
                    c["read"] += 1
                    if reason := check(ref):
                        c["removed_" + reason] += 1
                    else:
                        # The prompt shows 120 characters of a title. Long ones made the pack bigger and slower.
                        yield replace(ref, title=textwrap.shorten(ref.title, TITLE, placeholder=" ..."))

            c["stored"] = tools.add(conn, kept())
            report(source=name, **c)
        # One index segment makes searches faster, and VACUUM drops the space the merges freed.
        conn.execute("INSERT INTO terms(terms) VALUES ('optimize')")
        conn.commit()
        conn.execute("VACUUM")
        languages = dict(conn.execute("SELECT language, count(*) FROM refs GROUP BY language"))
        licenses = dict(conn.execute("SELECT license, count(*) FROM refs GROUP BY license"))
    finally:
        conn.close()
    summary = dict(
        rows=sum(languages.values()),
        bytes=(out / tools.PACK).stat().st_size,
        title_characters=TITLE,
        sources=counts,
        languages=languages,
        licenses=licenses,
        decontamination=dict(
            benchmarks={k: v[:7] for k, v in BENCHMARKS.items()},
            tasks=len(tasks),
            ngram_words=NGRAM,
            entry_point_ratio=RATIO,
        ),
    )
    # Written last: without it the pack is from an interrupted build.
    (out / "sources.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    return summary


def row(conn, rowid):
    """The pack's reference with this id, cleaned the way search() returns references."""
    title, code, *rest = conn.execute(
        "SELECT title, code, language, source, license, url FROM refs WHERE id = ?", (rowid,)
    ).fetchone()
    return tools.clean(Reference(title, zlib.decompress(code).decode(), *rest))


def ids(conn):
    """The pack's row ids by language, for picking random references."""
    found = {}
    for rowid, language in conn.execute("SELECT id, language FROM refs ORDER BY id"):
        found.setdefault(language, []).append(rowid)
    return found


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True, help="a new folder for the pack")
    p.add_argument("--references", type=Path, help="CodeSeed 1.1's references.jsonl, or download it")
    p.add_argument("--opencode", type=int, default=100_000, help="OpenCodeInstruct rows")
    p.add_argument("--per-language", type=int, default=5_000, help="GitHub functions per language")
    p.add_argument("--minutes", type=float, default=40, help="most minutes to mine GitHub code")
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()

    def report(**info):
        print(json.dumps(dict(minutes=round((time.monotonic() - started) / 60, 1), **info)), flush=True)

    _, repo, revision = assets.MODELS[assets.DEFAULT]
    examples = args.references or hf_hub_download(repo, "references.jsonl", revision=revision)
    tasks = benchmarks()
    report(benchmark_tasks=len(tasks))
    sources = [
        ("CodeSeed 1.1 examples", projects(examples)),
        ("self-oss-instruct", selfoss()),
        ("OpenCodeInstruct", itertools.islice(opencode(), args.opencode)),
        ("GitHub functions", github(args.per_language, args.minutes, args.workers, report)),
    ]
    report(done=build(args.out, sources, tasks, report))


if __name__ == "__main__":
    main()
