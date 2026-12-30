"""Measure a CodeSeed checkpoint on HumanEval and MBPP, with and without references. Runs on Kaggle.

pass@1 with greedy decoding, as /raw generates: HumanEval's 164 tasks as HumanEvalPack's Python
instructions and MBPP's 257 sanitized test tasks with their first assertion, the request formats of
the CodeSeed 1.1 release check. Every task runs in three settings: no references, up to two pack
references whose coverage reaches --tau (as the CLI picks them), and two random pack references.

Generated code is untrusted. It runs only after a static check refuses dangerous imports and calls,
in a subprocess in a new empty folder, with a time limit, a minimal environment and an audit hook
that blocks writes, processes and the network. On Linux it also runs as nobody, with memory, file
size and process limits. The canonical solutions run first, to show the harness works here.

Prints one JSON line per benchmark and setting. Writes OUT/NAME.jsonl with one line per task and
setting, then OUT/NAME.json with the summary, last.
"""

import argparse
import ast
import json
import math
import os
import random
import re
import signal
import sqlite3
import statistics
import subprocess
import sys
import tempfile
import textwrap
import time
import warnings
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE)]
import pack  # noqa: E402
from codeseed import tools  # noqa: E402

if os.name == "posix":
    import resource

warnings.filterwarnings("ignore", category=SyntaxWarning)
# (repository, commit, file) of each benchmark, the files the CodeSeed 1.1 release check used.
HUMANEVAL = (
    "openai/openai_humaneval",
    "7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544",
    "openai_humaneval/test-00000-of-00001.parquet",
)
INSTRUCTIONS = (
    "bigcode/humanevalpack",
    "9a41762f73a8cb23bb5811b73d5aab164efcf378",
    "python/test-00000-of-00001.parquet",
)
MBPP = (
    "google-research-datasets/mbpp",
    "4bb6404fdc6cacfda99d4ac4205087b89d32030c",
    "sanitized/test-00000-of-00001.parquet",
)
# MBPP's sanitized prompt, validation and train splits, for tuning the CLI's thresholds without the test split.
MBPP_DEV = [(MBPP[0], MBPP[1], f"sanitized/{split}-00000-of-00001.parquet") for split in ("prompt", "validation", "train")]
SETTINGS = ("none", "pack", "distractors")
# The least coverage of a docs example measured with --docs, below the CLI's research.MIN_COVERAGE, so the
# results show which coverage helps.
DOCS_LEAST = 0.2
# Edges of the surprisal bands that bands() counts, for choosing a model's thresholds in codeseed/neural.py.
EDGES = (0, 0.04, 0.06, 0.08, 0.10, 0.12, 0.14, 0.16, 0.18, 0.20, 0.25, 0.30, math.inf)
# Ways to write files, open connections, start processes or escape, refused before anything runs.
DENY_MODULES = {
    "os", "sys", "subprocess", "shutil", "socket", "pathlib", "ctypes", "multiprocessing", "signal",
    "importlib", "requests", "urllib", "http", "ftplib", "glob", "tempfile", "pickle", "webbrowser",
    "io", "codecs", "builtins", "asyncio", "sqlite3", "shelve", "dbm", "zipfile", "tarfile", "gzip",
    "bz2", "lzma", "mmap", "pty", "telnetlib", "smtplib", "poplib", "imaplib", "xmlrpc",
    "socketserver", "ssl", "select", "selectors", "winreg", "_winapi", "msvcrt", "nt", "posix",
    "runpy", "marshal", "concurrent", "_thread",
}
DENY_CALLS = {"open", "exec", "eval", "compile", "__import__", "input", "breakpoint"}
DENY_NAMES = {"__builtins__", "__subclasses__", "__globals__", "__code__", "__loader__", "__spec__"}
# sys is allowed for these alone: MBPP's canonical solutions use sys.maxsize.
SAFE_SYS = {
    "maxsize", "float_info", "getsizeof", "maxunicode", "version_info", "byteorder",
    "setrecursionlimit", "getrecursionlimit", "int_info", "hash_info",
}
# Defense in depth: an audit hook that can't be removed blocks process, network, registry,
# native-library and file-write events, even where the static check missed something.
PRELUDE = textwrap.dedent('''\
    def _harness_install():
        import sys
        blocked = {"os.system", "subprocess.Popen", "os.exec", "os.spawn", "os.posix_spawn", "os.startfile",
                   "os.fork", "os.kill", "os.remove", "os.rmdir", "os.rename", "os.truncate", "os.chmod",
                   "shutil.rmtree", "shutil.move", "shutil.copyfile", "socket.connect", "socket.bind",
                   "socket.sendto", "socket.getaddrinfo", "socket.__new__", "_winapi.CreateProcess",
                   "webbrowser.open", "urllib.Request", "ftplib.connect", "smtplib.connect",
                   "http.client.connect", "os.chdir"}
        def hook(event, args):
            if event in blocked or event.startswith(("winreg.", "ctypes.")):
                raise RuntimeError("HARNESS_BLOCKED " + event)
            if event == "open" and len(args) >= 3:
                mode, flags = args[1], args[2]
                writes = isinstance(mode, str) and any(c in mode for c in "wax+")
                if writes or (isinstance(flags, int) and flags & (0x1 | 0x2 | 0x8 | 0x100 | 0x200)):
                    raise RuntimeError("HARNESS_BLOCKED open-for-write " + str(args[0]))
        sys.addaudithook(hook)
    _harness_install()
    del _harness_install
''')
# The base interpreter: a venv launcher on Windows would leave the real one running after a timeout.
PYTHON = getattr(sys, "_base_executable", None) or sys.executable
FENCE = re.compile(r"```[ \t]*([A-Za-z0-9+#]*)[ \t]*\n(.*?)(?:```|\Z)", re.S)


def denied(code):
    """Why the code may not run, or None. Code that doesn't parse is left to the syntax check."""
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return None
    nodes = list(ast.walk(tree))
    safe = {
        id(n.value)
        for n in nodes
        if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name)
        and n.value.id == "sys" and n.attr in SAFE_SYS
    }
    sys_ok = all(id(n) in safe for n in nodes if isinstance(n, ast.Name) and n.id == "sys")
    for node in nodes:
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name == "sys" and a.asname is None and sys_ok:
                    continue
                if a.name.split(".")[0] in DENY_MODULES:
                    return f"import {a.name}"
        elif isinstance(node, ast.ImportFrom):
            if node.module == "sys" and all(a.name in SAFE_SYS for a in node.names):
                continue
            if node.module and node.module.split(".")[0] in DENY_MODULES:
                return f"from {node.module} import"
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in DENY_CALLS:
                return f"call {node.func.id}()"
        elif isinstance(node, ast.Name) and node.id in DENY_NAMES:
            return f"name {node.id}"
        elif isinstance(node, ast.Attribute) and node.attr in DENY_NAMES:
            return f"attribute {node.attr}"
    return None


def limits():
    """Linux limits for the program: 1 GB of memory, 1 MB files, 64 processes and no core file."""
    for name, value in (("AS", 1 << 30), ("FSIZE", 1 << 20), ("NPROC", 64), ("CORE", 0)):
        kind = getattr(resource, "RLIMIT_" + name)
        hard = resource.getrlimit(kind)[1]
        # A limit can only go down. Asking for more than the hard limit would fail the run.
        value = value if hard == resource.RLIM_INFINITY else min(value, hard)
        resource.setrlimit(kind, (value, value))


def run(program, timeout=10):
    """Run Python source in a new empty folder. Returns (exit code, or None after a timeout, stderr)."""
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder)
        (path / "prog.py").write_text(PRELUDE + program, encoding="utf8")
        env = {"PATH": os.defpath, "TEMP": folder, "TMP": folder, "TMPDIR": folder}
        if os.name == "nt":
            env["SYSTEMROOT"] = os.environ.get("SYSTEMROOT", r"C:\Windows")
        options = {}
        if os.name == "posix":
            options = dict(start_new_session=True, preexec_fn=limits)
            if os.geteuid() == 0:
                # Root could write anywhere, so the program runs as nobody, who can only read prog.py.
                path.chmod(0o755)
                options.update(user=65534, group=65534, extra_groups=[])
        with open(path / "stderr.txt", "w+b") as err:
            child = subprocess.Popen(
                [PYTHON, "-I", "-B", "-X", "utf8", "prog.py"],
                cwd=folder,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=err,
                **options,
            )
            try:
                code = child.wait(timeout)
            except subprocess.TimeoutExpired:
                code = None
                try:
                    if os.name == "posix":
                        os.killpg(child.pid, signal.SIGKILL)  # with anything it started
                    else:
                        child.kill()
                except OSError:
                    pass  # it ended by itself
                child.wait()
            err.seek(0)
            return code, err.read()[-3000:].decode("utf8", "replace")


def defines(code, name):
    """Whether the code defines name at its top level."""
    for n in ast.parse(code).body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n.name == name:
            return True
        if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in n.targets):
            return True
    return False


def check(task, code, timeout=10):
    """(status, reason) of an answer: pass, fail, timeout, blocked, no_entry or syntax."""
    try:
        ast.parse(code)
    except (SyntaxError, ValueError) as exc:
        return "syntax", str(exc)[:200]
    if reason := denied(code):
        return "blocked", reason
    if not defines(code, task["entry_point"]):
        return "no_entry", task["entry_point"] + " is not defined"
    rc, err = run(f"{task['setup']}\n{code}\n\n{task['test']}\n", timeout)
    if "HARNESS_BLOCKED" in err:
        return "blocked", "runtime: " + err.split("HARNESS_BLOCKED", 1)[1][:80].strip()
    if rc is None:
        return "timeout", f"over {timeout} seconds"
    if rc == 0:
        return "pass", ""
    last = [line.strip() for line in err.splitlines() if line.strip()]
    return "fail", (last[-1] if last else f"exit code {rc}")[:200]


def extract(text):
    """The first fenced block if the answer has one, else the whole answer."""
    match = FENCE.search(text)
    return match[2] if match else text


def drop_main_guard(code):
    """Remove top-level `if __name__ == "__main__":` blocks. The tests call the function themselves."""
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return code
    lines = code.splitlines(keepends=True)
    for node in reversed(tree.body):
        test = getattr(node, "test", None)
        if isinstance(node, ast.If) and isinstance(test, ast.Compare):
            if isinstance(test.left, ast.Name) and test.left.id == "__name__":
                del lines[node.lineno - 1 : node.end_lineno]
    return "".join(lines)


def mbpp_entry(task):
    """The function an MBPP task's first test calls."""
    names = [n.name for n in ast.parse(task["code"]).body if isinstance(n, ast.FunctionDef)]
    hits = [n for n in names if re.search(rf"\b{re.escape(n)}\s*\(", task["test_list"][0])]
    return hits[0] if hits else names[-1]


def download(repo, revision, name):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(repo, name, repo_type="dataset", revision=revision)
    return pq.read_table(path).to_pylist()


def tasks(dev=False):
    """HumanEval and MBPP as dicts of bench, task_id, request, entry_point, setup, test and canonical.

    With dev, MBPP's development splits only, which may tune settings that the test results judge.
    """
    found = []
    for t, p in [] if dev else zip(download(*HUMANEVAL), download(*INSTRUCTIONS), strict=True):
        if t["entry_point"] != p["entry_point"]:
            raise ValueError(f"HumanEvalPack does not match HumanEval at {t['task_id']}.")
        prompt, entry = t["prompt"], t["entry_point"]
        head = re.search(rf"^def {re.escape(entry)}\s*\(", prompt, re.M)
        found.append(dict(
            bench="humaneval", task_id=t["task_id"], request=p["instruction"], entry_point=entry,
            # Imports and helpers the prompt gives before the function
            setup=prompt[: head.start()] if head else "",
            test=f"{t['test']}\n\ncheck({entry})", canonical=prompt + t["canonical_solution"],
        ))
    for t in (row for split in MBPP_DEV for row in download(*split)) if dev else download(*MBPP):
        request = (
            f"{t['prompt']}\n\nYour code should pass the following assertion:\n"
            f"```python\n{t['test_list'][0]}\n```"
        )
        found.append(dict(
            bench="mbpp", task_id=t["task_id"], request=request, entry_point=mbpp_entry(t),
            setup="\n".join(t["test_imports"]), test="\n".join(t["test_list"]), canonical=t["code"],
        ))
    return found


def similarity(ref, canonical):
    """The highest difflib ratio between a function in the reference and one in the solution."""
    pairs = [(a, b) for a in pack.bodies(ref).values() for b in pack.bodies(canonical).values()]
    return max((SequenceMatcher(None, a, b, autojunk=False).ratio() for a, b in pairs), default=0.0)


def references(conn, task, setting, ids, tau, seconds):
    """The references a setting gives a task, best first."""
    if setting == "pack":
        hits = tools.search(conn, task["request"], "Python", 8, seconds)
        return [r for r in hits if r.score >= tau][:2]
    if setting == "distractors":
        # Seeded by the task, so every model sees the same distractors.
        rng = random.Random(f"{task['bench']} {task['task_id']}")
        return [r for r in (pack.row(conn, i) for i in rng.sample(ids, 2)) if r]
    if setting == "docs":
        from codeseed import research

        return research.find(task["request"], "Python", least=DOCS_LEAST)
    return []


def usable(answer):
    """Whether a draft could be shown without running it: it ended, parses and defines a function."""
    try:
        tree = ast.parse(drop_main_guard(extract(answer.text)))
    except (SyntaxError, ValueError):
        return False
    return answer.ended and not getattr(answer, "repeated", False) and any(isinstance(n, ast.FunctionDef) for n in tree.body)


def best_of(model, prompt, samples, temperature):
    """The greedy draft, or when it isn't usable, the surest usable one of a few sampled drafts."""
    greedy = model.generate(prompt)
    if not samples or usable(greedy):
        return greedy
    drafts = [model.generate(prompt, temperature=temperature, seed=seed) for seed in range(1, samples + 1)]
    return min((d for d in drafts if usable(d)), key=lambda d: d.nll, default=greedy)


def measure(model, found, conn, setting, tau=0.5, seconds=2.0, samples=0, temperature=0.7):
    """One result per task. model needs tok and generate(prompt), like codeseed.neural.Neural."""
    ids = pack.ids(conn).get("Python", [])
    rows = []
    for task in found:
        began = time.perf_counter()
        refs = references(conn, task, setting, ids, tau, seconds)
        searched = time.perf_counter() - began
        prompt = tools.context(task["request"], refs, model.tok)
        # The CLI's test of which references context() kept
        used = [r for r in refs if "Reference: " + r.title[:120] + "\n" + r.code.partition("\n")[0] in prompt]
        try:
            answer = best_of(model, prompt, samples, temperature)
            status, reason = check(task, drop_main_guard(extract(answer.text)))
            nll = answer.nll if math.isfinite(answer.nll) else None
        except ValueError as exc:  # a request too long for the model's context
            status, reason, nll = "too_long", str(exc)[:200], None
        rows.append(dict(
            bench=task["bench"], task_id=task["task_id"], setting=setting + (f"-best{samples}" if samples else ""), status=status,
            reason=reason, nll=nll, references=[r.source for r in used],
            similarity=round(max((similarity(r.code, task["canonical"]) for r in used), default=0.0), 3),
            search_ms=round(1000 * searched, 1), coverage=round(max((r.score for r in used), default=0.0), 3),
        ))
    return rows


def bands(rows, setting):
    """How many drafts passed in each surprisal band, as (low, high, passed, drafts)."""
    found = [r for r in rows if r["setting"] == setting and r["nll"] is not None]
    out = []
    for low, high in zip(EDGES, EDGES[1:]):
        inside = [r for r in found if low <= r["nll"] < high]
        if inside:
            # None for the open last band, since JSON has no infinity
            out.append((low, high if math.isfinite(high) else None, sum(r["status"] == "pass" for r in inside), len(inside)))
    return out


def wins(rows, setting):
    """{bench: ids of the tasks that passed} in a setting."""
    found = {}
    for r in rows:
        if r["setting"] == setting:
            passed = found.setdefault(r["bench"], set())
            if r["status"] == "pass":
                passed.add(r["task_id"])
    return found


def mcnemar(gained, lost):
    """The exact two-sided McNemar p-value of paired pass and fail results."""
    n = gained + lost
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(gained, lost) + 1)) / 2**n) if n else 1.0


def compare(passed, other):
    gained, lost = len(passed - other), len(other - passed)
    return dict(gained=gained, lost=lost, net=gained - lost, p=round(mcnemar(gained, lost), 4))


def summarize(name, rows, setting, baseline=None):
    """One summary line per benchmark for a setting, compared with no references and the baseline."""
    lines = []
    for bench, passed in wins(rows, setting).items():
        group = [r for r in rows if r["bench"] == bench and r["setting"] == setting]
        line = dict(
            model=name, bench=bench, setting=setting, passed=len(passed), total=len(group),
            pass_at_1=round(len(passed) / len(group), 4),
            with_references=sum(bool(r["references"]) for r in group),
            statuses=dict(Counter(r["status"] for r in group)),
        )
        if setting != "none":
            line["vs_none"] = compare(passed, wins(rows, "none")[bench])
        if baseline:
            line["vs_baseline_none"] = compare(passed, wins(baseline, "none")[bench])
        if setting == "pack":
            # Gains from near-copies of the solution show up in the highest bin.
            bins = {"no references": [0, 0], "<=0.5": [0, 0], "0.5-0.8": [0, 0], ">0.8": [0, 0]}
            for r in group:
                s = r["similarity"]
                key = "<=0.5" if s <= 0.5 else "0.5-0.8" if s <= 0.8 else ">0.8"
                key = key if r["references"] else "no references"
                bins[key][0] += r["status"] == "pass"
                bins[key][1] += 1
            line["passed_by_similarity"] = bins
            ms = sorted(r["search_ms"] for r in group)
            line["search_ms"] = dict(median=statistics.median(ms), p90=ms[int(0.9 * (len(ms) - 1))])
        lines.append(line)
    return lines


def gate(name, lines):
    """The ship gate's benchmark checks, for a model with references measured against the baseline."""
    get = {(line["bench"], line["setting"]): line for line in lines}
    checks = {}
    for bench in ("humaneval", "mbpp"):
        checks[f"{bench} with the pack gains 5 or more"] = get[bench, "pack"]["vs_baseline_none"]["net"] >= 5
        checks[f"{bench} without references loses 2 or fewer"] = get[bench, "none"]["vs_baseline_none"]["net"] >= -2
        checks[f"{bench} with distractors loses 2 or fewer"] = get[bench, "distractors"]["vs_none"]["net"] >= -2
    return dict(
        model=name, gate=checks, benchmarks_pass=all(checks.values()),
        measure_on_a_laptop=["refusal rate", "median latency", "shown-draft precision"],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True, help="transformer.pt, with bpe.json beside it")
    p.add_argument("--pack", type=Path, required=True, help="references.db from pack.py")
    p.add_argument("--out", type=Path, required=True, help="folder for the results")
    p.add_argument("--name", required=True, help="the model's name in the results, such as 1.2")
    p.add_argument("--baseline", type=Path, help="another model's NAME.jsonl, such as 1.1's")
    p.add_argument("--tau", type=float, default=0.5, help="least coverage of a pack reference")
    p.add_argument("--dev", action="store_true", help="MBPP's development splits, with surprisal bands")
    p.add_argument("--samples", type=int, default=0, help="also measure the best of this many sampled drafts")
    p.add_argument("--docs", action="store_true", help="also measure examples that research finds in the Python docs")
    args = p.parse_args()
    found = tasks(args.dev)
    totals = Counter(t["bench"] for t in found)
    passed = Counter(t["bench"] for t in found if check(t, t["canonical"])[0] == "pass")
    print(json.dumps(dict(model=args.name, setting="canonical solutions", passed=passed, total=totals)), flush=True)
    # The release check passed all but HumanEval/160, whose solution calls eval().
    if sum(passed.values()) < 0.95 * len(found):
        raise SystemExit("The harness fails canonical solutions on this machine, so its results would be wrong.")
    import torch

    from codeseed.neural import Neural

    if torch.cuda.is_available():
        torch.set_default_device("cuda")  # Neural makes its tensors on the default device
    model = Neural(args.model)
    conn = sqlite3.connect(args.pack.resolve().as_uri() + "?mode=ro", uri=True)
    conn.execute("PRAGMA mmap_size = 1000000000")
    baseline = None
    if args.baseline:
        baseline = [json.loads(line) for line in args.baseline.read_text(encoding="utf8").splitlines()]
    rows, lines = [], []
    runs = [(s, 0) for s in (SETTINGS[:2] if args.dev else SETTINGS)]
    runs += [(s, args.samples) for s in (SETTINGS[:2] if args.dev else SETTINGS) if args.samples]
    runs += [("docs", 0)] if args.docs else []
    for setting, samples in runs:
        rows += measure(model, found, conn, setting, args.tau, samples=samples)
        setting += f"-best{samples}" if samples else ""
        for line in summarize(args.name, rows, setting, baseline):
            if args.dev:
                line["bands"] = bands(rows, setting)
            print(json.dumps(line), flush=True)
            lines.append(line)
    conn.close()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{args.name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf8")
    summary = dict(model=args.name, checkpoint=str(args.model), tau=args.tau, lines=lines)
    if baseline:
        summary["gate"] = gate(args.name, lines)
        print(json.dumps(summary["gate"]), flush=True)
    # Written last: without it the results are from an interrupted run.
    (args.out / f"{args.name}.json").write_text(json.dumps(summary, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
