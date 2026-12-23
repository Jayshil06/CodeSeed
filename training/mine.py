"""Read Python source and non-merge change hunks without checking out or running upstream code."""

import ast
import collections
import hashlib
import json
import pathlib
import re
import subprocess
import textwrap
from concurrent.futures import ThreadPoolExecutor

ROOT = pathlib.Path(__file__).resolve().parents[1]
SKIP = re.compile(
    r"(?i)(?:^|/)(?:vendor|vendored|_vendor|third_party|fixtures|_vendored|migrations|benchmarks|contrib|data|generated|certs?|security|auth)(?:/|\.py)|(?:passw|vulnerab|exploit|private key|oauth|credential|authenticat|cve-|csrf|xss|jwt|cryptograph|token theft|keylogger|bypass|sql injection|malicious|smuggling|ssrf|traversal|dos attack|cipher|malware|ldap|bearer token)",
    re.I,
)
FIX = re.compile(
    r"\b(fix(?:e[ds]|ing)?|bugs?|bugfix|workaround|prevent|correct(?:ly)?|avoid|resolve[sd]?|regression|handle[sd]?|raise[sd]?|wrong|crash(?:es)?|broken|fail(?:s|ed|ing|ure)?|exception|invalid)\b",
    re.I,
)
IGNORE = re.compile(
    r"\b(typos?|docs?|documentation|spelling|mypy|lint|style|formatting|ruff|reformat|whitespace|docstrings?|changelog|flake8|pre-commit|isort|type hints?)\b",
    re.I,
)


def git(path, *args):
    return subprocess.check_output(["git", "--git-dir=" + str(path), *args]).decode(
        "utf8", "replace"
    )


def snippets(src):
    try:
        tree = ast.parse(src)
    except (ValueError, SyntaxError):
        return
    lines = src.splitlines()
    for f in ast.walk(tree):
        if not isinstance(f, (ast.FunctionDef, ast.AsyncFunctionDef)) or f.name.startswith("__"):
            continue
        if f.end_lineno - f.lineno > 65 or f.end_lineno == f.lineno:
            continue
        doc = ast.get_docstring(f)
        code = lines[f.lineno - 1 : f.end_lineno]
        if doc:
            node = f.body[0]
            del code[node.lineno - f.lineno : node.end_lineno - f.lineno + 1]
        code = textwrap.dedent("\n".join(code)).strip()
        if (
            len(code) < 34
            or len(code) > 1450
            or SKIP.search(code)
            or code.endswith(("...", "pass", "NotImplementedError"))
        ):
            continue
        title = f.name.replace("_", " ").strip()
        if len(title) < 3:
            continue
        try:
            ast.parse(code)
        except SyntaxError:
            continue
        summary = " ".join(doc.split("\n\n")[0].split())[:220] if doc else ""
        if SKIP.search(summary):
            continue
        yield title, summary, code, f.lineno


def changes(path):
    log = git(
        path,
        "log",
        "-p",
        "--no-merges",
        "--no-renames",
        "--format=%x1e%H %s",
        "--no-ext-diff",
        "-U2",
        "--",
        "*.py",
    )
    for entry in log.split("\x1e")[1:]:
        header, _, rest = entry.partition("\n")
        sha, _, title = header.partition(" ")
        if (
            not FIX.search(title)
            or IGNORE.search(title)
            or SKIP.search(title)
            or len(title) < 14
            or len(rest) > 36000
        ):
            continue
        for patch in rest.split("diff --git ")[1:]:
            file = patch.split("\n")[0].split(" b/")[-1]
            if SKIP.search(file) or re.search(r"(^|/)(tests?|docs?|examples?|testing)(/|_)", file):
                continue
            for chunk in re.split(r"(?m)^@@ -", patch)[1:]:
                first, _, body = chunk.partition("\n")
                a, b = [], []
                for line in body.rstrip("\n").splitlines():
                    if line.startswith((" ", "-")):
                        a.append(line[1:])
                    if line.startswith((" ", "+")):
                        b.append(line[1:])
                before, after = [textwrap.dedent("\n".join(x)).rstrip() for x in (a, b)]
                if (
                    not 8 < len(before) < 550
                    or not 8 < len(after) < 550
                    or SKIP.search(before + after)
                ):
                    continue
                if re.sub(r"\s+|#.*", "", before) == re.sub(r"\s+|#.*", "", after):
                    continue
                if not any(x.startswith("-") and x[1:].strip() for x in body.splitlines()):
                    continue
                yield title, before, after, file, sha, first.split(",")[0].split()[0]


def repo(path):
    project = path.name
    commit = git(path, "rev-parse", "HEAD").strip()
    # Only use the public origin declared in the manifest, never credentials
    # or a private mirror URL from the developer's Git configuration.
    sources = json.loads((ROOT / "data/projects.json").read_text(encoding="utf8"))
    origin = next(r for r in sources if r["name"] == project)
    if commit != origin["revision"]:
        raise ValueError(f"Unexpected revision for {project}. Check the pinned manifest.")
    url = origin["url"]
    files = git(path, "ls-tree", "-r", "--name-only", "HEAD").splitlines()
    notices = [f for f in files if "/" not in f and re.match(r"^(LICENSE|NOTICE|COPYING)", f, re.I)]
    if not notices:
        raise ValueError(project)
    for name in notices:
        (ROOT / "notices" / f"{project}-{name}").write_text(
            git(path, "show", "HEAD:" + name), encoding="utf8"
        )
    rows = []
    for file in files:
        if (
            not file.endswith(".py")
            or SKIP.search(file)
            or file.startswith((".", "scripts/", "docs/", "tools/"))
        ):
            continue
        if (
            project == "fastapi"
            and file.startswith("docs_src/")
            and not file.endswith(("001.py", "002.py", "003.py"))
        ):
            continue
        if re.search(r"(^|/)(tests?|testing)(/|_)", file) and not file.startswith("docs_src"):
            continue
        src = git(path, "show", "HEAD:" + file)
        for name, doc, code, lineno in snippets(src):
            rows.append(
                dict(
                    kind="source",
                    title=name,
                    description=doc,
                    answer=code,
                    file=file,
                    ref=commit,
                    line=lineno,
                )
            )
    for title, before, after, file, sha, line in changes(path):
        rows.append(
            dict(
                kind="fix",
                title=title,
                description=before,
                answer=after,
                file=file,
                ref=sha,
                line=int(line),
            )
        )
    for row in rows:
        row.update(project=project, url=url)
    print(project, len(rows), flush=True)
    return rows


def main():
    seen = set()
    manifest = json.loads((ROOT / "data/projects.json").read_text(encoding="utf8"))
    parts = {"train": [], "dev": [], "test": []}
    with ThreadPoolExecutor(4) as ex:
        for records in ex.map(repo, [ROOT / "repos" / row["name"] for row in manifest]):
            for row in records:
                key = " ".join(row["answer"].split())
                if key in seen:
                    continue
                seen.add(key)
                group = row["ref"] if row["kind"] == "fix" else row["project"] + "/" + row["file"]
                fold = int(hashlib.sha256(group.encode()).hexdigest()[:8], 16) % 100
                split = "test" if fold < 5 else "dev" if fold < 10 else "train"
                parts[split].append(row)
    for k, rows in parts.items():
        print(k, collections.Counter(x["kind"] for x in rows))
        with (ROOT / f"data/real-{k}.jsonl").open("w", encoding="utf8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
