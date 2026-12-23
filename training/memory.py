"""Build an optional local search corpus. Only training records may enter the index."""

import json
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Skip entire excerpts with email addresses, credential-like values or local paths.
# This is a publication filter, not a substitute for reviewing an export.
EXCLUDE = re.compile(
    r"(?i)(?:[a-z]:[\\/]|/home/|/users/|appdata|onedrive|\.venv|"
    r"[\w.+-]+@[\w.-]+\.[a-z]{2,}|https?://[^\s/:]+:[^/\s]+@|"
    r"\b(?:password|secret|api[_-]?key|access[_-]?token)\b|"
    r"gh[pousr]_[a-z0-9]{24,}|github_pat_|AKIA[A-Z0-9]{16}|sk-[a-z0-9_-]{24,}|"
    r"-----BEGIN [A-Z ]*PRIVATE KEY|xox[bpa]-|bearer [a-z0-9_-]{12,})"
)


def records():
    grouped = defaultdict(list)
    with (ROOT / "data/legacy.jsonl").open(encoding="utf8") as f:
        for line in f:
            r = json.loads(line)
            if r["group"] != "api":
                grouped[(r["group"], r["answer"])].append(r["prompt"])
    for (group, code), questions in grouped.items():
        # Favor short variants. Discard long near-duplicates by token-set containment.
        sets = []
        for q in sorted(questions, key=len):
            bag = set(q.lower().split())
            if any(previous <= bag for previous in sets):
                continue
            sets.append(bag)
            yield dict(kind=group, title=q, description="", answer=code, project="CodeSeed")
            if len(sets) == 8:
                break
    with (ROOT / "data/real-train.jsonl").open(encoding="utf8") as f:
        for s in f:
            row = json.loads(s)
            if not EXCLUDE.search(
                "\n".join(str(row[k]) for k in ("title", "file", "description", "answer"))
            ):
                yield row


if __name__ == "__main__":
    target = ROOT / "codeseed/references.jsonl"
    with target.with_suffix(".tmp").open("w", encoding="utf8") as dst:
        for count, row in enumerate(records(), 1):
            dst.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    target.with_suffix(".tmp").replace(target)
    print(count, "search examples")
