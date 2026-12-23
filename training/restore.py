"""Re-create the optional bare Git inputs from the saved manifest. No checkout or hooks."""

import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def restore():
    for r in json.loads((ROOT / "data/projects.json").read_text(encoding="utf8")):
        name = r["name"]
        if (
            not re.fullmatch(r"[A-Za-z0-9_-]+", name)
            or not re.fullmatch("https://github.com/[A-Za-z0-9_.-]+/" + re.escape(name), r["url"])
            or not re.fullmatch("[a-f0-9]{40}", r["revision"])
        ):
            raise ValueError("Unexpected manifest entry.")
        path = ROOT / "repos" / name
        if path.exists():
            print("Already present:", name)
            continue
        subprocess.run(["git", "init", "--bare", str(path)], check=True)

        def run(*args):
            subprocess.run(["git", "--git-dir=" + str(path), *args], check=True)

        run("remote", "add", "origin", r["url"] + ".git")
        depth = (
            2600
            if name in ("fastapi", "more-itertools", "boltons", "rich", "black", "packaging")
            else 4000
        )
        run("fetch", "--no-tags", "--depth=" + str(depth), "origin", r["revision"])
        run("update-ref", "HEAD", r["revision"])


if __name__ == "__main__":
    restore()
