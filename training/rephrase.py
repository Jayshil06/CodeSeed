"""Unseen phrasing of real tasks with known solutions. Different from held-out file tests."""

import argparse
import json
import random
import re
from pathlib import Path

from train import read

from codeseed.neural import Neural


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    model = Neural(args.checkpoint)
    rows = list(read("adaptation.jsonl"))
    normalize = lambda s: re.sub(r"\W+", " ", s.strip().lower()).strip()
    seen = {normalize(r["prompt"]) for r in rows}
    real = list(read("real-train.jsonl"))
    rng = random.Random(8828)
    results = {}
    for kind in ("source", "change"):
        variants = {}
        for r in rows:
            if r["kind"] != kind:
                continue
            variants[r["answer"]] = r
        samples = []
        for r in rng.sample(list(variants.values()), 25):
            a = r["answer"]
            origin = next(
                x
                for x in real
                if x["ref"] == r["ref"] and x["file"] == r["file"] and a in x["answer"]
            )
            if kind == "source":
                query = "I need a helper for this task. " + origin["description"][:96]
            else:
                query = (
                    "Can you repair this line? "
                    + origin["title"][:96]
                    + "\n"
                    + r["prompt"].splitlines()[-1]
                )
            assert normalize(query) not in seen
            c = model.generate(query)
            samples.append(
                dict(
                    prompt=query,
                    expected=a,
                    prediction=c.text,
                    match=c.ended and c.text.strip() == a.strip(),
                    project=r["project"],
                    revision=r["ref"],
                )
            )
        results[kind] = samples
        print(kind, sum(r["match"] for r in samples), "/", len(samples))
    args.out.write_text(json.dumps(results, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
