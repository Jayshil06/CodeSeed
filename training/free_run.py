"""Generate held-out, complete targets from project prompts. No token from the reference is fed back."""

import argparse
import json
import random
from pathlib import Path

from train import pair, read

from codeseed.neural import Neural
from codeseed.transformer import CONTEXT


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    model = Neural(args.checkpoint)
    rng = random.Random(1042)
    results = {}
    for kind in ("source", "fix"):
        pool = []
        for r in read("real-test.jsonl"):
            if r["kind"] != kind:
                continue
            q, a = pair(r)
            nq, na = (len(seq.ids) for seq in model.tok.encode_batch([q, a]))
            if nq <= 80 and na <= 100 and nq + na + 3 < CONTEXT:
                pool.append(r)
        data = []
        for row in rng.sample(pool, min(25, len(pool))):
            q, expected = pair(row)
            c = model.generate(q, limit=120)
            match = c.ended and expected.strip() == c.text.strip()
            data.append(
                dict(
                    prompt=q,
                    reference=expected,
                    prediction=c.text,
                    match=match,
                    ref=row["ref"],
                    project=row["project"],
                )
            )
        print(kind, sum(r["match"] for r in data), "/", len(data))
        results[kind] = data
    args.out.write_text(json.dumps(results, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
