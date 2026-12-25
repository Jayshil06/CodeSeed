"""Score a frozen model on project data. No project snippet is run."""

import argparse
import json
from difflib import SequenceMatcher
from pathlib import Path

import torch
from torch.nn import functional as F
from train import Tokenizer, Transformer, encode, pair, read


@torch.inference_mode()
def score(net, rows, delta):
    total = hits = loss = 0
    for start in range(0, len(rows), 12):
        batch = rows[start : start + 12]
        size = max(len(x) for x, i in batch)
        ids = torch.tensor([x + [0] * (size - len(x)) for x, i in batch])
        valid = torch.zeros_like(ids, dtype=torch.bool)
        for j, (x, i) in enumerate(batch):
            valid[j, i + 1 : len(x)] = True
            if delta:
                old = x[1:i]
                new = x[i + 1 :]
                # Exclude all identical blocks the matcher aligns, plus EOS.
                for _, b, n in SequenceMatcher(
                    None, old, new, autojunk=False
                ).get_matching_blocks():
                    valid[j, i + 1 + b : i + 1 + b + n] = False
                if new[-1] == 3:
                    valid[j, len(x) - 1] = False
        mask = valid[:, 1:]
        if not mask.any():
            continue
        logits = net(ids[:, :-1], mask)
        target = ids[:, 1:][mask]
        loss += F.cross_entropy(logits, target, reduction="sum").item()
        hits += int((logits.argmax(-1) == target).sum())
        total += len(target)
    return dict(nll=round(loss / total, 4), top1=round(hits / total, 4), tokens=total)


def audit():
    groups = {}

    def norm(s):
        return " ".join(s.split())

    for split in ("train", "dev", "test"):
        unique = set()
        for x in read(f"real-{split}.jsonl"):
            unique.add(
                ("commit", x["ref"]) if x["kind"] == "fix" else ("file", x["project"], x["file"])
            )
            unique.add(("answer", norm(x["answer"])))
        for k, v in groups.items():
            if v & unique:
                raise ValueError("Group overlap: " + split + " / " + k)
        groups[split] = unique


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--split", choices=["dev", "test"], default="dev")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--random", action="store_true")
    args = p.parse_args()
    audit()
    torch.set_num_threads(5)
    torch.manual_seed(410)
    netpath = args.checkpoint
    tok = Tokenizer.from_file(str(netpath.parent / "bpe.json"))
    state = None if args.random else torch.load(netpath, weights_only=True, map_location="cpu")
    net = Transformer(tok.get_vocab_size(), **(state or {}).get("config", {})).eval()
    if state:
        net.load_state_dict(state["weights"])
    data = list(read(f"real-{args.split}.jsonl"))
    scores = {"checkpoint": "initial" if args.random else netpath.name, "split": args.split}
    for kind in ("source", "fix"):
        rows = encode(tok, [pair(r) for r in data if r["kind"] == kind], 160)
        scores[kind] = dict(records=len(rows), **score(net, rows, False))
        if kind == "fix":
            scores["unaligned_fix_tokens"] = score(net, rows, True)
    args.out.write_text(json.dumps(scores, indent=2), encoding="utf8")
    print(scores)


if __name__ == "__main__":
    main()
