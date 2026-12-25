"""Train a byte BPE tokenizer and causal Transformer on real Python and bug-fix examples."""

import argparse
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from codeseed.transformer import BOS, CONTEXT, EOS, PAD, SEP, Transformer


def read(name):
    with (ROOT / "data" / name).open(encoding="utf8") as f:
        for line in f:
            yield json.loads(line)


def pair(r):
    title = r["title"]
    if r["kind"] == "source":
        return "write " + title + (" " + r["description"] if r["description"] else ""), r["answer"]
    return "fix " + title + "\n" + r["description"], r["answer"]


def fit(rows, path):
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=6144,
        min_frequency=3,
        show_progress=False,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        special_tokens=["<|pad|>", "<|start|>", "<|reply|>", "<|end|>"],
    )
    tok.train_from_iterator((q + "\n" + a for q, a in rows), trainer=trainer)
    tok.save(str(path))
    return tok


def encode(tok, pairs, limit):
    texts = [str(x) for qa in pairs for x in qa]
    enc = tok.encode_batch(texts)
    rows = []
    for q, a in zip(enc[::2], enc[1::2]):
        prefix = [BOS] + q.ids[: limit // 2] + [SEP]
        target = a.ids + [EOS]
        if len(prefix) + len(target) > limit + 1 and len(target) < limit - 10:
            prefix = prefix[: limit - len(target)] + [SEP]
        ids = (prefix + target)[: limit + 1]
        rows.append((ids, len(prefix) - 1))
    return rows


def batches(rows, budget, rng):
    rows = sorted(rows, key=lambda r: len(r[0]) + rng.random() * 6)
    groups = []
    end = len(rows)
    while end:
        pos = max(0, end - max(1, budget // (len(rows[end - 1][0]) - 1)))
        groups.append(rows[pos:end])
        end = pos
    rng.shuffle(groups)
    for group in groups:
        n = max(len(x) for x, i in group)
        ids = torch.tensor([x + [PAD] * (n - len(x)) for x, i in group])
        answer = torch.arange(n - 1)[None, :] >= torch.tensor([i for x, i in group])[:, None]
        yield ids[:, :-1], ids[:, 1:], answer


@torch.inference_mode()
def evaluate(net, rows):
    net.eval()
    loss = correct = count = 0
    for x, y, mask in batches(rows, 2048, random.Random(1)):
        mask = mask & (y != PAD)
        logits = net(x, mask)
        truth = y[mask]
        loss += F.cross_entropy(logits, truth, reduction="sum").item()
        correct += int((logits.argmax(1) == truth).sum())
        count += len(truth)
    net.train()
    return dict(nll=round(loss / count, 4), top1=round(correct / count, 4), tokens=count)


def train(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(410)
    rng = random.Random(821)
    out = args.run
    out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()

    def report(**info):
        line = json.dumps(dict(seconds=round(time.monotonic() - started, 1), **info))
        print(line, flush=True)
        with (out / "metrics.jsonl").open("a", encoding="utf8") as f:
            f.write(line + "\n")

    real = [pair(r) for r in read("real-train.jsonl")]
    local = [(r["prompt"], r["answer"]) for r in read("legacy.jsonl") if r["group"] != "api"]
    extra = []
    if args.extra:
        with args.extra.open(encoding="utf8") as f:
            for line in f:
                item = json.loads(line)
                if not all(
                    isinstance(item.get(k), str) and item[k].strip() for k in ("prompt", "answer")
                ):
                    raise ValueError("Need prompt and answer strings")
                extra.append((item["prompt"], item["answer"]))
    if args.start:
        bpe = (args.start.parent / "bpe.json").read_bytes()
        previous = torch.load(args.start, weights_only=True, map_location="cpu")
        if hashlib.sha256(bpe).hexdigest() != previous["bpe_hash"]:
            raise ValueError("Tokenizer mismatch. Use the tokenizer from the checkpoint folder.")
        tok = Tokenizer.from_str(bpe.decode("utf8"))
        tok.save(str(out / "bpe.json"))
    else:
        tok = fit(real + local + extra, out / "bpe.json")
    # A checkpoint stores its size. CodeSeed 1.1 is larger than the defaults, which match CodeSeed 1.0.
    net = Transformer(tok.get_vocab_size(), **(previous.get("config", {}) if args.start else {}))
    if args.start:
        net.load_state_dict(previous["weights"])
    # Use the full collection for pretraining and introduce local instruction pairs in later passes.
    dev = list(read("real-dev.jsonl"))
    rng.shuffle(dev)
    validation = encode(tok, [pair(r) for r in dev[:160]], args.context)
    corpus = encode(tok, real, args.context)
    report(
        parameters=sum(p.numel() for p in net.parameters()),
        real=len(corpus),
        tokens=sum(len(x) - 1 for x, _ in corpus),
        vocab=tok.get_vocab_size(),
        baseline=evaluate(net, validation),
    )
    opt = torch.optim.AdamW(
        net.parameters(), betas=(0.9, 0.96), lr=args.lr, weight_decay=0.03, fused=True
    )
    step = seen = 0
    for ep in range(1, args.epochs + 1):
        mode = "pretrain" if ep <= args.pretrain else "instruction"
        if mode == "pretrain":
            examples = corpus
        else:
            samples = rng.sample(local, min(args.local, len(local))) + extra
            examples = encode(tok, samples, args.context) + rng.sample(
                corpus, min(args.replay, len(corpus))
            )
        total = sum(len(x) - 1 for x, _ in examples)
        partial = loss_total = count = 0
        for x, y, answer in batches(examples, args.batch, rng):
            step += 1
            valid = y != PAD
            mask = valid if mode == "pretrain" else valid & answer
            lr = args.lr * min(1, step / 80)
            if mode == "instruction":
                lr *= 0.65
            if ep == args.epochs:
                lr *= 0.15 + 0.85 * 0.5 * (1 + math.cos(math.pi * partial / total))
            opt.param_groups[0]["lr"] = lr
            opt.zero_grad(set_to_none=True)
            logits = net(x, mask)
            target = y[mask]
            loss = F.cross_entropy(logits, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            m = int(valid.sum())
            partial += m
            seen += m
            count += len(target)
            loss_total += loss.item() * len(target)
            if step % 100 == 0 or step == 10:
                report(
                    epoch=ep,
                    mode=mode,
                    step=step,
                    done=round(partial / total, 3),
                    seen=seen,
                    train_nll=round(loss_total / count, 4),
                )
        report(
            epoch=ep,
            mode=mode,
            step=step,
            seen=seen,
            train_nll=round(loss_total / count, 4),
            validation=evaluate(net, validation),
        )
        tmp = out / "saving.tmp"
        torch.save(
            dict(
                weights=net.state_dict(),
                epoch=ep,
                seen=seen,
                vocab=tok.get_vocab_size(),
                bpe_hash=hashlib.sha256((out / "bpe.json").read_bytes()).hexdigest(),
            ),
            tmp,
        )
        tmp.replace(out / f"epoch{ep}.pt")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--pretrain", type=int, default=1)
    p.add_argument("--context", type=int, default=160)
    p.add_argument("--threads", type=int, default=7)
    p.add_argument("--batch", type=int, default=1536)
    p.add_argument("--local", type=int, default=18000)
    p.add_argument("--replay", type=int, default=2400)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--start", type=Path)
    p.add_argument("--extra", type=Path)
    args = p.parse_args()
    if (
        not 16 <= args.context <= CONTEXT
        or min(args.batch, args.epochs, args.threads) < 1
        or not 0 <= args.pretrain <= args.epochs
    ):
        p.error("Check batch, epoch, context and thread limits.")
    train(args)
