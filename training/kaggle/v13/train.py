"""Fine-tune a base model into CodeSeed 1.3 on 2 x T4, from data.py's conversations.

  python train.py pack  --base Qwen/Qwen3-0.6B-Base --data DATA        (CPU: tokenize and pack once)
  torchrun --nproc_per_node 2 train.py train --base ... --data DATA --out OUT --hours H

Conversations are tokenized with codeseed/chat.py's encode() and the CLI's own tokenizer code, so the
model trains on exactly what the CLI sends, then packed whole into rows of --seq tokens. The loss counts
only the assistant's tokens. T4s have no bfloat16, so training keeps float32 weights and runs float16
autocast with loss scaling. To fit a T4's 15 GB: gradient checkpointing, 8-bit AdamW (bitsandbytes),
no cached float16 weights, and a loss over only the learned tokens, in chunks. latest.pt is saved every --save-minutes and
resumed, so a fine-tune can span Kaggle sessions. A finished run writes OUT/model: config.json,
model.safetensors in bfloat16 and the base model's tokenizer, the standard files the CLI reads.
"""
import argparse
import contextlib
import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from codeseed import chat  # noqa: E402
from codeseed.qwen import Text  # noqa: E402

TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt")


def pack(jsonl, text, seq, seed):
    """Rows of seq token ids and labels: whole conversations, shuffled, packed first-fit in order.
    Labels are -100 outside the assistant's words and on the padding at a row's end."""
    convs = []
    with open(jsonl, encoding="utf8") as f:
        for line in f:
            ids, learn = chat.encode(json.loads(line)["messages"], text.encode, text.plain, prompt=False)
            if any(learn[:seq]):
                convs.append((ids[:seq], learn[:seq]))
    random.Random(seed).shuffle(convs)
    pad = text.tok.token_to_id("<|endoftext|>")
    rows, ids_row, lab_row = [], [], []
    for ids, learn in convs + [([], [])]:
        if len(ids_row) + len(ids) > seq or not ids:
            if ids_row:
                rows.append((ids_row + [pad] * (seq - len(ids_row)), lab_row + [-100] * (seq - len(lab_row))))
            ids_row, lab_row = [], []
        ids_row += ids
        lab_row += [t if keep else -100 for t, keep in zip(ids, learn)]
    return np.array([r[0] for r in rows], dtype=np.int32), np.array([r[1] for r in rows], dtype=np.int32)


def tokenizer_folder(base):
    if Path(base).is_dir():  # a local model folder, as in a smoke test
        return Path(base)
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(base, allow_patterns=[*TOKENIZER_FILES, "config.json", "generation_config.json"]))


def do_pack(args):
    text = Text(tokenizer_folder(args.base) / "tokenizer.json")
    for name, seed in (("train", 5), ("val", 6)):
        ids, labels = pack(args.data / f"{name}.jsonl", text, args.seq, seed)
        np.save(args.data / f"{name}-ids.npy", ids)
        np.save(args.data / f"{name}-labels.npy", labels)
        learned = int((labels != -100).sum())
        print(json.dumps(dict(split=name, rows=len(ids), tokens=int(ids.size), learned=learned)), flush=True)


class Loss(torch.nn.Module):
    """The summed loss over a row's learned tokens, and their count. Logits for a 151,936-token vocabulary
    would need about 3 GB for a 2,048-token row, more than a T4 has left, so only the learned positions
    are scored, in chunks that are recomputed during the backward pass instead of stored."""

    CHUNK = 256

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x, y):
        hidden = self.model.model(input_ids=x).last_hidden_state[:, :-1]
        keep = y[:, 1:] != -100
        h, t = hidden[keep], y[:, 1:][keep]
        head = self.model.get_output_embeddings().weight

        def chunk(a, b):
            return F.cross_entropy(F.linear(a, head).float(), b, reduction="sum")

        total = sum(checkpoint(chunk, h[i : i + self.CHUNK], t[i : i + self.CHUNK], use_reentrant=False)
                    for i in range(0, len(t), self.CHUNK))
        return total, len(t)


def schedule(step, args, steps):
    if step < args.warmup:
        return args.lr * (step + 1) / args.warmup
    done = min(1.0, (step - args.warmup) / max(1, steps - args.warmup))
    return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * done)))


def do_train(args):
    from transformers import AutoModelForCausalLM

    cuda = torch.cuda.is_available()  # without CUDA, a smoke test of this loop on the CPU
    device = "cuda" if cuda else "cpu"
    dist.init_process_group("nccl" if cuda else "gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    if cuda:
        torch.cuda.set_device(rank)
    master = rank == 0
    out = args.out
    ids = np.load(args.data / "train-ids.npy", mmap_mode="r")
    labels = np.load(args.data / "train-labels.npy", mmap_mode="r")
    val_ids, val_labels = np.load(args.data / "val-ids.npy"), np.load(args.data / "val-labels.npy")
    per_step = world * args.accum
    steps = int(args.epochs * len(ids)) // per_step
    model = AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.float32).to(device)
    model.gradient_checkpointing_enable()
    model.config.use_cache = False
    if cuda:
        import bitsandbytes

        # 8-bit states take 1.2 GB instead of the 4.8 GB of float32 ones, which don't fit beside the rest.
        opt = bitsandbytes.optim.AdamW8bit(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)
    scaler = torch.amp.GradScaler(enabled=cuda)
    step = 0
    latest = out / "latest.pt"
    if latest.exists():
        state = torch.load(latest, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        step = state["step"]
    net = torch.nn.parallel.DistributedDataParallel(Loss(model), device_ids=[rank] if cuda else None, gradient_as_bucket_view=True)
    began = saved = time.monotonic()
    if master:
        out.mkdir(parents=True, exist_ok=True)
        print(json.dumps(dict(rows=len(ids), seq=ids.shape[1], world=world, accum=args.accum, steps=steps, start=step)), flush=True)

    def agreed(flag):
        """Rank 0's decision. Each rank has its own clock, so ranks that decided alone could save or stop
        at different steps, wait on mismatched collectives and hang until NCCL's watchdog ends the run."""
        t = torch.tensor([float(flag)], device=device)
        dist.broadcast(t, 0)
        return bool(t.item())

    def order(epoch):
        return np.random.default_rng(epoch).permutation(len(ids))

    def save():
        if master:
            torch.save(dict(model=model.state_dict(), optimizer=opt.state_dict(), scaler=scaler.state_dict(), step=step),
                       out / "latest.tmp")
            os.replace(out / "latest.tmp", latest)
        dist.barrier()

    def evaluate():
        net.eval()
        loss = torch.zeros(2, device=device)
        with torch.no_grad(), torch.autocast(device, dtype=torch.float16, cache_enabled=False, enabled=cuda):
            for i in range(rank, len(val_ids), world):
                x = torch.from_numpy(val_ids[i : i + 1].astype(np.int64)).to(device)
                y = torch.from_numpy(val_labels[i : i + 1].astype(np.int64)).to(device)
                summed, n = net(x, y)
                loss += torch.tensor([float(summed), n], device=device)
        dist.all_reduce(loss)
        net.train()
        return (loss[0] / loss[1]).item()

    net.train()
    while step < steps:
        if agreed((time.monotonic() - began) / 3600 > args.hours):
            save()
            if master:
                print(json.dumps(dict(stopped_at=step, of=steps, reason="session hours")), flush=True)
            return
        for group in opt.param_groups:
            group["lr"] = schedule(step, args, steps)
        epoch, at = divmod(step * per_step, len(ids))
        picks = np.concatenate((order(epoch), order(epoch + 1)))[at : at + per_step]
        mine = picks[rank::world]
        total_loss = 0.0
        for j, i in enumerate(mine):
            x = torch.from_numpy(ids[i : i + 1].astype(np.int64)).to(device)
            y = torch.from_numpy(labels[i : i + 1].astype(np.int64)).to(device)
            sync = net.no_sync() if j < len(mine) - 1 else contextlib.nullcontext()  # gradients sync on the last row
            with sync, torch.autocast(device, dtype=torch.float16, cache_enabled=False, enabled=cuda):
                summed, n = net(x, y)
                loss = summed / max(1, n) / len(mine)
            scaler.scale(loss).backward()
            total_loss += loss.item()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        step += 1
        if master and step % args.log_every == 0:
            print(json.dumps(dict(step=step, loss=round(total_loss, 4), lr=opt.param_groups[0]["lr"],
                                  minutes=round((time.monotonic() - began) / 60, 1))), flush=True)
        if step % args.eval_every == 0 or step == steps:
            val = evaluate()
            if master:
                print(json.dumps(dict(step=step, val_loss=round(val, 4))), flush=True)
                with open(out / "metrics.jsonl", "a", encoding="utf8") as f:
                    f.write(json.dumps(dict(step=step, train_loss=round(total_loss, 4), val_loss=round(val, 4))) + "\n")
        if agreed((time.monotonic() - saved) / 60 > args.save_minutes):
            save()
            saved = time.monotonic()
    if master:
        final = out / "model"
        model.config.use_cache = True
        model.to(torch.bfloat16).save_pretrained(final, safe_serialization=True)
        for name in TOKENIZER_FILES + ("generation_config.json",):
            if (tokenizer_folder(args.base) / name).exists():
                shutil.copy(tokenizer_folder(args.base) / name, final / name)
        print(json.dumps(dict(finished=str(final))), flush=True)
    dist.barrier()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("pack", "train"))
    p.add_argument("--base", default="Qwen/Qwen3-0.6B-Base")
    p.add_argument("--data", type=Path, required=True, help="data.py's output folder")
    p.add_argument("--out", type=Path)
    p.add_argument("--seq", type=int, default=2048)
    p.add_argument("--epochs", type=float, default=2, help="passes over the data, such as 0.9")
    p.add_argument("--accum", type=int, default=16, help="rows per GPU in each step")
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--warmup", type=int, default=50)
    p.add_argument("--hours", type=float, default=11.0, help="stop and save after this long")
    p.add_argument("--save-minutes", type=float, default=40)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--eval-every", type=int, default=200)
    args = p.parse_args()
    do_pack(args) if args.mode == "pack" else do_train(args)


if __name__ == "__main__":
    main()
