"""Train CodeSeed 1 on a Kaggle TPU, one or two GPUs, or a CPU. Resumes from its last checkpoint.

Reads the token files from data.py. Pretrains on code, then mixes in request and answer pairs.
"""

import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from codeseed.transformer import BOS, Transformer  # noqa: E402

try:
    import torch_xla.core.xla_model as xm
    import torch_xla.distributed.xla_multiprocessing as xmp
    import torch_xla.runtime as xr
except ImportError:
    xm = None


class Windows:
    """Random fixed-length windows from a token file. The mask marks positions with a loss."""

    def __init__(self, path, context):
        self.ids = np.memmap(path, dtype=np.uint16, mode="r")
        mask = path.with_suffix(".mask")
        self.mask = np.memmap(mask, dtype=np.uint8, mode="r") if mask.exists() else None
        self.context = context
        if len(self.ids) <= context + 1:
            raise ValueError(f"{path.name} is smaller than one window.")
        if self.mask is not None:
            # A pair window starts at a [BOS], so no answer in it loses the start of its request.
            starts = np.flatnonzero(self.ids == BOS)
            self.starts = starts[starts < len(self.ids) - context - 1]

    def sample(self, rng, count):
        if self.mask is None:
            starts = rng.integers(0, len(self.ids) - self.context - 1, count)
        else:
            starts = self.starts[rng.integers(0, len(self.starts), count)]
        x = np.stack([self.ids[s : s + self.context + 1] for s in starts]).astype(np.int64)
        if self.mask is None:
            m = np.ones((count, self.context), dtype=np.float32)
        else:
            m = np.stack([self.mask[s : s + self.context] for s in starts]).astype(np.float32)
        return torch.from_numpy(x), torch.from_numpy(m)


def schedule(step, args):
    if step < args.warmup:
        return args.lr * (step + 1) / args.warmup
    done = min(1.0, (step - args.warmup) / max(1, args.steps - args.warmup))
    return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * done)))


def batch(data, rng, step, args):
    """Pretraining first, then a mix that keeps general code while learning requests."""
    pretrain, instruct = data["pretrain"], data["instruct"]
    share = 0.0 if step < args.steps * args.instruct_from else args.instruct_share
    n = int(round(args.batch * share))
    parts = [w.sample(rng, k) for w, k in ((pretrain, args.batch - n), (instruct, n)) if k]
    x = torch.cat([p[0] for p in parts])
    m = torch.cat([p[1] for p in parts])
    return x[:, :-1], x[:, 1:], m


def loss_of(net, x, y, m):
    hidden, _ = net.encode(x)
    logits = F.linear(hidden, net.token.weight)
    loss = F.cross_entropy(logits.float().flatten(0, 1), y.flatten(), reduction="none")
    return (loss * m.flatten()).sum() / m.sum().clamp(min=1)


def to_cpu(value):
    if torch.is_tensor(value):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {k: to_cpu(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(to_cpu(v) for v in value)
    return value


def run(rank, args):
    try:
        train(rank, args)
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


def train(rank, args):
    # Each process owns one TPU chip or GPU and sees different random windows.
    if args.backend == "xla":
        device = xm.xla_device()
        world, rank = xr.world_size(), xr.global_ordinal()
    elif args.backend == "cuda":
        world = torch.cuda.device_count()
        device = torch.device("cuda", rank)
        torch.cuda.set_device(device)
        if world > 1:
            torch.distributed.init_process_group(
                "nccl", init_method="tcp://127.0.0.1:29511", rank=rank, world_size=world
            )
    else:
        world, device = 1, torch.device("cpu")
    master = rank == 0
    out = args.out
    files = {"pretrain": "pretrain", "instruct": args.pairs}
    data = {k: Windows(args.data / f"{v}.bin", args.context) for k, v in files.items()}
    val = {k: Windows(args.data / f"{v}-val.bin", args.context) for k, v in files.items()}
    bpe = (args.data / "bpe.json").read_bytes()
    vocab = json.loads(bpe)["model"]["vocab"]
    torch.manual_seed(410)
    net = Transformer(len(vocab), args.width, args.depth, args.heads, args.context, dropout=0).to(
        device
    )
    decay = [p for p in net.parameters() if p.dim() >= 2]
    other = [p for p in net.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.1}, {"params": other, "weight_decay": 0.0}],
        lr=args.lr,
        betas=(0.9, 0.95),
    )
    step = 0
    resume = next((p for p in (out / "latest.pt", args.resume) if p and p.exists()), None)
    # A run resumes its own checkpoint. Otherwise --init starts from trained weights with a new optimizer.
    if resume or args.init:
        state = torch.load(resume or args.init, map_location="cpu", weights_only=False)
        if state["config"] != net.config or state["bpe_hash"] != hashlib.sha256(bpe).hexdigest():
            raise ValueError("The checkpoint does not match this model size or tokenizer.")
        net.load_state_dict(state["weights"])
        if resume:
            opt.load_state_dict(state["optimizer"])
            step = state["step"]
            # Keep the planned length, so a finished run is not trained again with a re-warmed learning rate.
            args.steps = state.get("steps", args.steps)
    cuda = args.backend == "cuda"
    # Older cards such as the T4 only emulate bfloat16, which is slow. They use float16 with scaling.
    native = cuda and torch.cuda.get_device_capability(device)[0] >= 8
    half = torch.bfloat16 if native else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=cuda and half == torch.float16)
    rng = np.random.default_rng([rank, step])
    started = time.monotonic()
    saved = started
    if master:
        out.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(args.data / "bpe.json", out / "bpe.json")
        params = sum(p.numel() for p in net.parameters())
        tokens = world * args.batch * args.accum * args.context
        print(json.dumps(dict(params=params, world=world, tokens_per_step=tokens, start=step)))

    def log(**info):
        if master:
            line = json.dumps(dict(minutes=round((time.monotonic() - started) / 60, 1), **info))
            print(line, flush=True)
            with (out / "metrics.jsonl").open("a", encoding="utf8") as f:
                f.write(line + "\n")

    def largest(number):
        """All devices must decide together, or a collective operation waits forever."""
        if world == 1:
            return number
        value = torch.tensor(float(number), device=device)
        if args.backend == "xla":
            value = xm.all_reduce(xm.REDUCE_MAX, value)
        else:
            torch.distributed.all_reduce(value, op=torch.distributed.ReduceOp.MAX)
        return value.item()

    def agree(flag):
        return bool(largest(flag))

    def save(final=False):
        state = dict(
            weights=to_cpu(net.state_dict()),
            optimizer=to_cpu(opt.state_dict()),
            step=step,
            steps=args.steps,
            config=net.config,
            vocab=len(vocab),
            bpe_hash=hashlib.sha256(bpe).hexdigest(),
        )
        if master:
            tmp = out / "saving.tmp"
            torch.save(state, tmp)
            tmp.replace(out / "latest.pt")
            if final:
                # The CLI checkpoint has no optimizer state, which halves its size.
                del state["optimizer"], state["step"], state["steps"]
                state["weights"] = {k: v.half() for k, v in state["weights"].items()}
                torch.save(state, out / "transformer.pt")

    @torch.no_grad()
    def evaluate():
        net.eval()
        result = {}
        for name, windows in val.items():
            vr = np.random.default_rng(99)
            total = 0.0
            for _ in range(args.eval_batches):
                x, m = windows.sample(vr, args.batch)
                x, m = x.to(device), m.to(device)
                total += loss_of(net, x[:, :-1], x[:, 1:], m)
                if args.backend == "xla":
                    xm.mark_step()
            result[name] = round(float(total) / args.eval_batches, 4)
        net.train()
        return result

    deadline = started + args.hours * 3600
    first = step
    while step < args.steps:
        for group in opt.param_groups:
            group["lr"] = schedule(step, args)
        total = torch.zeros((), device=device)
        for micro in range(args.accum):
            x, y, m = batch(data, rng, step, args)
            x, y, m = x.to(device), y.to(device), m.to(device)
            with torch.autocast("cuda", dtype=half, enabled=cuda):
                loss = loss_of(net, x, y, m)
            scaler.scale(loss / args.accum).backward()
            total += loss.detach()
        if cuda:
            scaler.unscale_(opt)
        if args.backend == "xla":
            xm.reduce_gradients(opt)
        elif cuda and world > 1:
            for p in net.parameters():
                torch.distributed.all_reduce(p.grad, op=torch.distributed.ReduceOp.AVG)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        if args.backend == "xla":
            xm.mark_step()
        step += 1
        if step % args.log_every == 0 or step == 1:
            log(
                step=step,
                lr=round(schedule(step, args), 7),
                loss=round(float(total) / args.accum, 4),
            )
        if step % args.eval_every == 0:
            log(step=step, validation=evaluate())
        if step % args.log_every:
            continue
        now = time.monotonic()
        if args.fit and step - first == args.fit:
            # Size the schedule so it finishes, with its learning rate decayed, before the deadline.
            per_step = largest((now - started) / args.fit)
            # Evaluations and saves come later and cost about 6% more, so leave a margin for them.
            args.steps = min(args.steps, step + int((deadline - now) / per_step * 0.9))
            log(step=step, seconds_per_step=round(per_step, 3), steps=args.steps)
        late = agree(now > deadline)
        if late or agree(now - saved > args.save_minutes * 60):
            save()
            saved = now
            if late:
                log(step=step, note="time limit reached, run again to continue")
                return
    if step % args.eval_every:
        log(step=step, validation=evaluate())
    save(final=True)
    log(step=step, note="finished")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--resume", type=Path, help="latest.pt from an earlier session")
    p.add_argument("--init", type=Path, help="start from these weights, such as a finished transformer.pt")
    p.add_argument("--pairs", default="instruct", help="request and answer file name, such as tune")
    p.add_argument("--width", type=int, default=768)
    p.add_argument("--depth", type=int, default=12)
    p.add_argument("--heads", type=int, default=12)
    p.add_argument("--context", type=int, default=1024)
    p.add_argument("--batch", type=int, default=8, help="windows per device per micro-step")
    p.add_argument("--accum", type=int, default=8)
    p.add_argument("--steps", type=int, default=10000)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--warmup", type=int, default=1000)
    p.add_argument("--instruct-from", type=float, default=0.85)
    p.add_argument("--instruct-share", type=float, default=0.7)
    p.add_argument("--hours", type=float, default=8.5)
    p.add_argument("--fit", type=int, default=0, help="after this many steps, fit --steps to --hours")
    p.add_argument("--save-minutes", type=float, default=30)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--eval-batches", type=int, default=20)
    p.add_argument("--backend", choices=["auto", "xla", "cuda", "cpu"], default="auto")
    args = p.parse_args()
    if args.width % args.heads or min(args.batch, args.accum, args.steps) < 1:
        p.error("Width must divide by heads, and batch, accum and steps must be positive.")
    if args.backend == "auto":
        tpu = xm is not None and os.environ.get("PJRT_DEVICE", "TPU") == "TPU"
        args.backend = "xla" if tpu else "cuda" if torch.cuda.is_available() else "cpu"
    print("backend", args.backend, flush=True)
    if args.backend == "xla":
        xmp.spawn(run, args=(args,))
    elif args.backend == "cuda" and torch.cuda.device_count() > 1:
        torch.multiprocessing.spawn(run, args=(args,), nprocs=torch.cuda.device_count())
    else:
        run(0, args)


if __name__ == "__main__":
    main()
