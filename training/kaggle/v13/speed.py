"""Time fine-tuning steps on one GPU: float32 weights, float16 autocast with loss scaling and gradient
checkpointing, as a T4 needs. It trains on real English text, so a float16 overflow shows up as a
non-finite loss. (Kaggle ran each TPU request from the CLI on CPUs, so CodeSeed 1.3 trains on GPUs.)
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch  # noqa: E402

from bake import english_pairs  # noqa: E402


def batches(tok, seq, batch, steps):
    """Rows of seq tokens from OpenAssistant answers, joined end to end."""
    ids = []
    for q, a in english_pairs(3000):
        ids += tok(f"User: {q}\nAssistant: {a}").input_ids + [tok.eos_token_id]
    rows = [ids[i : i + seq] for i in range(0, len(ids) - seq, seq)]
    need = batch * steps
    return torch.tensor((rows * (need // len(rows) + 1))[:need]).view(steps, batch, seq)


def gpu(args, tok):
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32).cuda()
    model.gradient_checkpointing_enable()
    model.config.use_cache = False
    opt = torch.optim.AdamW(model.parameters(), lr=1e-5)
    scaler = torch.amp.GradScaler()
    times, losses = [], []
    for x in batches(tok, args.seq, args.batch, args.steps).cuda():
        began = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.float16):
            loss = model(input_ids=x, labels=x).loss
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        losses.append(loss.item())
        times.append(time.perf_counter() - began)
    return times, losses, torch.cuda.max_memory_allocated() / 2**30


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-0.6B-Base")
    p.add_argument("--seq", type=int, default=1024)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--steps", type=int, default=12)
    args = p.parse_args()
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    times, losses, memory = gpu(args, tok)
    steady = times[3:] or times  # the first steps include compiling
    print(json.dumps(dict(
        model=args.model, seq=args.seq, batch=args.batch, first_step_s=round(times[0], 1),
        step_s=round(sum(steady) / len(steady), 3), tokens_per_s=round(args.batch * args.seq * len(steady) / sum(steady)),
        losses=[round(x, 3) for x in losses], finite=all(map(lambda x: x == x and abs(x) != float("inf"), losses)),
        peak_gib=round(memory, 2),
    )), flush=True)


if __name__ == "__main__":
    main()
