"""Time fine-tuning steps on one GPU or on a TPU, to choose where CodeSeed 1.3 trains.

GPU: float32 weights, float16 autocast with loss scaling and gradient checkpointing, as a T4 needs.
TPU: PyTorch/XLA SPMD with FSDPv2 and bfloat16, the way the Hugging Face Trainer runs on a TPU.
Both train on real English text, so a float16 overflow shows up as a non-finite loss.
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


def tpu(args, tok):
    import torch_xla.runtime as xr

    xr.use_spmd()
    from transformers import AutoModelForCausalLM, Trainer, TrainerCallback, TrainingArguments

    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32)
    data = [{"input_ids": x, "labels": x} for x in batches(tok, args.seq, args.batch, args.steps).view(-1, args.seq)]
    times, losses = [], []

    class Timer(TrainerCallback):
        def on_step_begin(self, *a, **k):
            self.began = time.perf_counter()

        def on_log(self, _args, _state, _control, logs=None, **k):
            if logs and "loss" in logs:
                losses.append(logs["loss"])
                times.append(time.perf_counter() - self.began)

    cls = type(model.model.layers[0]).__name__
    targs = TrainingArguments(
        output_dir="/tmp/speed", per_device_train_batch_size=args.batch, max_steps=args.steps, logging_steps=1,
        save_strategy="no", report_to=[], bf16=True, learning_rate=1e-5, dataloader_drop_last=True,
        fsdp="full_shard", fsdp_config={"fsdp_transformer_layer_cls_to_wrap": [cls], "xla": True,
                                        "xla_fsdp_v2": True, "xla_fsdp_grad_ckpt": True},
    )
    Trainer(model=model, args=targs, train_dataset=data, callbacks=[Timer()]).train()
    return times, losses, None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-0.6B-Base")
    p.add_argument("--device", choices=("gpu", "tpu"), required=True)
    p.add_argument("--seq", type=int, default=1024)
    p.add_argument("--batch", type=int, default=4, help="per GPU, or the whole TPU's batch")
    p.add_argument("--steps", type=int, default=12)
    args = p.parse_args()
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    times, losses, memory = (gpu if args.device == "gpu" else tpu)(args, tok)
    steady = times[3:] or times  # the first steps include compiling
    print(json.dumps(dict(
        model=args.model, device=args.device, seq=args.seq, batch=args.batch, first_step_s=round(times[0], 1),
        step_s=round(sum(steady) / len(steady), 3), tokens_per_s=round(args.batch * args.seq * len(steady) / sum(steady)),
        losses=[round(x, 3) for x in losses], finite=all(map(lambda x: x == x and abs(x) != float("inf"), losses)),
        peak_gib=round(memory, 2) if memory else None,
    )), flush=True)


if __name__ == "__main__":
    main()
