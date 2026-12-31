"""Run train.py's loop on two CPU processes with a tiny model, before it spends GPU hours. Linux only:
Windows builds of PyTorch have no gloo transport. Checks that both ranks train every step, save, stop
together on --hours, resume, and write the final model."""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import transformers

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from test_chat import byte_tokenizer  # noqa: E402


def train(folder, out, *extra):
    cmd = ["torchrun", "--nproc_per_node", "2", str(HERE / "train.py"), "train", "--base", f"{folder}/base",
           "--data", f"{folder}/data", "--out", out, "--accum", "2", "--eval-every", "4", "--log-every", "1",
           "--warmup", "2", "--epochs", "1", *extra]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    lines = [json.loads(line) for line in result.stdout.splitlines() if line.startswith("{")]
    print(result.stdout[-3000:], result.stderr[-3000:] if result.returncode else "", flush=True)
    assert result.returncode == 0, "train.py failed"
    return lines


with tempfile.TemporaryDirectory() as folder:
    config = transformers.Qwen3Config(hidden_size=32, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                                      head_dim=8, intermediate_size=64, vocab_size=272, tie_word_embeddings=True)
    torch.manual_seed(0)
    transformers.AutoModelForCausalLM.from_config(config).save_pretrained(f"{folder}/base")
    byte_tokenizer(f"{folder}/base/tokenizer.json")
    os.makedirs(f"{folder}/data")
    rng = np.random.default_rng(0)
    for name, rows in (("train", 40), ("val", 4)):
        ids = rng.integers(0, 256, (rows, 64)).astype(np.int32)
        labels = ids.copy()
        labels[:, : rng.integers(5, 60)] = -100  # rows learn different numbers of tokens, as real ones do
        np.save(f"{folder}/data/{name}-ids.npy", ids)
        np.save(f"{folder}/data/{name}-labels.npy", labels)

    # A whole run: 40 rows, 2 ranks x 2 rows a step, so 10 steps, saving every few seconds
    lines = train(folder, f"{folder}/full", "--save-minutes", "0.01")
    steps = [x["step"] for x in lines if "loss" in x]
    assert steps == list(range(1, 11)), steps
    assert any("finished" in x for x in lines) and Path(f"{folder}/full/model/model.safetensors").exists()
    assert [x["step"] for x in lines if "val_loss" in x] == [4, 8, 10]

    # Stop on the session limit at once, then resume to the end
    lines = train(folder, f"{folder}/resume", "--hours", "0")
    assert any(x.get("stopped_at") == 0 for x in lines), lines
    lines = train(folder, f"{folder}/resume")
    assert [x["step"] for x in lines if "loss" in x] == list(range(1, 11))
    assert Path(f"{folder}/resume/model/model.safetensors").exists()
    print("smoke test passed", flush=True)
