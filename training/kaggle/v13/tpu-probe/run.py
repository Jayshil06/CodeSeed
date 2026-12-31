"""Probe a Kaggle TPU session for CodeSeed 1.3: which libraries it has, and how fast speed.py fine-tunes
Qwen3-0.6B-Base with PyTorch/XLA. Each test runs in its own process, so a failure can't hold the TPU."""
import importlib.metadata
import json
import subprocess
import sys

COMMIT = "codeseed-1.3"  # a branch, or a commit hash to repeat a run exactly
subprocess.run(["git", "clone", "-q", "https://github.com/Jayshil06/CodeSeed.git", "/tmp/src"], check=True)
subprocess.run(["git", "-C", "/tmp/src", "checkout", "-q", COMMIT], check=True)


def version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


print(json.dumps({n: version(n) for n in ("torch", "torch_xla", "jax", "jaxlib", "libtpu", "libtpu-nightly",
                                          "transformers", "accelerate", "peft", "datasets")}), flush=True)
subprocess.run([sys.executable, "-c", "import torch_xla.runtime as xr; print('xla devices', xr.global_runtime_device_count())"])
subprocess.run([sys.executable, "-c", "import jax; print('jax devices', jax.devices())"])
if tuple(map(int, (version("transformers") or "0.0").split(".")[:2])) < (4, 51):  # Qwen3 needs 4.51
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers>=4.51"], check=True)
V13 = "/tmp/src/training/kaggle/v13"
for seq, batch in ((1024, 32), (2048, 16)):
    try:
        subprocess.run([sys.executable, f"{V13}/speed.py", "--device", "tpu", "--seq", str(seq), "--batch", str(batch)], timeout=1800)
    except subprocess.TimeoutExpired:
        print(f"seq {seq} batch {batch}: over 30 minutes", flush=True)
