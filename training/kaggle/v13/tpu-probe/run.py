"""Probe a Kaggle TPU session for CodeSeed 1.3: which hardware and libraries it has, and how fast speed.py
fine-tunes Qwen3-0.6B-Base with PyTorch/XLA. Each test runs in its own process, so a failure can't hold
the TPU. probe.ipynb runs it: kaggle kernels push -p training/kaggle/v13/tpu-probe --accelerator TpuV5E8
"""
import glob
import importlib.metadata
import json
import os
import subprocess
import sys

COMMIT = "codeseed-1.3"  # a branch, or a commit hash to repeat a run exactly
if not os.path.exists("/tmp/src"):  # probe.ipynb clones it first
    subprocess.run(["git", "clone", "-q", "https://github.com/Jayshil06/CodeSeed.git", "/tmp/src"], check=True)
    subprocess.run(["git", "-C", "/tmp/src", "checkout", "-q", COMMIT], check=True)


def version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def check(code):
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)


def pip(*args):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *args], check=True)


print(json.dumps(dict(
    devices=glob.glob("/dev/accel*") + glob.glob("/dev/vfio/*"), cpus=os.cpu_count(),
    env={k: v for k, v in os.environ.items() if "TPU" in k or "ACCELERATOR" in k},
    versions={n: version(n) for n in ("torch", "torch_xla", "jax", "jaxlib", "libtpu", "transformers")},
)), flush=True)
if not glob.glob("/dev/accel*") and not glob.glob("/dev/vfio/*"):
    raise SystemExit("This session has no TPU.")
jax = "import jax; print('jax devices', jax.devices())"
if "TPU" not in check(jax).stdout:
    pip("-U", "jax[tpu]")
print(check(jax).stdout.strip() or check(jax).stderr[-300:], flush=True)
xla = "import torch_xla.runtime as xr; print('xla devices', xr.global_runtime_device_count())"
if check(xla).returncode:
    pip("torch==2.9.0", "torch_xla[tpu]==2.9.0")  # torch_xla 2.9.0 is the newest release, built for torch 2.9.0
result = check(xla)
print(result.stdout.strip() or result.stderr[-600:], flush=True)
if tuple(map(int, (version("transformers") or "0.0").split(".")[:2])) < (4, 51):  # Qwen3 needs 4.51
    pip("-U", "transformers>=4.51")
V13 = "/tmp/src/training/kaggle/v13"
for seq, batch in ((1024, 32), (2048, 16)):
    try:
        subprocess.run([sys.executable, f"{V13}/speed.py", "--device", "tpu", "--seq", str(seq), "--batch", str(batch)], timeout=1800)
    except subprocess.TimeoutExpired:
        print(f"seq {seq} batch {batch}: over 30 minutes", flush=True)
