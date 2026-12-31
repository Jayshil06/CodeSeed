"""CodeSeed 1.3's base-model bake-off on 2 x T4: each candidate is measured on its own GPU with bake.py,
then speed.py times fine-tuning steps on one GPU."""
import importlib.metadata
import os
import subprocess
import sys

COMMIT = "codeseed-1.3"  # a branch, or a commit hash to repeat a run exactly
CANDIDATES = ["Qwen/Qwen2.5-Coder-0.5B", "Qwen/Qwen3-0.6B-Base"]
subprocess.run(["git", "clone", "-q", "https://github.com/Jayshil06/CodeSeed.git", "/tmp/src"], check=True)
subprocess.run(["git", "-C", "/tmp/src", "checkout", "-q", COMMIT], check=True)
if tuple(map(int, importlib.metadata.version("transformers").split(".")[:2])) < (4, 51):  # Qwen3 needs 4.51
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers>=4.51"], check=True)
V13 = "/tmp/src/training/kaggle/v13"
runs = [subprocess.Popen([sys.executable, f"{V13}/bake.py", "--model", m, "--out", "/kaggle/working/bakeoff"],
                         env={**os.environ, "CUDA_VISIBLE_DEVICES": str(i)}) for i, m in enumerate(CANDIDATES)]
print("bake.py exit codes:", [r.wait() for r in runs], flush=True)
subprocess.run([sys.executable, f"{V13}/speed.py", "--device", "gpu", "--seq", "1024", "--batch", "4"],
               env={**os.environ, "CUDA_VISIBLE_DEVICES": "0"})
