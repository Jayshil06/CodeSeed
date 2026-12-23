"""CodeSeed 1 on Kaggle GPUs: build the data if needed, then train until the session limit.

A later run picks up this run's data and checkpoint from its output, so each run continues the last.
"""
import glob, os, shutil, subprocess, sys, time
START = time.time()
SESSION_HOURS = 11.6  # Kaggle stops GPU sessions at 12 hours
DATA = ["--tokens", "1.6e9", "--hours", "3"]
TRAIN = ["--batch", "8", "--accum", "16", "--steps", "100000", "--warmup", "500", "--fit", "100",
         "--save-minutes", "40", "--log-every", "50", "--eval-every", "1000", "--eval-batches", "10"]

def found(pattern):
    hits = glob.glob("/kaggle/input/**/" + pattern, recursive=True)
    return os.path.dirname(hits[0]) if hits else None

code = os.path.dirname(os.path.dirname(found("training/kaggle/train.py")))
shutil.copytree(code, "/tmp/code")
subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"])
data = found("data/pretrain.bin")
if data is None:
    subprocess.run([sys.executable, "/tmp/code/training/prepare.py"], check=True)
    data = "/kaggle/working/data"
    subprocess.run([sys.executable, "/tmp/code/training/kaggle/data.py", "--out", data,
                    "--legacy", "/tmp/code/data/legacy.jsonl", *DATA], check=True)
elif not data.startswith("/kaggle/working"):
    # Keep the data in this run's output too, so the next run can find it.
    shutil.copytree(data, "/kaggle/working/data")
    data = "/kaggle/working/data"
previous = found("run/latest.pt")
extra = ["--resume", previous + "/latest.pt"] if previous else []
os.makedirs("/kaggle/working/run", exist_ok=True)
if previous and os.path.exists(previous + "/metrics.jsonl"):
    shutil.copyfile(previous + "/metrics.jsonl", "/kaggle/working/run/metrics.jsonl")
# Two GPUs first. If that fails early, retry on one GPU, then with a smaller batch.
attempts = [({}, []), ({"CUDA_VISIBLE_DEVICES": "0"}, []), ({"CUDA_VISIBLE_DEVICES": "0"}, ["--batch", "4", "--accum", "32"])]
for env, override in attempts:
    began = time.time()
    hours = SESSION_HOURS - (began - START) / 3600
    print(f"data {data} resume {previous} training hours {hours:.2f} env {env} {override}", flush=True)
    result = subprocess.run([sys.executable, "/tmp/code/training/kaggle/train.py", "--data", data,
                             "--out", "/kaggle/working/run", "--hours", f"{hours:.3f}", *TRAIN, *override, *extra],
                            env={**os.environ, **env})
    print("exit", result.returncode, flush=True)
    if result.returncode == 0 or time.time() - began > 1800:
        break
sys.exit(result.returncode)
