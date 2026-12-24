"""CodeSeed 1 on Kaggle GPUs: build the data if needed, then train until the session limit.

A later run picks up this run's data and checkpoints from its output, so each run continues the last.
Stage 1 pretrains into run/. Once run/transformer.pt exists, stage 2 fine-tunes it into TUNE_NAME/ on
request and answer pairs in every language.
"""
import glob, os, shutil, subprocess, sys, time
START = time.time()
SESSION_HOURS = 11.6  # Kaggle stops GPU sessions at 12 hours
TUNE_HOURS = 3
# A new name starts a fresh fine-tune from run/transformer.pt instead of resuming an earlier one.
TUNE_NAME = "tune2"
DATA = ["--tokens", "1.6e9", "--hours", "3"]
COMMON = ["--batch", "8", "--accum", "16", "--steps", "100000", "--save-minutes", "40", "--eval-batches", "10"]
TRAIN = COMMON + ["--warmup", "500", "--fit", "100", "--log-every", "50", "--eval-every", "1000"]
# A lower learning rate keeps what pretraining learned. A quarter of each batch stays plain code.
TUNE = COMMON + ["--warmup", "100", "--fit", "50", "--log-every", "25", "--eval-every", "250",
                 "--lr", "1.5e-4", "--instruct-from", "0", "--instruct-share", "0.75", "--pairs", TUNE_NAME]
WORK = "/kaggle/working"

try:
    # Optional Kaggle secret. Without it, the public datasets still download anonymously.
    from kaggle_secrets import UserSecretsClient
    os.environ.setdefault("HF_TOKEN", UserSecretsClient().get_secret("HF_TOKEN"))
except Exception:
    pass

def found(pattern):
    hits = glob.glob("/kaggle/input/**/" + pattern, recursive=True)
    return os.path.dirname(hits[0]) if hits else None

def carry(folder, name):
    """Copy a folder from the previous run's output into this one, so the next run can find it."""
    shutil.copytree(folder, f"{WORK}/{name}")
    return f"{WORK}/{name}"

code = os.path.dirname(os.path.dirname(found("training/kaggle/train.py")))
shutil.copytree(code, "/tmp/code")
subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"])
data = found("data/pretrain.bin")
if data is None:
    subprocess.run([sys.executable, "/tmp/code/training/prepare.py"], check=True)
    data = f"{WORK}/data"
    subprocess.run([sys.executable, "/tmp/code/training/kaggle/data.py", "--out", data,
                    "--legacy", "/tmp/code/data/legacy.jsonl", *DATA], check=True)
else:
    data = carry(data, "data")
base = found("run/transformer.pt")
if base:
    base = carry(base, "run")
    done = found(f"{TUNE_NAME}/transformer.pt")
    if done:
        carry(done, TUNE_NAME)
        print(f"{TUNE_NAME} has finished. Change TUNE_NAME to start a new fine-tune.", flush=True)
        sys.exit(0)
    # tune_data.py writes its summary last, so without it any tune files are from an interrupted run.
    if not os.path.exists(f"{data}/{TUNE_NAME}.json"):
        for partial in glob.glob(f"{data}/{TUNE_NAME}.*") + glob.glob(f"{data}/{TUNE_NAME}-val.*"):
            os.remove(partial)
        subprocess.run([sys.executable, "/tmp/code/training/kaggle/tune_data.py", "--data", data, "--name", TUNE_NAME], check=True)
    previous, out = found(f"{TUNE_NAME}/latest.pt"), f"{WORK}/{TUNE_NAME}"
    stage = TUNE + ["--init", base + "/transformer.pt"]
else:
    previous, out, stage = found("run/latest.pt"), f"{WORK}/run", TRAIN
extra = ["--resume", previous + "/latest.pt"] if previous else []
os.makedirs(out, exist_ok=True)
if previous and os.path.exists(previous + "/metrics.jsonl"):
    shutil.copyfile(previous + "/metrics.jsonl", out + "/metrics.jsonl")
# Two GPUs first. If that fails early, retry on one GPU, then with a smaller batch.
attempts = [({}, []), ({"CUDA_VISIBLE_DEVICES": "0"}, []), ({"CUDA_VISIBLE_DEVICES": "0"}, ["--batch", "4", "--accum", "32"])]
for env, override in attempts:
    began = time.time()
    hours = SESSION_HOURS - (began - START) / 3600
    if base:
        hours = min(hours, TUNE_HOURS)
    print(f"data {data} base {base} resume {previous} training hours {hours:.2f} env {env} {override}", flush=True)
    result = subprocess.run([sys.executable, "/tmp/code/training/kaggle/train.py", "--data", data,
                             "--out", out, "--hours", f"{hours:.3f}", *stage, *override, *extra],
                            env={**os.environ, **env})
    print("exit", result.returncode, flush=True)
    if result.returncode == 0 or time.time() - began > 1800:
        break
sys.exit(result.returncode)
