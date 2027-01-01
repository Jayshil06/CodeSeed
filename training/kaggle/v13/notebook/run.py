"""CodeSeed 1.3 on Kaggle: each stage runs once, and a later session continues where this one stopped.

A session reads its own previous output and CodeSeed 1.2's token files from codeseed-1-train
(kernel_sources). GPU sessions only train, so GPU hours go to training; sessions without a GPU build the
data, and once the model is trained, measure it.
  1. data.py writes DATA/{train,val}.jsonl, and train.py pack tokenizes them for BASE.
  2. train.py fine-tunes BASE into NAME/, resuming NAME/latest.pt. NAME/model is the finished model.
  3. evaluate13.py measures NAME/model into eval13/NAME.json, on the CPU of a session without a GPU.
"""
import glob
import importlib.metadata
import os
import shutil
import subprocess
import sys
import time

START = time.time()
SESSION_HOURS = 11.5  # Kaggle stops sessions at 12 hours
# Training stops and saves by then, so a session never outlasts the week's GPU quota, which could end it
# without saving its output. 9.1 hours were left on 31 December; a later session continues the run.
MAX_TRAIN_HOURS = 8.3
COMMIT = "modes-and-tools"  # a branch, or a commit hash to repeat a run exactly
# The weights to start from: CodeSeed 1.3, released 1 January 2027 (the c13b run, fine-tuned from Qwen3-0.6B-Base)
BASE = "jayshil06/CodeSeed-1.3"
BUILT_ON = "Qwen3-0.6B-Base"  # what the identity answers say the model is built on
NAME = "c13e"  # a new name starts a fresh fine-tune instead of resuming this one
# c13e teaches CodeSeed 1.3 the edit tools and the modes (data.py --edits), replaying a smaller share of
# its first mix so it keeps what it knows. One pass, at a lower learning rate than c13b's 2e-5.
DATA = "v13data-e"  # a new name builds the data again
MIX = ["--pairs", "12000", "--rag", "3000", "--projects", "1500", "--english-copies", "1", "--edits", "8000"]
TRAIN = ["--epochs", "1", "--lr", "1e-5", "--warmup", "20"]
EVAL = ["--edits"]  # measure with the edit tools' system prompt
PACK = ("jayshil06/CodeSeed-1", "b80bae7ed79ec00a7e1cd69a1982c977418c34bb")  # CodeSeed 1.2's reference pack
WORK = "/kaggle/working"


def found(pattern):
    hits = glob.glob("/kaggle/input/**/" + pattern, recursive=True)
    return os.path.dirname(hits[0]) if hits else None


def carry(folder, name):
    """Copy a folder of the previous output into this one, so the next session finds it."""
    shutil.copytree(folder, f"{WORK}/{name}", dirs_exist_ok=True)
    return f"{WORK}/{name}"


def left():
    return SESSION_HOURS - (time.time() - START) / 3600


def run(*args):
    subprocess.run([sys.executable, *args], check=True)


subprocess.run(["git", "clone", "-q", "https://github.com/Jayshil06/CodeSeed.git", "/tmp/src"], check=True)
subprocess.run(["git", "-C", "/tmp/src", "checkout", "-q", COMMIT], check=True)
V13 = "/tmp/src/training/kaggle/v13"
if tuple(map(int, importlib.metadata.version("transformers").split(".")[:2])) < (4, 51):  # Qwen3 needs 4.51
    run("-m", "pip", "install", "-q", "-U", "transformers>=4.51")
try:
    importlib.metadata.version("bitsandbytes")  # train.py's 8-bit AdamW
except importlib.metadata.PackageNotFoundError:
    run("-m", "pip", "install", "-q", "bitsandbytes")

data = found(f"{DATA}/train-labels.npy")
if data:
    data = carry(data, DATA)
else:
    data = f"{WORK}/{DATA}"
    run(f"{V13}/data.py", "--data", found("data/tune3.bin"), "--out", data, "--base", BUILT_ON, *MIX)
    run(f"{V13}/train.py", "pack", "--base", BASE, "--data", data)
model = f"{WORK}/{NAME}/model"
if done := found(f"{NAME}/model/model.safetensors"):
    carry(done, f"{NAME}/model")
elif not shutil.which("nvidia-smi"):
    print("This session has no GPU, so it stops after the data. Run again with a GPU to train.", flush=True)
    sys.exit(0)
else:
    if previous := found(f"{NAME}/latest.pt"):
        carry(previous, NAME)
    hours = min(left() - 0.3, MAX_TRAIN_HOURS)
    subprocess.run(["torchrun", "--nproc_per_node", "2", f"{V13}/train.py", "train", "--base", BASE, "--data", data,
                    "--out", f"{WORK}/{NAME}", "--hours", f"{hours:.2f}", *TRAIN], check=True,
                   env={**os.environ, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    if not os.path.exists(f"{model}/model.safetensors"):
        print("The session ended before training finished. Run again to continue.", flush=True)
        sys.exit(0)
    os.remove(f"{WORK}/{NAME}/latest.pt")  # the finished model replaces it
    print("Trained. Run again without a GPU to measure it, which takes no GPU hours.", flush=True)
    sys.exit(0)
if results := found(f"eval13/{NAME}.json"):
    carry(results, "eval13")
else:
    from huggingface_hub import hf_hub_download

    pack = hf_hub_download(PACK[0], "references.db", revision=PACK[1])
    run(f"{V13}/evaluate13.py", "--model", model, "--pack", pack, "--val", f"{data}/val.jsonl",
        "--out", f"{WORK}/eval13", "--name", NAME, *EVAL)
print("Every stage has finished. Change NAME to start a new fine-tune.", flush=True)
