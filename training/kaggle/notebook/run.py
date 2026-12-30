"""CodeSeed 1 on Kaggle GPUs: each stage runs once, and a later run continues where this one stopped.

A run picks up the previous run's output, listed in kernel_sources, and skips each stage whose result
is there. Training resumes from latest.pt. Token files, the pack and results whose summary file,
written last, is missing come from an interrupted run and are built again.
  1. data.py writes the token files to data/. train.py pretrains them into run/.
  2. tune_data.py writes TUNE_NAME's pairs, pack.py builds pack/references.db (or the published pack
     is used), and rag_data.py writes RAG_NAME's pairs. No stage before this needs a GPU, so a CPU
     session can build them all.
  3. train.py --init continues pretraining run/transformer.pt into BASE_NAME/, unless it is "run".
  4. train.py --init fine-tunes BASE_NAME/transformer.pt into TUNE_NAME/: CodeSeed 1.1.
  5. train.py --init fine-tunes TUNE_NAME/transformer.pt into RAG_NAME/ on requests with references:
     the CodeSeed 1.2 candidate.
  6. evaluate.py measures both models into eval/TUNE_NAME.json and eval/RAG_NAME.json, with and
     without references.
"""
import glob, os, shutil, subprocess, sys, time
START = time.time()
SESSION_HOURS = 11.6  # Kaggle stops GPU sessions at 12 hours
CONTINUE_HOURS = 7
TUNE_HOURS = 3
RAG_HOURS = 2.5
EVAL_HOURS = 1  # the most one model's evaluation should take
# A new name continues pretraining from run/transformer.pt into it. "run" fine-tunes the first pretraining.
BASE_NAME = "run2"
# A new name starts a fresh fine-tune from BASE_NAME/transformer.pt instead of resuming an earlier one.
TUNE_NAME = "tune3"
# A new name starts a fresh fine-tune with references from TUNE_NAME/transformer.pt.
RAG_NAME = "rag3"
# rag2 trains and is measured with the pack the CLI downloads with CodeSeed 1.2, which is Python only.
# None builds a pack with pack.py instead.
PUBLISHED_PACK = ("jayshil06/CodeSeed-1", "a0105256963d7c6e6e25ff9a35aa41b533ac7abf")
DATA = ["--tokens", "1.6e9", "--hours", "3"]
COMMON = ["--batch", "8", "--accum", "16", "--steps", "100000", "--save-minutes", "40", "--eval-batches", "10"]
TRAIN = COMMON + ["--warmup", "500", "--fit", "100", "--log-every", "50", "--eval-every", "1000"]
# More pretraining from the trained base: a short warmup to half the first run's learning rate.
CONTINUE = COMMON + ["--warmup", "200", "--fit", "100", "--log-every", "50", "--eval-every", "1000", "--lr", "3e-4"]
# A lower learning rate keeps what pretraining learned. A quarter of each batch stays plain code.
TUNE = COMMON + ["--warmup", "100", "--fit", "50", "--log-every", "25", "--eval-every", "250",
                 "--lr", "1.5e-4", "--instruct-from", "0", "--instruct-share", "0.75", "--pairs", TUNE_NAME]
# Lower again, as it starts from the fine-tuned model.
RAG = COMMON + ["--warmup", "100", "--fit", "50", "--log-every", "25", "--eval-every", "250",
                "--lr", "1e-4", "--instruct-from", "0", "--instruct-share", "0.75", "--pairs", RAG_NAME]
WORK = "/kaggle/working"
CODE = "/tmp/code/training"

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

def left():
    return SESSION_HOURS - (time.time() - START) / 3600

def script(name, *args):
    subprocess.run([sys.executable, f"{CODE}/{name}", *args], check=True)

def train(out, stage, previous, hours):
    """Train into out, resuming previous/latest.pt. Returns whether out/transformer.pt is finished."""
    if not shutil.which("nvidia-smi"):
        # A CPU session, which can build the data and the pack without using GPU hours
        print("This session has no GPU, so it stops before training. Run again with a GPU.", flush=True)
        sys.exit(0)
    extra = ["--resume", previous + "/latest.pt"] if previous else []
    os.makedirs(out, exist_ok=True)
    if previous and os.path.exists(previous + "/metrics.jsonl"):
        shutil.copyfile(previous + "/metrics.jsonl", out + "/metrics.jsonl")
    # Two GPUs first. If that fails early, retry on one GPU, then with a smaller batch.
    attempts = [({}, []), ({"CUDA_VISIBLE_DEVICES": "0"}, []), ({"CUDA_VISIBLE_DEVICES": "0"}, ["--batch", "4", "--accum", "32"])]
    for env, override in attempts:
        began = time.time()
        limit = min(hours, left())
        print(f"data {data} out {out} resume {previous} training hours {limit:.2f} env {env} {override}", flush=True)
        result = subprocess.run([sys.executable, f"{CODE}/kaggle/train.py", "--data", data, "--out", out,
                                 "--hours", f"{limit:.3f}", *stage, *override, *extra], env={**os.environ, **env})
        print("exit", result.returncode, flush=True)
        if result.returncode == 0 or time.time() - began > 1800:
            break
    if result.returncode:
        sys.exit(result.returncode)
    return os.path.exists(out + "/transformer.pt")

def ready_for(hours, previous):
    """Whether a fresh stage of this many hours fits in the session. --fit would squeeze the whole
    schedule into the time left, which makes a different model, so a short session stops instead."""
    if previous or left() >= hours + 0.25:
        return True
    print(f"{left():.2f} hours left, too few to start a {hours}-hour stage. Run again to train it.", flush=True)
    return False

def fresh(data, name):
    """True when NAME's token files are complete. The builders write NAME.json last, so without it
    any NAME files are from an interrupted run and are deleted."""
    if os.path.exists(f"{data}/{name}.json"):
        return True
    for partial in glob.glob(f"{data}/{name}.*") + glob.glob(f"{data}/{name}-val.*"):
        os.remove(partial)
    return False

# bootstrap.py sets CODESEED_SOURCE to a clone of the repository. Otherwise the code comes from the code dataset.
code = os.environ.get("CODESEED_SOURCE") or os.path.dirname(os.path.dirname(found("training/kaggle/train.py")))
shutil.copytree(code, "/tmp/code", ignore=shutil.ignore_patterns(".git"))
if shutil.which("nvidia-smi"):
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"])
data = found("data/pretrain.bin")
if data is None:
    script("prepare.py")
    data = f"{WORK}/data"
    script("kaggle/data.py", "--out", data, "--legacy", "/tmp/code/data/legacy.jsonl", *DATA)
else:
    data = carry(data, "data")

# Stages 1 and 2: the pretrained model and CodeSeed 1.1.
base = found("run/transformer.pt")
if not base:
    train(f"{WORK}/run", TRAIN, found("run/latest.pt"), SESSION_HOURS)
    sys.exit(0)
base = carry(base, "run")

# Stage 2: every training set, before any training, so a CPU session can build them.
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "tree-sitter-language-pack==0.13.0"], check=True)
if not fresh(data, TUNE_NAME):
    script("kaggle/tune_data.py", "--data", data, "--name", TUNE_NAME)
if PUBLISHED_PACK:
    from huggingface_hub import hf_hub_download

    pack = hf_hub_download(PUBLISHED_PACK[0], "references.db", revision=PUBLISHED_PACK[1])
else:
    pack = found("pack/sources.json")
    if pack:
        pack = carry(pack, "pack")
    else:
        pack = f"{WORK}/pack"
        shutil.rmtree(pack, ignore_errors=True)
        script("kaggle/pack.py", "--out", pack)
    pack += "/references.db"
if not fresh(data, RAG_NAME):
    if not os.path.exists("/tmp/code/data/legacy.jsonl"):
        script("prepare.py")
    script("kaggle/rag_data.py", "--data", data, "--pack", pack, "--name", RAG_NAME,
           "--legacy", "/tmp/code/data/legacy.jsonl", "--exclude", TUNE_NAME, "--minutes", "240")

def stage(name, args, init, hours):
    """The folder of NAME's finished model: carried from the previous run, or trained from init now."""
    done = found(f"{name}/transformer.pt")
    if done:
        return carry(done, name)
    previous = found(f"{name}/latest.pt")
    if not ready_for(hours, previous) or not train(f"{WORK}/{name}", args + ["--init", init + "/transformer.pt"], previous, hours):
        sys.exit(0)
    return f"{WORK}/{name}"

# Stages 3 to 5: more pretraining, CodeSeed 1.1, and CodeSeed 1.2 fine-tuned from 1.1, not from the base.
if BASE_NAME != "run":
    base = stage(BASE_NAME, CONTINUE, base, CONTINUE_HOURS)
tuned = stage(TUNE_NAME, TUNE, base, TUNE_HOURS)
rag = stage(RAG_NAME, RAG, tuned, RAG_HOURS)

# Stage 6: HumanEval and MBPP for 1.1 and 1.2, with and without references. Results take the model
# folder's name, so a new TUNE_NAME or RAG_NAME is measured instead of reusing an older model's results.
results = found("eval/*.json")
results = carry(results, "eval") if results else f"{WORK}/eval"
for name, folder, baseline in [(TUNE_NAME, tuned, []), (RAG_NAME, rag, ["--baseline", f"{results}/{TUNE_NAME}.jsonl"])]:
    if os.path.exists(f"{results}/{name}.json"):
        continue
    if left() < EVAL_HOURS:
        print(f"{left():.2f} hours left, too few to evaluate {name}. Run again to evaluate it.", flush=True)
        sys.exit(0)
    script("kaggle/evaluate.py", "--model", folder + "/transformer.pt", "--pack", pack,
           "--out", results, "--name", name, *baseline)
print("Every stage has finished. Change RAG_NAME to start a new fine-tune with references.", flush=True)
