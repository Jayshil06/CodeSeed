"""Measure the CLI's models on MBPP's development splits, to set their confidence thresholds. CPU only.

Clones this repository at COMMIT, downloads each model at the commit the CLI pins and CodeSeed 1.2's
reference pack, then runs evaluate.py --dev. The surprisal bands it prints are what THRESHOLDS in
codeseed/neural.py come from. Push it with: kaggle kernels push -p training/kaggle/dev-notebook
"""
import os, shutil, subprocess, sys

COMMIT = "main"  # a branch, or a commit hash to repeat a run exactly
# The models to measure. evaluate.py's --samples and --docs measure best-of sampling and docs research too.
KEYS = ["codeseed-1.2"]
subprocess.run(["git", "clone", "-q", "https://github.com/Jayshil06/CodeSeed.git", "/tmp/src"], check=True)
subprocess.run(["git", "-C", "/tmp/src", "checkout", "-q", COMMIT], check=True)
sys.path.insert(0, "/tmp/src")
from huggingface_hub import hf_hub_download  # noqa: E402

from codeseed import assets  # noqa: E402

_, repo, revision = assets.MODELS["codeseed-1.2"]
pack = hf_hub_download(repo, "references.db", revision=revision)
for key in KEYS:
    _, repo, revision = assets.MODELS[key]
    folder = f"/kaggle/working/models/{key}"
    os.makedirs(folder, exist_ok=True)
    for name in ("transformer.pt", "bpe.json"):
        shutil.copyfile(hf_hub_download(repo, name, revision=revision), f"{folder}/{name}")
    subprocess.run([sys.executable, "/tmp/src/training/kaggle/evaluate.py", "--dev", "--model", f"{folder}/transformer.pt",
                    "--pack", pack, "--out", "/kaggle/working/eval-dev", "--name", key], check=True)
