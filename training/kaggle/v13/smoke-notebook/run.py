"""Run training/kaggle/v13/smoke.py on a free Kaggle CPU session, before a fine-tune spends GPU hours."""
import subprocess
import sys

COMMIT = "codeseed-1.3"  # a branch, or a commit hash to repeat a run exactly
subprocess.run(["git", "clone", "-q", "https://github.com/Jayshil06/CodeSeed.git", "/tmp/src"], check=True)
subprocess.run(["git", "-C", "/tmp/src", "checkout", "-q", COMMIT], check=True)
subprocess.run([sys.executable, "/tmp/src/training/kaggle/v13/smoke.py"], check=True, cwd="/tmp/src")
