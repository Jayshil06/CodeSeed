"""The Kaggle notebook's code: run run.py from this repository on GitHub, at COMMIT.

To change the pipeline, push the code and set COMMIT in the notebook to the commit to run. The
notebook needs internet, which it has anyway for the dataset downloads.
"""
import os, runpy, subprocess

COMMIT = "improvements"  # a branch, or a commit hash to repeat a run exactly
subprocess.run(["git", "clone", "-q", "https://github.com/Jayshil06/CodeSeed.git", "/tmp/src"], check=True)
subprocess.run(["git", "-C", "/tmp/src", "checkout", "-q", COMMIT], check=True)
os.environ["CODESEED_SOURCE"] = "/tmp/src"
runpy.run_path("/tmp/src/training/kaggle/notebook/run.py", run_name="__main__")
