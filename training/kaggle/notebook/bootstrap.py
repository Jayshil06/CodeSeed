"""The Kaggle notebook's code: run run.py from the attached CodeSeed code dataset.

To change the pipeline, upload the code as a new version of the dataset. This file stays the same.
"""
import glob, runpy

found = glob.glob("/kaggle/input/**/training/kaggle/notebook/run.py", recursive=True)
if not found:
    raise SystemExit("Attach the CodeSeed code dataset, such as jayshil06/codeseed-1-code.")
runpy.run_path(found[0], run_name="__main__")
