# Handoff: CodeSeed 1.2 retraining (step 4) on Kaggle

Written 30 December 2026 for the next agent. Delete this file before merging `improvements` into `main`.

## Rules

- Never train on the user's PC. Training and evaluation run on Kaggle.
- Work on branch `improvements`. A branch push starts no GitHub Actions; a push to `main` or a pull request does, so keep both to one at the end.
- Commit messages: one or two short lines, no Co-Authored-By.
- Kaggle token: the user saves it in `~/.kaggle/access_token` themselves. Never ask for it in chat, never read or print it. The same goes for the Hugging Face login (`hf auth login`, done by the user).
- If Hugging Face connections keep resetting, force IPv4 in your scripts.
- Report times in IST (UTC+5:30).
- CodeSeed 1.1 stays as it is. Only CodeSeed 1.2 is being improved.
- The user approved: finish step 4, then merge into `main` and publish v1.3.1. Confirm with the user once before pushing to `main` and before pushing the `v1.3.1` tag.

## Where things stand

Done and committed on `improvements` (all 205 tests pass, `python -m unittest discover -p "test_*.py"`):
1. CodeSeed 1.2's thresholds recalibrated from MBPP's development splits (`codeseed/neural.py`, `THRESHOLDS`).
2. Best of 3 sampled drafts: measured, no gain, not added to the CLI.
3. Docs research coverage: measured, no gain, `MIN_COVERAGE` stays 0.4.
   Results of 1 to 3 are in `docs/training.md` under "Tuning the CLI on MBPP's development splits".
4. In progress: parse-checked training data plus more pretraining, then a new 1.2. The pipeline is `training/kaggle/notebook/run.py`; its notebook `bootstrap.py` clones this branch (`COMMIT = "improvements"`).

Main still has release 1.3.1 ready (`__version__` and `npm/package.json` are 1.3.1), not published. It pins CodeSeed 1.2 to the rag2 run, Hugging Face commit `ee43d512d934eb8c604e03b4161873a8ca81a1d3`.

## The Kaggle notebook: jayshil06/codeseed-1-train

Each session continues from the previous session's output, so you only push it again; never change `BASE_NAME`, `TUNE_NAME` or `RAG_NAME` in run.py, or a stage starts over.

| Session | Machine | What it does | Expected end (IST) |
| --- | --- | --- | --- |
| 1 | CPU | Builds the pairs `tune3` (parse-checked) and `rag3` | Done, 16:05, 30 Dec (version 7) |
| 2 | GPU (T4 x2) | `run2`: 7 h more pretraining from `run/` (2,913 steps), then `tune3`: 3 h fine-tune | Started 16:35, 30 Dec (version 8); `run2` ends about 23:35, the session about 02:40, 31 Dec |
| 3 | GPU | `rag3`: 2.5 h fine-tune from `tune3`, the new 1.2, then evaluation into `eval/rag3.json` | about 07:30, 31 Dec |

Session 1 kept 143,474 parse-checked functions in the 10 non-Python languages (the previous build had 159,513) and 167,037 rag3 examples. It was pushed with GPU switched off for that push only. The committed `kernel-metadata.json` has GPU on, so a plain push starts a GPU session.

### Check the status

```bash
kaggle kernels status jayshil06/codeseed-1-train
kaggle kernels logs jayshil06/codeseed-1-train | tail -20
```

Read the end of the log of the latest session:

| Log line | Meaning | Next |
| --- | --- | --- |
| `This session has no GPU, so it stops before training.` | Session 1 finished | Push a GPU session |
| `data ... out /kaggle/working/run2 ...` | Continued pretraining is running or ran | Wait, then push again when complete |
| `... hours left, too few to start a ... stage. Run again to train it.` | Session ended before the next stage | Push again |
| `... too few to evaluate rag3. Run again to evaluate it.` | Model trained, evaluation not | Push again |
| `Every stage has finished.` | Done | Compare the results (below) |
| Status ERROR | Read the log from the first `Traceback` | Fix on the branch, push the branch, push the notebook |

### Start the next session

```bash
cd CodeSeed && git checkout improvements && git pull
kaggle kernels push -p training/kaggle/notebook
```

Only push while no session is running. GPU quota is about 30 hours a week; this needs about 14.

### Download the results

The output is many gigabytes; download only what you need, into a new empty folder:

```bash
kaggle kernels output jayshil06/codeseed-1-train -p <empty-folder> --file-pattern '.*eval/.*'
kaggle kernels output jayshil06/codeseed-1-train -p <empty-folder> --file-pattern '.*rag3/transformer\.pt$'
```

## Decide whether to release the new 1.2

Compare `eval/rag3.json` (its `lines`) with the current 1.2, rag2. Tasks passed:

| Benchmark | Setting | rag2 |
| --- | --- | --- |
| HumanEval (164) | none | 14 |
| MBPP (257) | none | 20 |
| HumanEval | pack | 14 |
| MBPP | pack | 31 |
| HumanEval | distractors | 11 |
| MBPP | distractors | 20 |

Release rag3 only if it beats or ties rag2 in most settings and loses no more than 2 tasks anywhere. Then also try it in the CLI with a handful of requests, including harmful ones (rag2 refused 15 of 16 harmful requests), and a few in Rust, Go and Java, comparing with rag2.

### If rag3 is better

1. Upload it, with the user's Hugging Face login:
   ```python
   from huggingface_hub import HfApi, CommitOperationAdd
   info = HfApi().create_commit("jayshil06/CodeSeed-1",
       [CommitOperationAdd("transformer.pt", "<folder>/rag3/transformer.pt")],
       commit_message="CodeSeed 1.2: third run (rag3), on more pretraining and parse-checked pairs")
   print(info.oid)
   ```
2. Set `REVISION_1_2` in `codeseed/assets.py` to that commit id. Leave `REVISION` (1.1) alone.
3. Recalibrate the thresholds: push the branch, then `kaggle kernels push -p training/kaggle/dev-notebook` (a CPU run of about an hour that measures the pinned models). Set the `codeseed-1.2` entry of `THRESHOLDS` from its bands as the comment above it describes.
4. Update `training/kaggle/notebook/model-card.md` (then upload it as `README.md` to the model repo), `docs/training.md` and the README with rag3's results.

### If rag3 is not better

Keep `REVISION_1_2` as it is. Add a short note on the result to `docs/training.md`.

## Finish

1. Set `COMMIT = "main"` in `training/kaggle/notebook/bootstrap.py` and `training/kaggle/dev-notebook/run.py`.
2. Delete this file. Run all tests.
3. Ask the user, then merge `improvements` into `main` and push `main` once. Wait for GitHub Actions to pass (`gh run list`).
4. Ask the user, then publish: `git tag v1.3.1 && git push origin v1.3.1`. The release workflow publishes PyPI and npm and creates the GitHub release. Check https://pypi.org/project/codeseed/ and `npm view codeseed-cli version`.
