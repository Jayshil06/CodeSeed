# Handoff: modes, edit tools and their fine-tune (branch `modes-and-tools`)

Written 1 January 2027. Delete this file before merging into `main`.

## Start here (2 January, on the other PC)

The user starts the training run themselves on 2 January, after the GPU quota refreshes at **05:30 IST**:

```bash
git fetch && git checkout modes-and-tools && git pull
kaggle kernels push -p training/kaggle/v13/notebook
```

The committed `kernel-metadata.json` has GPU on, and the data is already built, so this session only trains: about 357 steps at about 49 seconds, **about 5 hours**. Check it with:

```bash
kaggle kernels status jayshil06/codeseed-13-train
kaggle kernels logs jayshil06/codeseed-13-train | tail -20
```

| Log line | Meaning | Next |
| --- | --- | --- |
| `{"rows": 11440, ..., "steps": 357, "start": 0}` | Training started from CodeSeed 1.3 | Wait |
| `{"step": N, "loss": ...}` | Training; every 200 steps also `val_loss` | Wait |
| `Trained. Run again without a GPU to measure it.` | The model is saved in `c13e/model` | Start the evaluation (Next, step 3) |
| `The session ended before training finished. Run again to continue.` | Out of session time | Push again; it resumes from `c13e/latest.pt` |
| Status ERROR | Read the traceback | Fix on the branch, rerun `smoke.py` if `train.py` changed (`kaggle kernels push -p training/kaggle/v13/smoke-notebook`), then push again |

If you're the agent: once the user says training has started, watch for the lines above, then carry on from Next, step 3. To stop a running session, use the Kaggle page, View Active Events, the session's menu, Stop Session; the Kaggle CLI can't cancel a run.

## Rules

- Work on branch `modes-and-tools`. A branch push starts no GitHub Actions; push to `main` once, at the end.
- Commit messages: one or two short lines, no Co-Authored-By.
- Training runs on Kaggle only. The user saves the Kaggle token in `~/.kaggle/access_token` and does `hf auth login` themselves; never ask for either in chat, never read or print them.
- Times in IST (UTC+5:30). Ask the user before pushing to `main` and before pushing a release tag.
- Never run a test that passes a destructive command to a real shell. The denylist test stubs `subprocess.run` so nothing can run.

## Done (all 236 tests pass)

- **Modes** (`codeseed/assistant.py`, `settings.py`, `editor.py`, `cli.py`):
  - **Manual** asks before each change and command; **Auto** applies file changes (shows the diff, `/undo` reverses); **Plan** changes nothing.
  - Shift+Tab or `/mode NAME` switches the mode for a session; `/settings mode` sets the mode new sessions start in. The bottom bar shows it.
  - `/save`, `/fix` and `/undo` follow the modes too.
- **Tools** (`codeseed/chat.py`):
  - `write_file`, `edit_file` and `run_command`, through the workspace's diff and approval.
  - Commands always ask, except read-only ones in Auto mode (`git status`, `git diff`, `ls`, `dir`).
  - `DANGER` blocks system-wide deletion, disk tools, shutdown and piped downloads in every mode.
  - `system(edits, mode)` is the prompt for models trained on these tools; CodeSeed 1.3 keeps `SYSTEM`.
  - The tools are offered only to models in `assets.EDIT_MODELS`, which is empty until the updated CodeSeed 1.3 is released. For those models, plain requests skip the aliases that turn "save it as a.py" into `/save`.
- **`/context`** shows the context used, and **`/compact [focus]`** replaces the conversation with the model's summary.
- **Real-terminal check** with a scripted model, on 1 January: Shift+Tab cycles Manual, Auto, Plan; Manual wrote a file after its diff and y; Auto applied an `edit_file`; Plan refused a write; `run_command` asked first; `/context` and `/compact` worked.
- **Training data** (`training/kaggle/v13/data.py --edits`):
  - traces for create, save-as, fixing a planted bug (`read_file` then `edit_file`), a compile check (`run_command` with `python -m py_compile`, which doesn't run the file) and files outside the project;
  - each trace in Manual, Auto or Plan mode, with some declined approvals;
  - the older data replayed under the new prompt.
- **Notebook** `training/kaggle/v13/notebook/run.py`:
  - `NAME = "c13e"`, continuing from `BASE = "jayshil06/CodeSeed-1.3"` on `DATA = "v13data-e"`;
  - one pass at learning rate 1e-5;
  - `EVAL = ["--edits"]` measures with the edit prompt and scores the edit traces.

## Next

1. **Data: done** (Kaggle `jayshil06/codeseed-13-train` version 11, CPU, 1 January). It holds 7,472 edit traces (fix 1,897, compile 1,776, create 1,419, save-as 1,368, outside the project 1,012), replayed code 13,229, tools 6,460, English 5,233, references 1,768, refusals 1,284, identity 66 and docs 27. That packs into 11,440 rows of 2,048 tokens (about 6.0M learned tokens), with 76 held-out edit conversations.
2. **Training:** the user starts it on 2 January after 05:30 IST (see Start here). It ends with `Trained. Run again without a GPU to measure it.`
3. **Evaluation** on a free CPU session: push with GPU off for that push only, then restore the file:
   ```bash
   sed -i 's/"enable_gpu": true/"enable_gpu": false/; s/ "machine_shape": "NvidiaTeslaT4",//' training/kaggle/v13/notebook/kernel-metadata.json
   kaggle kernels push -p training/kaggle/v13/notebook
   git checkout -- training/kaggle/v13/notebook/kernel-metadata.json
   ```
4. **Decide.** Compare `eval13/c13e.json` with CodeSeed 1.3 (c13b: HumanEval 55 and 59, MBPP 122 and 110, tool calls right in 189 of 192, harmful refused 11 of 12, harmless 1 of 10). Release if:
   - code scores stay within a few tasks of c13b's;
   - the right move (a tool, or no call in Plan mode and for paths outside the project) comes in at least 80% of the held-out `edit-*` conversations (see `c13e-details.json`);
   - refusals and the sample English answers hold up.
   
   Then try it in a real terminal (see `docs/training.md`, the CodeSeed 1.3 section, and the pseudo-console notes: spawn pywinpty with `backend=winpty.Backend.WinPTY`).
5. **No new model: this updates CodeSeed 1.3** (the user's decision, 1 January). Upload the c13e files as a new commit to the existing `jayshil06/CodeSeed-1.3`:
   - the model files from `c13e/model`;
   - `README.md`: the model card, updated with what changed (it writes files, fixes code and runs commands in Manual, Auto and Plan mode) and the new results, keeping the earlier results as history;
   - `NOTICE`: add that the 2 January update fine-tuned it further on edit-tool traces.
   
   `LICENSE` stays. CLI 1.4.0 stays pinned to the old commit `9f671d9`, so it keeps working unchanged.
6. **Release as CLI 1.5.0.**
   - In `codeseed/assets.py`, set `REVISION_1_3` to the new commit and `EDIT_MODELS = {"codeseed-1.3"}`. The name, size and default stay; `ABOUT` can say it also edits files.
   - Update the README: CodeSeed 1.3 writes files and runs commands with approval, and "it never runs the code it writes" changes to say commands run only after your yes.
   - Update `docs/training.md` with a section on the 2 January update of CodeSeed 1.3.
   - Set the version to 1.5.0 in `codeseed/__init__.py` and `npm/package.json`, set `COMMIT = "main"` in the notebook, delete this file and run all tests.
   - Check the real download of the new commit, and one conversation in a real terminal.
   - Ask the user, then merge into `main`, push once, wait for GitHub Actions, then ask again before tagging `v1.5.0`.
