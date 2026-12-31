# Handoff: CodeSeed 1.3 (fine-tuned Qwen3-0.6B-Base) on Kaggle

Written 31 December 2026 for the next agent. Delete this file before merging `codeseed-1.3` into `main`.

## Rules

- Work on branch `codeseed-1.3`. A branch push starts no GitHub Actions; a push to `main` or a pull request does, so push to `main` once, at the end.
- Commit messages: one or two short lines, no Co-Authored-By.
- Real training runs on Kaggle, never on this PC. Small CPU tests of up to 2 or 3 hours on the user's PC are allowed.
- Kaggle token: the user saves it in `~/.kaggle/access_token` themselves. Never ask for it in chat, never read or print it. The same goes for the Hugging Face login (`hf auth login`, done by the user).
- If Hugging Face connections keep resetting, force IPv4 in your scripts.
- Report times in IST (UTC+5:30).
- The model is named **CodeSeed 1.3** (not CodeSeed 2). It gets its own Hugging Face repo, `jayshil06/CodeSeed-1.3`. CodeSeed 1.1 and 1.2 stay selectable and unchanged.
- Copyright: the weights are Apache-2.0, as a modified version of Qwen3-0.6B-Base (Copyright 2024 Alibaba Cloud). Ship its LICENSE, `training/kaggle/v13/hub/NOTICE` and a card with `base_model: Qwen/Qwen3-0.6B-Base`. Never put "Qwen" in the model's name.
- The user approved: when the fine-tune is done and good, make CodeSeed 1.3 the CLI's default and publish. Confirm with the user once before pushing to `main` and once before pushing the release tag.

## What is done (branch `codeseed-1.3`, all 222 tests pass)

- **Base model:** Qwen3-0.6B-Base, chosen by `training/kaggle/v13/bake.py` on 2 x T4. As a bare base model, with CodeSeed's harness, it solved HumanEval 47/164 and MBPP 117/257, against Qwen2.5-Coder-0.5B's 46 and 123, and had clearly better English (loss 1.586 against 1.721 on held-out OpenAssistant answers). CodeSeed 1.2 solves 15 and 28 with its pack.
- **TPU:** Kaggle ran every TPU request from the CLI (script, script with `--accelerator TpuV5E8`, notebook) on a 4-CPU machine with no TPU, so training uses GPUs.
- **CLI** (not yet the default, because the model isn't published):
  - `codeseed/qwen.py`: the Qwen2/Qwen3 engine written from the architecture, with no transformers library. Logits match transformers to 4e-5, and greedy text is identical. It caches across turns, and is safe against Ctrl+C.
  - `codeseed/chat.py`: the system prompt, `encode()` (also used by training), tool calls, read-only tools (`list_files`, `read_file`, `search_files`, `search_docs`) and the turn loop.
  - `codeseed/assistant.py`: with a chat model selected, free text, `/explain`, `/fix`, `/new` and image questions go to the conversation; `/clear` starts a new one.
  - `codeseed/assets.py`: `CHAT_MODELS`, `CHAT_FILES` and per-file sources; 1.3 shares 1.2's `references.db`.
  - Tests are in `test_chat.py`.
- **Training pipeline** (`training/kaggle/v13/`):
  - `data.py` builds conversations: oasst2 English, CodeSeed 1.2's tune3/rag3 sets decoded, tool traces, docs traces, identity and refusals.
  - `train.py` packs (on CPU) and fine-tunes on 2 x T4 with DDP, 8-bit AdamW, float16 autocast and a chunked loss over learned tokens only.
  - `evaluate13.py` measures HumanEval/MBPP in the chat format (with and without the pack), tool calls, refusals and sample answers.
  - `notebook/run.py` is the Kaggle notebook `jayshil06/codeseed-13-train`.

## Running now

Kaggle notebook `jayshil06/codeseed-13-train`, **version 9**, on GPU (T4 x2), fine-tune `NAME = "c13b"` on data `v13data-b`:
- **What it does:** 0.9 of a pass (`EPOCHS = "0.9"`), so 584 steps of about 49 seconds, about 8.1 hours with evaluations and checkpoints. It was pushed at 15:37 IST on 31 December (version 8 was cancelled before it trained), so training should end about 23:50 IST. `MAX_TRAIN_HOURS = 8.3` makes it stop and save before the week's GPU quota (9.1 hours left) runs out. If it stops early, push it again after the quota refresh on 2 January at 05:30 IST, and it resumes from `c13b/latest.pt`.
- **Progress at 17:53 IST:** step 150 of 584, 124 minutes in, about 50 seconds a step. It passed step 61, where versions 5 and 6 failed, so the fix works. Training loss was 0.67 to 0.76, down from 0.9 to 1.0 at the start; the first held-out loss is at step 200. 6.96 GPU hours were left for the remaining 434 steps (about 6 hours).
- **GPU sessions only train.** When the model is saved, the session prints `Trained. Run again without a GPU to measure it` and stops.
- **Evaluation runs on a free CPU session:** push the notebook with GPU switched off for that push only, then restore the file (`git checkout`):
  ```bash
  sed -i 's/"enable_gpu": true/"enable_gpu": false/; s/ "machine_shape": "NvidiaTeslaT4",//' training/kaggle/v13/notebook/kernel-metadata.json
  kaggle kernels push -p training/kaggle/v13/notebook
  git checkout -- training/kaggle/v13/notebook/kernel-metadata.json
  ```
  On a CPU, evaluation takes about 5 to 7 hours (0.6B in float32 at about 7 tokens a second).
- **Versions 5 and 6 failed at step 61.** In `train.py`, `total, n = net(x, y)` overwrote `total`, the number of steps, with a row's loss sum. So rank 0 left the loop when its last row's loss sum fell below the step, saved a "final" model, and waited at a barrier while rank 1 trained on, until NCCL's 10-minute watchdog ended the run. The schedule's learning rate was wrong too. Fixed in `498c2a1`. `training/kaggle/v13/smoke.py` now runs the loop on two CPU processes with a tiny model (`jayshil06/codeseed-13-smoke`, a free CPU session), and it passed: every step, evaluations, checkpoints, a stop on `--hours` with a resume, and the final save. Run it again after changing `train.py`. Earlier, rank 0 also started deciding when to save or stop (`7c3928a`); that wasn't the cause, but it is still right.

### Check it

```bash
kaggle kernels status jayshil06/codeseed-13-train
kaggle kernels logs jayshil06/codeseed-13-train | tail -20
```

| Log line | Meaning | Next |
| --- | --- | --- |
| `{"step": N, "loss": ...}` | Training | Wait |
| `{"step": N, "val_loss": ...}` | Held-out loss, every 200 steps | Wait |
| `{"stopped_at": N, ...}` then `The session ended before training finished. Run again to continue.` | Out of session time | Push again with a GPU (after the quota refresh if it ran out). It resumes from `c13b/latest.pt` |
| `Trained. Run again without a GPU to measure it` | The model is saved | Push a CPU session (above) |
| `{"model": "c13b", "humaneval none": ...}` then `Every stage has finished.` | Measured | Download and decide (below) |
| Status ERROR | Read the traceback | Fix on the branch, push the branch, push the notebook |

Only push while no session runs. To stop a running session, the CLI has no command: use the Kaggle page, View Active Events, the session's menu, Stop Session.

### Download the results (into a new, empty folder)

```bash
kaggle kernels output jayshil06/codeseed-13-train -p <empty-folder> --file-pattern '.*eval13/.*'
kaggle kernels output jayshil06/codeseed-13-train -p <empty-folder> --file-pattern '.*c13b/model/.*'
```

## Decide whether to release

Compare `eval13/c13b.json` with CodeSeed 1.2: HumanEval 14 (none) and 15 (pack), MBPP 22 (none) and 28 (pack). Release CodeSeed 1.3 if:
- HumanEval and MBPP beat 1.2 clearly in both settings (the base model alone reached 47 and 117 in completion style);
- the right tool is called in at least 80% of held-out tool conversations (`tool calls: right tool`);
- it refuses most harmful requests with the CLI's rules off (1.2: 9 of 12), and at most 3 of the 10 harmless ones;
- the sample answers in `answers` read as clear English, and "Who are you?" says CodeSeed 1.3, built on Qwen3-0.6B-Base.

Then try it in the CLI on a CPU before publishing. Without publishing, the CLI can run local files with this (put the downloaded `c13b/model` folder path in `M`):

```python
import os, sys, tempfile
from unittest import mock
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from codeseed import assets
from codeseed.assistant import Session
from codeseed.qwen import Engine
M = r"<folder>/c13b/model"
with mock.patch.dict(assets.MODELS, {"codeseed-1.3": ("CodeSeed 1.3", "x", "y")}), \
     mock.patch.object(assets, "CHAT_MODELS", {"codeseed-1.3"}), mock.patch.object(assets, "selected", "codeseed-1.3"), \
     mock.patch.object(Session, "build", lambda self: Engine(*(os.path.join(M, n) for n in assets.CHAT_FILES))):
    s = Session("<a test project folder>", approve=lambda d: False, interactive=False)
    for line in ("Who are you?", "What is a list comprehension?", "show me one", "What's in calc.py?", "/fix calc.py"):
        print(">>>", line); s.route(line)
```

To test the real terminal (prompt, streaming, tool lines, Ctrl+C), drive `codeseed` in a pseudo-console with pywinpty and pyte, installed with `pip install --target <folder>` so CodeSeed's venv stays clean. Spawn with `backend=winpty.Backend.WinPTY`: the default ConPTY backend doesn't turn `\x03` into a real Ctrl+C. On 31 December this passed with the untrained base model and a scripted model: the picker, a `read_file` call, `/clear`, `/fix` with its diff, and Ctrl+C mid-answer followed by a working follow-up.

If it doesn't meet the bar, don't release. Record the results in `docs/training.md`, tell the user, and suggest a next run: a second pass with `NAME = "c13c"`, which continues from `c13b/model` with a new `--base`, or more English data.

## Release

1. **Model repo.** Create `jayshil06/CodeSeed-1.3` (a public model repo) and upload in one commit:
   - from `c13b/model`: `config.json`, `model.safetensors`, `tokenizer.json`, `tokenizer_config.json`, `vocab.json`, `merges.txt` and `generation_config.json`;
   - `LICENSE`, a copy of `hf_hub_download("Qwen/Qwen3-0.6B-Base", "LICENSE")`;
   - `NOTICE`, from `training/kaggle/v13/hub/NOTICE`;
   - `README.md`, a model card you write in `training/kaggle/v13/hub/README.md`. Its YAML: `license: apache-2.0`, `base_model: Qwen/Qwen3-0.6B-Base`, `base_model_relation: finetune`, `language: [en]`, `library_name: transformers`, `pipeline_tag: text-generation`, `tags: [code]`, `datasets: [OpenAssistant/oasst2, nvidia/OpenCodeInstruct, bigcode/self-oss-instruct-sc2-exec-filter-50k, codeparrot/github-code-clean]`. Its sections: what it is and how to use it (the CLI, and transformers with the chat format of `codeseed/chat.py`), training data and procedure, results against 1.2, limitations and safety, and license and credits (Qwen's copyright, Apache-2.0, NOTICE). Follow the style of `training/kaggle/notebook/model-card.md`.
   
   Use `HfApi().create_repo(..., repo_type="model", exist_ok=True)` and `create_commit`, and note the commit id.
2. **Pin and make it the default**, in `codeseed/assets.py`:
   - `REVISION_1_3 = "<commit>"`;
   - add `"codeseed-1.3": ("CodeSeed 1.3", "jayshil06/CodeSeed-1.3", REVISION_1_3)` to `MODELS`;
   - set `CHAT_MODELS = {"codeseed-1.3"}` and `DEFAULT = "codeseed-1.3"`;
   - add `SIZES["codeseed-1.3"] = "1.3 GB"` (1.19 GB model plus the 135 MB pack) and a short `ABOUT` entry, such as "Chats, explains and reads your files" (picker lines must not wrap).
   
   Then fix the tests that assume 1.2 is the default (search the tests for `DEFAULT` and `codeseed-1.2`), run all tests, and check the real download (`assets.choose("codeseed-1.3"); assets.download()`) and one answer.
3. **Docs.**
   - `README.md`: the default model and what it can do (conversation, follow-ups, reading project files, `/clear`), about 1.3 GB to download and about 2.5 GB of memory, and slower answers than 1.2 on CPU, about 9 tokens a second on a 4-core laptop.
   - `docs/training.md`: a CodeSeed 1.3 section with the base model choice, the data mix, the T4 settings, the TPU finding and the results.
   - The HF card of `jayshil06/CodeSeed-1`: a line saying the default moved to CodeSeed 1.3 from CLI 1.4.0.
4. **Version 1.4.0** in `codeseed/__init__.py` and `npm/package.json`.
5. **Merge.** Set `COMMIT = "main"` in `training/kaggle/v13/notebook/run.py` and `bakeoff/run.py`, delete this file, run all tests, then ask the user. Fast-forward `main` to `codeseed-1.3`, push `main` once and wait for GitHub Actions (`gh run list`).
6. **Publish.** Ask the user, then run `git tag v1.4.0 && git push origin v1.4.0`. The release workflow publishes PyPI and npm and creates the GitHub release. Check https://pypi.org/pypi/codeseed/1.4.0/json and `npm view codeseed-cli dist-tags`.
