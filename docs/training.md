# Training and evaluation

Training is optional. The trained models are published on [Hugging Face](https://huggingface.co/jayshil06/CodeSeed-1) and the CLI downloads them. That includes two smaller frozen models that support the assisted interface. The sections up to [Interpret the CodeSeed 1.0 results](#interpret-the-codeseed-10-results) rebuild CodeSeed 1.0, the original six-layer model, on a CPU. CodeSeed 1.1 trains on Kaggle GPUs, as described in [Train CodeSeed 1 on Kaggle](#train-codeseed-1-on-kaggle).

## Prepare the data

Use Python 3.13 in a virtual environment, Git and a separate working clone. The following steps create local files under `data/` and `repos/`. The original project histories are fetched from GitHub, so this step needs network access and disk space. There is no need to supply credentials for the public repositories.

```sh
python -m pip install -r requirements.txt
python training/prepare.py
python training/restore.py
python training/mine.py
```

The preparation script creates 34,813 local exercises and refuses to overwrite an existing file. The restore script fetches bare histories pinned by [the manifest](../data/projects.json). The miner reads Git objects and parses Python source without running project code. It derives examples from functions and from commits whose subjects suggest a bug fix. Some are maintenance changes. Sources are split by file, changes by commit, with duplicate normalized targets removed. Revisions of related code can still appear in different splits.

The original run used 6,401 functions and 9,013 change hunks for training, 1,145 examples for validation and 749 for testing. The training scripts use local CPU resources. The byte-pair tokenizer starts with byte coverage and learns merges from training data. The decoder has six causal attention blocks, 8 heads, width 256, feed-forward width 1,024, and tied input and output embeddings. Training used windows of up to 160 prediction positions, within 256 positional slots. The optimization loop uses AdamW, learning-rate warmup and gradient clipping.

## Reproduction

Run from the source directory in a fresh copy. Use fresh output directories or the trainer will refuse to overwrite existing checkpoints. The code is CPU-only. The first three epochs initialize a new network from scratch. The last two continue this local model.

```text
python training/train.py --run runs/base --epochs 3 --pretrain 1 --context 160 --batch 1664 --threads 7 --local 18500 --replay 2200
python training/adapt.py
python training/train.py --run runs/focus --start runs/base/epoch3.pt --extra data/adaptation.jsonl --epochs 2 --pretrain 0 --threads 7 --batch 1664 --context 160 --local 4000 --replay 900 --lr 0.00065
python training/memory.py
python make_pyz.py runs/focus/epoch2.pt --out candidate.pyz
python candidate.pyz --raw "implement binary search"
```

The build also puts the model in the codeseed source folder as transformer.pt and bpe.json. The CLI uses files in that folder before the Hugging Face version. Delete them to return to the released model. The tokenizer and floating point values can differ across environments.

## Train on your examples

Put one JSON object per line in a UTF-8 file. Use plain Python source for the answer and keep new test prompts separate.

```json
{"prompt":"how do I triple n","answer":"n * 3"}
{"prompt":"count all missing entries in values","answer":"sum(x is None for x in values)"}
```

To continue the included checkpoint with personal.jsonl as the additional instruction set, try the following in a working copy. Use many varied high-quality examples and compare the results with the unmodified checkpoint. This starts a new optimizer and keeps the same tokenizer. To train from scratch, omit --start and include at least one pretraining pass and one instruction pass. A tiny number of examples may have little effect.

```text
hf download jayshil06/CodeSeed-1 transformer.pt bpe.json --revision 83d94c63481889f4544e3f2815187b242eeda11d --local-dir codeseed
python training/train.py --run runs/personal --start codeseed/transformer.pt --extra personal.jsonl --pretrain 0 --epochs 2 --lr 0.0003
python make_pyz.py runs/personal/epoch2.pt --out personal.pyz
python personal.pyz --raw "how do I triple n"
```

## Evaluation commands

Install fastapi, httpx and email-validator to include the HTTP tests. The integration suite runs the reviewed student sample against a temporary database. It never executes arbitrary model output.

```text
python -m unittest -q test_cli test_language test_transformer test_paste test_ocr test_release
hf download jayshil06/CodeSeed-1 transformer.pt bpe.json --revision 83d94c63481889f4544e3f2815187b242eeda11d --local-dir codeseed
python training/compare.py --mode raw --out raw-results.json
python training/compare.py --mode cli --out assisted-results.json
python training/score.py codeseed/transformer.pt --split test --out project-scores.json
python training/rephrase.py codeseed/transformer.pt --out familiar-projects.json
python training/free_run.py codeseed/transformer.pt --out new-project-targets.json
```


## Interpret the CodeSeed 1.0 results

CodeSeed 1.1's results are on its [model card](https://huggingface.co/jayshil06/CodeSeed-1#results).

The 30-prompt development set uses new wording for familiar solutions. The raw network matched 21 Python syntax trees and the assisted CLI matched 28. On different wording of known project examples, raw generation matched 7 of 25 functions and 15 of 25 changed lines exactly. In a separate free-generation check involving withheld targets, it matched 0 of 25 functions and 0 of 25 complete change hunks. An exact match can reject valid alternatives. Token prediction scores use earlier correct tokens and cannot measure the fraction of bugs solved.

## Train CodeSeed 1 on Kaggle

CodeSeed 1 (12 layers, width 768, about 111M parameters) trains on Kaggle GPUs, not on your own computer. The notebook in `training/kaggle/notebook` runs `run.py`, which reads this repository's code from a private Kaggle dataset and continues from its own previous output, listed in `kernel_sources`.

1. **Pretraining.** `training/kaggle/data.py` downloads permissively licensed code and request and answer pairs and writes token files to `data/`. `training/kaggle/train.py` then trains into `run/` until the session limit.
2. **Fine-tuning.** Once `run/transformer.pt` exists, `training/kaggle/tune_data.py` turns documented functions in the 10 languages other than Python into requests that name their language, adds refusals of harmful requests and keeps a sample of the earlier pairs. `train.py --init` then fine-tunes the model for about three hours into the folder named by `TUNE_NAME` in `run.py`. Change that name to start a new fine-tuning round from the pretrained model.

Upload changed code with `kaggle datasets version -p FOLDER -m "Update CodeSeed code" --dir-mode zip`, where FOLDER holds a copy of `codeseed/`, `training/` and `data/projects.json` plus a `dataset-metadata.json` whose `id` is your copy of `jayshil06/codeseed-1-code`, then start a run with `kaggle kernels push -p training/kaggle/notebook --accelerator NvidiaTeslaT4`. The finished model, CodeSeed 1.1, is `transformer.pt` in that folder, with `run/bpe.json`.

## Publish a new model

Log in with `hf auth login`, then upload the files you changed.

```text
hf upload jayshil06/CodeSeed-1 codeseed/transformer.pt transformer.pt
hf upload jayshil06/CodeSeed-1 codeseed/bpe.json bpe.json
```

Set `REVISION` in codeseed/assets.py to the newest commit ID on the model page. Each CLI version stays on its own model version until you do this.

## Keep private work local

Git ignores local model files and the example index. Use a separate private clone for personal training. Inspect `git status` and `git diff --cached --stat` before sharing a commit. Do not commit private prompts, logs, checkpoints or compiled distributions.
