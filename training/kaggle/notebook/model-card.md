---
license: mit
language:
- en
library_name: pytorch
pipeline_tag: text-generation
tags:
- code
- python
- javascript
- typescript
- java
- c
- cpp
- csharp
- go
- rust
- php
- shell
datasets:
- codeparrot/github-code-clean
- bigcode/commitpackft
- bigcode/self-oss-instruct-sc2-exec-filter-50k
- nvidia/OpenCodeInstruct
---

# 🍃 CodeSeed 1

CodeSeed 1 is a small coding model for the [CodeSeed](https://github.com/Jayshil06/CodeSeed) terminal assistant. It writes and fixes short pieces of code in 11 programming languages, and it runs on an ordinary CPU.

> **Status:** CodeSeed 1 is in training. Until its files are uploaded, this page serves the earlier 6.37M-parameter model, which handles Python only.

## Languages

Python, JavaScript, TypeScript, Java, C, C++, C#, Go, Rust, PHP and shell scripts. Python has the largest share of the training data, about 30%. Requests are written in English.

## Use it

Install the [CodeSeed CLI](https://github.com/Jayshil06/CodeSeed#quick-start). It downloads these files the first time it runs, then works offline.

These are custom PyTorch weights. They do not load with the `transformers` library.

## Model

- Decoder-only Transformer with about 111 million parameters
- 12 layers, 12 attention heads, width 768
- Context of 1,024 tokens
- Byte-level BPE tokenizer with 32,768 tokens
- Trained from scratch on Kaggle GPUs (2 × NVIDIA T4)

## Files

| File | Purpose |
| --- | --- |
| `transformer.pt`, `bpe.json` | Main code model and its tokenizer |
| `language.bin`, `language.json` | Small model that recognizes the type of request |
| `weights.bin`, `config.json` | Earlier small decoder used as a helper |
| `references.jsonl` | Searchable code examples with links to their sources |

## Training data

GitHub code and commits were limited to permissive licenses: MIT, Apache-2.0, BSD-2-Clause, BSD-3-Clause, ISC, CC0-1.0 or the Unlicense. Datasets written by models with restrictive terms, such as OpenAI's, were left out.

| Source | Used for |
| --- | --- |
| [codeparrot/github-code-clean](https://huggingface.co/datasets/codeparrot/github-code-clean) | Pretraining on public GitHub code |
| [bigcode/commitpackft](https://huggingface.co/datasets/bigcode/commitpackft) | Real code changes and their commit messages |
| [bigcode/self-oss-instruct-sc2-exec-filter-50k](https://huggingface.co/datasets/bigcode/self-oss-instruct-sc2-exec-filter-50k) | Python tasks with tested answers |
| [nvidia/OpenCodeInstruct](https://huggingface.co/datasets/nvidia/OpenCodeInstruct) | Python tasks whose answers passed all their unit tests, used under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| CodeSeed exercises | The CLI's own tasks, plus refusals of harmful requests |

Files containing keys, tokens or private keys were removed, and email addresses were replaced with `user@example.com`.

## Results

Test results will be added here after training.

## Limitations

CodeSeed 1 is a small experimental model. It can produce wrong or insecure code, so review every answer before you use it. It works best on short, focused requests. Languages with less training data, such as Rust and Go, are weaker than Python.

## License

The model is released under the [MIT License](LICENSE). The training data keeps its own licenses. `references.jsonl` contains excerpts from other open-source projects, listed in [NOTICE.txt](NOTICE.txt).
