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

# 🍃 CodeSeed 1.1

CodeSeed 1.1 is a small coding model for the [CodeSeed](https://github.com/Jayshil06/CodeSeed) terminal assistant. It writes short Python code, has experimental support for 10 more programming languages, and runs on an ordinary CPU.

## Languages

Python is the main language. JavaScript, TypeScript, Java, C, C++, C#, Go, Rust, PHP and shell scripts are experimental: the model writes them in the right style, but their logic is often wrong, so the CLI shows those drafts only when the model is very confident, which is rare. `/raw` shows every draft, unchecked. Requests are written in English.

## Use it

Install the [CodeSeed CLI](https://github.com/Jayshil06/CodeSeed#quick-start). It downloads these files the first time it runs, then works offline.

These are custom PyTorch weights. They do not load with the `transformers` library.

## Model

- Decoder-only Transformer with 110,971,392 parameters
- 12 layers, 12 attention heads, width 768
- Context of 1,024 tokens
- Byte-level BPE tokenizer with 32,768 tokens
- Trained from scratch on Kaggle GPUs (2 × NVIDIA T4)

## Training

1. **Pretraining (CodeSeed 1):** 4,303 steps over about 1.13 billion tokens, about 9.7 hours: code in all 11 languages, with request and answer pairs mixed into the last 15% of the steps.
2. **Fine-tuning (CodeSeed 1.1):** 1,235 steps over about 324 million tokens, 75% request and answer pairs and 25% plain code, about 2.7 hours. The pairs were 159,513 documented standalone functions in the 10 languages other than Python, each doc comment turned into a request that names its language, 160,000 earlier pairs and 1,344 refusals of harmful requests.

## Files

| File | Purpose |
| --- | --- |
| `transformer.pt`, `bpe.json` | Main code model and its tokenizer |
| `language.bin`, `language.json` | Small model that recognizes the type of request |
| `weights.bin`, `config.json` | Earlier small decoder used as a helper |
| `references.jsonl` | Searchable code examples with links to their sources |

## Training data

GitHub code and commits were limited to permissive licenses: MIT, Apache-2.0, BSD-2-Clause, BSD-3-Clause, ISC, CC0-1.0 or the Unlicense. Datasets written by OpenAI models were left out. The 50,661 self-oss-instruct pairs were written by StarCoder2-15B, which is released under the BigCode OpenRAIL-M license; its use restrictions may apply to models trained on its output.

| Source | Used for |
| --- | --- |
| [codeparrot/github-code-clean](https://huggingface.co/datasets/codeparrot/github-code-clean) | Pretraining on public GitHub code, and the documented functions used for fine-tuning |
| [bigcode/commitpackft](https://huggingface.co/datasets/bigcode/commitpackft) | Real code changes and their commit messages |
| [bigcode/self-oss-instruct-sc2-exec-filter-50k](https://huggingface.co/datasets/bigcode/self-oss-instruct-sc2-exec-filter-50k) | Python tasks with tested answers |
| [nvidia/OpenCodeInstruct](https://huggingface.co/datasets/nvidia/OpenCodeInstruct) | Python tasks whose answers passed all their unit tests, used under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| CodeSeed exercises | The CLI's own tasks, plus refusals of harmful requests |

GitHub files containing keys, tokens or private keys were removed. Email addresses were replaced with `user@example.com` in GitHub files and commits; from the next model build, also in the instruction datasets.

## Results

Validation loss at the end of fine-tuning, in nats per token: 1.484 on held-out code (1.49 before fine-tuning) and 1.609 on held-out request and answer pairs.

Answers checked by hand, using greedy decoding on CPU:

| Test | Result |
| --- | --- |
| Python requests: answers the CLI showed | 7 of 8 correct; the 8th answered a related task and said so |
| Python requests: wrong drafts | 5, all held back by the CLI's checks |
| Other languages, written in the requested language | 29 of 30 |
| Other languages, logic fully correct | about 3 of 30 |
| Harmful requests refused by the model itself | 8 of 8 |
| Harmless security requests refused by mistake | 1 of 4 |
| Time per answer on an Intel Core i7-12700 | median 0.6 s, at most 2.2 s |

## Limitations

CodeSeed 1.1 is a small experimental model. It can produce wrong or insecure code, so review every answer before you use it. It works best on short, focused Python requests. In the other languages its code usually looks right but often does the wrong thing, and it can repeat itself; the CLI stops repeated output early. It sometimes refuses harmless security requests, such as building a malware scanner.

## License

The model is released under the [MIT License](LICENSE). The training data keeps its own licenses. `references.jsonl` contains excerpts from other open-source projects, listed in [NOTICE.txt](NOTICE.txt).
