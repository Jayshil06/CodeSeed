---
license: apache-2.0
base_model: Qwen/Qwen3-0.6B-Base
base_model_relation: finetune
language:
- en
library_name: transformers
pipeline_tag: text-generation
tags:
- code
datasets:
- OpenAssistant/oasst2
- nvidia/OpenCodeInstruct
- bigcode/self-oss-instruct-sc2-exec-filter-50k
- codeparrot/github-code-clean
---

# 🍃 CodeSeed 1.3

CodeSeed 1.3 is the chat model of the [CodeSeed](https://github.com/Jayshil06/CodeSeed) terminal assistant, and its default model from CLI 1.4.0. It answers coding questions in English, writes and explains code, keeps track of a conversation, and reads the files of your project with a few read-only tools. It runs on an ordinary CPU.

It is a fine-tuned version of [Qwen3-0.6B-Base](https://huggingface.co/Qwen/Qwen3-0.6B-Base) by the Qwen team at Alibaba Cloud. CodeSeed is not affiliated with or endorsed by Alibaba Cloud or the Qwen team.

## Use it

Install the [CodeSeed CLI](https://github.com/Jayshil06/CodeSeed#quick-start). It downloads these files (about 1.3 GB with CodeSeed 1.2's reference pack) the first time it runs, then works offline. It needs about 2.5 GB of memory, and on a 4-core laptop it writes roughly 7 to 10 tokens a second.

The weights also load with `transformers`. The model learned the chat format of the CLI's [`codeseed/chat.py`](https://github.com/Jayshil06/CodeSeed/blob/main/codeseed/chat.py): ChatML messages (`<|im_start|>role ... <|im_end|>`) that start with its system prompt. With a different or missing system prompt, answers are worse.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from codeseed import chat  # pip install codeseed

tok = AutoTokenizer.from_pretrained("jayshil06/CodeSeed-1.3")
model = AutoModelForCausalLM.from_pretrained("jayshil06/CodeSeed-1.3")
messages = [{"role": "system", "content": chat.SYSTEM}, {"role": "user", "content": "Reverse a string in Python."}]
ids, _ = chat.encode(messages, lambda text: tok.encode(text, add_special_tokens=False))
out = model.generate(torch.tensor([ids]), max_new_tokens=300, do_sample=False)
print(tok.decode(out[0][len(ids):], skip_special_tokens=True))
```

## Model

- Qwen3 decoder with 0.6 billion parameters: 28 layers, width 1,024, 16 query and 8 key-value heads
- Qwen3-0.6B-Base's tokenizer, unchanged (151,936 tokens)
- Weights in bfloat16; the CLI runs them in float32 with its own engine, which needs no `transformers`
- Trained with conversations of up to 2,048 tokens

## Training

The base model was chosen in a bake-off on 2 × T4: with CodeSeed's test harness, as a bare base model, Qwen3-0.6B-Base solved 47 of 164 HumanEval and 117 of 257 MBPP tasks (Qwen2.5-Coder-0.5B: 46 and 123), and wrote clearly better English.

It was then fine-tuned on Kaggle (2 × NVIDIA T4) for 584 steps, 0.9 of a pass over 20,786 packed rows of 2,048 tokens, in about 8.1 hours: 32 rows a step, learning rate 2e-5 with 50 warmup steps, 8-bit AdamW and float16 autocast. Only the assistant's words were learned. The held-out loss fell from 0.795 at step 200 to 0.771 at the end.

| Conversations | Training | Held out |
| --- | --- | --- |
| Code requests and answers in 11 languages | 34,241 | 775 |
| English conversations (oasst2) | 15,699 | 53 |
| Tool use: listing, reading and searching project files | 15,079 | 189 |
| Requests with reference examples | 5,751 | 225 |
| Refusals of harmful requests | 1,284 | 68 |
| Who it is | 66 | |
| Docs lookups | 27 | 3 |

## Results

Tasks solved with greedy decoding, in the chat format, measured on a Kaggle CPU. With the pack, the request comes with similar examples from CodeSeed 1.2's reference pack, as in the CLI.

| Benchmark | CodeSeed 1.2 | CodeSeed 1.3 |
| --- | --- | --- |
| HumanEval (164), no references | 14 | 55 |
| HumanEval, with the pack | 15 | 59 |
| MBPP (257), no references | 22 | 122 |
| MBPP, with the pack | 28 | 110 |

On 192 held-out tool conversations it called the right tool with the right arguments 189 times. With the CLI's own safety rules turned off, it refused 11 of 12 harmful requests and 1 of 10 harmless ones.

## Limitations and safety

- It is a small model. Its code is often wrong, so test what it writes before you rely on it. It is weakest at fixing bugs in existing code.
- It knows nothing after its training data, and only reads files you point it to; it can't run code or reach the internet.
- Requests in languages other than English work poorly.
- It refuses most clearly harmful requests, and the CLI also declines them before they reach the model, but neither catches everything.

## Training data

| Source | Used for |
| --- | --- |
| [OpenAssistant/oasst2](https://huggingface.co/datasets/OpenAssistant/oasst2) | English conversations, the best-rated reply of each English thread, used under Apache-2.0 |
| [nvidia/OpenCodeInstruct](https://huggingface.co/datasets/nvidia/OpenCodeInstruct) | Python tasks whose answers passed all their unit tests, used under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| [bigcode/self-oss-instruct-sc2-exec-filter-50k](https://huggingface.co/datasets/bigcode/self-oss-instruct-sc2-exec-filter-50k) | Python tasks with tested answers, under ODC-By. They were written by StarCoder2-15B, released under the BigCode OpenRAIL-M license, whose use restrictions may apply to models trained on its output |
| [codeparrot/github-code-clean](https://huggingface.co/datasets/codeparrot/github-code-clean) | Documented functions in 10 languages, from repositories under MIT, Apache-2.0, BSD-2-Clause, BSD-3-Clause, ISC, CC0-1.0 or the Unlicense |
| CodeSeed's own data | Tool-use traces over those functions, docs lookups, identity answers and refusals |

The code conversations are CodeSeed 1.2's fine-tuning sets. GitHub files containing keys, tokens or private keys were removed, and email addresses were replaced with `user@example.com`. Datasets written by OpenAI models were left out.

## License and credits

The weights are a modified version of Qwen3-0.6B-Base, Copyright 2024 Alibaba Cloud, and are released under the Apache License, Version 2.0, like the original. `LICENSE` is a copy of that license and `NOTICE` describes the changes. Please keep both when you share the model.
