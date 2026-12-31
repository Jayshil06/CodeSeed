"""Measure a candidate base model for CodeSeed 1.3 on a GPU: HumanEval and MBPP pass@1 with CodeSeed's
harness, English loss on held-out OpenAssistant answers, a few English answers to read, and CPU speed.

The candidates are base models, so HumanEval completes its raw prompt and MBPP gets one worked example
from MBPP's prompt split, never from the test split.
"""
import argparse
import gzip
import json
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import evaluate as ev  # noqa: E402  CodeSeed's harness: the tasks, sandbox and checks of the 1.2 results

import torch  # noqa: E402
from huggingface_hub import hf_hub_download  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

# The usual stop sequences for HumanEval completions
STOPS = ("\ndef ", "\nclass ", "\nif __name__", "\nprint(", "\n#", "\nassert ")
QUESTIONS = (
    "What is a Python list comprehension? Explain it simply.",
    "My program says 'IndexError: list index out of range'. What does that mean?",
    "Write a short, friendly email asking my team to review a pull request.",
)


def english_pairs(count=300):
    """(prompt, answer) pairs: the top-ranked English answers in OpenAssistant oasst2 (Apache-2.0)."""
    path = hf_hub_download("OpenAssistant/oasst2", "2023-11-05_oasst2_ready.messages.jsonl.gz", repo_type="dataset")
    with gzip.open(path, "rt", encoding="utf8") as f:
        msgs = [json.loads(line) for line in f]
    byid = {m["message_id"]: m for m in msgs}
    found = sorted(
        (m["message_id"], byid[m["parent_id"]]["text"], m["text"]) for m in msgs
        if m["role"] == "assistant" and m.get("lang") == "en" and m.get("rank") == 0 and m.get("parent_id") in byid
    )
    return [(q, a) for _, q, a in found[:count]]


def complete(model, tok, prompt, stops, limit=384):
    ids = tok(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=limit, do_sample=False, stop_strings=list(stops),
                             tokenizer=tok, pad_token_id=tok.eos_token_id)
    text = tok.decode(out[0, ids.input_ids.shape[1]:], skip_special_tokens=True)
    return text[: min((i for s in stops if (i := text.find(s)) >= 0), default=len(text))]


def english_loss(model, tok, pairs):
    """Mean loss per answer token, in nats, of answers after their prompt."""
    total, count = 0.0, 0
    for q, a in pairs:
        head = tok(f"User: {q}\nAssistant: ").input_ids
        body = tok(a).input_ids
        ids = torch.tensor([(head + body)[:1024]], device=model.device)
        labels = ids.clone()
        labels[0, : len(head)] = -100
        with torch.no_grad():
            loss = model(input_ids=ids, labels=labels).loss
        n = int((labels[0, 1:] != -100).sum())
        total, count = total + loss.item() * n, count + n
    return total / count


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32).cuda().eval()
    raw = {t["task_id"]: t["prompt"] for t in ev.download(*ev.HUMANEVAL)}
    shot = ev.download(*ev.MBPP_DEV[0])[0]
    example = (f"{shot['prompt']}\n\nYour code should pass the following assertion:\n```python\n{shot['test_list'][0]}\n```\n\n"
               f"```python\n{shot['code'].strip()}\n```\n\n")
    rows = []
    for task in ev.tasks():
        if task["bench"] == "humaneval":
            prompt = raw[task["task_id"]]
            code = prompt + complete(model, tok, prompt, STOPS)
        else:
            code = ev.drop_main_guard(complete(model, tok, example + task["request"] + "\n\n```python\n", ("```",)))
        status, reason = ev.check(task, code)
        rows.append(dict(bench=task["bench"], task_id=task["task_id"], status=status, reason=reason))
    result = dict(model=args.model, params=sum(p.numel() for p in model.parameters()))
    for bench in ("humaneval", "mbpp"):
        statuses = Counter(r["status"] for r in rows if r["bench"] == bench)
        result[bench] = dict(passed=statuses["pass"], total=sum(statuses.values()), statuses=statuses)
    result["english_loss"] = round(english_loss(model, tok, english_pairs()), 4)
    result["answers"] = {q: complete(model, tok, f"User: {q}\nAssistant:", ("\nUser:",), 160).strip() for q in QUESTIONS}
    model = model.cpu()
    torch.set_num_threads(4)
    ids = tok("def fibonacci(n):", return_tensors="pt")
    began = time.perf_counter()
    with torch.no_grad():
        model.generate(**ids, max_new_tokens=64, min_new_tokens=64, do_sample=False, pad_token_id=tok.eos_token_id)
    result["cpu_tokens_per_second"] = round(64 / (time.perf_counter() - began), 1)
    args.out.mkdir(parents=True, exist_ok=True)
    name = args.model.split("/")[-1]
    (args.out / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf8")
    (args.out / f"{name}.json").write_text(json.dumps(result, indent=1), encoding="utf8")
    print(json.dumps({k: v for k, v in result.items() if k != "answers"}), flush=True)


if __name__ == "__main__":
    main()
