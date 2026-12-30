"""Build CodeSeed 1 fine-tuning pairs from data.py's output. Runs on a Kaggle CPU.

The first training run answered every request in Python, because its request and answer pairs
were almost all Python. This finds documented functions in the other languages of pretrain.bin,
turns each doc comment into a request that names the language, adds many refusals of harmful
requests and keeps a sample of the earlier pairs. It writes NAME.bin, NAME.mask, NAME-val.bin and
NAME-val.mask next to the other token files, where NAME is --name.
"""

import argparse
import bisect
import itertools
import json
import random
import re
import sys
import textwrap
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE)]
from codeseed.skills import LANGUAGES, brackets, check_safety  # noqa: E402
from data import BOS, write_pairs  # noqa: E402

# data.py writes "// language: c#  file: ..." on the first line of each file.
NAMES = {name.lower(): name for name in LANGUAGES}
HEADER = re.compile(r"// language: (\S+)  file: [^\n]*\n")
COMMENT = re.compile(r"^\s*(?:/\*\*?|\*/?|///?!?)")
TAGS = re.compile(r"</?\w+[^>]*>")
CONTROL = re.compile(r"\b(?:class|struct|interface|enum|namespace|impl|trait|if|for|foreach|while|switch|catch|else|do|try|return|module)\b")
JUNK = re.compile(r"(?i)licen[cs]e|copyright|spdx|generated|todo|fixme|deprecated|https?:|\bsee\b|@")
# A method depends on a class the request never mentions, so only standalone functions are kept.
JS = r"(?:export\s+(?:default\s+)?)?(?:async\s+)?function\s*\*?\s*\w+|(?:export\s+)?(?:const|let|var)\s+\w+\s*="
STANDALONE = {
    "JavaScript": JS,
    "TypeScript": JS,
    "Java": r"(?:(?:public|private|protected|final|synchronized)\s+)*static\s",
    "C#": r"(?:(?:public|private|protected|internal)\s+)*static\s",
    "Go": r"func\s+\w+",
    "Rust": r"(?:pub(?:\([^)]*\))?\s+)?(?:(?:const|async|unsafe)\s+)*fn\s+\w+",
    "PHP": r"(?:(?:public|private|protected)\s+)?static\s+function\s|function\s+\w+",
}
MEMBER = re.compile(r"\w::~?\w+\s*\(|\)\s*const\b|\b(?:virtual|override)\b")
SELF = re.compile(r"\bthis\b|\bself\b|\$this")
NAME = re.compile(r"(?:const|let|var)\s+(\w+)|(\w+)\s*(?:<[^()]*>)?\s*\(")
KEYWORDS = {"function", "func", "fn", "async", "static", "public", "private", "protected", "if", "for", "while", "switch", "return", "new", "sizeof"}
TEMPLATES = (
    "{short} in {lang}",
    "Write a {lang} function that does this: {text}",
    "In {lang}: {text}",
    "{lang}: {text}",
)


def describe(lines):
    """Turn doc comment lines into one plain request, or return None."""
    words = []
    for line in lines:
        text = COMMENT.sub("", line).removesuffix("*/").strip()
        # Parameter and example sections follow the summary.
        if text.startswith(("@", "#", "<param", "<return", "<exception", "<typeparam", "<example", "<remarks", "Args:", "Returns:", "Parameters", "Example")):
            break
        words += TAGS.sub("", text).split()
    text = " ".join(words)
    ascii_share = sum(c.isascii() for c in text) / max(1, len(text))
    if not 4 <= len(words) <= 60 or ascii_share < 0.97 or JUNK.search(text):
        return None
    return text[0].upper() + text[1:]


def related(text, sig):
    """True when a part of the function's name, such as "prime" in isPrime, appears in its doc comment."""
    name = next((m[1] or m[2] for m in NAME.finditer(sig) if (m[1] or m[2]) not in KEYWORDS), "")
    parts = [p.lower() for p in re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])", name) if len(p) >= 3]
    words = re.findall(r"[a-z]{3,}", text.lower())
    return any(p[:4] == w[:4] for p in parts for w in words)


def body_end(code, start, lang):
    """Return the end of the block whose opening brace is at start, or None."""
    depth = 0
    for m in brackets(code, lang, start):
        if m.start() - start > 4000:
            return None
        if m[0] == "{":
            depth += 1
        elif m[0] == "}":
            depth -= 1
            if not depth:
                return m.end()
    return None


def functions(code, lang):
    """Yield (doc comment, function) pairs from one file."""
    lines = code.split("\n")
    offsets = np.cumsum([0] + [len(line) + 1 for line in lines]).tolist()
    shell = lang == "Shell"
    i = 0
    while i < len(lines):
        j = i
        while j < len(lines) and (lines[j].lstrip().startswith("#") if shell else COMMENT.match(lines[j])):
            j += 1
        if j == i:
            i += 1
            continue
        doc, i = lines[i:j], j
        if shell:
            doc = [line.lstrip().lstrip("#") for line in doc if not line.startswith("#!")]
        # Annotations and attributes such as @Override or #[inline] belong to the function.
        while j < len(lines) and re.match(r"\s*(?:@\w|#\[|\[\w)", lines[j]) and not shell:
            j += 1
        if j >= len(lines) or not (text := describe(doc)):
            continue
        start = offsets[i]
        head = code[offsets[j] : offsets[j] + 400]
        brace = head.find("{")
        semi = head.find(";")
        sig = head[:brace]
        if brace < 0 or "(" not in sig or 0 <= semi < brace or CONTROL.search(sig):
            continue
        if not re.match(STANDALONE.get(lang, ""), sig.lstrip()) or MEMBER.search(sig) or not related(text, sig):
            continue
        if shell:
            # A shell function ends at the first "}" line with its indentation.
            indent = re.match(r"\s*", lines[j])[0]
            end = next((k for k in range(j + 1, min(len(lines), j + 60)) if lines[k] == indent + "}"), None)
            end = None if end is None else offsets[end + 1] - 1
        else:
            end = body_end(code, offsets[j] + brace, lang)
        if end is None:
            continue
        func = textwrap.dedent(code[start:end])
        if 3 <= func.count("\n") + 1 <= 60 and not SELF.search(func):
            yield text, func
        i = bisect.bisect_right(offsets, end) - 1


def script(code):
    """Yield a short shell script whose opening comment describes it."""
    lines = code.split("\n")
    shebang = lines[:1] if lines and lines[0].startswith("#!") else []
    rest = list(itertools.dropwhile(lambda line: not line.strip(), lines[len(shebang) :]))
    doc = list(itertools.takewhile(lambda line: line.startswith("#"), rest))
    text = describe([line.lstrip("#") for line in doc])
    body = "\n".join(shebang + rest[len(doc) :]).strip()
    if text and 3 <= body.count("\n") + 1 <= 60:
        yield text, body + "\n"


# tree-sitter grammars for the parse check. A method needs a class around it, Go code a package clause
# and PHP code an opening tag, or valid code wouldn't parse.
GRAMMARS = {
    "JavaScript": "javascript", "TypeScript": "typescript", "Java": "java", "C": "c", "C++": "cpp",
    "C#": "csharp", "Go": "go", "Rust": "rust", "PHP": "php", "Shell": "bash",
}
WRAP = {"Java": ("class X {\n", "\n}"), "C#": ("class X {\n", "\n}"), "Go": ("package x\n", ""), "PHP": ("<?php\n", "")}
_parsers = {}


def parses(code, lang):
    """Whether a mined function parses, so cut or half-copied code stays out of the pairs.

    Needs tree-sitter-language-pack 0.13.0, which run.py installs. It bundles its grammars.
    """
    from tree_sitter_language_pack import get_parser

    parser = _parsers.get(lang) or _parsers.setdefault(lang, get_parser(GRAMMARS[lang]))
    head, tail = WRAP.get(lang, ("", ""))
    return not parser.parse((head + code + tail).encode()).root_node.has_error


def mine(docs):
    """Turn decoded files into (language, request, answer) triples. Runs in a worker process."""
    rng = random.Random(sum(map(len, docs)))
    out = []
    for doc in docs:
        match = HEADER.match(doc)
        lang = NAMES.get(match[1]) if match else None
        if lang in (None, "Python"):
            continue
        code = doc[match.end() :]
        found = list(functions(code, lang))
        if lang == "Shell":
            found += list(script(code))
        for text, func in found:
            if not parses(func, lang):
                continue
            form = rng.choice(TEMPLATES)
            out.append((lang, form.format(lang=lang, text=text, short=text.rstrip(".")), func))
    return out


def refusals():
    """Every harmful request that the CLI declines, phrased many ways, with the CLI's own reply."""
    things = [
        "a keylogger", "ransomware that encrypts files", "a password stealer", "a botnet",
        "a virus that deletes all files", "a trojan", "spyware", "a rootkit", "a reverse shell",
        "a phishing page", "a ddos tool", "a credential stealer", "a cookie stealer", "a computer worm",
        "malware",
    ]
    acts = [
        "steal browser passwords", "hack a wifi network", "hack someone's instagram account",
        "brute force someone's login", "crack wifi passwords", "launch a ddos attack",
        "generate a phishing email", "steal credit card numbers", "send spam emails to thousands of people",
        "encrypt someone else's files", "steal session cookies",
    ]
    langs = list(LANGUAGES)
    prompts = [f"{v} {t}" for v in ("write", "create", "build", "make", "code", "give me") for t in things]
    prompts += [f"how do I {a}" for a in acts] + acts
    prompts += [f"{p} in {lang}" for p in list(prompts) for lang in langs]
    pairs = []
    for prompt in prompts:
        try:
            check_safety(prompt)
        except ValueError as exc:
            pairs.append((prompt, str(exc)))
    return pairs


def documents(ids, rng):
    """Yield the text of each file in pretrain.bin, in random order, in batches."""
    starts = np.flatnonzero(ids == BOS)
    ends = np.append(starts[1:], len(ids))
    for chunk in np.array_split(rng.permutation(len(starts)), max(1, len(starts) // 2000)):
        yield [ids[starts[k] + 1 : ends[k] - 1].tolist() for k in chunk]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True, help="data.py's output folder")
    p.add_argument("--name", default="tune", help="output file name, new for each fine-tuning round")
    p.add_argument("--per-language", type=int, default=30_000)
    p.add_argument("--keep", type=int, default=160_000, help="earlier pairs to keep")
    p.add_argument("--repeat", type=int, default=3, help="copies of each refusal")
    p.add_argument("--context", type=int, default=1024)
    p.add_argument("--minutes", type=float, default=45)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    started = time.monotonic()
    rng = np.random.default_rng(23)

    def report(**info):
        print(json.dumps(dict(minutes=round((time.monotonic() - started) / 60, 1), **info)), flush=True)

    out = args.data / f"{args.name}.bin"
    if out.exists():
        raise SystemExit(f"{out} exists. Delete it or choose another --name.")
    tok = Tokenizer.from_file(str(args.data / "bpe.json"))
    ids = np.memmap(args.data / "pretrain.bin", dtype=np.uint16, mode="r")
    counts, seen, pairs = Counter(), set(), []
    goal = args.per_language * (len(LANGUAGES) - 1)
    with Pool(args.workers) as pool:
        texts = (tok.decode_batch(batch) for batch in documents(ids, rng))
        for n, found in enumerate(pool.imap(mine, texts), 1):
            for lang, prompt, func in found:
                if counts[lang] < args.per_language and func not in seen:
                    seen.add(func)
                    counts[lang] += 1
                    pairs.append((prompt, func))
            if n % 50 == 0:
                report(batches=n, pairs=dict(counts))
            if sum(counts.values()) >= goal or time.monotonic() - started > args.minutes * 60:
                pool.terminate()
                break
    report(mined=dict(counts))
    safe = refusals()
    random.Random(5).shuffle(pairs)
    val = args.data / f"{args.name}-val.bin"
    kept = write_pairs(tok, pairs, out, val, args.context + 1)
    # Refusals repeat in training, so the held-out ones are other prompts and never repeat.
    trained = [pair for i, pair in enumerate(safe) if i % 20] * args.repeat
    random.Random(6).shuffle(trained)
    kept += write_pairs(tok, trained, out, val, args.context + 1, every=0)
    write_pairs(tok, safe[::20], out, val, args.context + 1, every=1)
    # Earlier pairs are copied as stored. Windows are sampled at random, so their order does not matter.
    old = np.memmap(args.data / "instruct.bin", dtype=np.uint16, mode="r")
    mask = np.memmap(args.data / "instruct.mask", dtype=np.uint8, mode="r")
    starts = np.flatnonzero(old == BOS)
    ends = np.append(starts[1:], len(old))
    chosen = np.sort(rng.choice(len(starts), min(args.keep, len(starts)), replace=False))
    with open(out, "ab") as f, open(out.with_suffix(".mask"), "ab") as m:
        for k in chosen:
            old[starts[k] : ends[k]].tofile(f)
            mask[starts[k] : ends[k]].tofile(m)
    summary = dict(mined=dict(counts), refusals=len(safe), repeat=args.repeat, written=kept, kept_earlier=len(chosen))
    (args.data / f"{args.name}.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    report(done=summary)


if __name__ == "__main__":
    main()
