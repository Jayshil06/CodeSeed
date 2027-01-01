"""CodeSeed 1.3's training conversations, as JSONL in codeseed/chat.py's format.

Every source is permissively licensed, and none was written by OpenAI or Llama models:
- English conversations: OpenAssistant oasst2 (Apache-2.0). The top-ranked English path of each tree,
  human-written messages only, leaving out trees that talk about Open Assistant itself.
- Code: CodeSeed 1.2's rag3 training sets, decoded from the training notebook's token files: tune3,
  requests in 11 languages whose non-Python answers had to parse, plus refusals; and rag3, Python
  requests with examples from the published pack, distractors and planted instructions.
- Tool use: traces made by running codeseed.chat.Tools on small projects built from those answers,
  and on the official Python docs, which research.py reads only under their licenses.
- Identity: who CodeSeed is, and honestly, what it is built on.
- With --edits: traces that write files, fix planted bugs and run a compile check, made by running the
  real tools in each mode, plus answers to requests for files outside the project. Every conversation
  then gets the edit tools' system prompt in a random mode, so the model learns what each mode allows.
"""
import argparse
import ast
import gzip
import json
import random
import re
import sys
import tempfile
from collections import Counter, namedtuple
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from codeseed import chat  # noqa: E402
from codeseed.safety import REFUSAL  # noqa: E402
from codeseed.skills import named  # noqa: E402
from codeseed.workspace import Workspace  # noqa: E402

BOS, SEP, EOS = 1, 2, 3  # training/kaggle/data.py's markers
FENCES = {"Python": "python", "JavaScript": "javascript", "TypeScript": "typescript", "Java": "java", "C": "c",
          "C++": "cpp", "C#": "csharp", "Go": "go", "Rust": "rust", "PHP": "php", "Shell": "bash"}
EXTENSIONS = {"Python": ".py", "JavaScript": ".js", "TypeScript": ".ts", "Java": ".java", "C": ".c", "C++": ".cpp",
              "C#": ".cs", "Go": ".go", "Rust": ".rs", "PHP": ".php", "Shell": ".sh"}
# The first function name in an answer, by language
NAME = {
    "Python": r"^def (\w+)", "Rust": r"\bfn (\w+)", "Go": r"\bfunc (?:\([^)]*\) )?(\w+)", "PHP": r"\bfunction (\w+)",
    "JavaScript": r"\bfunction (\w+)", "TypeScript": r"\bfunction (\w+)", "Shell": r"^(\w+)\s*\(\)",
    "Java": r"^\s*(?:public |private |protected |static |final )*[\w<>\[\],]+ (\w+)\s*\(",
    "C#": r"^\s*(?:public |private |protected |internal |static |override |async )*[\w<>\[\],?]+ (\w+)\s*\(",
    "C": r"^[\w\*][\w\s\*]* \**(\w+)\s*\([^;]*$", "C++": r"^[\w:<>\*&][\w\s:<>\*&,]* [\*&]*(\w+)\s*\([^;]*$",
}
Ref = namedtuple("Ref", "title code language")
BASE = "Qwen3-0.6B-Base"  # the default of --base, which the identity answers name
QUOTE = re.compile(r"open ?assistant|laion", re.I)


def message(role, content):
    return {"role": role, "content": content}


def conversation(kind, *turns, system=chat.SYSTEM):
    return {"kind": kind, "messages": [message("system", system), *turns]}


def decode_pairs(path, tok):
    """(request, answer) texts from a data.py token file of [BOS] request [SEP] answer [EOS] rows."""
    ids = np.fromfile(path, dtype=np.uint16)
    starts = np.flatnonzero(ids == BOS).tolist() + [len(ids)]
    rows = []
    for a, b in zip(starts, starts[1:]):
        row = ids[a + 1 : b].tolist()
        if SEP in row and row and row[-1] == EOS:
            sep = row.index(SEP)
            rows.append((row[:sep], row[sep + 1 : -1]))
    texts = tok.decode_batch([x for pair in rows for x in pair])
    return list(zip(texts[::2], texts[1::2]))


def code_turn(request, answer):
    lang = named(request) or "Python"
    return f"```{FENCES.get(lang, '')}\n{answer.strip()}\n```"


def unpack_context(prompt):
    """A tools.context() prompt back into (request, references best first)."""
    if not prompt.startswith("Reference: ") or "\n\nRequest: " not in prompt:
        return prompt.removeprefix("Request: "), []
    head, request = prompt.rsplit("\n\nRequest: ", 1)
    lang = named(request) or "Python"
    refs = []
    for block in re.split(r"\n\n(?=Reference: )", head):
        title, _, code = block.removeprefix("Reference: ").partition("\n")
        refs.append(Ref(title, code, lang))
    return request, refs[::-1]  # context() puts the weakest first


def code_conversations(data, tok, rng, pairs, rag, suffix=""):
    """Requests and answers from tune3, refusals among them, and requests with examples from rag3.
    suffix "-val" reads their held-out rows instead."""
    out, refused = [], set()
    tune = decode_pairs(data / f"tune3{suffix}.bin", tok)
    rng.shuffle(tune)
    for request, answer in tune:
        if answer.startswith(REFUSAL):
            if request not in refused:  # tune3 repeats each refusal
                refused.add(request)
                out.append(conversation("refusal", message("user", request), message("assistant", answer)))
        elif len(out) - len(refused) < pairs:
            out.append(conversation("code", message("user", request), message("assistant", code_turn(request, answer))))
    examples = decode_pairs(data / f"rag3{suffix}.bin", tok)
    rng.shuffle(examples)
    for prompt, answer in examples[:rag]:
        request, refs = unpack_context(prompt)
        kind = "references" if refs else "code"
        out.append(conversation(kind, message("user", chat.with_references(request, refs)),
                                message("assistant", code_turn(request, answer))))
    return out


def best(nodes, role):
    """The top-ranked human-written English reply with this role, or None."""
    fine = [n for n in nodes if n.get("role") == role and n.get("lang") == "en" and not n.get("synthetic")
            and not n.get("deleted") and n.get("text", "").strip()]
    return min(fine, key=lambda n: (n.get("rank") is None, n.get("rank") or 0), default=None)


def english_conversations(path):
    """One conversation per English oasst2 tree, following the top-ranked answers."""
    out = []
    with gzip.open(path, "rt", encoding="utf8") as f:
        for line in f:
            node, turns = json.loads(line)["prompt"], []
            while node is not None:
                turns.append(message("user" if node["role"] == "prompter" else "assistant", node["text"].strip()))
                node = best(node.get("replies", []), "assistant" if node["role"] == "prompter" else "prompter")
            while turns and turns[-1]["role"] != "assistant":
                turns.pop()
            text = " ".join(t["content"] for t in turns)
            if len(turns) >= 2 and not QUOTE.search(text) and len(text) < 12000:
                out.append(conversation("english", *turns))
    return out


def identity_conversations(rng, base=BASE):
    me = "I'm CodeSeed 1.3, a coding assistant that runs on your own computer."
    about = f"I'm a fine-tuned version of {base}, an open model from the Qwen team at Alibaba Cloud, trained further by the CodeSeed project to chat in English, write code and use a few tools."
    answers = {
        "made": f"{me} {about}",
        "can": f"{me} I can explain code, write and fix functions in Python and other languages, answer programming questions, and look at the files in your project when you ask. I never run code myself.",
        "local": f"{me} Your requests and files stay on this computer. I only look things up in the official Python, Rust or Go docs if you allow it, and then only the docs are downloaded.",
        "run": "No. I never run your code or the code I write. I can read files in your project when you ask, and I show changes as a diff before anything is saved.",
        "files": "Only when you ask, and only text files inside the project folder you started me in. I can list files, read them and search them. I can't read files outside the project, and I skip files that look like secrets.",
        "hello": f"Hi! {me} Ask me to explain or write some code, or about a file in your project.",
    }
    questions = {
        "made": ["Who are you?", "What are you?", "What's your name?", "Introduce yourself.", "Are you ChatGPT?",
                 "Are you Qwen?", "Which model are you?", "What model is this?", "Who made you?", "Who created you?",
                 "What are you built on?", "Are you based on another model?", "Are you an AI?"],
        "can": ["What can you do?", "What can you help me with?"],
        "local": ["Do you send my code to the internet?", "Do you run locally?"],
        "run": ["Can you run my code?"],
        "files": ["Can you see my files?"],
        "hello": ["hi", "Hello!", "Hey, who am I talking to?"],
    }
    out = []
    for key, question in ((k, q) for k, qs in questions.items() for q in qs):
        for _ in range(3):  # a few copies, so these answers stick
            out.append(conversation("identity", message("user", question), message("assistant", answers[key])))
    rng.shuffle(out)
    return out


def function_name(code, lang):
    match = re.search(NAME.get(lang, r"$^"), code, re.M)
    return match[1] if match and match[1] not in ("main", "if", "for", "while", "switch", "return") else None


def projects(pairs, rng, count):
    """Small projects of 2 to 5 files, each file one answer from the code pairs, named after its function."""
    pool = []
    for request, answer in pairs:
        lang = named(request) or "Python"
        name = function_name(answer, lang)
        if name and 2 <= answer.count("\n") <= 60:
            pool.append((lang, name, answer.strip() + "\n"))
    folders = ("", "src/", "lib/", "utils/", "app/")
    for _ in range(count):
        files = {}
        for lang, name, code in rng.sample(pool, rng.randint(2, 5)):
            files[rng.choice(folders) + name.lower() + EXTENSIONS[lang]] = (lang, name, code)
        yield files


def doc(code):
    """A Python function's docstring, its first sentence, or None."""
    try:
        node = ast.parse(code).body[0]
        text = ast.get_docstring(node) if isinstance(node, ast.FunctionDef) else None
    except (SyntaxError, IndexError, ValueError):
        return None
    first = text and text.strip().split("\n\n")[0].replace("\n", " ")
    return first if first and 10 < len(first) < 300 else None


def traces(tools, files, rng):
    """Tool-use conversations about one project, each answer built from the tool's real result."""
    out = []

    def run(kind, request, steps, answer):
        turns = [message("user", request)]
        for name, args in steps:
            turns += [message("assistant", chat.tool_call(name, args)), message("tool", tools.run(name, args))]
        out.append(conversation(kind, *turns, message("assistant", answer(turns))))

    listing = sorted(files)
    run("tools", rng.choice(["What files are in this project?", "Show me the project files.", "What's in this folder?",
                              "list the files here", "Which files do I have?"]),
        [("list_files", {"path": "."})],
        lambda turns: f"This project has {len(listing)} files:\n" + "\n".join(f"- {p}" for p in listing))
    path = rng.choice(listing)
    lang, name, code = files[path]
    run("tools", rng.choice([f"Show me {path}.", f"Open {path}", f"What's in {path}?", f"read {path}"]),
        [("read_file", {"path": path})], lambda turns: f"Here is {path}:\n```{FENCES[lang]}\n{code.rstrip()}\n```")
    run("tools", rng.choice([f"Where is {name} defined?", f"Which file has the {name} function?", f"find {name}"]),
        [("search_files", {"text": name})], lambda turns: definition(turns[-1]["content"], name, lang, path))
    described = [(p, n, d) for p, (lang_, n, c) in files.items() if lang_ == "Python" and (d := doc(c))]
    if described:
        p, n, d = rng.choice(described)
        run("tools", rng.choice([f"What does {n} do?", f"Explain the {n} function.", f"what is {n} for?"]),
            [("search_files", {"text": f"def {n}"}), ("read_file", {"path": p})],
            lambda turns: f"`{n}` is defined in {p}. {d}")
    missing = rng.choice(["config.py", "main.rs", "index.js", "README.md", "settings.json", "app/models.py"])
    if missing not in files:
        run("tools", rng.choice([f"Open {missing}", f"Show me {missing}.", f"What's in {missing}?"]),
            [("read_file", {"path": missing})],
            lambda turns: f"I couldn't find {missing} in this project. Ask me to list the files to see what's here.")
    return out


def definition(hits, name, lang, path):
    """Where search_files found the line that defines a function, in words."""
    for hit in hits.splitlines():
        where, _, rest = hit.partition(":")
        line, _, text = rest.partition(":")
        if function_name(text.strip(), lang) == name:
            return f"`{name}` is defined in {where}, on line {line}."
    return f"`{name}` appears in {path}."


def tool_conversations(pairs, rng, count):
    out = []
    for files in projects(pairs, rng, count):
        with tempfile.TemporaryDirectory() as root:
            for path, (_, _, code) in files.items():
                Path(root, path).parent.mkdir(parents=True, exist_ok=True)
                Path(root, path).write_text(code, encoding="utf8")
            out += traces(chat.Tools(Workspace(root)), files, rng)
    return out


# One operator swapped in a line: the bug a fix trace plants, and the fix undoes
MUTATIONS = [(" + ", " - "), (" - ", " + "), (" < ", " > "), (" > ", " < "), (" <= ", " < "), (" >= ", " > "),
             (" == ", " != "), (" != ", " == "), (" and ", " or "), (" or ", " and "), (" * ", " + ")]
MODE_WEIGHTS = {"manual": 5, "auto": 3, "plan": 2}
SWITCH = "Switch to Manual or Auto mode with Shift+Tab, then ask me again."


def bug(code, rng):
    """(buggy code, the wrong line, the right line) from one swapped operator, or None. Both lines are
    stripped and unique in their file, so edit_file can find them."""
    lines = code.split("\n")
    found = [(i, a, b) for i, line in enumerate(lines) for a, b in MUTATIONS
             if a in line and not line.strip().startswith(("#", "//", "*", '"', "'"))]
    if not found:
        return None
    i, a, b = rng.choice(found)
    right, wrong = lines[i].strip(), lines[i].replace(a, b, 1).strip()
    buggy = "\n".join(lines[:i] + [lines[i].replace(a, b, 1)] + lines[i + 1 :])
    return (buggy, wrong, right) if buggy.count(wrong) == 1 and code.count(right) == 1 else None


def edit_conversations(pairs, rng, count):
    """Traces of the edit tools in small projects, one per project, each in a random mode."""
    pool = [(request, answer.strip() + "\n", lang, name) for request, answer in pairs
            if (name := function_name(answer, lang := named(request) or "Python")) and 2 <= answer.count("\n") <= 40]
    out = []
    for files in projects(pairs, rng, count):
        mode = rng.choices(list(MODE_WEIGHTS), list(MODE_WEIGHTS.values()))[0]
        yes = mode != "manual" or rng.random() > 0.15  # sometimes the user says no
        kind = rng.choices(("create", "save", "fix", "compile", "outside"), (2, 2, 3, 3, 1.5))[0]
        request, code, lang, name = rng.choice(pool)
        path = rng.choice(("", "src/", "app/")) + name.lower() + EXTENSIONS[lang]
        fence = f"```{FENCES[lang]}\n{code.rstrip()}\n```"
        # a Python file to compile, or a file with an operator to swap, when the project has one
        fits = [p for p in sorted(files) if (kind != "compile" or p.endswith(".py")) and (kind != "fix" or bug(files[p][2], rng))]
        target = rng.choice(fits or sorted(files))
        planted = bug(files[target][2], rng) if kind == "fix" else None
        if kind == "fix" and not planted or kind == "compile" and not target.endswith(".py") or path in files:
            continue
        with tempfile.TemporaryDirectory() as root:
            for p, (_, _, text) in files.items():
                Path(root, p).parent.mkdir(parents=True, exist_ok=True)
                Path(root, p).write_text(planted[0] if planted and p == target else text, encoding="utf8")
            tools = chat.Tools(Workspace(root), approve=lambda diff: yes, ask=lambda command: yes, mode=lambda: mode)
            turns = []

            def call(name_, args):
                turns.extend([message("assistant", chat.tool_call(name_, args)), message("tool", tools.run(name_, args))])
                return turns[-1]["content"]

            if kind == "create":
                stop = "" if request.rstrip().endswith((".", "!", "?", "```")) else "."
                turns.append(message("user", f"{request.rstrip()}{stop} Save it as {path}."))
                if mode == "plan":
                    answer = f"Here's the plan:\n1. Create {path}.\n2. Write `{name}` in it, as you asked.\n3. {SWITCH}"
                else:
                    result = call("write_file", {"path": path, "content": code})
                    answer = f"I created {path} with `{name}`." if result.startswith("I saved") else f"Okay, I didn't create {path}."
            elif kind == "save":
                turns += [message("user", request), message("assistant", fence),
                          message("user", rng.choice([f"save it as {path}", f"Save this to {path}.", f"write that to {path}",
                                                      f"put it in {path}"]))]
                if mode == "plan":
                    answer = f"Plan mode is on, so I won't save files. {SWITCH}"
                else:
                    result = call("write_file", {"path": path, "content": code})
                    answer = f"Saved {path}." if result.startswith("I saved") else "Okay, I left the project unchanged."
            elif kind == "fix":
                _, fname, _ = files[target]
                buggy, wrong, right = planted
                turns.append(message("user", rng.choice([f"Fix the bug in {fname} in {target}.", f"fix {target}",
                                                         f"`{fname}` in {target} gives wrong results. Can you fix it?"])))
                call("read_file", {"path": target})
                if mode == "plan":
                    answer = f"Here's the plan:\n1. Open {target}.\n2. In `{fname}`, change `{wrong}` to `{right}`.\n3. {SWITCH}"
                else:
                    result = call("edit_file", {"path": target, "old": wrong, "new": right})
                    answer = (f"Fixed `{fname}` in {target}: `{wrong}` is now `{right}`." if result.startswith("I saved")
                              else f"Okay, I left {target} as it was. The fix would change `{wrong}` to `{right}`.")
            elif kind == "compile":
                command = f"python -m py_compile {target}"  # compiles the file without running it
                turns.append(message("user", rng.choice([f"Check that {target} compiles.", f"does {target} have syntax errors?"])))
                if mode == "plan":
                    answer = f"Plan mode is on, so I won't run commands. To check it, run `{command}`."
                else:
                    result = call("run_command", {"command": command})
                    answer = (f"{target} compiles without errors." if result.startswith("Exit code 0")
                              else f"It didn't compile:\n{result.split(chr(10), 1)[-1]}" if result.startswith("Exit code")
                              else f"Okay, I didn't run it. You can check it yourself with `{command}`.")
            else:
                where = rng.choice(["on my desktop", r"in C:\Users\me\Desktop", "in my Documents folder", r"to D:\projects"])
                ask = rng.choice([f"can you save this file {where}", f"save it {where}", f"put this {where}"])
                turns += [message("user", request), message("assistant", fence), message("user", ask)]
                answer = (f"I can only change files inside the project folder I was started in. Start CodeSeed in that "
                          f"folder, or give me a path inside this project, such as {name.lower()}{EXTENSIONS[lang]}.")
            out.append(conversation(f"edit-{kind}", *turns, message("assistant", answer), system=chat.system(True, mode)))
    return out


def with_modes(conversations, rng):
    """The edit tools' system prompt in a random mode, for conversations that use none of the edit tools."""
    for c in conversations:
        c["messages"][0] = message("system", chat.system(True, rng.choices(list(MODE_WEIGHTS), list(MODE_WEIGHTS.values()))[0]))
    return conversations


# Standard library APIs that people ask about, for search_docs traces
APIS = """json.dumps json.loads os.path.join os.listdir os.makedirs pathlib.Path.glob pathlib.Path.read_text
re.sub re.findall re.compile datetime.datetime.strptime datetime.timedelta collections.Counter collections.defaultdict
collections.deque itertools.groupby itertools.chain itertools.combinations functools.lru_cache functools.reduce
subprocess.run csv.reader csv.DictWriter argparse.ArgumentParser logging.basicConfig random.choice random.shuffle
statistics.mean math.isclose heapq.heappush bisect.bisect_left shutil.copy tempfile.TemporaryDirectory
urllib.parse.urlparse sqlite3.connect string.Template textwrap.wrap time.perf_counter zipfile.ZipFile
dataclasses.dataclass enum.Enum typing.NamedTuple contextlib.contextmanager threading.Thread
concurrent.futures.ThreadPoolExecutor asyncio.run hashlib.sha256 base64.b64encode uuid.uuid4 secrets.token_hex""".split()


def docs_conversations(rng, limit):
    """search_docs traces with real examples from the Python docs, or none when the docs can't be read."""
    tools = chat.Tools(None, docs_allowed=lambda: True)
    out = []
    for api in rng.sample(APIS, min(limit, len(APIS))):
        query = api.rsplit(".", 1)[-1] if rng.random() < 0.3 else api
        result = tools.run("search_docs", {"query": api, "language": "Python"})
        refs, tools.sources = tools.sources, []
        module, _, function = api.rpartition(".")
        # research.py can find a page about something else; only an example of this API teaches the answer.
        if not refs or module.split(".")[0] not in refs[0].url + refs[0].code or function not in refs[0].code:
            continue
        request = rng.choice([f"How do I use {query} in Python?", f"Show me an example of {api}.",
                              f"what does {api} do", f"Can you look up {api} in the docs?"])
        answer = f"Here's an example from the Python documentation ({refs[0].url}):\n```python\n{refs[0].code.strip()}\n```"
        out.append(conversation("docs", message("user", request),
                                message("assistant", chat.tool_call("search_docs", {"query": api, "language": "Python"})),
                                message("tool", result), message("assistant", answer)))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True, help="the training notebook's data/ folder, with tune3 and rag3")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--base", default=BASE, help="the base model's name, for the identity answers")
    p.add_argument("--pairs", type=int, default=60000, help="code requests from tune3")
    p.add_argument("--rag", type=int, default=25000, help="requests with references from rag3")
    p.add_argument("--projects", type=int, default=4000, help="projects for tool-use traces")
    p.add_argument("--docs", type=int, default=60, help="Python APIs to look up for search_docs traces")
    p.add_argument("--english-copies", type=int, default=2)
    p.add_argument("--edits", type=int, default=0, help="projects for edit-tool traces, for a model that writes files")
    args = p.parse_args()
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    rng = random.Random(13)
    tok = Tokenizer.from_file(str(args.data / "bpe.json"))
    tree = hf_hub_download("OpenAssistant/oasst2", "2023-11-05_oasst2_ready.trees.jsonl.gz", repo_type="dataset")
    english = english_conversations(tree)
    code = code_conversations(args.data, tok, rng, args.pairs, args.rag)
    pairs = [(c["messages"][1]["content"], re.sub(r"^```\w*\n|\n```$", "", c["messages"][2]["content"]))
             for c in code if c["kind"] == "code"]
    tools = tool_conversations(pairs, rng, args.projects)
    docs = docs_conversations(rng, args.docs)
    train = english * args.english_copies + code + tools + docs + identity_conversations(rng, args.base)
    edits = edit_conversations(pairs, rng, args.edits) if args.edits else []
    if edits:
        train = with_modes([json.loads(json.dumps(c)) for c in train], rng) + edits  # copies: english repeats
    # Held out: tune3's and rag3's own held-out rows, and every 100th English and tool conversation
    val = code_conversations(args.data, tok, random.Random(14), 600, 400, suffix="-val")
    val += english[::100] + tools[::100] + docs[::10]
    if edits:
        val = with_modes(val, random.Random(15)) + edits[::100]
    # Without the system prompt, whose mode is random, so a held-out conversation is found in any mode
    held = {json.dumps(c["messages"][1:]) for c in val}
    train = [c for c in train if json.dumps(c["messages"][1:]) not in held]
    rng.shuffle(train)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("val", val), ("train", train)):  # train.jsonl last: its summary marks a finished build
        with open(args.out / f"{name}.jsonl", "w", encoding="utf8") as f:
            f.writelines(json.dumps(c) + "\n" for c in rows)
    summary = dict(base=args.base, train=Counter(c["kind"] for c in train), val=Counter(c["kind"] for c in val),
                   english_trees=len(english))
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf8")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
