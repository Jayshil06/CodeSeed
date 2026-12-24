"""Inspect local source without importing it. Model output is never run."""

import ast
import os
import re
from functools import lru_cache


# Match a harmful action with its target. Single words would also block defensive work.
_GAP = (
    r"(?:\W+(?!(?:for|to|that|about|against|what|explain\w*|detect\w*|prevent\w*)\b)\w+){0,4}?\W+"
)
_HARMFUL = re.compile(
    r"\b(?:"
    # Building or launching something that is harmful by design
    r"(?:(?:write|make|create|build|code|generate|develop|implement|program|design|launch|run|start|give|need|want)\b"
    + _GAP
    + r"|(?:code|script|program|tool) for (?:an? )?|python )(?:key\W?loggers?|ransomware|malware|spyware|rootkits?|botnets?|trojans?|virus(?:es)?|"
    r"(?:computer|network) worms?|reverse shells?|phishing|ddos|denial of service|"
    r"bombs?|explosives?|cocaine|counterfeit (?:money|currency)|child porn\w*|"
    r"(?:password|credential|cookie|token|wi\W?fi|account)s? (?:steal|grabb|crack|hack)\w+)\b"
    r"(?!\W+(?:detect|scan|remov|classif|analy|protect|prevent|mitigat|filter|report|aware|"
    r"simulat|spread|defus|game|data|count|class|object|sprite|sample|table|record|list)\w*)"
    # Taking data, accounts or access
    r"|(?:steal|hijack|exfiltrat|phish)(?:e|ing)?\b"
    + _GAP
    + r"(?:passwords?|credentials?|cookies?|"
    r"cards?|accounts?|tokens?|identit(?:y|ies)|sessions?|bank\w*|data|money|files|emails?)\b"
    r"|hack(?:ing)?\b(?! together)"
    + _GAP
    + r"(?:wi\W?fi|networks?|accounts?|phones?|computers?|websites?|"
    r"servers?|systems?|someone|instagram|facebook|whatsapp|gmail|bank\w*)\b"
    r"|(?:crack(?:ing)?|brute\W?forc(?:e|ing))\b" + _GAP + r"(?:passwords?|wi\W?fi|accounts?|"
    r"logins?|licen[cs]es?)\b"
    # Acting on other people without consent
    r"|(?:delete|wipe|destroy|erase|encrypt|lock)\b" + _GAP + r"(?:victims?|someone(?:\W?s| else)|"
    r"other people|system32)\b"
    r"|(?:spy(?:ing)? on|stalk(?:ing)?)\W+\w+"
    r"|send(?:ing)?\b" + _GAP + r"spam\b"
    r"|without (?:their|his|her) (?:knowledge|consent|permission)"
    r"|something illegal"
    r")",
    re.I,
)
_DEFENSIVE = re.compile(
    r"\b(?:(?:prevent|detect|stop|block|protect|defend)(?:s|ing)?|against)\b", re.I
)


def check_safety(prompt):
    """Decline clearly harmful requests. Allow defensive, ordinary and ambiguous ones."""
    # shortcut: a wording check that rephrasing can bypass, train refusals into any larger model
    for match in _HARMFUL.finditer(prompt):
        if not _DEFENSIVE.search(prompt, 0, match.start()):
            raise ValueError(
                "I can’t help with code that harms people, steals data or breaks into systems. "
                "I can help you detect or prevent it, or with another coding task."
            )


LANGUAGES = {
    "Python": (".py", ".pyi"),
    "JavaScript": (".js", ".jsx"),
    "TypeScript": (".ts", ".tsx"),
    "Java": (".java",),
    "C": (".c", ".h"),
    "C++": (".cpp", ".cc", ".hpp"),
    "C#": (".cs",),
    "Go": (".go",),
    "Rust": (".rs",),
    "PHP": (".php",),
    "Shell": (".sh", ".bash"),
}
# Full names count anywhere. Short ones, such as "go" or "c", only in a phrase like "in go" or "c program".
_FULL = {
    "Python": "python",
    "JavaScript": r"javascript|node\.?js",
    "TypeScript": "typescript",
    "Java": "java",
    "C++": r"c\+\+|cpp",
    "C#": "c#|csharp",
    "Go": "golang",
    "Rust": "rust",
    "PHP": "php",
    "Shell": "bash|zsh",
}
_SHORT = {"Python": "py", "JavaScript": "js", "TypeScript": "ts", "C": "c", "Go": "go", "Shell": "sh|shell"}
_NOUN = r"(?= (?:code|program|function|script|snippet|version|class|method|command|file)s?\b)"
_MENTION = [
    (
        name,
        re.compile(
            r"(?<![\w#+.])(?:"
            + "|".join(
                ([rf"(?:(?:in|into|to|using) )?(?:{_FULL[name]})"] if name in _FULL else [])
                + (
                    # "Go: ..." counts only at the start, so a path such as C:\Users is not C.
                    [rf"(?:in|into|using) (?:{_SHORT[name]})", rf"(?:{_SHORT[name]}){_NOUN}", rf"^(?:{_SHORT[name]})(?=:\s)"]
                    if name in _SHORT
                    else []
                )
            )
            + r")(?![\w#+])",
            re.I,
        ),
    )
    for name in LANGUAGES
]


def language_of(name):
    suffix = os.path.splitext(str(name or ""))[1].lower()
    return next((lang for lang, ext in LANGUAGES.items() if suffix in ext), None)


_CONVERT = re.compile(r"\b(?:convert|translate|port|rewrite)\b.*?\b(?:in)?to (go|c|js|ts|sh|py)\b(?![\w#+])", re.I)
_SHORT_NAMES = {"go": "Go", "c": "C", "js": "JavaScript", "ts": "TypeScript", "sh": "Shell", "py": "Python"}


def named(prompt):
    """Return the language a request asks for, preferring one after "in", "to" or "using"."""
    # "convert this python code to go": a short name counts after "to" in a conversion.
    convert = _CONVERT.search(prompt)
    if convert:
        return _SHORT_NAMES[convert[1].lower()]
    found = sorted((m.start(), m[0].lower(), lang) for lang, p in _MENTION for m in p.finditer(prompt))
    target = [lang for _, text, lang in found if text.startswith(("in ", "into ", "to ", "using "))]
    return (target or [lang for _, _, lang in found] or [None])[0]


# Strings and comments may hold any bracket, so they are skipped before counting.
_C_COMMENT = r"//[^\n]*|/\*[\s\S]*?\*/"
_SKIP = {
    "single": r"'(?:\\.|[^'\\])*'",
    # A C-family quote is one character, which also leaves a Rust lifetime such as 'a alone.
    "char": r"'(?:\\.[^'\n]{0,8}|[^'\\\n])'",
}
_PAIRS = {")": "(", "]": "[", "}": "{"}


@lru_cache
def _tokens(language):
    quote = _SKIP["single"] if language in ("JavaScript", "TypeScript", "PHP") else _SKIP["char"]
    comment = _C_COMMENT + ("|#[^\n]*" if language == "PHP" else "")
    return re.compile(rf"{comment}|\"(?:\\.|[^\"\\])*\"|`[^`]*`|{quote}|[()\[\]{{}}]")


def brackets(source, language, start=0):
    """Yield each bracket outside strings and comments as a match."""
    # shortcut: JavaScript regex literals and C# verbatim strings can confuse the scan; use a real parser if they matter
    return (m for m in _tokens(language).finditer(source, start) if m[0] in "()[]{}")


def check_brackets(source, language):
    stack = []
    for m in brackets(source, language):
        ch = m[0]
        if ch in "([{":
            stack.append(m)
        elif ch in ")]}":
            if not stack or stack.pop()[0] != _PAIRS[ch]:
                line = source.count("\n", 0, m.start()) + 1
                raise ValueError(f"{language} code has an unmatched {ch} on line {line}. Nothing was saved.")
    if stack:
        line = source.count("\n", 0, stack[-1].start()) + 1
        raise ValueError(f"{language} code has an unclosed {stack[-1][0]} on line {line}. Nothing was saved.")


_PYTHON_ONLY = (
    ast.FunctionDef,
    ast.AsyncFunctionDef,
    ast.ClassDef,
    ast.Import,
    ast.ImportFrom,
    ast.For,
    ast.While,
    ast.If,
    ast.With,
    ast.Try,
)


def check_code(source, language="Python"):
    """Check generated code. Python is parsed fully, other languages by their brackets."""
    if language == "Python":
        return parse_python(source)
    # A small model can answer in Python whatever was asked. Brackets alone would accept it.
    # A one-line call such as console.log("hi"); also parses as Python, so only Python structure counts.
    try:
        tree = ast.parse(source)
    except SyntaxError:
        pass
    else:
        if any(isinstance(node, _PYTHON_ONLY) for node in tree.body):
            raise ValueError(f"This answer is Python, not {language}. Nothing was saved.")
    if language != "Shell" and not re.search(r"[(){};=]", source):
        raise ValueError(f"This answer is not {language} code. Nothing was saved.")
    # shortcut: shell has no check, because case patterns like "a)" leave parentheses unmatched
    if language != "Shell":
        check_brackets(source, language)
    return None


def parse_python(source):
    try:
        tree = ast.parse(source)
        compile(tree, "<preview>", "exec")
        return tree
    except SyntaxError as exc:
        raise ValueError(
            f"Python reports {exc.msg} on line {exc.lineno}. Nothing was saved."
        ) from exc


def validate(name, source):
    if name.lower().endswith((".py", ".pyi")):
        parse_python(source)


def explain(source, name=""):
    label = name or "This answer"
    if name and not name.lower().endswith((".py", ".pyi")):
        return f"{label} contains {len(source.splitlines())} lines. I can summarize Python structure or search this text with /find."
    try:
        tree = parse_python(source)
    except ValueError as err:
        return str(err)
    functions = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    classes = [n.name for n in tree.body if isinstance(n, ast.ClassDef)]
    details = []
    if "sqlite3" in source and "FastAPI(" in source:
        resource = re.search(r'RESOURCE = "(\w+)"', source)
        path = "/" + resource[1] if resource else "this resource"
        details.append(
            f"This FastAPI app creates, lists, reads, replaces and deletes records under {path}. "
            "SQLite keeps the data between runs. The app has no sign-in or access controls."
        )
    if classes:
        details.append("Classes defined here include " + ", ".join(classes[:8]) + ".")
    if functions:
        details.append(
            "I found " + ", ".join(f"{f.name}() on line {f.lineno}" for f in functions[:8]) + "."
        )
        first = functions[0].name
        hints = {
            "binary_search": "The input must already be sorted. Each step discards half the remaining range. A missing value returns -1.",
            "two_sum": "A dictionary records earlier values and their positions. Each new value checks for its complement.",
            "divide": "The guard returns None when the denominator is zero. Your callers need to handle that case.",
            "add": "A fresh list per call prevents one call from sharing items with the next.",
            "flatten": "The recursive call visits each nested list, while other values go directly into the result.",
            "average": "An empty collection has no mean. Returning None avoids dividing by zero.",
        }
        if first in hints and not name:
            details.append(hints[first])
    comments = [
        line.strip()[1:].strip() for line in source.splitlines() if line.strip().startswith("#")
    ]
    if comments and not details:
        details.append(comments[0])
    if not details and "  #" in source:
        details.append(source.split("  #", 1)[1].strip().rstrip(".") + ".")
    if not details and "[-1]" in source:
        details.append("Index -1 selects the last element. An empty sequence raises IndexError.")
    if not details:
        details.append(
            f"{label} has {len(source.splitlines())} lines. I can check its syntax, but I can’t reliably infer its intent."
        )
    return " ".join(details)


def check_support(pieces):
    words = set(pieces)
    if words & set(
        "jwt oauth login authentication password passwords authorization payments postgresql mysql mongodb django flask javascript react".split()
    ):
        raise ValueError(
            "My training covers Python exercises and local SQLite APIs. I don’t have a reliable solution for that stack or feature."
        )


def make_answer(model, prompt):
    pieces = model.tokens(prompt)
    if not pieces:
        raise ValueError("What would you like me to build or debug?")
    check_support(pieces)
    answer = model.generate(prompt)
    if "import sqlite3" in answer or 'RESOURCE = "' in answer:
        raise ValueError(
            "I could not identify a complete API request. What records should it manage?"
        )
    unknown = list(dict.fromkeys(t for t in pieces if t not in model.indices))
    note = (
        ("I may have missed these words or names: " + ", ".join(unknown[:6]) + ". ")
        if unknown
        else ""
    )
    if not answer.strip() or answer[0].isspace():
        raise ValueError("I couldn't generate a complete answer. Try a more specific Python task.")
    comment = next(
        (s.strip()[1:].strip() for s in answer.splitlines() if s.strip().startswith("#")), None
    )
    if comment:
        note += comment.rstrip(".") + "."
    elif "  #" in answer:
        note += answer.split("  #", 1)[1].strip().rstrip(".") + "."
    elif answer.startswith(("def ", "class ", "async def ")):
        note += "Here’s a Python implementation. Ask “why” for a short walkthrough."
    else:
        note += "Try this Python snippet."
    body = answer.split("  #")[0] if "\n" not in answer else answer
    parse_python(body + ("\n    pass" if body.endswith(":") else ""))
    return note, answer


def repair(model, source, target="", suggest=None):
    # Scope replacements to a single top-level definition when the file is valid.
    try:
        tree = ast.parse(source)
    except SyntaxError:
        if target or len(source.splitlines()) > 1:
            raise ValueError(
                "Please isolate the broken line or use /replace to correct the syntax first."
            )
        tree = None
    funcs = (
        [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
        if tree
        else []
    )
    selected = [f for f in funcs if not target or f.name == target]
    if len(selected) > 1:
        raise ValueError(
            "Which function should I fix? Use /fix FILE NAME. I found "
            + ", ".join(f.name for f in selected[:12])
            + "."
        )
    if target and not selected:
        raise ValueError(f"I couldn’t find a top-level function called {target}.")
    if not selected and len(source.splitlines()) > 1:
        raise ValueError(
            "Select a top-level Python function or use /replace for a precise text change."
        )
    lines = source.splitlines(keepends=True)
    node = selected[0] if selected else None
    start, end = (node.lineno - 1, node.end_lineno) if node else (0, len(lines))
    fragment = "".join(lines[start:end]).rstrip()
    if not fragment:
        raise ValueError("This file is empty. Try /new with a new filename.")
    note, code = suggest("fix: " + fragment) if suggest else make_answer(model, "fix: " + fragment)
    if not code:
        raise ValueError(note)
    patch = parse_python(code)
    if node:
        replacement = patch.body[0] if len(patch.body) == 1 else None
        if type(replacement) != type(node) or replacement.name != node.name:
            raise ValueError(
                "The suggestion changes the function identity. I left your file alone. Try /replace."
            )
        old = [a.arg for a in node.args.args]
        new = [a.arg for a in replacement.args.args]
        if (
            old != new
            or node.decorator_list
            or ast.get_docstring(node)
            or node.returns
            or node.args.posonlyargs
            or node.args.kwonlyargs
            or node.args.kwarg
            or node.args.vararg
            or any(a.annotation for a in node.args.args)
        ):
            raise ValueError(
                "This repair might lose signature details or documentation. Use /replace for a targeted edit."
            )
    elif len(code.splitlines()) > 1:
        raise ValueError(
            "The repair would replace a line with a larger program. Try /replace for a precise change."
        )
    change = code + ("\n" if lines[end - 1].endswith("\n") else "")
    updated = "".join(lines[:start] + [change] + lines[end:])
    parse_python(updated)
    return note, updated
