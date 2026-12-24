"""Terminal styling. Piped output stays plain so it can be saved or compared."""

import keyword
import re
import shutil
import sys
import textwrap
import threading
import time
from contextlib import contextmanager
from functools import lru_cache

from wcwidth import wcswidth

from .workspace import visible

ICON = "🍃"
PROMPT = f"\n{ICON} › "
LOGO = """\
┏━╸┏━┓╺┳┓┏━╸┏━┓┏━╸┏━╸╺┳┓
┃  ┃ ┃ ┃┃┣╸ ┗━┓┣╸ ┣╸  ┃┃
┗━╸┗━┛╺┻┛┗━╸┗━┛┗━╸┗━╸╺┻┛"""
# Named colors follow the user's own terminal theme, light or dark.
STYLES = {
    "leaf": "ansigreen bold",
    "dim": "ansibrightblack",
    "error": "ansired bold",
    "add": "ansigreen",
    "remove": "ansired",
    "hunk": "ansicyan",
    "comment": "ansibrightblack italic",
    "string": "ansigreen",
    "name": "ansiblue bold",
    "keyword": "ansimagenta",
    "number": "ansicyan",
    "bottom-toolbar": "noreverse ansibrightblack",
}
_C = "break case const continue default do else enum for if return static struct switch void while"
_JS = "async await catch class export extends false finally function import let new null of super this throw true try typeof var yield"
KEYWORDS = {
    "Python": " ".join(keyword.kwlist),
    "JavaScript": f"{_C} {_JS}",
    "TypeScript": f"{_C} {_JS} as implements interface private public readonly type",
    "Java": f"{_C} boolean catch class extends final finally import int new null package private public this throw throws true false try",
    "C": f"{_C} char double extern float goto int long sizeof typedef union unsigned NULL",
    "C++": f"{_C} auto bool char class double int namespace new nullptr private public template this throw true false try using virtual",
    "C#": f"{_C} bool class foreach int namespace new null private public string this throw true false try using var",
    "Go": "break case chan const continue default defer else for func go if import interface map nil package range return select struct switch type var",
    "Rust": "as break const continue else enum false fn for if impl in let loop match mod mut pub return self Self struct trait true use where while",
    "PHP": f"{_C} {_JS} array echo elseif foreach public private",
    "Shell": "case do done elif else esac export fi for function if in local return then until while",
}
_CHAR_QUOTES = {"C", "C++", "C#", "Java", "Go", "Rust"}
_DEFINES = {"Python": "def class", "Go": "func type", "Rust": "fn struct enum trait"}
_STRING = r"\"(?:\\.|[^\"\\\n])*\"?|'(?:\\.|[^'\\\n])*'?"
_PY_STRING = r"\b[rRbBfFuU]{1,2}(?=['\"])|\"\"\"[\s\S]*?(?:\"\"\"|\Z)|'''[\s\S]*?(?:'''|\Z)|" + _STRING


@lru_cache
def pattern(language):
    c_comment = r"//[^\n]*|/\*[\s\S]*?(?:\*/|\Z)"
    # In shell, # starts a comment only at the start of a word, so ${#name} and $# are code.
    comment = {"Python": "#[^\n]*", "Shell": r"(?<!\S)#[^\n]*", "PHP": "#[^\n]*|" + c_comment}.get(
        language, c_comment
    )
    string = _PY_STRING if language == "Python" else _STRING + r"|`[^`]*`?"
    if language in _CHAR_QUOTES:
        # Here ' quotes one character, so a Rust lifetime such as 'a is not a string.
        string = string.replace(r"'(?:\\.|[^'\\\n])*'?", r"'(?:\\.[^'\n]{0,8}|[^'\\\n])'")
    names = "|".join(rf"(?<=\b{w} )\w+" for w in _DEFINES.get(language, "class function struct").split())
    words = "|".join(map(re.escape, KEYWORDS[language].split()))
    return re.compile(
        rf"(?P<comment>{comment})|(?P<string>{string})|(?P<name>{names})"
        rf"|(?P<keyword>\b(?:{words})\b)|(?P<number>\b\d[\w.]*)"
    )


def terminal():
    """Return a styled output, or None when text should stay plain."""
    if not sys.stdout.isatty():
        return None
    from prompt_toolkit.output import create_output

    try:
        return create_output()
    except Exception:
        # Windows reports NUL as a terminal, but it has no console to style.
        return None


def paint(*parts):
    """Print one line or block from (style, text) pairs."""
    parts = [(style, visible(str(text))) for style, text in parts]
    output = terminal()
    if output is None:
        print("".join(text for _, text in parts))
        return
    from prompt_toolkit import print_formatted_text
    from prompt_toolkit.formatted_text import FormattedText
    from prompt_toolkit.styles import Style

    print_formatted_text(
        FormattedText([(style and "class:" + style, text) for style, text in parts]),
        style=Style.from_dict(STYLES),
        output=output,
    )


def say(text, mark="", style="leaf"):
    """Print a message. The mark is decoration and only appears in a terminal."""
    if mark and terminal():
        # Wrap the first paragraph at word boundaries. Code after it keeps its lines.
        head, sep, rest = str(text).partition("\n")
        pad = " " * (wcswidth(mark) + 1)
        width = shutil.get_terminal_size().columns - 1
        head = textwrap.fill(
            head, width, initial_indent=pad, subsequent_indent=pad, break_long_words=False, break_on_hyphens=False
        )[len(pad) :]
        paint((style, mark + " "), ("", head + sep + rest))
    else:
        paint(("", text))


def code(text, language="Python"):
    parts = []
    end = 0
    for match in pattern(language).finditer(text):
        parts += [("", text[end : match.start()]), (match.lastgroup, match[0])]
        end = match.end()
    return [*parts, ("", text[end:])]


def numbered(parts, number):
    out = [("dim", f"{number:4}  ")]
    for style, text in parts:
        for i, piece in enumerate(text.split("\n")):
            if i:
                number += 1
                out.append(("dim", f"\n{number:4}  "))
            out.append((style, piece))
    return out


def diff(text):
    parts = []
    for i, line in enumerate(text.splitlines(keepends=True)):
        # Only the first two lines are headers. A removed "-- note" also starts with "---".
        style = "dim" if i < 2 else {"+": "add", "-": "remove", "@": "hunk"}.get(line[0], "")
        parts.append((style, line))
    return parts


def commands(text):
    """Highlight the left column of a two-column help text."""
    parts = []
    for line in text.splitlines(keepends=True):
        row = re.match(r"  \S+(?: \S+)*(?=  )", line)
        end = row.end() if row else 0
        parts += [("leaf", line[:end]), ("", line[end:])]
    return parts


def banner(version, mode, root, model):
    if terminal() is None:
        say(f"{ICON} CodeSeed v{version}  /  {mode}\nModel: {model}\nProject: {root}\nTry /help for commands.")
        return
    print()
    for i, line in enumerate(LOGO.splitlines()):
        paint(("leaf", f"  {ICON if i == 1 else '  '}  {line}"))
    paint(("dim", f"\n  CodeSeed  ·  {mode}  ·  v{version}"))
    paint(("dim", "  Model    "), ("", model), ("dim", "  ·  /model to change"))
    paint(("dim", "  Project  "), ("", root))
    paint(("dim", "  Start    "), ("", "Describe some code, or try "), ("leaf", "/examples"))


@contextmanager
def working(label):
    """Show a growing leaf while the model is busy."""
    output = terminal()
    if output is None:
        yield
        return
    done = threading.Event()
    start = time.monotonic()

    def clear():
        output.write_raw("\r")
        output.erase_end_of_line()

    def spin():
        frame = 0
        while not done.wait(0.25):
            clear()
            output.write(f"{'🌱🌿🍃'[frame // 2 % 3]} {label} {time.monotonic() - start:.0f}s  ·  Ctrl+C to stop")
            output.flush()
            frame += 1

    thread = threading.Thread(target=spin, daemon=True)
    thread.start()
    try:
        yield
    finally:
        done.set()
        thread.join()
        clear()
        output.flush()
