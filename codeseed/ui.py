"""Terminal styling. Piped output stays plain so it can be saved or compared."""

import keyword
import re
import sys
import threading
import time
from contextlib import contextmanager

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
PYTHON = re.compile(
    r"(?P<comment>#[^\n]*)"
    r"|(?P<string>\b[rRbBfFuU]{1,2}(?=['\"])|\"\"\"[\s\S]*?(?:\"\"\"|\Z)|'''[\s\S]*?(?:'''|\Z)"
    r"|\"(?:\\.|[^\"\\\n])*\"?|'(?:\\.|[^'\\\n])*'?)"
    r"|(?P<name>(?<=\bdef )\w+|(?<=\bclass )\w+)"
    rf"|(?P<keyword>\b(?:{'|'.join(keyword.kwlist)})\b)"
    r"|(?P<number>\b\d[\w.]*)"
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
        paint((style, mark + " "), ("", text))
    else:
        paint(("", text))


def python(text):
    parts = []
    end = 0
    for match in PYTHON.finditer(text):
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


def banner(version, mode, root):
    if terminal() is None:
        say(f"{ICON} CodeSeed {version}  /  {mode}\nProject: {root}\nTry /help for commands.")
        return
    print()
    for i, line in enumerate(LOGO.splitlines()):
        paint(("leaf", f"  {ICON if i == 1 else '  '}  {line}"))
    paint(("dim", f"\n  {mode}  ·  v{version}"))
    paint(("dim", "  Project  "), ("", root))
    paint(("dim", "  Start    "), ("", "Describe some Python, or try "), ("leaf", "/examples"))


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
            output.write(f"{'🌱🌿🍃'[frame // 2 % 3]} {label} {time.monotonic() - start:.0f}s")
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
