"""Command names, help text, and the natural-language requests that stand for a command."""

import re
from pathlib import Path

from .skills import LANGUAGES, check_safety, language_of
from .workspace import EXTENSIONS

HELP = """Ask for Python code or choose a project command. Other languages are experimental:
/raw shows unchecked drafts in JavaScript, TypeScript, Java, C, C++, C#, Go, Rust, PHP and shell.
Quote paths containing spaces.

Explore
  /files [folder]             List project text files and images
  /find TEXT                  Search up to 300 files
  /read FILE [start end]      Show numbered lines
  /explain [FILE]             Summarize Python structure or the last result
  /docs NAME                  Search local Python documentation
  /sources                    Show the sources behind the last answer

Create and edit
  /new FILE PROMPT            Generate a new file in its extension's language
  /fix FILE [function]        Propose a focused repair
  /save FILE                  Save the last answer in a new file
  /append FILE [PROMPT]       Append the last answer, or new code for PROMPT
  /replace FILE "old" "new"   Change one unique piece of text
  /undo                       Reverse the last write in this session
  /raw PROMPT                 Decode with the Transformer alone

Session
  /model [NAME]               Choose the model, such as /model 1.1
  /settings [NAME VALUE]      Change the model, research and update checks
  /clear                      Start a new conversation with CodeSeed 1.3
  /mode [manual|auto|plan]    How I change files and run commands
  /context                    Show how much of the conversation's context is used
  /compact [focus]            Summarize the conversation to free context
  /examples                   Show requests to try
  /help                       Show this help
  /quit                       Close the session

Keys
  Tab                         Complete a command or file name
  Shift+Tab                   Switch between Manual, Auto and Plan mode
  Up and Down                 Recall requests from this session
  Ctrl+J or Alt+Enter         Start a new line in the request
  Alt+V                       Attach a copied image, then Enter to read it
  Ctrl+V                      Paste editable text at the cursor
  Ctrl+C                      Stop the current task or clear the line, twice to quit
  Ctrl+D                      Close the session
  Ctrl+L                      Clear the screen

In Manual mode I show each diff and ask before writing, and I ask before running any command."""
COMMANDS = dict(re.findall(r"^  (/\w+).*?  +(\S.*)$", HELP, re.M))
EXAMPLES = """Try a request like one of these.
  /raw implement binary search
  build a student CRUD API with name, email and grade
  add phone and age
  sum the squares of unique even numbers
  explain json.dumps
  make a full api of app user
  implement binary search
  /raw reverse a string in Rust
  create search.py with binary search
  /new main.py build a REST API for products
  /read main.py 1 30
  extract text from images/error.png
  /fix maths.py divide
  /replace notes.md "draft" "ready"
  /explain main.py"""
# Commands whose FILE names an existing file, so the editor completes project file names after them.
EXISTING_FILE_COMMANDS = ("/read", "/explain", "/fix", "/append", "/replace")


_CODE = "|".join(ext[1:] for exts in LANGUAGES.values() for ext in exts)
ALIASES = [
    (r"(?:please )?(?:save|write) (?:it|this|the code) (?:to|in|as) (.+)", r"/save \1"),
    (r"(?:please )?(?:read|open|show) (?:the file )?@?(.+\.\w+)", r"/read \1"),
    (r"(?:please )?explain (?:the (?:code|file) (?:in )?)?@?(.+\.\w+)", r"/explain \1"),
    (r"(?:please )?(?:fix|debug) @?([\w./-]+\.py)(?: (\w+))?", r"/fix \1 \2"),
    (
        r"(?:please )?(?:fix|debug) (?:the )?(\w+)(?: function)? in @?([\w./-]+\.py)",
        r"/fix \2 \1",
    ),
    (rf"(?:please )?(?:create|write|make) ([\w./-]+\.(?:{_CODE})) (?:with|for|to) (.+)", r"/new \1 \2"),
    (rf"(.+?) and save (?:it )?(?:as|in|to) ([\w./-]+\.(?:{_CODE}))", r"/new \2 \1"),
    # "edit notes.txt and add a sum function", "add a sum function to notes.txt"
    (
        r'(?:please )?(?:edit|update|change|modify|open) (?P<file>"[^"]+"|[^\s"]+\.\w+)(?: file)?,? (?:and )?'
        r"(?:add|append|insert|put|write) (?P<what>.+?)(?: (?:there|here|to it|in it|into it|at the end))?\.?",
        r"/append \g<file> \g<what>",
    ),
    (
        r'(?:please )?(?:add|append|insert|put) (?P<what>.+?) (?:to|into|in|at the end of) (?P<file>"[^"]+"|[^\s"]+\.\w+)',
        r"/append \g<file> \g<what>",
    ),
    # A bare "in FILE" names a file only for .py names or paths. "A web server in node.js" names a framework.
    (rf"(.+?) in ((?:[\w.-]+/)+[\w.-]+\.(?:{_CODE})|[\w./-]+\.py)", r"/new \2 \1"),
]
# An edit request appends a new definition. Other edits, such as "add error handling", change existing code.
_DEFINITION = re.compile(
    r"\b(?:functions?|class(?:es)?|methods?|tests?|snippets?|helpers?|endpoints?|routes?|structs?|enums?|interfaces?)\b",
    re.I,
)


def translate(line, focus=""):
    """Rewrite a request that stands for a command, such as "save it as a.py", as that command."""
    low = line.lower().rstrip("?.!")
    if low in ("fix it", "fix this", "debug it") and focus:
        line = f'/fix "{focus}"'
    if low in ("list files", "show files", "show me the files"):
        line = "/files"
    if not line.startswith("/"):
        # Check the whole request first: an alias below keeps only part of it.
        check_safety(line)
        for pattern, replace in ALIASES:
            match = re.fullmatch(pattern, line, re.I)
            if match:
                target = (match.groupdict().get("file") or match[1]).strip('"')
                suffix = Path(target).suffix.lower()
                if replace.startswith(("/explain ", "/read ", "/append ")) and suffix not in EXTENSIONS:
                    continue
                if replace.startswith("/append ") and not (
                    _DEFINITION.search(match["what"])
                    and (language_of(target) or suffix in (".txt", ".md"))
                ):
                    continue
                line = match.expand(replace).strip()
                break
    return line
