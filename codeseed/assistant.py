"""Local terminal assistant. Never execute project or generated code."""

import argparse
import difflib
import re
import shlex
import signal
import sys
from itertools import islice
from pathlib import Path

from . import __version__, assets, ui
from .engine import Decoder
from .features import words
from .language import Language
from .ocr import SIGNATURES, extract, recognize
from .program import Program
from .reference import reference
from .skills import LANGUAGES, check_safety, check_support, explain, language_of, named, repair, validate
from .ui import say
from .workspace import EXTENSIONS, Workspace, decode, visible

HELP = """Ask for Python code or choose a project command. Other languages are experimental:
/raw shows unchecked drafts in JavaScript, TypeScript, Java, C, C++, C#, Go, Rust, PHP and shell.
Quote paths containing spaces.

Explore
  /files [folder]             List project text files and images
  /find TEXT                  Search up to 300 files
  /read FILE [start end]      Show numbered lines
  /explain [FILE]             Summarize Python structure or the last result
  /docs NAME                  Search local Python documentation
  /related PROMPT             Inspect related examples and project fixes

Create and edit
  /new FILE PROMPT            Generate a new file in its extension's language
  /fix FILE [function]        Propose a focused repair
  /save FILE                  Save the last answer in a new file
  /append FILE [PROMPT]       Append the last answer, or new code for PROMPT
  /replace FILE "old" "new"   Change one unique piece of text
  /write FILE                 Type replacement text, then /end
  /undo                       Reverse the last write in this session
  /raw PROMPT                 Decode with the Transformer alone

Session
  /model [NAME]               Show or choose the model
  /examples                   Show requests to try
  /help                       Show this help
  /quit                       Close the session

Keys
  Tab                         Complete a command or file name
  Up and Down                 Recall requests from this session
  Ctrl+J or Alt+Enter         Start a new line in the request
  Alt+V                       Attach a copied image, then Enter to read it
  Ctrl+V                      Paste editable text at the cursor
  Ctrl+C                      Stop the current task or clear the line, twice to quit
  Ctrl+D                      Close the session
  Ctrl+L                      Clear the screen

I show the diff and ask before writing. I never execute your project."""
COMMANDS = dict(re.findall(r"^  (/\w+).*?  +(\S.*)$", HELP, re.M))
EXAMPLES = """Try a request like one of these.
  /raw implement binary search
  /related urllib3 retry after header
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


def confirm(diff):
    say("\nHere’s the proposed change.")
    ui.paint(*ui.diff(diff))
    try:
        return input("\nApply this change? [y/N] ").strip().lower() in ("yes", "y")
    except EOFError:
        return False


def unpack(value):
    match = re.fullmatch(r'(?:"([^"]+)"|(\S+))(?:\s+(.*))?', value, re.S)
    if not match:
        raise ValueError("Please provide a project file path. Use double quotes around spaces.")
    return match[1] or match[2], (match[3] or "").strip()


def consent(model, assume=False):
    """Ask before the one-time model download. Anything but yes declines."""
    if assume:
        return True
    note = f"{model} isn't installed yet. It's about 245 MB and runs on your computer. Cloud plans are coming soon."
    if sys.stdout.isatty():
        say(note, ui.ICON)
    else:
        print(note, file=sys.stderr)
    # The question goes to stderr, so an answer redirected to a file holds only the answer.
    print(f"Do you want to install {model} from Hugging Face? [y/N] ", end="", file=sys.stderr, flush=True)
    try:
        reply = input()
    except (EOFError, KeyboardInterrupt):
        print("\nTo install it without being asked, run codeseed --yes.", file=sys.stderr)
        return False
    return reply.strip().lower() in ("y", "yes")


def joined(before, content):
    """The file's text with content added at the end, after a blank line."""
    prefix = decode(before or b"")
    if prefix:
        prefix += "\n" if prefix.endswith("\n") else "\n\n"
    return prefix + content.rstrip() + "\n"


def typed_text(editor=None):
    say("Enter replacement text. Finish with /end on its own line, or /cancel to stop.")
    lines = []
    while True:
        try:
            s = editor.read("  │ ", images=False)[0] if editor else input()
        except EOFError:
            s = "/cancel"
        if s == "/cancel":
            raise ValueError("No changes made.")
        if s == "/end":
            return "\n".join(lines) + "\n"
        lines.append(s)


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
# A question about languages, such as "what is the difference between java and python", is not a request for code.
_QUESTION = re.compile(r"\s*(?:what(?:'s| is| are)|why|compare)\b|.*\bdifference between\b", re.I)


class Session:
    def __init__(self, root, approve=confirm, interactive=True):
        self.ws = Workspace(root)
        self.approve = approve
        self.interactive = interactive
        self.model = None
        self.generator = None
        self.raw_mode = False
        self.language = None
        self.program = None
        self.last_code = ""
        self.ocr_text = None
        self.focus = ""
        self.pending_api = False
        self.editor = None

    def decoder(self):
        if self.model is None:
            self.model = Decoder()
        return self.model

    def neural(self):
        if self.generator is None:
            # An interrupted PyTorch import cannot be retried, so finish it before stopping.
            pressed = []
            previous = signal.signal(signal.SIGINT, lambda *_: pressed.append(True))
            try:
                from .neural import Neural
            finally:
                signal.signal(signal.SIGINT, previous)
            if pressed:
                raise KeyboardInterrupt
            self.generator = Neural()
        return self.generator

    def raw(self, prompt):
        check_safety(prompt)
        with ui.working("Growing raw output"):
            result = self.neural().generate(prompt)
        self.last_code = self.focus = ""
        self.ocr_text = None
        self.pending_api = False
        self.program = None
        if result.text:
            ui.paint(*ui.code(result.text, named(prompt) or "Python"))
        if result.repeated:
            print("The output started repeating itself, so I stopped it.", file=sys.stderr)
        elif not result.ended:
            print("Incomplete generation. No end token before the context limit.", file=sys.stderr)
        elif not result.text:
            print("The model produced an empty response.", file=sys.stderr)
        else:
            self.last_code = result.text

    def choose_model(self, name):
        if name:
            before = assets.selected
            assets.choose(name.strip('"'))
            if assets.selected != before:
                # The next request loads the newly selected model's files.
                self.model = self.generator = self.language = None
            say(f"Using {assets.MODELS[assets.selected][0]}.", "✓")
            return
        for key, (title, *_) in assets.MODELS.items():
            width = max(map(len, assets.MODELS)) + 2
            ui.paint(("leaf", f"{'●' if key == assets.selected else '○'} {key:<{width}}"), ("", title))
        say("Choose one with /model NAME.")

    def save(self, name, text, before):
        validate(name, text)
        result = self.ws.write(name, text, self.approve, before)
        saved = result.startswith("I saved")
        if saved:
            self.focus = name
        say(result, "✓" if saved else "•")

    def show(self, name, span):
        lines = self.ws.read(name).splitlines()
        self.focus = name
        if span and not re.fullmatch(r"\d+\s+\d+", span):
            raise ValueError("Use /read FILE or /read FILE START END.")
        start, end = map(int, span.split()) if span else (1, min(len(lines), 100))
        if not lines:
            say(f"{name} is empty.")
            return
        if not 1 <= start <= end or start > len(lines) or end - start >= 200:
            raise ValueError("Choose up to 200 lines starting within the file.")
        end = min(end, len(lines))
        ui.paint(("leaf", name), ("dim", f"  |  lines {start}-{end} of {len(lines)}"))
        text = "\n".join(lines[start - 1 : end])
        lang = language_of(name)
        parts = ui.code(text, lang) if lang else [("", text)]
        ui.paint(*ui.numbered(parts, start))
        if end < len(lines):
            say(f'Continue with /read "{name}" {end + 1} {min(end + 100, len(lines))}')

    def search(self, term):
        if not term:
            raise ValueError("Use /find followed by a word or phrase.")
        count = 0
        for name in islice(self.ws.files(), 300):
            try:
                lines = self.ws.read(name).splitlines()
            except (ValueError, OSError):
                continue
            for i, line in enumerate(lines, 1):
                if term.casefold() in line.casefold():
                    ui.paint(("leaf", f"{name}:{i}"), ("", f"  {line.strip()[:180]}"))
                    count += 1
                    if count == 30:
                        say("Showing the first 30 matches.")
                        return
        if not count:
            say("I didn’t find that text in the files I checked.")

    def resolve_api(self, prompt, result):
        """Use an independent Transformer prediction for ambiguous resource tags."""
        labels = [(w, p) for w, t, p in result.labels if t == "resource" and p > 0.45]
        if len(labels) == 1:
            return result
        # The older model can hallucinate a familiar entity. Require explicit
        # evidence for its proposal in the original request before accepting it.
        try:
            prediction = self.decoder().generate(prompt)
        except ValueError:
            return None
        match = re.search(r'^RESOURCE = "([a-z_]+)"$', prediction, re.M)
        if not match:
            return None
        name = match[1]
        tokens = words(prompt)
        aliases = self.language.cfg["aliases"].get(name, [])
        if not any(alias in tokens for alias in aliases):
            return None
        revised = self.language.predict("build an API for " + name)
        if revised.intent != "api" or not any(
            w == name and t == "resource" for w, t, _ in revised.labels
        ):
            return None
        revised.labels.extend(entry for entry in result.labels if entry[1] != "resource")
        return revised

    def respond(self, prompt, lang=None):
        check_safety(prompt)
        lang = lang or (None if _QUESTION.match(prompt) else named(prompt)) or "Python"
        if lang != "Python":
            # The intent model and API templates are Python only.
            self.program = None
            self.pending_api = False
            return self.neural().propose(prompt, lang)
        if self.language is None:
            self.language = Language()
        if self.pending_api:
            self.pending_api = False
            if len(prompt.split()) <= 3:
                prompt = "build an API for " + prompt
        result = self.language.predict(prompt, sample=self.interactive)
        if result.intent in (
            "pipeline",
            "docs",
            "talk",
        ) and self.neural().prefers_code(prompt):
            self.program = None
            return self.neural().propose(prompt)
        if result.intent == "talk":
            if result.text and not result.text.startswith(("#", "def ", "@")):
                return result.text, None
        if result.intent == "docs":
            return reference(prompt), None
        if result.intent == "missing":
            self.pending_api = True
            return "What type of record should the API store? You can include the fields too.", None
        if result.intent in ("add", "remove") and self.program:
            changed = self.program.change(result)
            note, code = changed.render()
            self.program = changed
            return note + " This is a revised draft. Existing databases may need a migration.", code
        if result.intent in ("add", "remove"):
            return "Which API should I edit? Describe the API and its fields first.", None
        if result.intent == "api":
            check_support(words(prompt))
            if len(prompt.split()) > 48:
                raise ValueError("Please limit the API description to 48 words.")
            result = self.resolve_api(prompt, result)
            if result is None:
                self.pending_api = True
                return "Which record type do you want to manage?", None
            program = Program.from_result(result, self.language.cfg)
            note, code = program.render()
            self.program = program
            return note, code
        self.program = None
        if result.intent == "pipeline":
            if (
                not result.text.startswith("def process(values):")
                or "    return " not in result.text
            ):
                raise ValueError(
                    "I couldn’t complete that calculation. Please describe the steps separately."
                )
            validate("answer.py", result.text)
            return (
                "Here’s a function that takes a sequence of numbers. Check the order of operations against your requirements.",
                result.text,
            )
        return self.neural().propose(prompt)

    def generate(self, prompt, name=None, append=False):
        self.ocr_text = None
        before = self.ws.snapshot(name) if name else None
        if before is not None and not append:
            raise ValueError(
                f"{name} exists. Use /fix, /append or /replace to preserve surrounding code."
            )
        lang = language_of(name) or named(prompt) or "Python"
        if lang != (named(prompt) or "Python"):
            # The file name decides the language when the request names another or none.
            prompt += f" in {lang}"
        with ui.working("Growing an answer"):
            note, code = self.respond(prompt, lang)
        if code is None:
            say(note, ui.ICON)
            if name:
                say("No file was written.")
            return
        self.focus = ""
        self.last_code = code
        if not self.interactive:
            note = note.replace(" Ask “why” for a short walkthrough.", "")
        say(note, ui.ICON)
        if name:
            self.save(name, joined(before, code), before)
        else:
            ui.paint(("", "\n"), *ui.code(code, lang), ("", "\n"))
            if self.interactive:
                ui.paint(("dim", "Use /save FILE to review a file change."))

    def file_command(self, cmd, rest):
        name, arg = unpack(rest)
        if cmd not in ("/read", "/new", "/fix", "/append") and arg:
            raise ValueError("Please quote a file path that contains spaces.")
        if cmd == "/new" or (cmd == "/append" and arg):
            if not arg:
                raise ValueError("Use /new FILE followed by a description of the code.")
            self.generate(arg, name, append=cmd == "/append")
        elif cmd == "/read":
            self.show(name, arg)
        elif cmd == "/explain":
            say(explain(self.ws.read(name), name))
            self.focus = name
        else:
            before = self.ws.snapshot(name)
            if cmd == "/fix":
                if before is None or not name.lower().endswith(".py"):
                    raise ValueError("Choose an existing Python file with /fix FILE [function].")
                with ui.working("Looking for a repair"):
                    note, text = repair(
                        self.decoder(), decode(before), arg, suggest=self.neural().propose
                    )
                say(note, ui.ICON)
            elif cmd == "/write":
                text = typed_text(self.editor)
            else:
                content = self.ocr_text if self.ocr_text is not None else self.last_code
                if not content:
                    raise ValueError("Generate code or attach an image with Alt+V before saving.")
                if before is not None and cmd == "/save":
                    raise ValueError("That file exists. Use /append, /fix or /write to edit it.")
                text = joined(before, content)
            self.save(name, text, before)

    def read_images(self, sources, question=""):
        # Recognized text is data only. Never send it to the command router.
        self.last_code = self.focus = ""
        self.program = None
        self.ocr_text = None
        self.pending_api = False
        results = []
        for i, source in enumerate(sources, 1):
            try:
                with ui.working("Reading the image"):
                    results.append(
                        recognize(source) if isinstance(source, bytes) else extract(self.ws, source)
                    )
            except (ValueError, OSError) as exc:
                if len(sources) == 1:
                    raise
                say(f"Image {i}: {exc}")
        if not results:
            return
        text = "\n\n".join(results)
        self.ocr_text = text
        if self.interactive:
            say("Here’s the text I found. Check punctuation and spacing before using it.\n")
        say(text)
        if self.interactive:
            say("\nUse /save notes.txt to preview a new file.")
        if re.search(r"\b(fix|debug|repair)\b", question, re.I):
            try:
                with ui.working("Looking for a repair"):
                    note, code = self.neural().propose("fix: " + text)
            except ValueError as exc:
                say(f"I couldn't suggest a fix. {exc}")
            else:
                say(f"\n{note}\n{code or ''}\n\n/save still saves the extracted text.")
        elif re.search(r"\bexplain\b", question, re.I):
            say(explain(text))

    def route(self, request):
        line = request.strip()
        if not line:
            return
        low = line.lower().rstrip("?.!")
        if low in ("exit", "quit", "/quit", "/exit"):
            return False
        if low == "help" or low.partition(" ")[0] == "/help":
            ui.paint(*ui.commands(HELP))
            return
        if low.startswith("/raw ") or low == "/raw":
            self.raw(line.partition(" ")[2])
            return
        if low.startswith("/related ") or low == "/related":
            with ui.working("Searching examples"):
                found = self.neural().related(line.partition(" ")[2])
            say(found)
            return
        if self.raw_mode and not line.startswith("/"):
            self.raw(line)
            return
        if low in (
            "why",
            "explain",
            "explain it",
            "explain this",
            "what does it do",
            "explain this code",
            "/explain",
        ):
            if self.focus:
                say(explain(self.ws.read(self.focus), self.focus))
            elif self.last_code:
                say(explain(self.last_code))
            else:
                say("Read a file with /read FILE or ask me to generate code first.")
            return
        if low in ("how do i run it", "how to run it", "how do i run this", "run it"):
            if "FastAPI(" in self.last_code:
                name = Path(self.focus or "main.py")
                say(
                    f"Save the app as {name.name}. From its folder install fastapi, uvicorn and email-validator, then use "
                    f"python -m uvicorn {name.stem}:app and visit http://127.0.0.1:8000/docs. Keep this demo local."
                )
            else:
                say(
                    "Review the code first, then call the function in a test with sample inputs. I don’t execute project files."
                )
            return
        image_request = re.fullmatch(
            r"(?:please )?(?:extract|read|copy) (?:the )?text (?:from|in) (.+)", line, re.I
        )
        if image_request:
            self.read_images([image_request[1].strip('"')])
            return
        if low in ("fix it", "fix this", "debug it") and self.focus:
            line = f'/fix "{self.focus}"'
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
        cmd, _, rest = line.partition(" ")
        cmd = cmd.lower()
        rest = rest.strip()
        if cmd == "/examples":
            say(EXAMPLES)
        elif cmd == "/model":
            self.choose_model(rest)
        elif cmd == "/docs":
            say(reference(rest))
        elif cmd == "/files":
            names = list(islice(self.ws.files(rest.strip('"') or ".", images=SIGNATURES), 101))
            say("\n".join(names[:100]) if names else "I didn’t find any supported files here.")
            if len(names) > 100:
                say("Showing 100 files. Use /files FOLDER to narrow the list.")
        elif cmd == "/find":
            self.search(rest)
        elif cmd == "/undo":
            say(self.ws.undo(self.approve))
            self.focus = ""
        elif cmd == "/replace":
            parts = shlex.split(rest)
            if len(parts) != 3 or not parts[1]:
                raise ValueError('Use /replace FILE "old text" "new text". Use / for folders.')
            name, old, new = parts
            before = self.ws.snapshot(name)
            if before is None:
                raise ValueError(f"I couldn't find {name}. Use /files to check its path.")
            text = decode(before)
            if text.count(old) != 1:
                raise ValueError(
                    "The old text must occur exactly once. Use /find to choose a unique phrase."
                )
            self.save(name, text.replace(old, new, 1), before)
        elif cmd in ("/new", "/read", "/fix", "/explain", "/append", "/save", "/write"):
            self.file_command(cmd, rest)
        elif cmd.startswith("/"):
            close = difflib.get_close_matches(cmd, COMMANDS, 1)
            raise ValueError(
                f"I don’t recognize that command. Try {close[0] if close else '/help'}."
            )
        else:
            self.generate(line)


def main():
    # Python 3.14 would otherwise show the script's full path as the program name.
    parser = argparse.ArgumentParser(prog="codeseed", description="CodeSeed | local coding assistant")
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument(
        "--raw", action="store_true", help="send prompts directly to the Transformer"
    )
    parser.add_argument("--root", type=Path, help="project folder (default: current directory)")
    parser.add_argument(
        "--model", choices=list(assets.MODELS), default=assets.DEFAULT, help="model to use"
    )
    parser.add_argument(
        "--ocr", type=Path, metavar="IMAGE", help="print text from one local image and exit"
    )
    parser.add_argument(
        "--yes", action="store_true", help="download the model without asking, for scripts and CI"
    )
    parser.add_argument(
        "prompt", nargs="*", help="one request, or omit to start an interactive session"
    )
    opts = parser.parse_args()
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    try:
        if opts.ocr is not None:
            if opts.prompt:
                parser.error("Use --ocr with an image path only.")
            image = opts.ocr.expanduser()
            if opts.root is None:
                root, name = image.parent, image.name
            else:
                root, name = opts.root, str(image)
            say(extract(Workspace(root), name))
            return 0
        assets.choose(opts.model)
        session = Session(opts.root or Path.cwd(), interactive=not opts.prompt)
        session.raw_mode = opts.raw
    except (OSError, ValueError) as err:
        parser.error(str(err))
    if not opts.prompt:
        if sys.stdin.isatty() and sys.stdout.isatty():
            from .editor import Editor, Suggest

            session.editor = Editor(Suggest(COMMANDS, session.ws.files))
        mode = "Raw Transformer" if opts.raw else "Local coding assistant"
        ui.banner(__version__, mode, session.ws.root, assets.MODELS[assets.selected][0])
    if not assets.ready():
        model = assets.MODELS[assets.selected][0]
        if not consent(model, opts.yes):
            say(f"{model} was not installed. Run codeseed again when you want to install it.", "•")
            # File commands and /help still work. A request that needs the model says how to install it.
            assets.offline = f"{model} isn't installed. Run codeseed again and answer y, or run codeseed --yes."
        else:
            print("Downloading the model files, about 245 MB. This happens once.", file=sys.stderr)
            try:
                with ui.working("Downloading the model"):
                    assets.download()
            except KeyboardInterrupt:
                return 130
            except ValueError as err:
                # File commands still work offline. A single request reports its own error.
                if not opts.prompt:
                    say(err, "✗", "error")
    while True:
        images = []
        try:
            if session.editor:
                line, images = session.editor.read()
            else:
                line = " ".join(opts.prompt) if opts.prompt else input(ui.PROMPT)
        except (KeyboardInterrupt, EOFError):
            say("\nSession closed.")
            break
        try:
            if images:
                session.read_images(images, line)
            elif opts.raw and opts.prompt:
                session.raw(line)
            elif session.route(line) is False:
                say("Session closed.", ui.ICON)
                break
        except KeyboardInterrupt:
            if opts.prompt:
                return 130
            say("\nStopped. Use /quit to close the session.")
        except (ValueError, OSError, RecursionError) as err:
            if opts.prompt:
                print(visible(str(err)), file=sys.stderr)
                return 1
            say(err, "✗", "error")
        if opts.prompt:
            break
    return 0
