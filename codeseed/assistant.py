"""Local terminal assistant. Never execute project or generated code."""

import difflib
import re
import shlex
import signal
import sys
import threading
from itertools import islice
from pathlib import Path

from . import answer, assets, ui
from .commands import ALIASES, COMMANDS, EXAMPLES, HELP, translate  # noqa: F401  tests import HELP and COMMANDS from here
from .engine import Decoder
from .ocr import SIGNATURES, extract, recognize
from .answer import _QUESTION  # noqa: F401  imported from here by tests
from .reference import reference
from .skills import check_safety, explain, language_of, named, repair, validate
from .ui import say
from .workspace import Workspace, decode


def main(argv=None):
    """The entry point moved to codeseed.cli. This name stays for existing imports."""
    from .cli import main

    return main(argv)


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


def license_text(name):
    return "license unknown, check before reuse" if name == "unknown" else name


def show_references(refs):
    """Each reference's title, source, license, link and code. The code is data and never runs."""
    for i, ref in enumerate(refs, 1):
        ui.paint(("leaf", f"\n[{i}] {ref.title}"))
        ui.paint(("dim", f"    {ref.source} · {license_text(ref.license)} · {ref.url}"))
        ui.paint(*ui.code(ref.code, ref.language if ref.language in ui.KEYWORDS else "Python"))


def footer(refs, code):
    """The sources under an answer, and a notice for each stretch it copies from one of them."""
    from .tools import copied

    ui.paint(("dim", "Sources (untrusted, never run)"))
    for i, ref in enumerate(refs, 1):
        ui.paint(("dim", f"  [{i}] {ref.source} · {license_text(ref.license)} · {ref.url}"))
    for i, first, last in copied(code, refs):
        lines, them = (f"Lines {first}-{last} match", "them") if first < last else (f"Line {first} matches", "it")
        say(f"{lines} [{i + 1}] exactly. Keep its attribution if you reuse {them}.")


# Commands that name a file first. The others below take the rest of the line.
FILE_COMMANDS = ("/new", "/read", "/fix", "/explain", "/append", "/save", "/write")


class Session:
    # Each takes the text after the command.
    HANDLERS = {
        "/examples": "examples",
        "/model": "choose_model",
        "/docs": "docs",
        "/files": "list_files",
        "/find": "search",
        "/undo": "undo",
        "/replace": "replace",
        "/related": "related",
        "/web": "web",
        "/sources": "show_sources",
    }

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
        self.sources = []  # references behind the last answer, for its footer and /sources
        self.pinned = []  # /web references for the next code request
        self._loading = threading.Lock()  # held while preload() builds the Transformer
        self._import_error = None  # why the preload couldn't import PyTorch, if it couldn't
        self.unanswered = ""  # a request the model couldn't answer, which an example can complete

    def forget(self):
        """Drop the previous answer, file focus and API draft, so a follow-up can't use them."""
        self.last_code = self.focus = ""
        self.sources = []
        self.ocr_text = None
        self.pending_api = False
        self.program = None
        self.unanswered = ""

    def decoder(self):
        if self.model is None:
            self.model = Decoder()
        return self.model

    def preload(self):
        """Build the Transformer in the background, so the first code request doesn't wait for it."""

        self._loading.acquire()  # before the thread starts, so a request can't race it

        def work():
            try:
                try:
                    from .neural import Neural
                    from .references import index
                except Exception as exc:
                    # Importing PyTorch again after a failed import raises confusing errors, so keep this one.
                    self._import_error = exc
                    return
                self.generator = self.generator or Neural()
                index()  # the example index that Python answers search, about 2 s to build
            except Exception:
                pass  # the first request that needs the model loads it again and says what failed
            finally:
                self._loading.release()

        threading.Thread(target=work, daemon=True).start()

    def _wait(self):
        """Wait for a preload in short steps, so Ctrl+C still stops the wait on Windows."""
        while not self._loading.acquire(timeout=0.1):
            pass
        self._loading.release()

    def neural(self):
        self._wait()
        if self.generator is None:
            # An interrupted PyTorch import cannot be retried, so finish it before stopping.
            pressed = []
            previous = signal.signal(signal.SIGINT, lambda *_: pressed.append(True))
            try:
                if self._import_error:
                    raise ImportError(str(self._import_error)) from self._import_error
                from .neural import Neural
            except ImportError as exc:
                raise ValueError(
                    f"CodeSeed couldn't load PyTorch or tokenizers ({exc}). "
                    "Reinstall CodeSeed, for example with pip install --force-reinstall codeseed."
                ) from exc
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
        self.forget()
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
            self._wait()  # a preload must not finish with the old model's files
            before, offline = assets.selected, assets.offline
            assets.choose(name.strip('"'))
            if assets.selected != before:
                if not assets.ready():
                    from types import SimpleNamespace

                    from .cli import prepare_model

                    # Ask before downloading this model's files, its reference pack included.
                    assets.offline = ""
                    stopped = prepare_model(SimpleNamespace(yes=False, prompt=[])) is not None
                    if stopped or not assets.ready():
                        assets.selected, assets.offline = before, offline
                        say(f"Still using {assets.MODELS[before][0]}.", ui.ICON)
                        return
                # The next request loads the newly selected model's files.
                self.model = self.generator = self.language = None
            say(f"Using {assets.MODELS[assets.selected][0]}.", "✓")
            return
        for key, (title, *_) in assets.MODELS.items():
            width = max(map(len, assets.MODELS)) + 2
            title = assets.label() if key == assets.selected else title
            ui.paint(("leaf", f"{'●' if key == assets.selected else '○'} {key:<{width}}"), ("", title))
        say("Choose one with /model NAME.")

    def examples(self, rest):
        say(EXAMPLES)

    def docs(self, rest):
        say(reference(rest))

    def related(self, rest):
        from .tools import examples

        if not rest:
            raise ValueError("Type a description after /related.")
        with ui.working("Searching examples"):
            found = examples(rest, named(rest) or "Python", 3)
        if not found:
            say("I didn’t find related examples.")
        show_references(found)

    def web(self, rest):
        from .net import fetch  # the network code loads only when the user asks for a page

        if not rest:
            raise ValueError("Use /web followed by an https address, such as https://docs.python.org/3/.")
        with ui.working("Fetching the page"):
            refs = fetch(rest.strip('"'))
        self.forget()
        self.sources, self.pinned = refs, list(refs)
        self.last_code = "\n\n".join(ref.code for ref in refs)
        if len(refs) == 1:
            say(f"I found 1 code block at {refs[0].source}. It's an untrusted example, and I never run it.", ui.ICON)
        else:
            say(f"I found {len(refs)} code blocks at {refs[0].source}. They're untrusted examples, and I never run them.", ui.ICON)
        show_references(refs)
        if assets.selected in assets.REFERENCE_MODELS:
            say("\nYour next code request will use them as examples.")
        if self.interactive:
            ui.paint(("dim", "\nUse /save FILE to save this code. Keep its source and license with it."))

    def show_sources(self, rest):
        if not self.sources:
            say("The last answer didn't use any sources. Use /web URL to see code from a page.")
            return
        say("Sources behind the last answer (untrusted, never run)")
        show_references(self.sources)

    def list_files(self, rest):
        names = list(islice(self.ws.files(rest.strip('"') or ".", images=SIGNATURES), 101))
        say("\n".join(names[:100]) if names else "I didn’t find any supported files here.")
        if len(names) > 100:
            say("Showing 100 files. Use /files FOLDER to narrow the list.")

    def undo(self, rest):
        say(self.ws.undo(self.approve))
        self.focus = ""

    def replace(self, rest):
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

    def respond(self, prompt, lang=None):
        return answer.respond(self, prompt, lang)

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
        if not name:
            ui.paint(("", "\n"), *ui.code(code, lang), ("", "\n"))
        if self.sources:
            footer(self.sources, code)
        if name:
            self.save(name, joined(before, code), before)
        elif self.interactive:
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
                    note, text = repair(decode(before), arg, self.neural().propose)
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
        self.forget()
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
        line = translate(line, self.focus)
        cmd, _, rest = line.partition(" ")
        cmd = cmd.lower()
        rest = rest.strip()
        if cmd in self.HANDLERS:
            getattr(self, self.HANDLERS[cmd])(rest)
        elif cmd in FILE_COMMANDS:
            self.file_command(cmd, rest)
        elif cmd.startswith("/"):
            close = difflib.get_close_matches(cmd, COMMANDS, 1)
            raise ValueError(
                f"I don’t recognize that command. Try {close[0] if close else '/help'}."
            )
        else:
            self.generate(line)
