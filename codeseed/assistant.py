"""Local terminal assistant. Never execute project or generated code."""

import difflib
import re
import shlex
import signal
import sqlite3
import sys
import threading
from itertools import islice
from pathlib import Path

from . import answer, assets, research, settings, ui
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
FILE_COMMANDS = ("/new", "/read", "/fix", "/explain", "/append", "/save")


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
        "/settings": "change_settings",
        "/sources": "show_sources",
        "/clear": "clear",
        "/mode": "set_mode",
        "/context": "show_context",
        "/compact": "compact",
    }
    # What each mode allows, in a sentence for the user
    MODES = {
        "manual": "Manual mode: I show each file change and ask before writing it, and ask before running a command.",
        "auto": "Auto mode: file changes inside the project apply at once (/undo reverses them). Commands still ask, "
                "except read-only ones such as git status.",
        "plan": "Plan mode: I only read and search, then answer with steps. Nothing changes and nothing runs.",
    }

    def __init__(self, root, approve=confirm, interactive=True):
        self.ws = Workspace(root)
        self.approve = approve  # the user's yes or no to a diff; change() decides by mode
        self.interactive = interactive
        self.mode = settings.get("mode")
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
        self.unsure = None  # (request, language) of an answer research might improve
        self._loading = threading.Lock()  # held while preload() builds the Transformer
        self._import_error = None  # why the preload couldn't import PyTorch, if it couldn't
        self.unanswered = ""  # a request the model couldn't answer, which an example can complete
        self.talk = None  # CodeSeed 1.3's conversation, built on first use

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
                self.generator = self.generator or self.build()
                if not self.chatting:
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
            self.generator = self.build()
        return self.generator

    @property
    def chatting(self):
        """Whether the selected model chats and calls tools, as CodeSeed 1.3 does."""
        return assets.selected in assets.CHAT_MODELS

    def build(self):
        if self.chatting:
            from .qwen import Engine

            return Engine(*map(assets.asset, assets.CHAT_FILES))
        from .neural import Neural

        return Neural()

    @property
    def editing(self):
        """Whether the selected model was trained to write files and run commands."""
        return assets.selected in assets.EDIT_MODELS

    def conversation(self):
        from .chat import Conversation, Tools, system

        if self.talk is None:
            tools = Tools(self.ws, self.research_allowed, self.change, self.allow_command, lambda: self.mode)
            self.talk = Conversation(self.neural(), tools)
        self.talk.messages[0]["content"] = system(self.editing, self.mode)  # the mode may have changed
        return self.talk

    def writable(self):
        if self.mode == "plan":
            raise ValueError("Plan mode is on, so I don't change files. Press Shift+Tab or use /mode manual to allow it.")

    def change(self, diff):
        """A file change by mode: Auto applies it and shows the diff, Manual asks. Plan mode never gets here."""
        if self.mode != "auto":
            return self.approve(diff)
        say("\nAuto mode applied this change. /undo reverses it.")
        ui.paint(*ui.diff(diff))
        return True

    def allow_command(self, command):
        """The user's yes to a command the model wants to run. A one-shot run can't ask, so it never runs one."""
        if not self.interactive:
            return False
        ui.paint(("dim", "\nThe model wants to run: "), ("", command))
        try:
            return input("Run it in the project folder? [y/N] ").strip().lower() in ("yes", "y")
        except EOFError:
            return False

    def set_mode(self, rest):
        value = rest.strip().lower()
        if value and value not in settings.VALUES["mode"]:
            raise ValueError("Use /mode manual, /mode auto or /mode plan.")
        self.mode = value or self.mode
        say(self.MODES[self.mode], "✓" if value else ui.ICON)
        if not value:
            say("Change it with /mode NAME or Shift+Tab. /settings mode sets the mode new sessions start in.")

    def next_mode(self):
        """Shift+Tab: the next mode, for this session."""
        modes = settings.VALUES["mode"]
        self.mode = modes[(modes.index(self.mode) + 1) % len(modes)]

    def show_context(self, rest=""):
        if not self.chatting:
            say("CodeSeed 1.1 and 1.2 answer each request on its own, so there's no conversation to measure.")
            return
        system, used, window = self.conversation().tokens()
        total = system + used
        say(f"Context: {total:,} of {window:,} tokens used ({100 * total // window}%).", ui.ICON)
        ui.paint(("dim", "  System prompt  "), ("", f"{system:,}"))
        ui.paint(("dim", "  Conversation   "), ("", f"{used:,} in {len(self.talk.messages) - 1} messages"))
        ui.paint(("dim", "  Free           "), ("", f"{window - total:,}"))
        say("When it fills up, the oldest messages drop out. /compact summarizes them; /clear starts over.")

    def compact(self, rest=""):
        if not self.chatting:
            say("Only CodeSeed 1.3 keeps a conversation to compact.")
            return
        talk = self.conversation()
        if len(talk.messages) < 3:
            say("There's nothing to compact yet.")
            return
        before = sum(talk.tokens()[:2])
        with ui.working("Summarizing the conversation"):
            summary = talk.compact(rest.strip())
        if not summary:
            say("I couldn't summarize the conversation, so I kept it as it was.")
            return
        say(f"Compacted the conversation from {before:,} to {sum(talk.tokens()[:2]):,} tokens.\n{summary}", "✓")

    def clear(self, rest=""):
        if self.talk:
            self.talk.clear()
        self.forget()
        say("Started a new conversation." if self.chatting else "Cleared the last answer.", "✓")

    def quoted(self, name):
        """A file's text in a fenced block for a request, refused when it is too long for the model."""
        from .chat import MAX_RESULT

        text = self.ws.read(name)
        if len(text) > MAX_RESULT:
            raise ValueError(f"{name} is too long for CodeSeed 1.3 to read at once. Ask about one function instead.")
        return f"```{(language_of(name) or '').lower()}\n{text}\n```"

    def converse(self, request, lang=None):
        """CodeSeed 1.3's answer, streamed as it grows. Returns the last code block, or ""."""
        from .chat import describe, with_references

        check_safety(request)
        refs = []
        from . import tools

        # Only the pack: CodeSeed 1.3 doesn't download CodeSeed 1.1's example index.
        if answer.wants_code(request) and lang in (None, "Python") and (pack := tools.pack_path()):
            try:
                refs = [r for r in tools.search(pack, request, "Python", 8) if r.score >= answer.TAU][:2]
            except (sqlite3.Error, ValueError):
                pass  # a damaged pack: answer without examples
        talk = self.conversation()
        talk.tools.sources = []
        line = {"open": False}

        def write(text):
            sys.stdout.write(ui.visible(text))
            sys.stdout.flush()
            line["open"] = not text.endswith("\n")

        def step(name, args):
            if line["open"]:
                print()
                line["open"] = False
            ui.paint(("dim", f"› {describe(name, args)}"))

        if ui.terminal():
            write(ui.ICON + " ")  # the answer follows on the same line
        try:
            text, out = talk.ask(with_references(request, refs), write, step)
        finally:
            if line["open"]:
                print()
        if out.repeated:
            say("The answer started repeating itself, so I stopped it.")
        blocks = re.findall(r"```[^\n]*\n(.*?)```", text, re.S)
        code = blocks[-1].rstrip("\n") if blocks else ""
        self.focus = ""
        self.last_code = code or self.last_code
        self.sources = refs + talk.tools.sources
        if self.sources:
            footer(self.sources, code)
        return code

    def raw(self, prompt):
        if not prompt.strip():
            raise ValueError("Enter a nonempty request.")
        check_safety(prompt)
        with ui.working("Growing raw output"):
            engine = self.neural()
            result = engine.generate(engine.encode(engine.plain(prompt))) if self.chatting else engine.generate(prompt)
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

    def model_options(self):
        """(key, name, note) for each model, the current one marked, for the picker, the list and the dropdown."""
        for key, (title, *_) in assets.MODELS.items():
            state = "installed" if assets.ready(key) else f"{assets.SIZES[key]} download"
            default = ", default" if key == assets.DEFAULT else ""
            yield key, f"{'✔' if key == assets.selected else ' '} {title}", f"{assets.ABOUT[key]} ({state}{default})"

    def model_lines(self):
        options = list(self.model_options())
        width = max(len(name) for _, name, _ in options)
        for key, name, note in options:
            yield key, f"{name:<{width}}  {note}"

    def choose_model(self, name):
        if not name and self.editor:
            # In a terminal, pick with the arrow keys and Enter, as other coding agents do.
            name = self.pick("Choose a model. Enter selects, Ctrl+C keeps the current one.",
                             list(self.model_lines()), assets.selected)
            if name is None:
                say(f"Still using {assets.MODELS[assets.selected][0]}.", ui.ICON)
                return
        if name:
            self._wait()  # a preload must not finish with the old model's files
            before, offline = assets.selected, assets.offline
            assets.choose(name.strip('"'))
            if assets.selected != before or not assets.ready():
                if not assets.ready():
                    from types import SimpleNamespace

                    from .cli import prepare_model

                    # Ask before downloading this model's files, its reference pack included.
                    assets.offline = ""
                    again = f"Use /model {assets.selected.removeprefix('codeseed-')} again"
                    stopped = prepare_model(SimpleNamespace(yes=False, prompt=[], again=again)) is not None
                    if stopped or not assets.ready():
                        assets.selected, assets.offline = before, offline
                        say(f"Still using {assets.MODELS[before][0]}.", ui.ICON)
                        return
                # The next request loads the newly selected model's files.
                self.model = self.generator = self.language = self.talk = None
            settings.put("model", assets.selected)  # new sessions start with it too
            say(f"Using {assets.MODELS[assets.selected][0]}.", "✓")
            return
        for key, line in self.model_lines():
            ui.paint(("leaf" if key == assets.selected else "", line))
        say("Choose one with /model NAME, such as /model 1.1.")

    def examples(self, rest):
        say(EXAMPLES)

    def docs(self, rest):
        say(reference(rest))

    def research_allowed(self):
        """Whether research may run. The first time, an interactive session asks and keeps the answer."""
        on = research.enabled()
        if on is None and self.interactive:
            say(
                "I'm not confident in this answer. I can look for examples in the official Python, Rust "
                "and Go docs. Only the docs are downloaded; your request stays on this computer.",
                ui.ICON,
            )
            try:
                on = input("Search the official docs when I'm unsure? I'll remember your answer. [y/N] ")
            except (EOFError, KeyboardInterrupt):
                print()
                return False
            on = on.strip().lower() in ("y", "yes")
            research.remember(on)
            say("Change it any time with /settings research.")
        return bool(on)

    def pick(self, message, options, default):
        """The value of the option chosen with the arrow keys and Enter, or None after Ctrl+C."""
        from prompt_toolkit.shortcuts import choice

        try:
            return choice(message, options=options, default=default)
        except (KeyboardInterrupt, EOFError):
            return None

    def setting(self, name):
        if name == "model":
            saved = settings.load().get("model")
            return assets.MODELS[saved if saved in assets.MODELS else assets.DEFAULT][0]
        return settings.get(name)

    def change_settings(self, rest):
        """All settings in one place: a picker in a terminal, or /settings NAME VALUE."""
        name, _, value = rest.strip().lower().partition(" ")
        value = value.strip()
        if not name and self.editor:
            rows = [(key, f"{key:<9} {self.setting(key):<13} {about}") for key, about in settings.OPTIONS.items()]
            name = self.pick("Settings. Enter changes one, Ctrl+C closes.", rows, "model")
            if name is None:
                return
        if not name:
            for key, about in settings.OPTIONS.items():
                ui.paint(("leaf", f"  {key:<9} "), ("", f"{self.setting(key):<13} "), ("dim", about))
            say("Change one with /settings NAME VALUE, such as /settings research off.")
            return
        if name not in settings.OPTIONS:
            raise ValueError("I don't have that setting. Settings: " + ", ".join(settings.OPTIONS) + ".")
        if name == "model":
            self.choose_model(value)  # switches now and saves it for new sessions
            return
        choices = settings.VALUES[name]
        if not value and self.editor:
            value = self.pick(f"{settings.OPTIONS[name]}.", [(v, v) for v in choices], settings.get(name))
            if value is None:
                return
        if value not in choices:
            raise ValueError(f"Use /settings {name} followed by " + ", ".join(choices[:-1]) + f" or {choices[-1]}.")
        settings.put(name, value)
        if name == "mode":
            self.mode = value  # new sessions start in it, and so does this one from now
        say(f"{name.capitalize()} is now {value}.", "✓")

    def show_sources(self, rest):
        if not self.sources:
            say("The last answer didn't use any sources.")
            return
        say("Sources behind the last answer (untrusted, never run)")
        show_references(self.sources)

    def list_files(self, rest):
        names = list(islice(self.ws.files(rest.strip('"') or ".", images=SIGNATURES), 101))
        say("\n".join(names[:100]) if names else "I didn’t find any supported files here.")
        if len(names) > 100:
            say("Showing 100 files. Use /files FOLDER to narrow the list.")

    def undo(self, rest):
        self.writable()
        say(self.ws.undo(self.change))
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
        self.writable()
        validate(name, text)
        result = self.ws.write(name, text, self.change, before)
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
        if self.chatting:
            ask = f"{prompt}\n\nWrite it as {lang} code for {name}, in one code block." if name else prompt
            code = self.converse(ask, lang)
            if name and code:
                self.save(name, joined(before, code), before)
            elif name:
                say("No file was written.")
            elif code and self.interactive and not self.editing:
                ui.paint(("dim", "Use /save FILE to review a file change."))
            return
        self.unsure = None
        with ui.working("Growing an answer"):
            note, code = self.respond(prompt, lang)
        if self.unsure and self.research_allowed():
            with ui.working("Searching the official docs"):
                docs = research.find(*self.unsure)
            if docs:
                before = note, code, self.sources
                with ui.working("Growing an answer"):
                    note, code = answer.draft(self, *self.unsure, docs)
                if code is None and before[1] is not None:
                    note, code, self.sources = before  # the docs didn't help, so the first answer stays
            elif code is None:
                note += " I also searched the official docs and found no example that fits."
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
            if self.chatting:
                self.converse(f"Explain {name}.\n\n{self.quoted(name)}" if name else "Explain the code in your last answer.")
            else:
                say(explain(self.ws.read(name), name))
            self.focus = name
        else:
            before = self.ws.snapshot(name)
            if cmd == "/fix" and self.chatting:
                if before is None:
                    raise ValueError(f"I couldn't find {name}. Use /files to check its path.")
                what = f": {arg}" if arg else ""
                text = self.converse(f"Fix the bugs in {name}{what}. Answer with the whole corrected file in one "
                                     f"code block.\n\n{self.quoted(name)}", language_of(name))
                if not text:
                    say("No file was written.")
                    return
            elif cmd == "/fix":
                if before is None or not name.lower().endswith(".py"):
                    raise ValueError("Choose an existing Python file with /fix FILE [function].")
                with ui.working("Looking for a repair"):
                    note, text = repair(decode(before), arg, self.neural().propose)
                say(note, ui.ICON)
            else:
                content = self.ocr_text if self.ocr_text is not None else self.last_code
                if not content:
                    raise ValueError("Generate code or attach an image with Alt+V before saving.")
                if before is not None and cmd == "/save":
                    raise ValueError("That file exists. Use /append, /replace or /fix to edit it.")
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
        if self.chatting and re.search(r"\b(fix|debug|repair|explain)\b", question, re.I):
            self.converse(f"{question.strip()}\n\nText from the image:\n{text}")
        elif re.search(r"\b(fix|debug|repair)\b", question, re.I):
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
        if not self.chatting and low in (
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
        if not self.chatting and low in ("how do i run it", "how to run it", "how do i run this", "run it"):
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
        if self.editing and not line.startswith("/"):
            # A model that writes files itself gets plain requests such as "save it as a.py" or "fix calc.py"
            # with the whole conversation, instead of the aliases that turn them into commands for older models.
            self.converse(line)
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
