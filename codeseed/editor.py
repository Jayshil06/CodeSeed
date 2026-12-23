"""Interactive prompt with in-memory image attachments and editable multiline pastes."""

import re
import sys
from itertools import islice

from prompt_toolkit import PromptSession
from prompt_toolkit.completion import Completer, Completion, ConditionalCompleter, DummyCompleter
from prompt_toolkit.filters import Condition
from prompt_toolkit.history import InMemoryHistory
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.keys import Keys
from prompt_toolkit.output import create_output
from prompt_toolkit.styles import Style

from .paste import clean_text, clipboard
from .ui import PROMPT, STYLES

MARKER = re.compile(r"\[Image (\d{1,3})\]")


class Suggest(Completer):
    """Complete slash commands, then the project file they act on."""

    def __init__(self, commands, files):
        self.commands = commands
        self.files = files
        self.listing = None

    def get_completions(self, document, event):
        cmd, space, name = document.text_before_cursor.partition(" ")
        if not space:
            self.listing = None
            for item, note in self.commands.items():
                if cmd.startswith("/") and item.startswith(cmd.lower()):
                    yield Completion(item, -len(cmd), display_meta=note)
        elif cmd.lower() in ("/read", "/explain", "/fix", "/append", "/replace", "/write"):
            if '"' in name[1:] or (" " in name and not name.startswith('"')):
                return
            # shortcut: offers the first 300 files like /find, search by prefix for larger projects
            if self.listing is None:
                self.listing = list(islice(self.files(), 300))
            for item in self.listing:
                if name.strip('"').lower() in item.lower():
                    value = f'"{item}"' if " " in item else item
                    yield Completion(value, -len(name), display=item)


class Editor:
    def __init__(self, completer=None, **terminal):
        self.images = {}
        self.note = ""
        self.enable_images = True
        keys = KeyBindings()

        @keys.add("escape", "v", eager=True)
        @keys.add("escape", "V", eager=True)
        def attach(event):
            buf = event.current_buffer
            if not self.enable_images:
                self.note = "Use Alt+V at the main prompt."
                return
            # Discard data for any placeholder that was removed manually.
            active = set(MARKER.findall(buf.text))
            self.images = {k: v for k, v in self.images.items() if k in active}
            if len(self.images) >= 4:
                self.note = "Attach up to four images per message."
                return
            try:
                raw = clipboard(True)
            except ValueError as exc:
                self.note = str(exc)
                return
            number = next((str(i) for i in range(1, 1000) if str(i) not in active), None)
            if not number:
                self.note = "Remove unused image markers before attaching an image."
                return
            self.images[number] = raw
            buf.insert_text(f"[Image {number}]")
            self.note = "Image attached. Enter reads the text. Backspace removes the attachment."

        @keys.add("c-v", eager=True)
        @keys.add(Keys.BracketedPaste, eager=True)
        def paste(event):
            # Some terminals intercept Ctrl+V and send a complete bracketed paste.
            try:
                value = (
                    clean_text(event.data)
                    if event.key_sequence[-1].key == Keys.BracketedPaste
                    else clipboard(False)
                )
                event.current_buffer.insert_text(value)
                self.note = ""
            except ValueError as exc:
                self.note = str(exc)

        @keys.add("backspace")
        def remove(event):
            buf = event.current_buffer
            token = re.search(r"\[Image (\d{1,3})\]$", buf.document.text_before_cursor)
            if token and token[1] in self.images:
                del self.images[token[1]]
                buf.delete_before_cursor(count=len(token[0]))
                self.note = ""
            else:
                buf.delete_before_cursor()

        @keys.add("c-c", filter=Condition(lambda: bool(self.prompt.default_buffer.text)))
        def clear(event):
            event.current_buffer.reset()
            self.images.clear()
            self.note = ""

        editor = self

        class History(InMemoryHistory):
            def append_string(self, text):
                # Attachments are gone after sending, and /write lines are file content.
                text = MARKER.sub("", text).strip()
                if text and editor.enable_images:
                    super().append_string(text)

        # Windows shells can export TERM=dumb even when native console rendering works.
        if sys.platform == "win32" and "output" not in terminal:
            terminal["output"] = create_output()
        self.prompt = PromptSession(
            key_bindings=keys,
            history=History(),
            completer=ConditionalCompleter(
                completer or DummyCompleter(), Condition(lambda: self.enable_images)
            ),
            style=Style.from_dict(STYLES),
            placeholder=lambda: (
                [("class:dim", "Ask for Python code, or type / for commands")]
                if self.enable_images
                else ""
            ),
            bottom_toolbar=lambda: (
                self.note
                or (
                    "  Enter send  ·  Tab complete  ·  Alt+V image  ·  Ctrl+V paste  ·  Ctrl+D quit"
                    if self.enable_images
                    else "  Enter add line  ·  /end finish  ·  /cancel stop  ·  Ctrl+V paste"
                )
            ),
            **terminal,
        )

    def read(self, label=PROMPT, images=True):
        self.enable_images = images
        self.images.clear()
        self.note = ""
        try:
            text = self.prompt.prompt([("class:leaf", label)])
            selected = []

            def collect(match):
                if match[1] not in self.images:
                    return match[0]
                selected.append(self.images.pop(match[1]))
                return " "

            return MARKER.sub(collect, text).strip() if images else text, selected
        finally:
            self.images.clear()
