"""Run actual key sequences through the editor without accessing the user's clipboard."""

import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from codeseed.assistant import Session
from codeseed.editor import Editor, Suggest
from codeseed.paste import clean_text
from prompt_toolkit.document import Document
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput


class PasteTests(unittest.TestCase):
    def setUp(self):
        self.input_context = create_pipe_input()
        self.pipe = self.input_context.__enter__()
        self.addCleanup(self.input_context.__exit__, None, None, None)
        self.editor = Editor(input=self.pipe, output=DummyOutput())

    def read(self, keys, **opts):
        self.pipe.send_text(keys + "\r")
        return self.editor.read(**opts)

    def test_alt_v_captures_bitmap_and_preserves_existing_text(self):
        with patch("codeseed.editor.clipboard", return_value=b"clipboard image") as reader:
            self.assertEqual(self.read("explain\x1bv"), ("explain", [b"clipboard image"]))
            reader.assert_called_once_with(True)
        self.assertFalse(self.editor.images)

    def test_ctrl_v_insert_at_cursor(self):
        with patch("codeseed.editor.clipboard", return_value="Hello\nWorld") as reader:
            self.assertEqual(self.read("()" + "\x1b[D" + "\x16"), ("(Hello\nWorld)", []))
            reader.assert_called_once_with(False)

    def test_native_paste_is_one_message(self):
        with patch("codeseed.editor.clipboard") as reader:
            self.assertEqual(
                self.read("\x1b[200~one\r\ntwo\nthree\x1b[201~!"), ("one\ntwo\nthree!", [])
            )
            reader.assert_not_called()
        self.assertEqual(clean_text("foo\x1b[0m\r\nbar"), "foo?[0m\nbar")

    def test_image_removal(self):
        with patch("codeseed.editor.clipboard", return_value=b"one"):
            self.assertEqual(self.read("ab\x1bv\x7fc"), ("abc", []))

    def test_mixed_data(self):
        with patch("codeseed.editor.clipboard", side_effect=[b"one", "please read", b"two"]):
            self.assertEqual(self.read("\x1bv\x16\x1bV"), ("please read", [b"one", b"two"]))

    def test_ctrl_j_adds_a_line(self):
        self.assertEqual(self.read("one\ntwo"), ("one\ntwo", []))

    def test_alt_enter_adds_a_line(self):
        self.assertEqual(self.read("one\x1b\rtwo"), ("one\ntwo", []))

    def test_enter_sends_where_terminals_send_ctrl_j(self):
        # Some WSL consoles send Ctrl+J for Enter, so there Ctrl+J must send the request.
        with patch("codeseed.editor.WSL", True):
            self.pipe.send_text("one\n")
            self.assertEqual(self.editor.read(), ("one", []))

    def test_failure_leaves_buffer(self):
        with patch("codeseed.editor.clipboard", side_effect=ValueError("Empty")):
            self.assertEqual(self.read("hello\x1bv"), ("hello", []))
            self.assertEqual(self.editor.note, "Empty")

    def test_attachment_text_is_never_a_command(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            redirect_stdout(StringIO()),
            patch("codeseed.assistant.recognize", return_value="/write unwanted.txt"),
        ):
            session = Session(folder, lambda diff: True)
            session.read_images([b"raw"])
            self.assertFalse((Path(folder) / "unwanted.txt").exists())
            session.route("/save pasted.txt")
            self.assertEqual(session.ws.read("pasted.txt"), "/write unwanted.txt\n")

    def test_text_entry_keeps_indentation(self):
        with patch("codeseed.editor.clipboard", return_value="    pass"):
            self.assertEqual(self.read("\x16", images=False), ("    pass", []))

    def test_ctrl_c_clears_the_line_then_closes(self):
        with patch("codeseed.editor.clipboard", return_value=b"one"):
            self.assertEqual(self.read("draft\x1bv\x03done"), ("done", []))
        # One Ctrl+C on an empty line only warns. A second one quits.
        self.assertEqual(self.read("\x03hi"), ("hi", []))
        with self.assertRaises(KeyboardInterrupt):
            self.read("\x03\x03")

    def test_history_skips_file_content_and_attachments(self):
        with patch("codeseed.editor.clipboard", return_value=b"one"):
            self.read("explain\x1bv")
        self.read("private line", images=False)
        self.assertEqual(self.editor.prompt.history.get_strings(), ["explain"])

    def test_suggestions(self):
        files = ["main.py", "my notes.md"]
        suggest = Suggest(
            {"/read": "Show", "/replace": "Change", "/undo": "Reverse"}, lambda: files
        )

        def complete(text):
            return [c.text for c in suggest.get_completions(Document(text), None)]

        self.assertEqual(complete("/re"), ["/read", "/replace"])
        self.assertEqual(complete("/read ma"), ["main.py"])
        self.assertEqual(complete('/read "my n'), ['"my notes.md"'])
        for text in ("", "read", "/undo ma", "/read main.py 1", '/read "my notes.md" '):
            self.assertEqual(complete(text), [], text)


if __name__ == "__main__":
    unittest.main()
