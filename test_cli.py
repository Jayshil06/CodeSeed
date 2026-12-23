"""Offline unit and integration tests. Project writes use a temporary folder."""

import codecs
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from codeseed.assistant import Session
from codeseed.engine import Decoder


class CLITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = Decoder()

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.session = Session(self.root, lambda diff: True)
        self.session.model = self.model
        self.ws = self.session.ws

    def send(self, line):
        buf = StringIO()
        with redirect_stdout(buf):
            self.session.route(line)
        return buf.getvalue()

    def test_generation_and_follow_up(self):
        self.assertIn("def binary_search", self.send("implement binary search"))
        self.assertIn("sorted", self.send("why"))
        self.send("save it as src/search.py")
        self.assertIn("def binary_search", self.send("/read src/search.py 1 2"))
        self.assertIn("src/search.py", self.send("/find target"))
        self.assertIn("src/search.py", self.send("/files"))
        self.send("/undo")
        self.assertFalse((self.root / "src/search.py").exists())

    def test_api(self):
        self.send("/new app.py make a full api of app user")
        text = self.ws.read("app.py")
        self.assertIn('RESOURCE = "users"', text)
        self.assertIn("@app.delete(", text)
        self.assertIn("SQLite", self.send("/explain app.py"))
        with self.assertRaises(ValueError):
            self.send("/new app.py implement binary search")

    def test_scoped_repair_and_undo(self):
        path = self.root / "maths.py"
        raw = (
            codecs.BOM_UTF8
            + b"def divide(a, b):\r\n    return a / b\r\n\r\ndef keep():\r\n    pass\r\n"
        )
        path.write_bytes(raw)
        with self.assertRaises(ValueError):
            self.send("/fix maths.py")
        self.send("/fix maths.py divide")
        self.assertIn("if b != 0", self.ws.read("maths.py"))
        self.assertTrue(path.read_bytes().endswith(b"def keep():\r\n    pass\r\n"))
        self.assertTrue(path.read_bytes().startswith(codecs.BOM_UTF8))
        self.send("/undo")
        self.assertEqual(path.read_bytes(), raw)

    def test_decline(self):
        self.session.approve = lambda d: False
        self.send("create search.py with binary search")
        self.assertFalse((self.root / "search.py").exists())

    def test_write_and_replace(self):
        with patch("builtins.input", side_effect=["draft", "/end"]):
            self.send('/write "todo list.md"')
        self.send('/replace "todo list.md" "draft" "ready"')
        self.assertEqual(self.ws.read("todo list.md"), "ready\n")
        with self.assertRaises(ValueError):
            self.send('/replace "todo list.md" "draft" "ready"')

    def test_append_and_invalid_python(self):
        path = self.root / "test.py"
        path.write_text("a=1\n")
        self.send("implement binary search")
        self.send("/append test.py")
        self.assertTrue(path.read_text().startswith("a=1\n\ndef binary_search"))
        old = path.read_bytes()
        with self.assertRaises(ValueError):
            self.send('/replace test.py "a=1" "a=!"')
        self.assertEqual(old, path.read_bytes())

    def test_no_path_escape(self):
        for name in [
            "../escape.py",
            "foo/../../escape.py",
            "/tmp/demo.py",
            r"C:\bad.py",
            "a.py:ads",
            ".env",
            ".git/config.py",
            "credentials.json",
            "a.bin",
            ".ssh/id_rsa",
        ]:
            with self.subTest(path=name), self.assertRaises(ValueError):
                self.ws.snapshot(name)

    def test_symlink(self):
        target = self.root / "real.py"
        target.write_text("a=1")
        try:
            (self.root / "alias.py").symlink_to(target)
        except OSError:
            self.skipTest("Host does not allow symlinks")
        with self.assertRaises(ValueError):
            self.ws.read("alias.py")

    def test_hard_link_and_binary(self):
        p = self.root / "sample.txt"
        p.write_bytes(b"\x00\x00")
        with self.assertRaises(ValueError):
            self.ws.read(p.name)
        p.write_text("one")
        os.link(p, self.root / "another.txt")
        with self.assertRaises(ValueError):
            self.ws.read(p.name)

    def test_change_during_review(self):
        path = self.root / "a.txt"
        path.write_bytes(b"original")

        def other_change(diff):
            path.write_bytes(b"modified")
            return True

        with self.assertRaises(ValueError):
            self.ws.write("a.txt", "mine", other_change, b"original")
        self.assertEqual(path.read_bytes(), b"modified")

    def test_prompt_limit(self):
        with self.assertRaises(ValueError):
            self.model.generate("word " * 97)


if __name__ == "__main__":
    unittest.main()
