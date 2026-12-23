"""Test OCR routing and file boundaries independently of installed language packs."""

import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from codeseed import ocr
from codeseed.assistant import Session


class OCRTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.input = self.root / "screen test.PNG"
        self.stub = ocr.SIGNATURES[".png"][0] + b"mock bytes"
        self.input.write_bytes(self.stub)
        self.session = Session(self.root, lambda diff: True)

    def send(self, line):
        buf = StringIO()
        with redirect_stdout(buf):
            self.session.route(line)
        return buf.getvalue()

    def test_read_review_and_undo(self):
        with patch.object(ocr, "recognize", return_value="/write dangerous.py\n中文") as decode:
            output = self.send('extract text from "screen test.PNG"')
            decode.assert_called_once_with(self.stub)
        self.assertIn("中文", output)
        self.assertFalse((self.root / "dangerous.py").exists())
        self.assertIsNone(self.session.model)
        self.session.approve = lambda d: False
        self.send("/save notes.txt")
        self.assertFalse((self.root / "notes.txt").exists())
        self.session.approve = lambda d: True
        self.send("save it as notes.txt")
        self.assertEqual(self.session.ws.read("notes.txt"), "/write dangerous.py\n中文\n")
        self.send("/undo")
        self.assertFalse((self.root / "notes.txt").exists())

    def test_image_listing_does_not_allow_writes(self):
        self.assertIn(self.input.name, self.send("/files"))
        with self.assertRaises(ValueError):
            self.send('/write "screen test.PNG"')
        self.assertEqual(self.input.read_bytes(), self.stub)

    def test_bad_input(self):
        with patch.object(ocr, "recognize") as decode:
            for name in [
                "../bad.png",
                "fake.pdf",
                "lost.jpg",
                ".hidden.png",
                str(self.root.parent / "external.png"),
            ]:
                with self.subTest(name=name), self.assertRaises(ValueError):
                    self.send("extract text from " + name)
            self.input.write_bytes(b"plain text")
            with self.assertRaisesRegex(ValueError, "extension"):
                self.send("extract text from screen test.PNG")
            decode.assert_not_called()

    def test_oversize(self):
        with patch.object(ocr, "MAX_IMAGE", 4), self.assertRaisesRegex(ValueError, "20 MiB"):
            self.send("extract text from screen test.PNG")

    def test_failed_ocr_clears_previous(self):
        with patch.object(ocr, "recognize", return_value="old"):
            self.send("extract text from screen test.PNG")
        with self.assertRaises(ValueError):
            self.send("extract text from missing.png")
        with self.assertRaises(ValueError):
            self.send("/save notes.txt")

    def test_tesseract_stdin_and_control_characters(self):
        result = subprocess.CompletedProcess([], 0, b"first\nsecond\x1b[0m\x0c")
        with (
            patch.object(ocr.sys, "platform", "linux"),
            patch.object(ocr.shutil, "which", return_value="/usr/bin/tesseract"),
            patch.object(ocr, "run_engine", return_value=result) as run,
        ):
            self.assertEqual(ocr.recognize(self.stub), "first\nsecond?[0m")
            run.assert_called_once_with(
                ["/usr/bin/tesseract", "stdin", "stdout", "-l", "eng"], self.stub
            )

    def test_no_text_or_engine(self):
        with (
            patch.object(ocr.sys, "platform", "darwin"),
            patch.object(ocr.shutil, "which", return_value=None),
        ):
            with self.assertRaisesRegex(ValueError, "Tesseract"):
                ocr.recognize(self.stub)
        with (
            patch.object(ocr.shutil, "which", return_value="tesseract"),
            patch.object(ocr, "run_engine", return_value=subprocess.CompletedProcess([], 0, b"\n")),
        ):
            with self.assertRaisesRegex(ValueError, "detect any text"):
                ocr.recognize(self.stub)

    def test_timeout(self):
        with patch.object(
            ocr.subprocess, "run", side_effect=subprocess.TimeoutExpired("adapter", 45)
        ):
            with self.assertRaisesRegex(ValueError, "timed out"):
                ocr.run_engine(["adapter"], self.stub)


if __name__ == "__main__":
    unittest.main()
