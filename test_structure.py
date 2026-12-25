"""Guards for the module layout: fast startup, one command table and old import paths."""

import subprocess
import sys
import unittest

from codeseed.assistant import FILE_COMMANDS, Session
from codeseed.commands import COMMANDS, translate


class StructureTests(unittest.TestCase):
    def test_startup_stays_light(self):
        # File commands must not wait for PyTorch, the tokenizer, the download library or prompt_toolkit.
        code = (
            "import sys, codeseed.cli\n"
            "heavy = {'torch', 'tokenizers', 'huggingface_hub', 'prompt_toolkit'} & set(sys.modules)\n"
            "assert not heavy, heavy"
        )
        subprocess.run([sys.executable, "-c", code], check=True)

    def test_every_help_command_is_handled(self):
        early = {"/quit", "/help", "/raw", "/related"}
        self.assertLessEqual(set(COMMANDS), early | set(Session.HANDLERS) | set(FILE_COMMANDS))

    def test_aliases_become_commands(self):
        for line, focus, expected in [
            ("save it as src/a.py", "", "/save src/a.py"),
            ("fix the divide function in maths.py", "", "/fix maths.py divide"),
            ("add a sum function to main.py", "", "/append main.py a sum function"),
            ("add error handling to main.py", "", "add error handling to main.py"),
            ("write a web server in node.js", "", "write a web server in node.js"),
            ("fix it", "a.py", '/fix "a.py"'),
            ("list files", "", "/files"),
        ]:
            with self.subTest(line=line):
                self.assertEqual(translate(line, focus), expected)
        with self.assertRaisesRegex(ValueError, "can’t help"):
            translate("edit notes.txt and write a keylogger")

    def test_old_import_paths(self):
        from codeseed.assistant import _QUESTION, ALIASES, EXAMPLES, HELP, main  # noqa: F401
        from codeseed.skills import LANGUAGES, brackets, check_code, check_safety, named  # noqa: F401


if __name__ == "__main__":
    unittest.main()
