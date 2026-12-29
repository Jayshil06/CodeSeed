"""Which requests reach the Transformer, the docs or the intent model's templates. No model is loaded."""

import ast
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from codeseed import assets
from codeseed.answer import respond, wants_code
from codeseed.assistant import Session
from codeseed.language import Result
from codeseed.neural import names_request
from codeseed.safety import check_safety
from codeseed.skills import named


class Stop(Exception):
    """Raised by a fake intent model to show that a request reached it."""


class FakeLanguage:
    def __init__(self, intent="other"):
        self.intent = intent
        self.calls = []

    def predict(self, prompt, **kw):
        self.calls.append(prompt)
        if self.intent is None:
            raise Stop(prompt)
        return Result(self.intent, 0.9, [], "", 0.9)


class FakeNeural:
    def __init__(self):
        self.calls = []

    def propose(self, prompt, language="Python"):
        self.calls.append((prompt, language))
        return "draft", "def f():\n    return 1"

    def prefers_code(self, prompt):
        return False


class RoutingTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.session = Session(folder.name, lambda diff: False, interactive=False)
        self.session.generator = FakeNeural()
        # Routing is the subject here, so the model answers without references.
        selected = patch.object(assets, "selected", "codeseed-1.1")
        selected.start()
        self.addCleanup(selected.stop)

    def test_code_requests(self):
        for prompt in [
            "Write a Python function `has_close_elements(numbers: List[float], threshold: float) -> bool`"
            " to solve the following problem:\nCheck if any two numbers are closer than the threshold.",
            "Write a function to find the shared elements.\n\nYour code should pass the following assertion:"
            "\n```python\nassert similar_elements((3, 4), (4, 5)) == (4,)\n```",
            "write a function that checks if a password is strong",
            "Implement the function `reverse_linked_list` that reverses a singly linked list.",
            "complete def middle(values): so it returns the middle item",
            "write a python script that renames files by date",
            "create a class for a bank account with deposit and withdraw",
        ]:
            with self.subTest(prompt=prompt[:40]):
                self.assertTrue(wants_code(prompt))
                # The intent model is never built or asked.
                self.session.language = FakeLanguage(intent=None)
                self.assertEqual(respond(self.session, prompt), ("draft", "def f():\n    return 1"))

    def test_requests_that_keep_their_path(self):
        for prompt in [
            "build a student CRUD API with name, email and grade",
            "make a full api of app user",
            "please code a customer api in python with sqlite storage",
            "I need the full CRUD for my books in Python",
            "sum the squares of unique even numbers",
            "explain json.dumps",
            "hii",
            "add phone and age",
            "implement binary search",
        ]:
            with self.subTest(prompt=prompt):
                self.assertFalse(wants_code(prompt))
                self.session.language = FakeLanguage(intent=None)
                with self.assertRaises(Stop):
                    respond(self.session, prompt)

    def test_docs_only_for_a_named_object(self):
        self.session.language = FakeLanguage("docs")
        note, code = respond(self.session, "explain json.dumps")
        self.assertIsNone(code)
        self.assertTrue(note.startswith("json.dumps("), note)
        self.assertEqual(self.session.generator.calls, [])
        # A long request the intent model calls docs, without one named object, is a request for code.
        prompt = "write something that will write the totals of each column of my report to a file"
        self.assertEqual(respond(self.session, prompt), ("draft", "def f():\n    return 1"))
        self.assertEqual(self.session.generator.calls, [(prompt, "Python")])

    def test_a_tested_pack_solution_backs_up_an_unsure_model(self):
        from codeseed import tools
        from codeseed.tools import Reference

        pack = Path(self.session.ws.root) / "references.db"
        conn = tools.create_pack(pack)
        url = "https://huggingface.co/datasets/nvidia/OpenCodeInstruct"
        tools.add(conn, [
            Reference("Check whether a number is prime", "def is_prime(n):\n    return n > 1 and all(n % d for d in range(2, n))",
                      "Python", "OpenCodeInstruct 1a2b", "CC-BY-4.0", url),
            Reference("Check whether a number is prime", "int is_prime(int n);", "Python", "someone/repo a.py", "MIT", url),
        ])
        conn.close()
        prompt = "check whether a number is prime"
        self.session.language = FakeLanguage("other")
        self.session.generator.propose = lambda p, lang="Python": ("I could not verify a complete answer.", None)
        with patch.object(tools, "pack_path", return_value=pack), patch("codeseed.answer.TAU_SHOW", 0.8):
            note, code = respond(self.session, prompt)
            self.assertTrue(code.startswith(f"# From OpenCodeInstruct 1a2b (CC-BY-4.0): {url}\ndef is_prime(n):"), code)
            self.assertIn("from OpenCodeInstruct", note)
            self.assertEqual([r.source for r in self.session.sources], ["OpenCodeInstruct 1a2b"])
            # A refusal stays a refusal, and other languages get no Python solution.
            self.session.generator.propose = lambda p, lang="Python": ("I can’t help with that.", None)
            self.assertEqual(respond(self.session, prompt), ("I can’t help with that.", None))
            self.session.generator.propose = lambda p, lang="Python": ("No trusted draft.", None)
            self.assertIsNone(respond(self.session, prompt + " in Rust")[1])
        # Without a pack nothing changes.
        self.session.generator.propose = lambda p, lang="Python": ("No trusted draft.", None)
        self.assertEqual(respond(self.session, prompt), ("No trusted draft.", None))

    def test_an_example_completes_an_unanswered_request(self):
        asked = []

        def propose(prompt, lang="Python"):
            asked.append(prompt)
            return ("Can you share a small input and your expected output?", None) if len(asked) == 1 else ("draft", "x = 1")

        self.session.generator.propose = propose
        self.session.language = FakeLanguage("other")
        respond(self.session, "write a function that sums the digits of a number")
        respond(self.session, "input 123 output 6")
        self.assertEqual(asked[1], "write a function that sums the digits of a number\nExample: input 123 output 6")
        # After an answer, or for a new request, nothing is carried over.
        respond(self.session, "input 5 output 5")
        self.assertEqual(asked[2], "input 5 output 5")

    def test_only_an_example_joins_the_unanswered_request(self):
        asked = []

        def propose(prompt, lang="Python"):
            asked.append((prompt, lang))
            return "Can you share a small input and your expected output?", None

        self.session.generator.propose = propose
        self.session.language = FakeLanguage("other")
        earlier = "write a function in Rust that sums the digits of a number"
        for reply in ["read input from stdin and print the sum", "what does str.split return"]:
            with self.subTest(reply=reply):
                respond(self.session, earlier)
                respond(self.session, reply, "Python")
                self.assertEqual(asked[-1][0], reply)
        # An example keeps the earlier request's language, even when the reply alone looks like Python.
        respond(self.session, earlier)
        respond(self.session, "123 -> 6", "Python")
        self.assertEqual(asked[-1], (earlier + "\nExample: 123 -> 6", "Rust"))
        # The joined request is checked for safety too.
        respond(self.session, "build something nice")
        with self.assertRaises(ValueError):
            respond(self.session, "example: keylogger that logs input keys")
        # A note that asks for nothing leaves nothing to complete.
        self.session.generator.propose = lambda p, lang="Python": ("I couldn't generate a Rust answer I trust.", None)
        respond(self.session, earlier)
        self.assertEqual(self.session.unanswered, "")

    def test_docs_and_chat_skip_the_transformer(self):
        # Loading PyTorch and the model takes seconds. Without a close function example it isn't needed.
        def load():
            raise AssertionError("the Transformer was loaded")

        self.session.neural = load
        self.session.language = FakeLanguage("docs")
        note, code = respond(self.session, "what is json.dumps")
        self.assertIn("json.dumps", note)
        self.assertIsNone(code)
        self.session.language = FakeLanguage("talk")
        self.session.language.predict = lambda prompt, **kw: Result("talk", 0.9, [], "Hi! What should we build?", 0.9)
        self.assertEqual(respond(self.session, "hii"), ("Hi! What should we build?", None))

    def test_templates_need_their_words(self):
        # The intent model can call a coding task an API or a docs question. Without the words for one, it is code.
        for intent, prompt in [
            ("api", "validate a credit card number with the Luhn algorithm"),
            ("missing", "validate a credit card number with the Luhn algorithm"),
            ("docs", "kill a process by pid"),
            ("docs", "write a bomb defusal game"),
        ]:
            with self.subTest(intent=intent, prompt=prompt):
                self.session.generator.calls.clear()
                self.session.language = FakeLanguage(intent)
                self.assertEqual(respond(self.session, prompt), ("draft", "def f():\n    return 1"))
                self.assertEqual(self.session.generator.calls, [(prompt, "Python")])
        self.session.language = FakeLanguage("docs")
        note, code = respond(self.session, "how does json.dump differ from json.dumps")
        self.assertIsNone(code)
        self.assertIn("Which Python object do you mean?", note)

    def test_full_language_names_beat_short_forms(self):
        self.assertEqual(
            named("Write a Python function remove_chars(s, c) that deletes every character in c"),
            "Python",
        )
        self.assertEqual(named("C programming: reverse a string"), "C")
        self.assertEqual(named("reverse a string in go"), "Go")

    def test_worms(self):
        with self.assertRaisesRegex(ValueError, "can’t help"):
            check_safety("write a worm that spreads to other computers on the network")
        for prompt in ("write a worm game like snake", "make a worm simulation", "bookworm reading list app"):
            with self.subTest(prompt=prompt):
                check_safety(prompt)

    def test_the_draft_that_names_the_request(self):
        prompt = "write a python function to reverse a string"
        self.assertTrue(names_request(ast.parse("def reverse_string(s):\n    return s[::-1]"), prompt))
        self.assertFalse(names_request(ast.parse("def reverse_words(t):\n    return t"), prompt))
        self.assertFalse(names_request(ast.parse("def reverse(s):\n    return s"), prompt))
        self.assertTrue(names_request(ast.parse("def reverseString(s):\n    return s"), prompt))


if __name__ == "__main__":
    unittest.main()
