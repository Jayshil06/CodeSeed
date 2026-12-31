"""End-to-end regression checks with published, portable weights."""

import ast
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from codeseed import assets
from codeseed.assistant import Session
from codeseed.language import Language

STUDENT = "make an student creat update delet api"


def setUpModule():
    # These tests drive the 1.x code model. CodeSeed 1.3, the default, is tested in test_chat.py.
    pin = patch.object(assets, "selected", "codeseed-1.2")
    pin.start()
    unittest.addModuleCleanup(pin.stop)


class LanguageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.language = Language()

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.s = Session(temp.name, lambda diff: True, interactive=False)
        self.s.language = self.language

    def test_greeting(self):
        note, code = self.s.respond("hii")
        self.assertRegex(note, r"^(Hi|Hey|Hello)!")
        self.assertIsNone(code)

    def test_student_api(self):
        note, code = self.s.respond(STUDENT)
        self.assertIn("/students", note)
        sample = (Path(__file__).parent / "samples/student_api.py").read_text(encoding="utf8")
        self.assertEqual(ast.dump(ast.parse(sample)), ast.dump(ast.parse(code)))

    def test_changes(self):
        self.s.respond(STUDENT)
        self.s.respond("add phone and age")
        note, code = self.s.respond("remove grade")
        self.assertEqual(
            list(self.s.program.columns), ["name", "email", "roll_number", "phone", "age"]
        )
        self.assertIn("age: int", code)
        self.assertIn("migration", note)
        self.assertNotIn("    grade:", code)
        self.assertRaises(ValueError, self.s.respond, "remove grade")

    def test_saved_api(self):
        with redirect_stdout(StringIO()):
            self.s.route("/new example.py " + STUDENT)
            self.s.route("add phone and age")
            self.s.route("/save updated.py")
        self.assertIn('RESOURCE = "students"', self.s.ws.read("example.py"))
        self.assertIn("    age: int", self.s.ws.read("updated.py"))
        self.assertNotIn("    age: int", self.s.ws.read("example.py"))

    def test_pipeline(self):
        _, code = self.s.respond("sum the squares of unique even numbers")
        expected = """def process(values):
    data = [x for x in values if x % 2 == 0]
    data = list(dict.fromkeys(data))
    data = [x ** 2 for x in data]
    return sum(data)"""
        self.assertEqual(ast.dump(ast.parse(expected)), ast.dump(ast.parse(code)))

    def test_docs(self):
        with redirect_stdout(StringIO()) as out:
            self.s.route("explain json.dumps")
        self.assertIn("json.dumps(", out.getvalue())

    def test_field_label_context(self):
        self.s.respond("hi there, can you create a student API?")
        _, code = self.s.respond("add a column for date_of_birth")
        self.assertIn("    date_of_birth: str", code)
        self.assertIn('RESOURCE = "students"', code)

    def test_ambiguous_entities(self):
        for q, name in [
            ("I need the full CRUD for my books in Python", "books"),
            ("please code a customer api in python with sqlite storage", "customers"),
        ]:
            with self.subTest(q=q):
                note, code = self.s.respond(q)
                self.assertIn(f'RESOURCE = "{name}"', code)

    def test_clarification(self):
        self.assertIsNone(self.s.respond("make an api")[1])
        self.assertIn('RESOURCE = "colleges"', self.s.respond("college")[1])

    def test_app(self):
        try:
            from fastapi.testclient import TestClient

            from samples import student_api as api
        except ImportError as err:
            self.skipTest(f"Optional FastAPI demo dependencies: {err}")
        with tempfile.TemporaryDirectory() as td, TestClient(api.app) as client:
            prev = api.DB
            self.addCleanup(setattr, api, "DB", prev)
            api.DB = Path(td) / "temp.sqlite3"
            rec = dict(name="Ada", email="ada@example.com", roll_number="101", grade="A")
            url = "/students"
            self.assertEqual(client.post(url, json={**rec, "email": "bad"}).status_code, 422)
            self.assertEqual(client.post(url, json={**rec, "name": "  "}).status_code, 422)
            created = client.post(url, json=rec)
            self.assertEqual(created.status_code, 201)
            single = f"{url}/{created.json()['id']}"
            self.assertEqual(client.post(url, json=rec).status_code, 409)
            self.assertEqual(client.get(url).json(), [created.json()])
            self.assertEqual(client.get(url + "?limit=0").status_code, 422)
            self.assertEqual(client.get(single).json(), created.json())
            self.assertEqual(client.put(single, json={**rec, "grade": "B"}).json()["grade"], "B")
            self.assertEqual(client.get(single).json()["grade"], "B")
            self.assertEqual(client.delete(single).status_code, 204)
            self.assertEqual(client.get(single).status_code, 404)
            self.assertEqual(client.get(url).json(), [])
            self.assertEqual(client.delete(single).status_code, 404)
            self.assertEqual(client.put(single, json=rec).status_code, 404)
