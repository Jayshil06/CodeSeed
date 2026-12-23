"""Bind learned resource and column slots to validated Python identifiers."""

import keyword
import re
from dataclasses import dataclass


def plural(word):
    if word.endswith(("ss", "sh", "ch", "x", "z")):
        return word + "es"
    if word.endswith("s"):
        return word
    if re.search("[^aeiou]y$", word):
        return word[:-1] + "ies"
    return word + "s"


def safe_name(value):
    if (
        not re.fullmatch("[a-z][a-z0-9_]{0,62}", value)
        or value.startswith("model_")
        or keyword.iskeyword(value)
    ):
        raise ValueError(f"Please use a simple Python identifier instead of {value!r}.")
    return value


def column_name(value):
    if keyword.iskeyword(value) or value in (
        "dict",
        "json",
        "schema",
        "copy",
        "validate",
        "construct",
        "parse_obj",
        "parse_raw",
        "parse_file",
        "from_orm",
        "update_forward_refs",
        "schema_json",
    ):
        value += "_name"
    return safe_name(value)


def field_line(name, kind):
    base = {
        "email": "EmailStr",
        "int": "int = Field(ge=0)",
        "float": "float = Field(allow_inf_nan=False)",
        "bool": "bool = " + ("True" if name == "active" else "False"),
        "str": "str = Field(min_length=1, max_length=200)",
    }
    return "    " + name + ": " + base[kind]


@dataclass
class Program:
    resource: str
    columns: dict
    template: str

    @classmethod
    def from_result(cls, result, config):
        entities = [w for w, t, p in result.labels if t == "resource" and p > 0.45]
        if len(entities) != 1:
            raise ValueError("I need one record type. What should this API manage?")
        word = entities[0]
        aliases = config.get("aliases", {})
        resource = next((name for name, names in aliases.items() if word in names), plural(word))
        resource = safe_name(resource)
        predicted = dict((w, k) for w, k, p in result.labels if k != "resource" and p > 0.45)
        defaults = re.findall(r"^    @field:([a-z_]+)$", result.text, re.M)
        if not defaults and "    @custom" not in result.text:
            raise ValueError("I couldn't infer a complete schema. Please give the field names.")
        fields = predicted or {x: config["fields"][x] for x in defaults}
        fields = {column_name(k): v for k, v in fields.items() if k != "id"}
        if not fields:
            raise ValueError("Which fields do you want besides the automatic id?")
        if len(fields) > 20:
            raise ValueError("Please use up to 20 fields besides the generated id.")
        code = re.sub(
            r"(?:^    @(?:field:[a-z_]+|custom)\n)+", "    @schema\n", result.text, flags=re.M
        )
        return cls(resource, fields, code)

    def change(self, result):
        names = {
            column_name(w): k
            for w, k, p in result.labels
            if k != "resource" and p > 0.45 and w != "id"
        }
        if not names:
            raise ValueError(
                "Which field should I change? Use a name such as phone or postal_code."
            )
        updated = self.columns.copy()
        for name, kind in names.items():
            if result.intent == "add":
                updated[name] = kind
            elif name in updated:
                del updated[name]
            else:
                raise ValueError(f"{name} is not a field on /{self.resource}.")
        if not updated or len(updated) > 20:
            raise ValueError("Keep between 1 and 20 fields besides the generated id.")
        return Program(self.resource, updated, self.template)

    def render(self):
        columns = "\n".join(field_line(name, kind) for name, kind in self.columns.items())
        key = next(
            (k for k in ("email", "roll_number", "sku", "isbn", "code") if k in self.columns), None
        )
        expr = f"str(data.{key}).casefold()" if key else "None"
        code = (
            self.template.replace("@resource", self.resource)
            .replace("    @schema", columns)
            .replace("@unique_value", expr)
        )
        if not key:
            code = code.replace("label TEXT UNIQUE NOT NULL", "label TEXT UNIQUE")
        else:
            code = code.replace("Duplicate unique value", "Duplicate " + key)
        markers = [
            'RESOURCE = "' + self.resource + '"',
            "class Input(",
            "class Record(",
            "def unique_value(",
            "def database(",
            "def read_record(",
            "def create(",
            "def list_records(",
            "def get(",
            "def replace(",
            "def delete(",
            "@app.post(",
            "@app.put(",
            "@app.delete(",
        ]
        if (
            not all(code.count(s) == 1 for s in markers)
            or code.count("@app.get(") != 2
            or "@schema" in code
        ):
            raise ValueError(
                "Some endpoints were incomplete. Try a shorter description of the API."
            )
        try:
            compile(code, "<generated API>", "exec")
        except SyntaxError as error:
            raise ValueError(
                "The generated API did not compile. Please use a shorter request."
            ) from error
        note = (
            f"I built a FastAPI example for /{self.resource} with " + ", ".join(self.columns) + ". "
        )
        note += f"The {key} field must be unique. " if key else ""
        note += "It uses local SQLite without authentication. Use sample data only."
        return note, code
