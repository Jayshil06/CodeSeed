"""Search a bundled snapshot of Python's public docstrings, with source locations."""

import json
import re
from functools import lru_cache
from importlib.resources import files

VERSION = "3.15.2"


@lru_cache(maxsize=1)
def index():
    return json.loads((files("codeseed") / "library.json").read_text(encoding="utf8"))


def match(query):
    """The names of the objects the query names most specifically. Empty when none match."""
    normalized = " " + re.sub("[^a-z0-9_]+", " ", query.lower()).strip() + " "
    matches = []
    for name in index():
        path = name.lower().split(".")
        if " " + " ".join(path) + " " in normalized:
            matches.append((len(path) + 2, name))
        elif len(path) >= 3 and " " + " ".join(path[-2:]) + " " in normalized:
            matches.append((2, name))
        elif len(path[-1]) > 3 and " " + path[-1] + " " in normalized:
            matches.append((1, name))
    if not matches:
        return []
    score = max(k for k, _ in matches)
    return [name for k, name in matches if k == score]


def reference(query):
    names = match(query)
    if not names:
        return "I couldn't identify the Python object. Give me its module and name, for example json.dumps or pathlib.Path.read_text."
    if len(names) > 1:
        return "Which Python object do you mean? I found " + ", ".join(names[:6]) + "."
    name = names[0]
    sig, doc, source, line = index()[name]
    return f"{name}{sig}\n\n{doc}\n\nPython {VERSION} library reference, {source} line {line}."
