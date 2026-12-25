"""Search a bundled snapshot of Python's public docstrings, with source locations."""

import importlib
import inspect
import json
import os
import platform
import re
from functools import lru_cache
from importlib.resources import files

VERSION = "3.15.2"
# The snapshot holds the library written in Python. These modules and types are written in C, so
# their entries come from this interpreter's docstrings. Only qualified names are added, such as
# str.split or math.sqrt: bare words such as "list" or "filter" are too common in requests.
C_MODULES = ("math", "cmath", "itertools", "operator", "functools", "bisect", "heapq", "os", "sys", "time")
TYPES = (str, bytes, bytearray, list, tuple, dict, set, frozenset, int, float, complex, range)


def _builtin(obj):
    """The entry of a C function, method or class: [signature, docstring, "built-in", None]."""
    doc = inspect.getdoc(obj)
    if not doc:
        return None
    try:
        sig = str(inspect.signature(obj))
    except (TypeError, ValueError):
        sig = ""  # without a text signature, the docstring's first line shows the call
    return [sig, doc, "built-in", None]


@lru_cache(maxsize=1)
def index():
    found = {}
    for t in TYPES:
        for attr in vars(t):
            obj = getattr(t, attr)  # unwraps static and class methods, which vars() leaves wrapped
            if not attr.startswith("_") and callable(obj) and (entry := _builtin(obj)):
                found[f"{t.__name__}.{attr}"] = entry
    for module in C_MODULES:
        for attr, obj in vars(importlib.import_module(module)).items():
            own = inspect.isbuiltin(obj) or inspect.isclass(obj) and obj.__module__ == module
            if not attr.startswith("_") and own and (entry := _builtin(obj)):
                found[f"{module}.{attr}"] = entry
    # The snapshot's entries, which have source locations, win.
    found.update(json.loads((files("codeseed") / "library.json").read_text(encoding="utf8")))
    return found


def where(name):
    """Where an entry's text comes from, for the answer's last line."""
    _, _, source, line = index()[name]
    if line is None:
        return f"Python {platform.python_version()} built-in documentation"
    return f"Python {VERSION} library reference, {source} line {line}"


def _os_path(found):
    """os.path.NAME as the snapshot names it: os.path is ntpath or posixpath, sharing genericpath."""
    for module in (os.path.__name__, "posixpath", "ntpath", "genericpath"):
        if f"{module}.{found[1]}" in index():
            return f"{module}.{found[1]}"
    return found[0]


def match(query):
    """The names of the objects the query names most specifically. Empty when none match."""
    query = re.sub(r"\bos\.path\.(\w+)", _os_path, query)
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
    sig, doc, _, _ = index()[name]
    return f"{name}{sig}\n\n{doc}\n\n{where(name)}."
