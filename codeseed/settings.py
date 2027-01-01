"""CodeSeed's settings, kept in one JSON file next to the environment the npm launcher creates."""

import json
import os
from pathlib import Path

# Each setting: what it does, its values, and the value before the user chooses one.
# The model's values are the model names, which /settings reads from assets.
OPTIONS = {
    "model": "The model for new sessions. /model changes it too",
    "research": "Search the official docs when the model is unsure",
    "updates": "Check once a day whether a newer CodeSeed is out",
    "mode": "The mode new sessions start in. Shift+Tab or /mode changes it for a session",
}
VALUES = {"research": ("ask", "on", "off"), "updates": ("on", "off"), "mode": ("manual", "auto", "plan")}
DEFAULTS = {"research": "ask", "updates": "on", "mode": "manual"}


def home():
    return Path(os.environ.get("CODESEED_HOME") or Path.home() / ".codeseed")


def path():
    return home() / "settings.json"


def load():
    """All saved settings. A missing or damaged file holds none."""
    try:
        data = json.loads(path().read_text(encoding="utf8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def get(name):
    """A setting's saved value, or its default. A value that isn't one of its choices counts as unset."""
    value = load().get(name)
    choices = VALUES.get(name)
    return value if isinstance(value, str) and (choices is None or value in choices) else DEFAULTS.get(name)


def put(name, value):
    data = {**load(), name: value}
    path().parent.mkdir(parents=True, exist_ok=True)
    path().write_text(json.dumps(data, indent=2), encoding="utf8")
