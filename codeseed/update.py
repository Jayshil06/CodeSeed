"""Tell the user when a newer CodeSeed is on PyPI, as other command-line tools do.

The notice comes from the last check, so starting never waits on the network. A check runs at most once
a day, in the background, and asks pypi.org for the latest version number only.
"""

import json
import os
import re
import sys
import threading
import time

from . import settings

URL = "https://pypi.org/pypi/codeseed/json"
DAY = 24 * 3600


def _state():
    return settings.home() / "update.json"


def version(text):
    """A release number as a tuple, or None for a pre-release such as 1.4.0rc1."""
    return tuple(map(int, text.split("."))) if re.fullmatch(r"\d+(?:\.\d+)*", text or "") else None


def how():
    """The command that updates this installation."""
    venv = settings.home() / "venv"
    try:
        npm = os.path.samefile(sys.prefix, venv)
    except OSError:
        npm = False
    if npm:
        return "npm install -g codeseed-cli@latest"
    return "pipx upgrade codeseed" if "pipx" in sys.prefix.lower() else "python -m pip install --upgrade codeseed"


def check():
    """Ask PyPI for the latest version and keep the answer. Failures are kept too, so they aren't retried at once."""
    from . import net

    try:
        text, *_ = net.get(URL, timeout=4, accept="application/json")
        latest = json.loads(text)["info"]["version"]
    except (ValueError, KeyError, TypeError):
        latest = None
    try:
        old = json.loads(_state().read_text(encoding="utf8"))
    except (OSError, ValueError):
        old = {}
    data = {"checked": time.time(), "latest": latest or (old.get("latest") if isinstance(old, dict) else None)}
    try:
        _state().parent.mkdir(parents=True, exist_ok=True)
        _state().write_text(json.dumps(data), encoding="utf8")
    except OSError:
        pass  # the next start checks again


def notice(current):
    """A line about a newer release, from the last check, or None. Starts a check when the last is a day old."""
    if settings.get("updates") == "off" or os.environ.get("CODESEED_NO_UPDATE_CHECK"):
        return None
    try:
        data = json.loads(_state().read_text(encoding="utf8"))
    except (OSError, ValueError):
        data = {}
    data = data if isinstance(data, dict) else {}
    if not isinstance(data.get("checked"), (int, float)) or time.time() - data["checked"] > DAY:
        threading.Thread(target=check, daemon=True).start()
    latest, mine = version(data.get("latest")), version(current)
    if latest and mine and latest > mine:
        return f"CodeSeed {data['latest']} is available (you have {current}). Update: {how()}"
    return None
