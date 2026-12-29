"""Research: look up examples in the official docs when the model isn't confident in its answer.

Each docs site's own index is downloaded and matched on this computer, so the request never leaves it.
Only the index and the chosen pages are fetched, and only after the user agreed once.
"""

import hashlib
import json
import math
import os
import re
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path

from .tools import STOP, coverage, words

INDEX_LIMIT = 8 * 1024 * 1024  # Python's search index is about 4 MB
# The least share of the request's words a docs example must cover to reach the model.
# shortcut: untuned, unlike the local pack's TAU; tune it on development requests if research misfires
MIN_COVERAGE = 0.4
# Python docs pages about CPython itself rather than about using the language and its library.
SKIP = (
    "whatsnew/", "c-api/", "extending/", "faq/", "using/", "installing/", "distributing/", "deprecations/",
    "license", "bugs", "about", "copyright", "glossary", "contents", "genindex", "py-modindex", "search",
)


def settings():
    """The settings file, next to the environment the npm launcher creates."""
    return Path(os.environ.get("CODESEED_HOME") or Path.home() / ".codeseed") / "settings.json"


def enabled():
    """True or False once the user chose, None before."""
    try:
        value = json.loads(settings().read_text(encoding="utf8")).get("research")
    except (OSError, ValueError, AttributeError):
        return None
    return value if isinstance(value, bool) else None


def remember(on):
    path = settings()
    try:
        data = json.loads(path.read_text(encoding="utf8"))
    except (OSError, ValueError):
        data = {}
    data = {**(data if isinstance(data, dict) else {}), "research": on}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf8")


def _terms(query):
    return [w for w in dict.fromkeys(words(query)) if len(w) > 2 and w not in STOP]


def _index(url):
    """A docs site's index, downloaded at most once a week."""
    from . import net

    path = net.cache() / ("index-" + hashlib.sha256(url.encode()).hexdigest() + ".txt")
    try:
        if time.time() - path.stat().st_mtime < net.DAYS * 86400:
            return path.read_text(encoding="utf8")
    except OSError:
        pass  # not downloaded yet, or too old
    text, *_ = net.get(url, limit=INDEX_LIMIT)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf8")
    except OSError:
        pass  # an index that can't be kept is only downloaded again
    return text


def _stems(word):
    """The forms Sphinx's English stemmer may have stored a word as, such as "sort" for "sorting"."""
    forms = [word] + [word[: -len(end)] for end in ("ing", "ed", "es", "s") if word.endswith(end) and len(word) > len(end) + 2]
    return forms + [word[:-1] + "i"] if word.endswith("y") else forms


def python_pages(query):
    """The 2 docs.python.org pages whose words, and above all whose titles, match the request best."""
    text = _index("https://docs.python.org/3/searchindex.js")
    data = json.loads(text[text.index("(") + 1 : text.rindex(")")])
    names, scores = data["docnames"], Counter()
    for word in _terms(query):
        for table, weight in ((data["terms"], 1), (data["titleterms"], 3)):
            hits = next((table[f] for f in _stems(word) if f in table), None)
            hits = [hits] if isinstance(hits, int) else hits or []
            for doc in hits:
                scores[doc] += weight * math.log(len(names) / len(hits))  # rare words count most
    pages = [names[d] for d, _ in scores.most_common() if not names[d].startswith(SKIP)]
    return [f"https://docs.python.org/3/{page}.html" for page in pages[:2]]


def _best(query, items, base):
    """The 2 items whose names share the most words with the request, shortest path first, as addresses."""
    wanted = set(_terms(query))
    scored = sorted(((len(wanted & set(words(name))), -len(path), path) for path, name in items), reverse=True)
    return [base + path for shared, _, path in scored if shared][:2]


# Everyday words for what Rust names differently. Sorting is a method of slices, which have a page.
RUST_WORDS = {"vector": "vec", "list": "vec", "dictionary": "hash map", "dict": "hash map", "sort": "slice"}


def rust_pages(query):
    query = " ".join(RUST_WORDS.get(w, w) for w in words(query))
    text = _index("https://doc.rust-lang.org/std/all.html")
    items = re.findall(r'<a href="([\w/.]+\.html)">([\w:]+)</a>', text)
    return _best(query, [(path, name.rsplit("::", 1)[-1]) for path, name in items], "https://doc.rust-lang.org/std/")


def go_pages(query):
    text = _index("https://pkg.go.dev/std")
    packages = set(re.findall(r'href="/([a-z0-9/]+)@go[\d.]+"', text))
    items = [(p, p.replace("/", " ")) for p in packages if not {"internal", "vendor"} & set(p.split("/"))]
    return _best(query, items, "https://pkg.go.dev/")


PAGES = {"Python": python_pages, "Rust": rust_pages, "Go": go_pages}


def find(query, language):
    """Up to 2 docs examples that cover the request best. A failed download finds nothing."""
    from . import net

    try:
        urls = PAGES[language](query)
    except (ValueError, KeyError, TypeError):
        return []
    refs = []
    for url in urls:
        try:
            refs += net.fetch(url, language)
        except ValueError:
            continue  # one page that fails leaves the other
    # pkg.go.dev shows each example's printed output in a block of its own, which is not code.
    scored = [replace(r, score=coverage(query, r)) for r in refs if not r.code.startswith("Output:")]
    return sorted((r for r in scored if r.score >= MIN_COVERAGE), key=lambda r: -r.score)[:2]
