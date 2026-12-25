"""References for the model: the trust boundary, the prompt format and the local reference pack.

A reference is data. It is never run or imported, and clean() filters it before the model or the
terminal sees it. Training builds its prompts with context() too, so the formats cannot drift apart.
"""

import re
import time
import zlib
from dataclasses import dataclass, replace
from difflib import SequenceMatcher
from pathlib import Path

from . import assets, reference
from .references import index, link
from .safety import EMAIL, SECRET, check_safety
from .workspace import visible

PACK = "references.db"
MAX_CODE = 4096  # bytes of code per reference, before tokenization
# Licenses whose code may reach the model. CC BY-SA is left out: it needs a share-alike notice.
LICENSES = {
    "mit",
    "apache-2.0",
    "bsd-2-clause",
    "bsd-3-clause",
    "isc",
    "cc0-1.0",
    "unlicense",
    "cc-by-4.0",
    "odc-by",
    "odc-by-1.0",
    "psf-2.0",
}
# SPDX ids of the projects in data/projects.json, read from their notices/ files at those revisions.
PROJECT_LICENSES = {
    "attrs": "MIT",
    "black": "MIT",
    "boltons": "BSD-3-Clause",
    "click": "BSD-3-Clause",
    "fastapi": "MIT",
    "flask": "BSD-3-Clause",
    "httpx": "BSD-3-Clause",
    "itsdangerous": "BSD-3-Clause",
    "jinja": "BSD-3-Clause",
    "more-itertools": "MIT",
    "packaging": "Apache-2.0 OR BSD-2-Clause",
    "pytest": "MIT",
    "requests": "Apache-2.0",
    "rich": "MIT",
    "urllib3": "MIT",
    "werkzeug": "BSD-3-Clause",
}
# shortcut: a pattern list that rewording can bypass, so references are also never run
DANGER = re.compile(
    # Piping a download into a shell or an interpreter
    r"(?i)\b(?:curl|wget|iwr|irm|invoke-webrequest|invoke-restmethod)\b[^\n]*\|\s*(?:sudo\s+)?"
    r"(?:(?:ba|z|da|k)?sh|python[\d.]*|perl|ruby|node|iex|invoke-expression)\b"
    r"|\b(?:iex|invoke-expression)\b[^\n]*(?:downloadstring|webclient|\biwr\b|\birm\b|invoke-web)"
    # Running downloaded or decoded data
    r"|\b(?:exec|eval)\s*\([^\n]*(?:base64|b64decode|a85decode|unhexlify|fromhex|decompress|"
    r"gzinflate|marshal|pickle|urlopen|urlretrieve|requests\.|httpx\.|fetch\(|atob\(|\.decode\()"
    # Reverse shells. dup2 alone is ordinary output capture, so it needs a socket and a shell too.
    r"|/dev/tcp/|\b(?:nc|ncat|netcat)\b[^\n]*\s-[a-z]*e\s"
    r"|\A(?=[\s\S]*\bsocket\b)(?=[\s\S]*\bdup2\s*\()(?=[\s\S]*(?:/bin/(?:ba|z)?sh\b|pty\.spawn))"
    # Deleting the whole disk or home folder
    r"|\brm\s+(?:-[-\w]+\s+)+(?:/|~|\$home|\$\{home\})/?\*?(?![\w./-])"
)
# The contentless index holds only words. The text, with the code zlib-compressed, lives in refs.
SCHEMA = """
CREATE TABLE refs (id INTEGER PRIMARY KEY, key TEXT UNIQUE, title TEXT, code BLOB,
    language TEXT, source TEXT, license TEXT, url TEXT);
CREATE VIRTUAL TABLE terms USING fts5(title, identifiers, content='');
"""
FIND = """
SELECT refs.title, refs.code, refs.language, refs.source, refs.license, refs.url
FROM terms JOIN refs ON refs.id = terms.rowid
WHERE terms MATCH ?1 AND (?2 IS NULL OR refs.language = ?2)
ORDER BY bm25(terms, 1.0, 0.3), refs.id LIMIT ?3
"""


@dataclass(frozen=True)
class Reference:
    title: str  # one line: the example's request, an API signature or a page title
    code: str  # data for the model: never run, never imported
    language: str  # a name from skills.LANGUAGES, such as "Python"
    source: str  # "CodeSeed exercise", "psf/requests src/requests/utils.py", ...
    license: str  # an SPDX id such as "MIT", or "unknown"
    url: str
    score: float = 0.0  # coverage() of the request, 0 to 1


def words(text):
    """Lowercase words with snake_case and camelCase split and a plural s dropped."""
    text = re.sub(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", " ", text)
    return [
        w[:-1] if len(w) > 3 and w[-1] == "s" and w[-2] not in "su" else w
        for w in re.findall(r"[^\W_]+", text.casefold())
    ]


# Words about how to answer rather than what to answer. They neither search nor count for coverage.
STOP = set(
    words(
        "a an and are as at be by can do does for from given has have how i if in into is it its me "
        "my of on or our please should so that the their them then this to was we what when which "
        "will with you your write create make implement return function method code program script "
        "python using use"
    )
)


def _content(text):
    return [w for w in words(text) if len(w) > 1 and w not in STOP]


def coverage(request, ref):
    """The share of the request's content words found in the reference's title or code, 0 to 1."""
    wanted = set(_content(request))
    if not wanted:
        return 0.0
    return len(wanted & set(words(ref.title + "\n" + ref.code))) / len(wanted)


def _visible(text):
    return visible(text.replace("\r\n", "\n"))


def _cap(code):
    """Whole lines within MAX_CODE bytes, with a "..." line if cut. One overlong line gives ""."""
    data = code.encode()
    if len(data) <= MAX_CODE:
        return code
    head = data[: MAX_CODE - 4].decode(errors="ignore")
    return head[: head.rfind("\n")] + "\n..." if "\n" in head else ""


def clean(ref, user_supplied=False):
    """Return a copy that is safe to show and to give the model, or None to drop the reference.

    Every reference passes through here, local or fetched. user_supplied means the user typed its
    address, the only case where an unknown license is allowed.
    """
    title = " ".join(_visible(ref.title).split())
    code = _visible(ref.code)
    license = _visible(ref.license).strip()
    allowed = any(part.casefold() in LICENSES for part in license.split(" OR "))
    if not (allowed or user_supplied and license.casefold() == "unknown"):
        return None
    if SECRET.search(title + "\n" + code) or DANGER.search(title + "\n" + code):
        return None
    try:
        check_safety(title)
    except ValueError:
        return None
    # "<|end|>" would encode to a model marker, and a "Request:" line would forge the prompt format.
    lines = code.replace("<|", "< |").split("\n")
    code = "\n".join(
        s.rstrip() for s in lines if not s.lstrip().startswith(("Request:", "Reference:"))
    )
    code = _cap(EMAIL.sub("user@example.com", code).strip("\n"))
    if not code.strip():
        return None
    return replace(
        ref,
        title=EMAIL.sub("user@example.com", title.replace("<|", "< |")),
        code=code,
        language=_visible(ref.language),
        source=_visible(ref.source),
        license=license,
        url=_visible(ref.url),
    )


def _block(ref, room, size):
    """The "Reference: <title>" line and the whole code lines that fit in room tokens."""
    head = "Reference: " + ref.title[:120]
    lines = ref.code.split("\n")

    def text(n):
        return "\n".join([head, *lines[:n]] + (["..."] if n < len(lines) else []))

    n, used = 0, size(text(0) + "\n\n")
    for line in lines:
        used += size(line + "\n")
        if used > room:
            break
        n += 1
    while n and size(text(n) + "\n\n") > room:
        n -= 1
    return text(n) if n else None


def context(request, refs, tok, reserve=320, window=1024):
    """The prompt for a request and its references, which come best first and go in weakest first.

    The best reference sits next to the request, so a window that starts late cuts the weakest.
    Without references, or without room for them, the request is returned unchanged. tok needs only
    encode(text).ids. Training builds its examples with this function, so it must stay deterministic.
    """

    def size(text):
        return len(tok.encode(text).ids)

    limit = window - reserve - 4  # [BOS], [SEP], [EOS] and one to spare
    tail = "Request: " + request.strip()
    room = min(480, limit - size(tail))
    blocks = []
    for ref in refs[:2]:
        if room < 48:
            break
        if block := _block(ref, min(240, room), size):
            blocks.append(block)
            room -= size(block + "\n\n")
    while blocks:
        prompt = "\n\n".join([*reversed(blocks), tail])
        if size(prompt) <= limit:
            return prompt
        blocks.pop()  # BPE merges across the joins pushed it over, so drop the weakest
    return request


def copied(answer, refs):
    """Stretches of the answer that repeat a reference, as (index in refs, first line, last line).

    Lines count from 1 and are compared stripped, skipping blank lines. A stretch counts from 5
    lines or 150 characters, about the window of Copilot's code referencing.
    """
    kept = [(n, s.strip()) for n, s in enumerate(answer.split("\n"), 1) if s.strip()]
    mine = [s for _, s in kept]
    found = []
    for i, ref in enumerate(refs):
        theirs = [s.strip() for s in ref.code.split("\n") if s.strip()]
        for a, _, size in SequenceMatcher(None, mine, theirs, autojunk=False).get_matching_blocks():
            if size >= 5 or size and sum(map(len, mine[a : a + size])) >= 150:
                found.append((i, kept[a][0], kept[a + size - 1][0]))
    return found


def create_pack(path):
    """Create an empty reference pack and return its open connection, for add()."""
    import sqlite3

    conn = sqlite3.connect(path)
    conn.executescript(SCHEMA)
    return conn


def add(conn, refs):
    """Clean and store references in a pack. Returns how many were stored.

    References that clean() drops and repeats of the same title and code are skipped.
    """
    import hashlib

    added = 0
    for ref in filter(None, map(clean, refs)):
        same = f"{ref.title}\0{' '.join(ref.code.split())}".encode()
        cur = conn.execute(
            "INSERT OR IGNORE INTO refs (key, title, code, language, source, license, url)"
            " VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                hashlib.blake2b(same, digest_size=8).hexdigest(),
                ref.title,
                zlib.compress(ref.code.encode(), 9),
                ref.language,
                ref.source,
                ref.license,
                ref.url,
            ),
        )
        if cur.rowcount:
            conn.execute(
                "INSERT INTO terms (rowid, title, identifiers) VALUES (?, ?, ?)",
                (
                    cur.lastrowid,
                    " ".join(_content(ref.title)),
                    " ".join(dict.fromkeys(_content(ref.code))),
                ),
            )
            added += 1
    conn.commit()
    return added


def search(pack, query, language="Python", count=8, seconds=1.0):
    """Up to count cleaned references from a pack, best BM25 match first, scored by coverage().

    pack is a path, opened read-only, or an open connection. language None matches every language.
    A search that takes longer than seconds returns [].
    """
    import sqlite3  # loaded on first use, like the other heavy modules, so the CLI starts fast

    # shortcut: only the first 32 content words search, enough for a request but not a whole file
    terms = list(dict.fromkeys(_content(query)))[:32]
    if not terms:
        return []
    if isinstance(pack, sqlite3.Connection):
        db = pack
    else:
        db = sqlite3.connect(Path(pack).resolve().as_uri() + "?mode=ro", uri=True)
        # Reading the pack through a memory map makes a search about a third faster. A full pack of
        # about 200k rows took around 0.4 s on a slow laptop, so the limit allows 1 s.
        db.execute("PRAGMA mmap_size = 268435456")
    deadline = time.monotonic() + seconds
    db.set_progress_handler(lambda: time.monotonic() > deadline, 1000)
    try:
        # Each word is quoted, so the request's text can't use FTS5 operators or break its syntax.
        query_text = " OR ".join(f'"{t}"' for t in terms)
        rows = db.execute(FIND, (query_text, language, count * 4)).fetchall()
    except sqlite3.OperationalError:
        if time.monotonic() > deadline:
            return []
        raise
    finally:
        db.set_progress_handler(None, 0)
        if db is not pack:
            db.close()
    found, seen = [], set()
    for title, code, *rest in rows:
        ref = clean(Reference(title, zlib.decompress(code).decode(), *rest))
        key = ref and " ".join(ref.code.split())
        if ref and key not in seen:
            seen.add(key)
            found.append(replace(ref, score=coverage(query, ref)))
    return found[:count]


def pack_path():
    """The reference pack in the package folder or the download cache, or None. Never downloads."""
    if path := assets.local(PACK):
        return Path(str(path))
    _, repo, revision = assets.MODELS[assets.selected]
    cached = assets.hub().try_to_load_from_cache(repo, PACK, revision=revision)
    return Path(cached) if isinstance(cached, str) else None


def _example(r):
    """A row of references.jsonl as a Reference."""
    if r["project"] == "CodeSeed":
        url = "https://github.com/Jayshil06/CodeSeed"
        return Reference(r["title"], r["answer"], "Python", "CodeSeed exercise", "MIT", url)
    source = r["url"].removeprefix("https://github.com/") + " " + r["file"]
    license = PROJECT_LICENSES.get(r["project"], "unknown")
    return Reference(r["title"], r["answer"], "Python", source, license, link(r))


def examples(query, language="Python", count=8):
    """Up to count cleaned examples for a request, best match first, scored by coverage().

    They come from the reference pack when one is installed, otherwise from the CodeSeed 1.1
    example index (references.jsonl), which holds only Python.
    """
    import sqlite3

    if path := pack_path():
        try:
            return search(path, query, language, count)
        except (sqlite3.Error, zlib.error, ValueError):
            pass  # a damaged pack, or a SQLite build without FTS5: use the older index
    if language != "Python":
        return []
    found = (clean(_example(r)) for _, r in index().search(query, count))
    return [replace(r, score=coverage(query, r)) for r in found if r]


def docs(query):
    """The bundled Python docs entry the request names, as a cleaned reference, or None."""
    names = reference.match(query)
    if len(names) != 1:
        return None
    name = names[0]
    sig, doc, _, _ = reference.index()[name]
    module = name.split(".")[0]
    page = "stdtypes" if module in {t.__name__ for t in reference.TYPES} else module
    # shortcut: private modules such as ntpath have no page of their own, so their links miss
    url = f"https://docs.python.org/3/library/{page}.html#{name}"
    where = reference.where(name)
    code = name + sig + "\n" + doc.split("\n\n")[0]
    ref = clean(Reference(name, code, "Python", where, "PSF-2.0", url))
    return ref and replace(ref, score=coverage(query, ref))
