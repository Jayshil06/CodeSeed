"""Fetch code from one https page that the user names with /web.

Besides the one-time model download, this is CodeSeed's only network use. The page is untrusted data:
its code blocks are cleaned, shown with their source and license, and never run.
"""

import hashlib
import http.client
import ipaddress
import json
import os
import re
import socket
import string
import threading
import time
import urllib.error
import urllib.request
from dataclasses import asdict
from html.parser import HTMLParser
from pathlib import Path, PurePosixPath
from urllib.parse import quote, urlsplit

from . import __version__
from .skills import language_of, named
from .tools import Reference, clean

TIMEOUT = 8  # seconds for the whole page
LICENSE_TIMEOUT = 4
MAX_PAGE = 512 * 1024
MAX_FILE = 16 * 1024  # a plain text or source file is one block
BLOCKS = 4
DAYS = 7  # how long a fetched page is kept
AGENT = f"codeseed/{__version__} (+https://github.com/Jayshil06/CodeSeed)"
BLOB = re.compile(r"https://github\.com/([\w.-]+)/([\w.-]+)/(?:blob|raw)/([^?#]+)")
RAW = re.compile(r"https://raw\.githubusercontent\.com/([\w.-]+)/([\w.-]+)/[^/?#]+/([^?#]+)")
# Stack Exchange posts are CC BY-SA, which CodeSeed doesn't reuse, and its terms bar collecting them for AI.
STACK_EXCHANGE = re.compile(
    r"(?:^|\.)(?:stackoverflow\.com|stackexchange\.com|superuser\.com|serverfault\.com|askubuntu\.com|"
    r"mathoverflow\.net)$"
)
_licenses = {}


def check(url):
    """Refuse an address that isn't https to a public host. Runs for the first request and every redirect."""
    try:
        parts = urlsplit(url)
        port = parts.port or 443
    except ValueError as exc:
        raise ValueError("That isn't a valid web address.") from exc
    host = parts.hostname
    if parts.scheme != "https" or not host:
        raise ValueError(f"I only fetch https addresses, not {url}.")
    # urllib decodes %XX in a host before it connects, so the name checked here must have none.
    if "%" in host:
        raise ValueError("That isn't a valid web address.")
    if parts.username is not None:
        raise ValueError("Remove the user name and password from the address.")
    if STACK_EXCHANGE.search(host.rstrip(".")):  # "stackoverflow.com." names the same site
        raise ValueError(
            "Stack Exchange content is CC BY-SA, so I don't fetch it. Open it in your browser instead."
        )
    try:
        found = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except (OSError, UnicodeError) as exc:
        raise ValueError(f"I couldn't find {host}. Check the address and your connection.") from exc
    # shortcut: no IP pinning against DNS rebinding; pin the connection if /web ever runs untyped URLs
    for *_, address in found:
        ip = ipaddress.ip_address(address[0])
        if not ip.is_global or ip.is_multicast or ip.is_reserved or getattr(ip, "is_site_local", False):
            raise ValueError(f"I don't fetch {host}, because it is a local or private address.")


class _Redirects(urllib.request.HTTPRedirectHandler):
    max_redirections = 3

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        check(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def get(url, timeout=TIMEOUT, accept="*/*"):
    """The text and content type of an https page, read within the time and size limits, and the
    address it redirected to, or None.

    Every failure is a ValueError with a message for the user.
    """
    check(url)
    # Socket timeouts apply to each wait, so a server that trickles its headers could hold the CLI for
    # minutes. The page is read in a thread that the CLI stops waiting for after the time limit.
    result = []

    def work():
        try:
            result.append(_read(url, timeout, accept))
        except BaseException as exc:  # handed to the waiting thread below
            result.append(exc)

    worker = threading.Thread(target=work, daemon=True)
    worker.start()
    worker.join(timeout + 1)
    if not result:
        raise ValueError(f"{urlsplit(url).hostname} didn't answer within {timeout} seconds. Try again later.")
    if isinstance(result[0], BaseException):
        raise result[0]
    return result[0]


def _read(url, timeout, accept):
    parts = urlsplit(url)
    host = parts.hostname
    # A browser percent-encodes spaces and accented letters in a path, and http.client refuses them raw.
    safe = string.punctuation
    url = parts._replace(path=quote(parts.path, safe), query=quote(parts.query, safe)).geturl()
    deadline = time.monotonic() + timeout
    headers = {"User-Agent": AGENT, "Accept": accept, "Accept-Encoding": "identity"}
    try:
        # build_opener adds no cookie handler, so cookies are never stored or sent.
        with urllib.request.build_opener(_Redirects).open(
            urllib.request.Request(url, headers=headers), timeout=timeout
        ) as response:
            kind = response.headers.get_content_type()
            if not (kind.startswith("text/") or kind == "application/json"):
                raise ValueError(f"{host} sent {kind}, not text. I only read pages and text files.")
            body = bytearray()
            while chunk := response.read1(MAX_PAGE + 1 - len(body)):
                body += chunk
                if len(body) > MAX_PAGE:
                    raise ValueError(
                        f"That page is larger than {MAX_PAGE // 1024} KB. Link to one file or a shorter page."
                    )
                if time.monotonic() > deadline:
                    raise TimeoutError
            charset = response.headers.get_content_charset() or "utf-8"
            final = response.geturl() if response.geturl() != url else None
    except urllib.error.HTTPError as exc:
        if 300 <= exc.code < 400:
            raise ValueError("That page redirects too often, or to an address I can't fetch.") from exc
        raise ValueError(f"{host} answered with error {exc.code}. Check the address.") from exc
    except (OSError, http.client.HTTPException) as exc:
        reason = getattr(exc, "reason", exc)
        if isinstance(reason, TimeoutError):
            raise ValueError(f"{host} didn't answer within {timeout} seconds. Try again later.") from exc
        raise ValueError(f"I couldn't reach {host} ({reason}). Check your internet connection.") from exc
    try:
        return body.decode(charset, errors="replace"), kind, final
    except LookupError:
        return body.decode("utf-8", errors="replace"), kind, final


def site_license(url):
    """The license a site states for its code examples, or "unknown"."""
    parts = urlsplit(url)
    if parts.hostname != "docs.python.org":
        return "unknown"
    # Python's docs examples are PSF-2.0, and also 0BSD from Python 3.8.6 on.
    version = parts.path.strip("/").split("/")[0]
    if version in ("3", "dev") or re.fullmatch(r"3\.(?:[89]|\d\d)", version):
        return "PSF-2.0 OR 0BSD"
    return "PSF-2.0"


def github_license(owner, repo):
    """The SPDX id GitHub reports for a repository, or "unknown". Found ids are kept for the session."""
    key = f"{owner}/{repo}".lower()
    if key not in _licenses:
        try:
            api = f"https://api.github.com/repos/{key}/license"
            text, *_ = get(api, LICENSE_TIMEOUT, "application/vnd.github+json")
            spdx = json.loads(text)["license"]["spdx_id"]
        except (ValueError, KeyError, TypeError):
            return "unknown"
        _licenses[key] = spdx if spdx and spdx != "NOASSERTION" else "unknown"
    return _licenses[key]


class _Page(HTMLParser):
    """The page title and the text of each outermost <pre> or <code> element."""

    def __init__(self):
        super().__init__()
        self.title, self.blocks, self.parts = "", [], []
        self.open = self.in_title = None

    def handle_starttag(self, tag, attrs):
        if tag == "title" and not self.title:
            self.in_title = True
        elif tag in ("pre", "code") and not self.open:
            self.open, self.parts = tag, []
        elif tag == "br" and self.open:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag == "title":
            self.in_title = False
        elif tag == self.open:
            self.blocks.append("".join(self.parts))
            self.open = None

    def handle_data(self, data):
        if self.in_title:
            self.title += data
        elif self.open:
            self.parts.append(data)


def cache():
    """Where fetched pages are kept: $XDG_CACHE_HOME/codeseed/tools, or ~/.cache/codeseed/tools."""
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "codeseed" / "tools"


def cached(path):
    """The references kept for a page fetched in the last 7 days, cleaned again, or None."""
    try:
        if time.time() - path.stat().st_mtime < DAYS * 86400:
            rows = json.loads(path.read_text(encoding="utf8"))
            refs = [clean(Reference(**r), user_supplied=True) for r in rows]
            return [r for r in refs if r] or None
    except (OSError, ValueError, TypeError, AttributeError):
        pass  # missing or damaged, so the page is fetched again
    return None


def fetch(url):
    """Up to 4 cleaned code blocks from one https page, each with its source, license and link.

    The user typing the address is the consent. A GitHub file page is read from its raw text.
    """
    url = url.strip()
    path = cache() / (hashlib.sha256(url.encode()).hexdigest() + ".json")
    if refs := cached(path):
        return refs
    blob = BLOB.match(url)
    target = f"https://raw.githubusercontent.com/{blob[1]}/{blob[2]}/{blob[3]}" if blob else url
    text, kind, final = get(target)
    # After a redirect, the source, license and link are those of the page the code came from.
    if final:
        target = url = final
    repo = RAW.match(target)
    source = f"{repo[1]}/{repo[2]} {repo[3]}" if repo else urlsplit(url).hostname
    license = github_license(repo[1], repo[2]) if repo else site_license(target)
    name = PurePosixPath(urlsplit(target).path).name
    if kind == "text/html":
        page = _Page()
        page.feed(text)
        title = page.title
        # Inline names and one-line commands are not examples. A block of digits is a line-number column.
        blocks = [
            b for b in page.blocks if len(b.strip().splitlines()) >= 3 and re.search(r"[^\W\d_]", b)
        ]
    else:
        title, blocks = name, [text[:MAX_FILE]]
    title = title.strip() or source
    language = language_of(name) or named(title) or "Python"
    refs = [clean(Reference(title, b, language, source, license, url), user_supplied=True) for b in blocks]
    refs = [r for r in refs if r][:BLOCKS]
    if not refs:
        if not blocks:
            raise ValueError("I didn't find a code block of 3 or more lines on that page.")
        raise ValueError(
            f"None of the code on that page passed my license and safety checks. Its license: {license}."
        )
    # A GitHub license that couldn't be looked up is not kept, so the next fetch asks again.
    if license != "unknown" or not repo:
        try:
            # shortcut: the cache has no size cap; add one if users report it growing
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps([asdict(r) for r in refs]), encoding="utf8")
        except OSError:
            pass  # a cache that can't be written only means fetching again next time
    return refs
