"""Fetch pages of the official docs that research reads when the model isn't confident.

Besides the model download, this is CodeSeed's only network use, and it runs only after the user
agreed to research. A page is untrusted data: its code blocks are cleaned, shown with their source
and license, and never run.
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
from pathlib import Path
from urllib.parse import quote, urlsplit

from . import __version__
from .tools import Reference, clean

TIMEOUT = 8  # seconds for the whole page
MAX_PAGE = 512 * 1024
BLOCKS = 64  # code blocks kept from one page, before research ranks them
DAYS = 7  # how long a fetched page is kept
AGENT = f"codeseed/{__version__} (+https://github.com/Jayshil06/CodeSeed)"
# The license each docs site states for its code examples.
LICENSES = {"doc.rust-lang.org": "MIT OR Apache-2.0", "pkg.go.dev": "BSD-3-Clause"}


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
    try:
        found = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except (OSError, UnicodeError) as exc:
        raise ValueError(f"I couldn't find {host}. Check the address and your connection.") from exc
    # shortcut: no IP pinning against DNS rebinding; research only builds addresses on fixed docs sites
    for *_, address in found:
        ip = ipaddress.ip_address(address[0])
        if not ip.is_global or ip.is_multicast or ip.is_reserved or getattr(ip, "is_site_local", False):
            raise ValueError(f"I don't fetch {host}, because it is a local or private address.")


class _Redirects(urllib.request.HTTPRedirectHandler):
    max_redirections = 3

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        check(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def get(url, timeout=TIMEOUT, accept="*/*", limit=MAX_PAGE):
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
            result.append(_read(url, timeout, accept, limit))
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


def _read(url, timeout, accept, limit):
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
            if not (kind.startswith("text/") or kind in ("application/json", "application/javascript")):
                raise ValueError(f"{host} sent {kind}, not text. I only read pages and text files.")
            body = bytearray()
            while chunk := response.read1(limit + 1 - len(body)):
                body += chunk
                if len(body) > limit:
                    raise ValueError(f"That page is larger than {limit // 1024} KB.")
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
        return LICENSES.get(parts.hostname, "unknown")
    # Python's docs examples are PSF-2.0, and also 0BSD from Python 3.8.6 on.
    version = parts.path.strip("/").split("/")[0]
    if version in ("3", "dev") or re.fullmatch(r"3\.(?:[89]|\d\d)", version):
        return "PSF-2.0 OR 0BSD"
    return "PSF-2.0"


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
            refs = [clean(Reference(**r)) for r in rows]
            return [r for r in refs if r] or None
    except (OSError, ValueError, TypeError, AttributeError):
        pass  # missing or damaged, so the page is fetched again
    return None


def fetch(url, language):
    """The cleaned code blocks of one docs page whose license allows reuse, each with its source and link."""
    path = cache() / (hashlib.sha256(url.encode()).hexdigest() + ".json")
    if refs := cached(path):
        return refs
    text, kind, final = get(url)
    # After a redirect, the source, license and link are those of the page the code came from.
    url = final or url
    if kind != "text/html":
        raise ValueError(f"{urlsplit(url).hostname} sent {kind}, not a docs page.")
    page = _Page()
    page.feed(text)
    title = page.title.strip() or urlsplit(url).hostname
    license = site_license(url)
    # Inline names and one-line commands are not examples. A block of digits is a line-number column.
    blocks = [b for b in page.blocks if len(b.strip().splitlines()) >= 3 and re.search(r"[^\W\d_]", b)]
    refs = [clean(Reference(title, b, language, urlsplit(url).hostname, license, url)) for b in blocks]
    refs = [r for r in refs if r][:BLOCKS]
    try:
        # shortcut: the cache has no size cap; add one if users report it growing
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps([asdict(r) for r in refs]), encoding="utf8")
    except OSError:
        pass  # a cache that can't be written only means fetching again next time
    return refs
