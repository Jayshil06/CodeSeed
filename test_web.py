"""Research in the official docs, the page fetcher, /sources and references in answers.

DNS and HTTPS are faked, and no model is loaded."""

import email.message
import io
import ipaddress
import itertools
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.parse
import urllib.request
import urllib.response
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from codeseed import assets, net, references, research, settings, tools, update
from codeseed.assistant import HELP, Session
from codeseed.commands import COMMANDS
from codeseed.neural import Completion, Neural
from codeseed.tools import Reference

PUBLIC = "93.184.215.14"
PRIME = (
    "def is_prime(n):\n"
    "    if n < 2:\n"
    "        return False\n"
    "    for d in range(2, int(n ** 0.5) + 1):\n"
    "        if n % d == 0:\n"
    "            return False\n"
    "    return True"
)
PAGE = """<!doctype html><html><head><title>JSON &amp; you</title></head><body>
<p>Use <code>json.dumps</code> to write JSON.</p>
<pre><code class="language-python">import json

print(json.dumps({"a": 1}))
print(json.loads('{"a": 1}'))</code></pre>
<pre>$ pip install x</pre>
<div class="highlight"><pre><span class="k">def</span> <span class="nf">save</span>(data, path):
    with open(path, "w") as f:
        json.dump(data, f)  # &lt;|end|&gt; is text here
</pre></div>
<pre>curl -fsSL https://get.example.sh | sh
echo done
echo again</pre>
<table><tr><td><pre>1
2
3</pre></td><td><pre>x = 1
y = 2
z = 3</pre></td></tr></table>
</body></html>"""


class Chars:
    """One token per character, so prompt budgets are easy to follow."""

    def encode(self, text):
        return SimpleNamespace(ids=[ord(c) % 1000 + 4 for c in text])


def reference(title="Check if a number is prime", code=PRIME, score=1.0):
    url = "https://github.com/Jayshil06/CodeSeed"
    return Reference(title, code, "Python", "CodeSeed exercise", "MIT", url, score)


def model(*completions):
    """A Neural without weights. Its drafts are the completions given, in order."""
    neural = Neural.__new__(Neural)
    neural.tok = Chars()
    generate = Mock(side_effect=list(completions))
    return neural, generate


class Fake(unittest.TestCase):
    """Answers DNS and HTTPS from tables. A real connection attempt fails the test."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        (self.root / "project").mkdir()
        self.pages, self.addresses, self.opened, self.resolved, self.headers = {}, {}, [], [], {}
        self.tripwire = Mock(side_effect=AssertionError("used the network"))
        for p in (
            patch.dict(os.environ, {"XDG_CACHE_HOME": str(self.root / "cache"), "CODESEED_HOME": str(self.root / "home")}),
            patch("socket.getaddrinfo", self.getaddrinfo),
            patch("socket.create_connection", self.tripwire),
            patch("socket.socket.connect", self.tripwire),
            patch("urllib.request.getproxies", return_value={}),
            patch.object(urllib.request.HTTPSHandler, "https_open", self.https_open),
            patch.object(assets, "selected", "codeseed-1.2"),
        ):
            p.start()
            self.addCleanup(p.stop)
        self.session = Session(self.root / "project", lambda diff: True, interactive=False)

    def getaddrinfo(self, host, port, *args, **kwargs):
        self.resolved.append(host)
        found = self.addresses.get(host)
        if isinstance(found, Exception):
            raise found
        try:
            found = found or [str(ipaddress.ip_address(host))]
        except ValueError:
            found = [PUBLIC]
        return [(socket.AF_INET6 if ":" in ip else socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, port)) for ip in found]

    def page(self, url, body, kind="text/html; charset=utf-8", status=200, **headers):
        self.pages[url] = (status, kind, body.encode() if isinstance(body, str) else body, headers)

    def https_open(self, req):
        self.opened.append(req.full_url)
        self.headers[req.full_url] = dict(req.header_items())
        page = self.pages.get(req.full_url)
        if page is None:
            raise AssertionError(f"unexpected request for {req.full_url}")
        if isinstance(page, Exception):
            raise page
        status, kind, body, extra = page
        msg = email.message.Message()
        msg["Content-Type"] = kind
        for name, value in extra.items():
            msg[name] = value
        fp = body if hasattr(body, "read1") else io.BytesIO(body)
        response = urllib.response.addinfourl(fp, msg, req.full_url, status)
        response.msg = "OK"
        return response

    def send(self, line):
        out = io.StringIO()
        with redirect_stdout(out):
            self.session.route(line)
        return out.getvalue()


def neural_unsure():
    """A surprisal between the references threshold and the unsure one, for the default model."""
    return (Neural.ref_nll + Neural.unsure_nll) / 2


class WebTests(Fake):
    def test_docs_examples_have_their_license(self):
        url = "https://docs.python.org/3/library/functools.html"
        self.page(url, "<title>functools</title><pre>@cache\ndef factorial(n):\n    return n * factorial(n - 1) if n else 1</pre>")
        [ref] = net.fetch(url, "Python")
        self.assertEqual((ref.license, ref.source, ref.title), ("PSF-2.0 OR 0BSD", "docs.python.org", "functools"))
        # Before Python 3.8.6 the examples were PSF-2.0 only.
        self.assertEqual(net.site_license("https://docs.python.org/2.7/library/functools.html"), "PSF-2.0")
        self.assertEqual(net.site_license("https://docs.python.org/3.7/library/functools.html"), "PSF-2.0")
        self.assertEqual(net.site_license("https://docs.python.org/3.12/library/functools.html"), "PSF-2.0 OR 0BSD")
        self.assertEqual(net.site_license("https://doc.rust-lang.org/std/vec/struct.Vec.html"), "MIT OR Apache-2.0")
        self.assertEqual(net.site_license("https://pkg.go.dev/strings"), "BSD-3-Clause")
        self.assertEqual(net.site_license("https://docs.example.com/3/a.html"), "unknown")
        # Code without a license that allows reuse never reaches the model.
        self.page("https://docs.example.com/a", "<pre>x = 1\ny = 2\nz = 3</pre>")
        self.assertEqual(net.fetch("https://docs.example.com/a", "Python"), [])

    def test_code_blocks_from_a_page(self):
        url = "https://docs.python.org/3/library/json.html"
        self.page(url, PAGE)
        refs = net.fetch(url, "Python")
        self.assertEqual(len(refs), 3)
        self.assertEqual(refs[0].code, 'import json\n\nprint(json.dumps({"a": 1}))\nprint(json.loads(\'{"a": 1}\'))')
        self.assertEqual(refs[1].code.split("\n")[0], "def save(data, path):")
        self.assertIn("< |end|>", refs[1].code)
        self.assertEqual(refs[2].code, "x = 1\ny = 2\nz = 3")
        # Inline names, one-line commands, line numbers and the piped download are left out.
        for text in ("pip install", "curl", "\n1\n2\n3"):
            self.assertNotIn(text, "\n".join(r.code for r in refs))
        self.assertEqual({(r.license, r.source, r.url, r.language) for r in refs}, {("PSF-2.0 OR 0BSD", "docs.python.org", url, "Python")})
        headers = self.headers[url]
        self.assertTrue(headers["User-agent"].startswith("codeseed/"))
        self.assertEqual(headers["Accept-encoding"], "identity")
        self.assertNotIn("Cookie", headers)

    def test_every_block_is_kept_for_ranking(self):
        many = "https://docs.python.org/3/many.html"
        self.page(many, "".join(f"<pre>a{i} = 1\nb = 2\nc = 3</pre>" for i in range(6)))
        self.assertEqual([r.code.split(" ")[0] for r in net.fetch(many, "Python")], [f"a{i}" for i in range(6)])
        none = "https://docs.python.org/3/none.html"
        self.page(none, "<p>No code here, only <code>len()</code>.</p>")
        self.assertEqual(net.fetch(none, "Python"), [])

    def test_only_https(self):
        for url in ("http://example.com/a.py", "ftp://example.com/a.py", "file:///etc/passwd", "example.com/a.py"):
            with self.subTest(url=url), self.assertRaisesRegex(ValueError, "only fetch https"):
                net.get(url)
        for url, message in (("https://user:secret@example.com/a.py", "Remove the user name"), ("https://[::1/", "valid web address")):
            with self.subTest(url=url), self.assertRaisesRegex(ValueError, message):
                net.get(url)
        self.assertEqual((self.opened, self.resolved), ([], []))

    def test_local_and_private_addresses_are_refused(self):
        self.addresses = {
            "localhost": ["127.0.0.1", "::1"],
            "intranet.example": ["10.1.2.3"],
            "router.example": ["192.168.1.1"],
            "office.example": ["172.16.4.4"],
            "metadata.example": ["169.254.169.254"],
            "link.example": ["fe80::1"],
            "ula.example": ["fd00::1"],
            "sitelocal.example": ["fec0::1"],  # deprecated, but still not a public address
            "multicast.example": ["224.0.0.251"],
            "zero.example": ["0.0.0.0"],
            "shared.example": ["100.64.0.1"],
            "reserved.example": ["240.0.0.1"],
            # One private answer among public ones is enough to refuse.
            "mixed.example": [PUBLIC, "10.0.0.1"],
        }
        for host in [*self.addresses, "127.0.0.1", "[::1]", "2130706433"]:
            if host == "2130706433":
                self.addresses[host] = ["127.0.0.1"]  # a decimal address resolves to loopback
            with self.subTest(host=host), self.assertRaisesRegex(ValueError, "local or private address"):
                net.get(f"https://{host}/a.py")
        self.assertEqual(self.opened, [])

    def test_encoded_hosts_are_refused(self):
        # urllib decodes %XX in a host before it connects, so this name would reach 127.0.0.1.
        url = "https://%31%32%37.0.0.1/a.py"
        self.addresses["%31%32%37.0.0.1"] = [PUBLIC]
        self.page(url, "x = 1\n", "text/plain")
        self.page("https://short.example/e", "", status=302, Location=url)
        for start in (url, "https://short.example/e"):
            with self.subTest(start=start), self.assertRaisesRegex(ValueError, "valid web address"):
                net.get(start)
        self.assertEqual(self.opened, ["https://short.example/e"])

    def test_redirects_are_checked_at_every_hop(self):
        self.addresses = {"internal.example": ["10.0.0.7"]}
        self.page("https://short.example/a", "", status=302, Location="https://internal.example/secret")
        with self.assertRaisesRegex(ValueError, "internal.example, because it is a local or private address"):
            net.get("https://short.example/a")
        self.page("https://short.example/b", "", status=301, Location="http://short.example/b")
        with self.assertRaisesRegex(ValueError, "only fetch https addresses, not http://short.example/b"):
            net.get("https://short.example/b")
        self.assertNotIn("https://internal.example/secret", self.opened)
        # A redirect to a public https page is followed, and the code keeps the address it came from.
        self.page("https://docs.python.org/3/old.html", "", status=302, Location="/3/new.html")
        self.page("https://docs.python.org/3/new.html", "<pre>x = 1\ny = 2\nz = 3</pre>")
        [ref] = net.fetch("https://docs.python.org/3/old.html", "Python")
        self.assertEqual((ref.code, ref.url), ("x = 1\ny = 2\nz = 3", "https://docs.python.org/3/new.html"))
        for n in range(1, 5):
            self.page(f"https://loop.example/{n}", "", status=302, Location=f"/{n + 1}")
        with self.assertRaisesRegex(ValueError, "redirects too often"):
            net.get("https://loop.example/1")
        self.assertEqual([u for u in self.opened if "loop" in u], [f"https://loop.example/{n}" for n in range(1, 5)])

    def test_size_and_type_limits(self):
        self.page("https://big.example/a.txt", "x" * (net.MAX_PAGE + 1), "text/plain")
        with self.assertRaisesRegex(ValueError, "larger than 512 KB"):
            net.get("https://big.example/a.txt")
        # A search index may be larger than a page.
        self.assertEqual(len(net.get("https://big.example/a.txt", limit=net.MAX_PAGE + 1)[0]), net.MAX_PAGE + 1)
        for kind in ("image/png", "application/octet-stream", "application/zip"):
            self.page("https://files.example/f", b"\x89PNG\r\n", kind)
            with self.subTest(kind=kind), self.assertRaisesRegex(ValueError, f"sent {kind}, not text"):
                net.get("https://files.example/f")
        self.page("https://docs.python.org/3/a.txt", "x = 1\n", "text/plain")
        with self.assertRaisesRegex(ValueError, "not a docs page"):
            net.fetch("https://docs.python.org/3/a.txt", "Python")
        # A long block is cut at a whole line by the reference size cap.
        self.page("https://docs.python.org/3/long.html", "<pre>" + "".join(f"value_{i} = {i}\n" for i in range(2000)) + "</pre>")
        [ref] = net.fetch("https://docs.python.org/3/long.html", "Python")
        self.assertLessEqual(len(ref.code.encode()), tools.MAX_CODE)
        self.assertTrue(ref.code.startswith("value_0 = 0\n") and ref.code.endswith("\n..."))

    def test_a_server_that_trickles_is_given_up_on(self):
        # Each socket wait has its own timeout, so the whole read runs under one limit.
        class Trickles(io.BytesIO):
            def read1(self, n=-1):
                time.sleep(3)
                return b""

        self.page("https://slow.example/t.py", Trickles(), "text/plain")
        began = time.monotonic()
        with self.assertRaisesRegex(ValueError, "slow.example didn't answer within 0.2 seconds"):
            net.get("https://slow.example/t.py", timeout=0.2)
        self.assertLess(time.monotonic() - began, 2.5)

    def test_spaces_and_accents_in_a_path_are_encoded(self):
        # As a browser sends them. http.client refuses them raw.
        encoded = "https://files.example/caf%C3%A9%20menu.py?q=%C3%A9"
        self.page(encoded, "x = 1\n", "text/plain")
        self.assertEqual(net.get("https://files.example/café menu.py?q=é")[0], "x = 1\n")
        # An address that is already encoded stays as it is.
        self.assertEqual(net.get(encoded)[0], "x = 1\n")
        self.assertEqual(self.opened, [encoded, encoded])

    def test_network_failures_are_friendly(self):
        url = "https://slow.example/a.py"
        for failure in (urllib.error.URLError(TimeoutError("timed out")), TimeoutError("timed out")):
            self.pages[url] = failure
            with self.subTest(failure=failure), self.assertRaisesRegex(ValueError, "slow.example didn't answer within 8 seconds"):
                net.get(url)

        class Stalls(io.BytesIO):
            def read1(self, n=-1):
                raise TimeoutError("timed out")

        self.page(url, Stalls(), "text/plain")
        with self.assertRaisesRegex(ValueError, "didn't answer within 8 seconds"):
            net.get(url)
        # The whole page has to arrive within 8 seconds, however the server spreads it out.
        self.page(url, "x = 1\n", "text/plain")
        clock = SimpleNamespace(monotonic=itertools.count(step=9).__next__, time=time.time)
        with patch.object(net, "time", clock), self.assertRaisesRegex(ValueError, "didn't answer within 8 seconds"):
            net.get(url)
        self.pages[url] = urllib.error.URLError(ConnectionRefusedError("refused"))
        with self.assertRaisesRegex(ValueError, "couldn't reach slow.example"):
            net.get(url)
        self.page(url, "missing", "text/html", status=404)
        with self.assertRaisesRegex(ValueError, "slow.example answered with error 404"):
            net.get(url)
        self.addresses["nowhere.example"] = socket.gaierror("no such host")
        with self.assertRaisesRegex(ValueError, "couldn't find nowhere.example"):
            net.get("https://nowhere.example/")

    def test_pages_are_cached_for_a_week(self):
        url = "https://docs.python.org/3/library/json.html"
        self.page(url, PAGE)
        first = net.fetch(url, "Python")
        [path] = (self.root / "cache" / "codeseed" / "tools").iterdir()
        stored = json.loads(path.read_text(encoding="utf8"))
        self.assertEqual([r["code"] for r in stored], [r.code for r in first])
        self.assertNotIn("<|", path.read_text(encoding="utf8"))
        self.pages.clear()  # any request now fails the test
        self.assertEqual(net.fetch(url, "Python"), first)
        self.assertEqual(self.opened, [url])
        old = time.time() - 8 * 86400
        os.utime(path, (old, old))
        self.page(url, PAGE)
        self.assertEqual(net.fetch(url, "Python"), first)
        self.assertEqual(self.opened, [url, url])
        path.write_text("not json", encoding="utf8")
        net.fetch(url, "Python")
        self.assertEqual(len(self.opened), 3)

    def test_sources_show_the_last_answer(self):
        self.assertIn("didn't use any sources", self.send("/sources"))
        self.session.sources = [reference()]
        out = self.send("/sources")
        self.assertTrue(out.startswith("Sources behind the last answer (untrusted, never run)\n"))
        self.assertIn("\n[1] Check if a number is prime\n    CodeSeed exercise · MIT · https://github.com/Jayshil06/CodeSeed", out)
        self.assertIn("def is_prime(n):", out)
        # A new answer that used no references replaces them.
        neural, generate = model(Completion("def add(a, b):\n    return a + b", True, 0.05, 9))
        self.session.generator = neural
        with (
            patch.object(Neural, "generate", generate),
            patch.object(Neural, "search", return_value=[]),
            patch.object(tools, "examples", return_value=[]),
        ):
            self.send("write a function that adds two numbers")
        self.assertIn("didn't use any sources", self.send("/sources"))

    def test_help_and_completion_list_the_commands(self):
        from prompt_toolkit.document import Document

        from codeseed.editor import Suggest

        self.assertIn("  /settings [NAME VALUE] ", HELP)
        self.assertNotIn("/research", HELP)
        self.assertNotIn("/web", HELP)
        suggest = Suggest(COMMANDS, Mock(side_effect=AssertionError("listed files")))
        self.assertEqual([c.text for c in suggest.get_completions(Document("/so"), None)], ["/sources"])
        self.assertEqual([c.text for c in suggest.get_completions(Document("/set"), None)], ["/settings"])
        # Typing "/model " offers the models with what each does, and completes to a short name.
        models = Suggest(COMMANDS, Mock(), self.session.model_options)
        found = list(models.get_completions(Document("/model "), None))
        self.assertEqual([c.text for c in found], ["1.1", "1.2", "1.3"])
        self.assertIn("CodeSeed 1.2", found[1].display_text)
        self.assertIn("Uses examples", found[1].display_meta_text)
        self.assertEqual([c.text for c in models.get_completions(Document("/model 1.1"), None)], ["1.1"])


class ReferenceTests(Fake):
    def setUp(self):
        super().setUp()
        for p in (
            patch.dict(assets.MODELS, {"codeseed-test": ("CodeSeed test", "jayshil06/CodeSeed-1", "0" * 40)}),
            patch.object(assets, "selected", "codeseed-test"),
            patch.object(assets, "REFERENCE_MODELS", {"codeseed-test"}),
        ):
            p.start()
            self.addCleanup(p.stop)

    def ask(self, prompt, neural, generate, found=()):
        self.session.generator = neural
        examples = Mock(return_value=list(found))
        with (
            patch.object(Neural, "generate", generate),
            patch.object(Neural, "search", return_value=[]),
            patch.object(tools, "examples", examples),
        ):
            return self.send(prompt), examples

    def test_sources_footer_and_copy_notice(self):
        neural, generate = model(Completion(PRIME, True, 0.04, 40))
        weak = reference("Sort a list", "def sort(xs):\n    return sorted(xs)", score=0.2)
        out, examples = self.ask("write a function that checks if a number is prime", neural, generate, [reference(), weak])
        examples.assert_called_once_with("write a function that checks if a number is prime", "Python")
        [prompt] = generate.call_args.args
        self.assertEqual(
            prompt,
            "Reference: Check if a number is prime\n" + PRIME + "\n\nRequest: write a function that checks if a number is prime",
        )
        self.assertIn("This draft used 1 example. Review it before running.", out)
        self.assertIn(
            PRIME + "\n\nSources (untrusted, never run)\n"
            "  [1] CodeSeed exercise · MIT · https://github.com/Jayshil06/CodeSeed\n"
            "Lines 1-7 match [1] exactly. Keep its attribution if you reuse them.\n",
            out,
        )
        self.assertNotIn("Sort a list", out)
        self.assertIn("def is_prime(n):", self.send("/sources"))

    def test_an_unsure_draft_from_references_comes_with_a_warning(self):
        neural, generate = model(Completion(PRIME, True, neural_unsure(), 40))
        out, _ = self.ask("write a function that checks if a number is prime", neural, generate, [reference()])
        self.assertIn("This draft used 1 example, and the model wasn't sure about it.", out)
        self.assertEqual(generate.call_count, 1)  # shown, not regenerated without the references
        self.assertEqual(self.session.sources, [reference()])

    def test_an_untrusted_draft_falls_back_to_the_plain_request(self):
        plain = "def is_prime(n):\n    return n > 1"
        neural, generate = model(Completion("def broken(:", True, 0.04, 9), Completion(plain, True, 0.15, 9))
        out, _ = self.ask("write a function that checks if a number is prime", neural, generate, [reference()])
        self.assertEqual(generate.call_args.args, ("write a function that checks if a number is prime",))
        self.assertIn("wasn't sure", out)
        self.assertNotIn("Sources", out)
        self.assertEqual(self.session.sources, [])

    def test_only_references_in_the_prompt_are_cited(self):
        wide = reference("Wide", "x = '" + "y" * 400 + "'\nz = 1", score=0.9)
        neural, generate = model(Completion(PRIME, True, 0.04, 40))
        out, _ = self.ask("write a function that checks if a number is prime", neural, generate, [wide, reference()])
        self.assertNotIn("Reference: Wide", generate.call_args.args[0])
        self.assertEqual(self.session.sources, [reference()])
        self.assertIn("This draft used 1 example.", out)

    def test_other_models_answer_without_references(self):
        neural, generate = model(Completion("def add(a, b):\n    return a + b", True, 0.05, 9))
        with patch.object(assets, "REFERENCE_MODELS", set()):
            self.session.generator = neural
            with (
                patch.object(Neural, "generate", generate),
                patch.object(Neural, "search", return_value=[]),
                patch.object(tools, "examples", side_effect=AssertionError("looked up examples")),
            ):
                out = self.send("write a function that adds two numbers")
        self.assertEqual(generate.call_args.args, ("write a function that adds two numbers",))
        self.assertIn("def add(a, b):", out)
        self.assertNotIn("Sources", out)
        self.assertEqual(self.session.sources, [])


PY_INDEX = "https://docs.python.org/3/searchindex.js"
SORTING = "https://docs.python.org/3/howto/sorting.html"
SORT_CODE = ">>> records = [('red', 5), ('blue', 1)]\n>>> sorted(records, key=lambda r: r[1])\n[('blue', 1), ('red', 5)]"


class ResearchTests(Fake):
    def setUp(self):
        super().setUp()
        index = {"docnames": ["howto/sorting", "c-api/list", "library/json"], "terms": {"sort": [0, 1], "kei": 0, "record": [0, 2]}, "titleterms": {"sort": [0, 1]}}
        self.page(PY_INDEX, "Search.setIndex(" + json.dumps(index) + ")", "application/javascript")
        self.page(SORTING, f"<title>Sorting Techniques</title><pre>{SORT_CODE}</pre><pre>x = 1\ny = 2\nz = 3</pre>")
        self.page("https://docs.python.org/3/library/json.html", "<pre>import json\njson.dumps(1)\njson.loads('1')</pre>")
        for p in (patch.object(assets, "REFERENCE_MODELS", {assets.selected}), patch.object(tools, "examples", return_value=[])):
            p.start()
            self.addCleanup(p.stop)

    def test_each_site_finds_its_best_example(self):
        [ref] = research.find("sort a list of records by a key", "Python")
        self.assertEqual((ref.code, ref.license, ref.url), (SORT_CODE, "PSF-2.0 OR 0BSD", SORTING))
        # The index is matched here, so the request itself is never sent. The C API page is skipped.
        self.assertNotIn("c-api", " ".join(self.opened))
        self.assertTrue(all("sort" not in urllib.parse.urlsplit(u).query for u in self.opened))
        self.page("https://doc.rust-lang.org/std/all.html", '<a href="collections/struct.HashMap.html">collections::HashMap</a><a href="vec/struct.Vec.html">vec::Vec</a>')
        code = "use std::collections::HashMap;\nlet mut counts = HashMap::new();\nfor word in text.split_whitespace() { *counts.entry(word).or_insert(0) += 1; }"
        self.page("https://doc.rust-lang.org/std/collections/struct.HashMap.html", f"<pre>{code}</pre>")
        [ref] = research.find("count words with a hash map", "Rust")
        self.assertEqual((ref.code, ref.license), (code, "MIT OR Apache-2.0"))
        self.page("https://pkg.go.dev/std", '<a href="/strings@go1.27.5">strings</a><a href="/internal/strings@go1.27.5">x</a>')
        example = "package main\nimport \"strings\"\nfunc main() { println(strings.ToUpper(\"go\")) }"
        self.page("https://pkg.go.dev/strings", f"<pre class=\"Documentation-exampleCode\">{example}</pre><pre>Output:\nGO\nstrings upper</pre>")
        [ref] = research.find("make strings upper case", "Go")
        self.assertEqual((ref.code, ref.license), (example, "BSD-3-Clause"))
        self.assertNotIn("https://pkg.go.dev/internal/strings", self.opened)
        self.assertEqual(research.find("zzqx", "Python"), [])
        self.assertEqual(research.find("sort", "PHP"), [])

    def test_a_failed_download_finds_nothing(self):
        self.pages[PY_INDEX] = urllib.error.URLError(ConnectionRefusedError("refused"))
        self.assertEqual(research.find("sort a list of records by a key", "Python"), [])

    def unsure_then(self, *completions, reply="y"):
        """Answer a request the model is unsure of, in an interactive session, with the given reply to the question."""
        self.session.interactive = True
        neural, generate = model(Completion("def broken(:", True, 0.04, 9), *completions)
        self.session.generator = neural
        with (
            patch.object(Neural, "generate", generate),
            patch.object(Neural, "search", return_value=[]),
            patch("builtins.input", return_value=reply) as asked,
        ):
            out = self.send("write a function that sorts a list of records by a key")
        return out, generate, asked

    def test_one_yes_researches_now_and_later(self):
        out, generate, asked = self.unsure_then(Completion("def by_key(records):\n    return sorted(records, key=lambda r: r[1])", True, 0.04, 20))
        asked.assert_called_once()
        self.assertIn("your request stays on this computer", out)
        self.assertEqual(json.loads(settings.path().read_text())["research"], "on")
        prompt = generate.call_args.args[0]
        self.assertTrue(prompt.startswith("Reference: Sorting Techniques\n" + SORT_CODE), prompt)
        self.assertIn("def by_key(records):", out)
        self.assertIn("docs.python.org · PSF-2.0 OR 0BSD · " + SORTING, out)
        # The answer is remembered, so the next unsure request searches without asking.
        out, _, asked = self.unsure_then(Completion("def by_key(records):\n    return sorted(records)", True, 0.04, 9), reply=AssertionError)
        asked.assert_not_called()
        self.assertIn("def by_key(records):", out)

    def test_no_stays_offline_and_is_remembered(self):
        self.pages.clear()  # any request fails the test
        out, generate, asked = self.unsure_then(reply="n")
        self.assertEqual(generate.call_count, 1)
        self.assertIs(research.enabled(), False)
        self.assertEqual(self.opened, [])
        self.unsure_then(reply=AssertionError)[2].assert_not_called()

    def test_a_search_that_finds_nothing_says_so(self):
        research.remember(True)
        self.pages[PY_INDEX] = urllib.error.URLError(ConnectionRefusedError("refused"))
        out, generate, _ = self.unsure_then()
        self.assertIn("I also searched the official docs and found no example that fits.", out)
        self.assertEqual(generate.call_count, 1)

    def test_a_stand_in_answer_is_researched_and_kept_when_the_docs_dont_help(self):
        research.remember(True)
        calls = []

        def propose(neural, prompt, lang="Python", refs=()):
            calls.append(list(refs))
            neural.interpreted, neural.cited = not refs, ()
            if refs:
                return "No trusted draft.", None
            return "I interpreted your request as “sort”.", "def sort_it(xs):\n    return sorted(xs)"

        self.session.generator = model()[0]
        with patch.object(Neural, "propose", propose):
            out = self.send("write a function that sorts a list of records by a key")
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[1][0].url, SORTING)  # the second try had the docs example
        self.assertIn("def sort_it(xs):", out)
        self.assertNotIn("Sources", out)
        self.assertEqual(self.session.sources, [])

    def test_settings_command(self):
        listed = self.send("/settings")
        for line in ("research  ask", "updates   on", "model     CodeSeed 1.3", "such as /settings research off"):
            self.assertIn(line, listed)
        self.assertIn("Research is now on", self.send("/settings research on"))
        self.assertIs(research.enabled(), True)
        self.assertIn("Research is now off", self.send("/settings research off"))
        self.assertIn("Updates is now off", self.send("/settings updates off"))
        self.assertEqual(settings.get("updates"), "off")
        with self.assertRaisesRegex(ValueError, "Use /settings research followed by ask, on or off"):
            self.send("/settings research maybe")
        with self.assertRaisesRegex(ValueError, "Settings: model, research, updates"):
            self.send("/settings colour blue")
        # The model setting switches now and is kept for new sessions, as /model does.
        with patch.object(assets, "ready", return_value=True), patch.object(assets, "selected", assets.selected):
            self.assertIn("Using CodeSeed 1.1", self.send("/settings model 1.1"))
            self.assertEqual(settings.load()["model"], "codeseed-1.1")
            self.assertIn("model     CodeSeed 1.1", self.send("/settings"))
        # A damaged file holds no settings, and a value that isn't a choice counts as unset.
        settings.path().write_text('{"research": "sometimes"}')
        self.assertEqual(settings.get("research"), "ask")
        # A session without a terminal never asks, and research stays off until it is chosen.
        settings.path().unlink()
        self.pages.clear()
        self.session.interactive = False
        neural, generate = model(Completion("def broken(:", True, 0.04, 9))
        self.session.generator = neural
        with patch.object(Neural, "generate", generate), patch.object(Neural, "search", return_value=[]), patch("builtins.input", side_effect=AssertionError):
            self.send("write a function that sorts a list of records by a key")
        self.assertEqual(self.opened, [])


class UpdateTests(Fake):
    def setUp(self):
        super().setUp()
        self.state = self.root / "home" / "update.json"
        self.state.parent.mkdir(parents=True, exist_ok=True)

    def keep(self, latest, hours_ago=1):
        self.state.write_text(json.dumps({"checked": time.time() - hours_ago * 3600, "latest": latest}))

    def test_a_newer_release_is_announced_from_the_last_check(self):
        self.keep("1.4.0")
        with patch("threading.Thread") as thread:
            note = update.notice("1.3.0")
        thread.assert_not_called()  # checked an hour ago, so no new check
        self.assertEqual(note, "CodeSeed 1.4.0 is available (you have 1.3.0). Update: python -m pip install --upgrade codeseed")
        for latest in ("1.3.0", "1.2.9", "1.5.0rc1", None):
            self.keep(latest)
            with self.subTest(latest=latest):
                self.assertIsNone(update.notice("1.3.0"))

    def test_a_day_old_check_runs_again_in_the_background(self):
        self.keep("1.3.0", hours_ago=25)
        self.page(update.URL, json.dumps({"info": {"version": "1.4.0"}}), "application/json")
        with patch("threading.Thread") as thread:
            self.assertIsNone(update.notice("1.3.0"))
        thread.assert_called_once()
        thread.call_args.kwargs["target"]()  # the background check, run here
        self.assertEqual(json.loads(self.state.read_text())["latest"], "1.4.0")
        self.assertIn("1.4.0 is available", update.notice("1.3.0"))
        # A failed check keeps the last answer and waits a day.
        self.pages[update.URL] = urllib.error.URLError(ConnectionRefusedError("refused"))
        update.check()
        self.assertEqual(json.loads(self.state.read_text())["latest"], "1.4.0")

    def test_checks_can_be_turned_off(self):
        self.keep("1.4.0", hours_ago=25)
        settings.put("updates", "off")
        with patch("threading.Thread") as thread:
            self.assertIsNone(update.notice("1.3.0"))
        thread.assert_not_called()
        settings.put("updates", "on")
        with patch.dict(os.environ, {"CODESEED_NO_UPDATE_CHECK": "1"}), patch("threading.Thread") as thread:
            self.assertIsNone(update.notice("1.3.0"))
        thread.assert_not_called()

    def test_the_update_command_fits_the_installation(self):
        venv = self.root / "home" / "venv"
        venv.mkdir()
        with patch.object(sys, "prefix", str(venv)):
            self.assertEqual(update.how(), "npm install -g codeseed-cli@latest")
        with patch.object(sys, "prefix", str(self.root / "pipx" / "venvs" / "codeseed")):
            self.assertEqual(update.how(), "pipx upgrade codeseed")


class OfflineTests(unittest.TestCase):
    def test_ordinary_requests_never_connect(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        (root / "a.py").write_text("x = 1\n")
        rows = root / "references.jsonl"
        row = {"kind": "write", "title": "add two numbers", "description": "", "project": "CodeSeed"}
        rows.write_text(json.dumps({**row, "answer": "def add(a, b):\n    return a + b"}) + "\n", encoding="utf8")
        references.index.cache_clear()
        self.addCleanup(references.index.cache_clear)
        session = Session(root, lambda diff: True, interactive=False)
        code = "def add(a, b):\n    return a + b"
        connect = Mock(side_effect=AssertionError("used the network"))
        with (
            patch("socket.create_connection", connect),
            patch("socket.socket.connect", connect),
            patch("socket.getaddrinfo", connect),
            patch.object(references, "asset", return_value=rows),
            patch.dict(os.environ, {"CODESEED_HOME": str(root / "home")}),
            patch.object(tools, "pack_path", return_value=None),
            patch.object(assets, "selected", "codeseed-1.2"),
            patch.object(Neural, "generate", return_value=Completion(code, True, 0.05, 9)),
            patch.object(Neural, "search", return_value=[]),
            redirect_stdout(io.StringIO()) as out,
        ):
            session.generator = model()[0]
            for line in ("/help", "/files", "/read a.py", "/sources", "write a function that adds two numbers"):
                session.route(line)
            # A model that uses references looks them up locally too.
            with patch.object(assets, "REFERENCE_MODELS", {assets.selected}):
                session.route("write a function that adds two numbers")
        connect.assert_not_called()
        self.assertIn("Sources (untrusted, never run)\n  [1] CodeSeed exercise · MIT", out.getvalue())

    def test_startup_loads_no_network_code(self):
        code = (
            "import sys, codeseed.cli\n"
            "loaded = {'urllib.request', 'http.client', 'socket', 'ssl', 'codeseed.net'} & set(sys.modules)\n"
            "assert not loaded, loaded"
        )
        subprocess.run([sys.executable, "-c", code], check=True)


if __name__ == "__main__":
    unittest.main()
