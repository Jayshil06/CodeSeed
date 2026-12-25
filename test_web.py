"""/web, /sources and references in answers. DNS and HTTPS are faked, and no model is loaded."""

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
import urllib.request
import urllib.response
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from codeseed import assets, net, references, tools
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
        net._licenses.clear()
        self.addCleanup(net._licenses.clear)
        self.tripwire = Mock(side_effect=AssertionError("used the network"))
        for p in (
            patch.dict(os.environ, {"XDG_CACHE_HOME": str(self.root / "cache")}),
            patch("socket.getaddrinfo", self.getaddrinfo),
            patch("socket.create_connection", self.tripwire),
            patch("socket.socket.connect", self.tripwire),
            patch("urllib.request.getproxies", return_value={}),
            patch.object(urllib.request.HTTPSHandler, "https_open", self.https_open),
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
    def test_python_docs_examples_have_their_license(self):
        url = "https://docs.python.org/3/library/functools.html"
        self.page(url, "<title>functools</title><pre>@cache\ndef factorial(n):\n    return n * factorial(n - 1) if n else 1</pre>")
        out = self.send(f"/web {url}")
        self.assertIn("I found 1 code block at docs.python.org. It's an untrusted example", out)
        self.assertEqual(self.session.sources[0].license, "PSF-2.0 OR 0BSD")
        # Before Python 3.8.6 the examples were PSF-2.0 only.
        self.assertEqual(net.site_license("https://docs.python.org/2.7/library/functools.html"), "PSF-2.0")
        self.assertEqual(net.site_license("https://docs.python.org/3.7/library/functools.html"), "PSF-2.0")
        self.assertEqual(net.site_license("https://docs.python.org/3.12/library/functools.html"), "PSF-2.0 OR 0BSD")
        self.assertEqual(net.site_license("https://docs.example.com/3/a.html"), "unknown")

    def test_code_blocks_from_a_page(self):
        url = "https://docs.example.com/json"
        self.page(url, PAGE)
        out = self.send(f"/web {url}")
        self.assertIn("I found 3 code blocks at docs.example.com. They're untrusted examples", out)
        self.assertIn("\n[1] JSON & you\n", out)
        self.assertIn("docs.example.com · license unknown, check before reuse · " + url, out)
        refs = self.session.sources
        self.assertEqual(refs[0].code, 'import json\n\nprint(json.dumps({"a": 1}))\nprint(json.loads(\'{"a": 1}\'))')
        self.assertEqual(refs[1].code.split("\n")[0], "def save(data, path):")
        self.assertIn("< |end|>", refs[1].code)
        self.assertEqual(refs[2].code, "x = 1\ny = 2\nz = 3")
        # Inline names, one-line commands, line numbers and the piped download are left out.
        for text in ("pip install", "curl", "\n1\n2\n3"):
            self.assertNotIn(text, out)
        self.assertEqual({(r.license, r.source, r.url, r.language) for r in refs}, {("unknown", "docs.example.com", url, "Python")})
        self.assertEqual(self.session.pinned, refs)
        headers = self.headers[url]
        self.assertTrue(headers["User-agent"].startswith("codeseed/"))
        self.assertEqual(headers["Accept-encoding"], "identity")
        self.assertNotIn("Cookie", headers)
        # The blocks are the last answer, so /save works.
        self.send("/save examples.py")
        self.assertEqual(self.session.ws.read("examples.py"), "\n\n".join(r.code for r in refs) + "\n")

    def test_at_most_four_blocks(self):
        self.page("https://many.example/", "".join(f"<pre>a{i} = 1\nb = 2\nc = 3</pre>" for i in range(6)))
        refs = net.fetch("https://many.example/")
        self.assertEqual([r.code.split(" ")[0] for r in refs], ["a0", "a1", "a2", "a3"])
        self.page("https://none.example/", "<p>No code here, only <code>len()</code>.</p>")
        with self.assertRaisesRegex(ValueError, "didn't find a code block"):
            net.fetch("https://none.example/")

    def test_github_file_is_read_raw_with_its_license(self):
        blob = "https://github.com/psf/requests/blob/main/src/requests/utils.py"
        raw = "https://raw.githubusercontent.com/psf/requests/main/src/requests/utils.py"
        api = "https://api.github.com/repos/psf/requests/license"
        self.page(raw, "def to_native(s):\n    return s\n", "text/plain; charset=utf-8")
        self.page(api, json.dumps({"license": {"spdx_id": "Apache-2.0"}}), "application/json; charset=utf-8")
        [ref] = net.fetch(blob)
        self.assertEqual(self.opened, [raw, api])
        self.assertEqual(
            (ref.title, ref.source, ref.license, ref.url, ref.language, ref.code),
            ("utils.py", "psf/requests src/requests/utils.py", "Apache-2.0", blob, "Python", "def to_native(s):\n    return s"),
        )
        # The license is looked up once per repository.
        other = "https://raw.githubusercontent.com/psf/requests/main/setup.sh"
        self.page(other, "echo one\necho two\n", "text/plain")
        [ref] = net.fetch(other)
        self.assertEqual((ref.license, ref.language), ("Apache-2.0", "Shell"))
        self.assertEqual(self.opened.count(api), 1)

    def test_github_licenses_that_cannot_be_used(self):
        raw = "https://raw.githubusercontent.com/someone/{}/main/a.py"
        api = "https://api.github.com/repos/someone/{}/license"
        for repo, answer in (("copyleft", "GPL-3.0"), ("unclear", "NOASSERTION")):
            self.page(raw.format(repo), "x = 1\n", "text/plain")
            self.page(api.format(repo), json.dumps({"license": {"spdx_id": answer}}), "application/json")
        with self.assertRaisesRegex(ValueError, "license and safety checks. Its license: GPL-3.0"):
            net.fetch(raw.format("copyleft"))
        self.assertEqual(net.fetch(raw.format("unclear"))[0].license, "unknown")
        # A lookup that fails shows the code as unknown, and the page isn't cached, so it is asked again.
        self.page(raw.format("gone"), "x = 1\n", "text/plain")
        self.page(api.format("gone"), "{}", "application/json", status=404)
        self.assertEqual(net.fetch(raw.format("gone"))[0].license, "unknown")
        net.fetch(raw.format("gone"))
        self.assertEqual(self.opened.count(api.format("gone")), 2)

    def test_only_https(self):
        for url in ("http://example.com/a.py", "ftp://example.com/a.py", "file:///etc/passwd", "example.com/a.py"):
            with self.subTest(url=url), self.assertRaisesRegex(ValueError, "only fetch https"):
                self.send(f"/web {url}")
        for url, message in (
            ("https://user:secret@example.com/a.py", "Remove the user name"),
            ("https://stackoverflow.com/questions/1", "CC BY-SA"),
            ("https://unix.stackexchange.com/q/2", "CC BY-SA"),
            ("https://stackoverflow.com./questions/1", "CC BY-SA"),
            ("https://[::1/", "valid web address"),
        ):
            with self.subTest(url=url), self.assertRaisesRegex(ValueError, message):
                net.fetch(url)
        with self.assertRaisesRegex(ValueError, "Use /web followed by an https address"):
            self.send("/web")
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
                net.fetch(f"https://{host}/a.py")
        self.assertEqual(self.opened, [])

    def test_encoded_hosts_are_refused(self):
        # urllib decodes %XX in a host before it connects, so this name would reach 127.0.0.1.
        url = "https://%31%32%37.0.0.1/a.py"
        self.addresses["%31%32%37.0.0.1"] = [PUBLIC]
        self.page(url, "x = 1\n", "text/plain")
        self.page("https://short.example/e", "", status=302, Location=url)
        for start in (url, "https://short.example/e"):
            with self.subTest(start=start), self.assertRaisesRegex(ValueError, "valid web address"):
                net.fetch(start)
        self.assertEqual(self.opened, ["https://short.example/e"])

    def test_redirects_are_checked_at_every_hop(self):
        self.addresses = {"internal.example": ["10.0.0.7"]}
        self.page("https://short.example/a", "", status=302, Location="https://internal.example/secret")
        with self.assertRaisesRegex(ValueError, "internal.example, because it is a local or private address"):
            net.fetch("https://short.example/a")
        self.page("https://short.example/b", "", status=301, Location="http://short.example/b")
        with self.assertRaisesRegex(ValueError, "only fetch https addresses, not http://short.example/b"):
            net.fetch("https://short.example/b")
        self.assertNotIn("https://internal.example/secret", self.opened)
        # A redirect to a public https page is followed.
        self.page("https://short.example/c", "", status=302, Location="/c2")
        self.page("https://short.example/c2", "x = 1\ny = 2\n", "text/plain")
        [ref] = net.fetch("https://short.example/c")
        self.assertEqual((ref.code, ref.url, ref.source), ("x = 1\ny = 2", "https://short.example/c2", "short.example"))
        # The source and license are those of the page the code came from, not of the typed address.
        self.page("https://short.example/gh", "", status=302, Location="https://raw.githubusercontent.com/psf/requests/main/src/a.py")
        self.page("https://raw.githubusercontent.com/psf/requests/main/src/a.py", "x = 1\ny = 2\nz = 3\n", "text/plain")
        self.page("https://api.github.com/repos/psf/requests/license", '{"license": {"spdx_id": "Apache-2.0"}}', "application/json")
        [ref] = net.fetch("https://short.example/gh")
        self.assertEqual((ref.source, ref.license), ("psf/requests src/a.py", "Apache-2.0"))
        for n in range(1, 5):
            self.page(f"https://loop.example/{n}", "", status=302, Location=f"/{n + 1}")
        with self.assertRaisesRegex(ValueError, "redirects too often"):
            net.fetch("https://loop.example/1")
        self.assertEqual([u for u in self.opened if "loop" in u], [f"https://loop.example/{n}" for n in range(1, 5)])

    def test_size_and_type_limits(self):
        self.page("https://big.example/a.txt", "x" * (net.MAX_PAGE + 1), "text/plain")
        with self.assertRaisesRegex(ValueError, "larger than 512 KB"):
            net.fetch("https://big.example/a.txt")
        for kind in ("image/png", "application/octet-stream", "application/zip"):
            self.page("https://files.example/f", b"\x89PNG\r\n", kind)
            with self.subTest(kind=kind), self.assertRaisesRegex(ValueError, f"sent {kind}, not text"):
                net.fetch("https://files.example/f")
        # A long source file is one block, cut at a whole line by the reference size cap.
        self.page("https://files.example/long.py", "".join(f"value_{i} = {i}\n" for i in range(2000)), "text/plain")
        [ref] = net.fetch("https://files.example/long.py")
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
        [ref] = net.fetch("https://files.example/café menu.py?q=é")
        self.assertEqual((ref.title, ref.url), ("café menu.py", "https://files.example/café menu.py?q=é"))
        # An address that is already encoded stays as it is.
        self.assertEqual(net.fetch(encoded)[0].code, "x = 1")
        self.assertEqual(self.opened, [encoded, encoded])

    def test_network_failures_are_friendly(self):
        url = "https://slow.example/a.py"
        for failure in (urllib.error.URLError(TimeoutError("timed out")), TimeoutError("timed out")):
            self.pages[url] = failure
            with self.subTest(failure=failure), self.assertRaisesRegex(ValueError, "slow.example didn't answer within 8 seconds"):
                net.fetch(url)

        class Stalls(io.BytesIO):
            def read1(self, n=-1):
                raise TimeoutError("timed out")

        self.page(url, Stalls(), "text/plain")
        with self.assertRaisesRegex(ValueError, "didn't answer within 8 seconds"):
            net.fetch(url)
        # The whole page has to arrive within 8 seconds, however the server spreads it out.
        self.page(url, "x = 1\n", "text/plain")
        clock = SimpleNamespace(monotonic=itertools.count(step=9).__next__, time=time.time)
        with patch.object(net, "time", clock), self.assertRaisesRegex(ValueError, "didn't answer within 8 seconds"):
            net.fetch(url)
        self.pages[url] = urllib.error.URLError(ConnectionRefusedError("refused"))
        with self.assertRaisesRegex(ValueError, "couldn't reach slow.example"):
            net.fetch(url)
        self.page(url, "missing", "text/html", status=404)
        with self.assertRaisesRegex(ValueError, "slow.example answered with error 404"):
            net.fetch(url)
        self.addresses["nowhere.example"] = socket.gaierror("no such host")
        with self.assertRaisesRegex(ValueError, "couldn't find nowhere.example"):
            net.fetch("https://nowhere.example/")

    def test_pages_are_cached_for_a_week(self):
        url = "https://docs.example.com/json"
        self.page(url, PAGE)
        first = net.fetch(url)
        [path] = (self.root / "cache" / "codeseed" / "tools").iterdir()
        stored = json.loads(path.read_text(encoding="utf8"))
        self.assertEqual([r["code"] for r in stored], [r.code for r in first])
        self.assertNotIn("<|", path.read_text(encoding="utf8"))
        self.pages.clear()  # any request now fails the test
        self.assertEqual(net.fetch(url), first)
        self.assertEqual(self.opened, [url])
        old = time.time() - 8 * 86400
        os.utime(path, (old, old))
        self.page(url, PAGE)
        self.assertEqual(net.fetch(url), first)
        self.assertEqual(self.opened, [url, url])
        path.write_text("not json", encoding="utf8")
        net.fetch(url)
        self.assertEqual(len(self.opened), 3)

    def test_sources_show_the_last_answer(self):
        self.assertIn("didn't use any sources", self.send("/sources"))
        url = "https://docs.example.com/json"
        self.page(url, PAGE)
        self.send(f"/web {url}")
        out = self.send("/sources")
        self.assertTrue(out.startswith("Sources behind the last answer (untrusted, never run)\n"))
        self.assertIn("\n[3] JSON & you\n    docs.example.com · license unknown, check before reuse · " + url, out)
        self.assertIn("def save(data, path):", out)
        # A new answer that used no references replaces them.
        neural, generate = model(Completion("def add(a, b):\n    return a + b", True, 0.05, 9))
        self.session.generator = neural
        with patch.object(Neural, "generate", generate), patch.object(Neural, "search", return_value=[]):
            self.send("write a function that adds two numbers")
        self.assertIn("didn't use any sources", self.send("/sources"))

    def test_help_and_completion_list_the_commands(self):
        from prompt_toolkit.document import Document

        from codeseed.editor import Suggest

        self.assertIn("  /web URL ", HELP)
        suggest = Suggest(COMMANDS, Mock(side_effect=AssertionError("listed files")))
        self.assertEqual([c.text for c in suggest.get_completions(Document("/so"), None)], ["/sources"])
        self.assertIn("/web", [c.text for c in suggest.get_completions(Document("/w"), None)])
        # An address is not a project file, so nothing is completed after /web.
        self.assertEqual(list(suggest.get_completions(Document("/web https://doc"), None)), [])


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

    def test_pinned_pages_serve_the_next_code_request(self):
        url = "https://docs.example.com/json"
        self.page(url, PAGE)
        self.assertIn("Your next code request will use them as examples.", self.send(f"/web {url}"))
        code = 'def save(data, path):\n    with open(path, "w") as f:\n        json.dump(data, f)'
        neural, generate = model(Completion(code, True, 0.05, 30), Completion("def f():\n    return 1", True, 0.05, 9))
        out, _ = self.ask("write a function that saves data to a json file", neural, generate, [reference(score=0.9)])
        prompt = generate.call_args.args[0]
        # The page's best match goes last, next to the request. Only two references fit.
        self.assertTrue(prompt.endswith("Request: write a function that saves data to a json file"), prompt)
        self.assertEqual(prompt.count("Reference: JSON & you\n"), 2)
        self.assertNotIn("Check if a number is prime", prompt)
        self.assertIn("  [1] docs.example.com · license unknown, check before reuse · " + url, out)
        self.assertEqual(self.session.pinned, [])
        self.ask("write a function that returns one", neural, generate)
        self.assertEqual(generate.call_args.args, ("write a function that returns one",))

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
            url = "https://docs.example.com/json"
            self.page(url, PAGE)
            self.assertNotIn("next code request", self.send(f"/web {url}"))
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

    def test_related_uses_the_examples_tool(self):
        out, examples = self.ask("/related check if a number is prime", None, Mock(), [reference()])
        examples.assert_called_once_with("check if a number is prime", "Python", 3)
        self.assertIn("[1] Check if a number is prime\n    CodeSeed exercise · MIT · https://github.com/Jayshil06/CodeSeed\n", out)
        self.assertIn("def is_prime(n):", out)
        self.assertIn("didn’t find related examples", self.ask("/related zzz", None, Mock())[0])
        with self.assertRaisesRegex(ValueError, "Type a description"):
            self.send("/related")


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
            patch.object(tools, "pack_path", return_value=None),
            patch.object(Neural, "generate", return_value=Completion(code, True, 0.05, 9)),
            patch.object(Neural, "search", return_value=[]),
            redirect_stdout(io.StringIO()) as out,
        ):
            session.generator = model()[0]
            for line in ("/help", "/files", "/read a.py", "/sources", "/related add two numbers", "write a function that adds two numbers"):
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
