#!/usr/bin/env python3
# ============================================================================
# NOTICE: Full documentation, design decisions, and fix history for this file
# live in docs/ci-and-workflows.md, section "test_crawl.py"
# ============================================================================
"""Self-tests for crawl.py. Standard library only.

A real HTTP server runs on 127.0.0.1 in a thread and serves a small site with the awkward
cases of the web; the clock is a fake one, so the one-request-a-second rule is tested without
waiting. Run with `python3 -m unittest discover -s scripts -p 'test_*.py'`.
"""
import http.server
import io
import os
import re
import sys
import tempfile
import threading
import unittest
from contextlib import redirect_stderr, redirect_stdout

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import crawl  # noqa: E402

FILLER = "This sentence is documentation text that makes a page long enough to keep. " * 4


def page(title, body, head=""):
    return f"<html><head><title>{title}</title>{head}</head><body>{body}</body></html>".encode()


def html_route(title, body, head=""):
    return (200, {"Content-Type": "text/html; charset=utf-8"}, page(title, body, head))


class Fixture:
    """A local web server with a table of routes and a log of the requests it got."""

    def __init__(self, routes):
        self.routes = routes
        self.log = []
        fixture = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                fixture.log.append((self.path, self.headers.get("User-Agent")))
                status, headers, body = fixture.routes.get(self.path, (404, {}, b"not found"))
                self.send_response(status)
                for key, value in headers.items():
                    self.send_header(key, value)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        self.base = f"http://127.0.0.1:{self.port}"
        threading.Thread(target=lambda: self.server.serve_forever(poll_interval=0.02), daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()

    def paths(self):
        return [path for path, _ in self.log]


class FakeTime:
    def __init__(self):
        self.now = 1000.0
        self.sleeps = []

    def clock(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds

    def throttle(self):
        return crawl.Throttle(self.clock, self.sleep)


def site_text(base, extra="", license_id="MIT", prefix="/docs/"):
    return (
        "midman-web-sites 1\n\n"
        f"id: fixture\nstart: {base}{prefix}\nallow: {base}{prefix}\n"
        f"license: {license_id}\nlicense-url: {base}/license\n{extra}"
    )


def make_site_routes(extra_robots=""):
    """The fixture site: links of every kind from the index."""
    index = (
        '<h1>Docs</h1><p>' + FILLER + "</p>"
        '<a href="/docs/a.html">a</a> <a href="/docs/b/">b</a> <a href="/docs/private/secret.html">s</a> '
        '<a href="/other/x.html">other</a> <a href="http://localhost:PORT/docs/c.html">c</a> '
        '<a href="/docs/file.pdf">pdf</a> <a href="/docs/missing.html">m</a> <a href="/docs/redirect">r</a> '
        '<a href="/docs/out-redirect">o</a> <a href="/docs/noindex.html">n</a> <a href="/docs/nofollow.html">f</a> '
        '<a href="/docs/thin.html">t</a> <a href="/docs/a.html?x=1#frag">q</a> <a href="mailto:a@b.c">mail</a> '
        '<a href="/docs/chain0">chain</a> <a href="/docs/x.xhtml">x</a> <a href="/docs/none.html">none</a>'
    )
    return {
        "/robots.txt": (200, {"Content-Type": "text/plain"}, ("User-agent: *\nDisallow: /docs/private/\nCrawl-delay: 2\n" + extra_robots).encode()),
        "/docs/": html_route("Docs index", index),
        "/docs/a.html": html_route("Page A", "<h2>Heading</h2><p>" + FILLER + "</p><pre>fn main() {}\n</pre>"),
        "/docs/a.html?x=1": html_route("Page A with a query", "<p>" + FILLER + "</p>"),
        "/docs/b/": html_route("Page B", "<p>" + FILLER + ' naïve café ✓</p><a href="/docs/b/deep.html">deep</a>'),
        "/docs/x.xhtml": (200, {"Content-Type": "application/xhtml+xml"}, page("Xhtml", "<p>" + FILLER + "</p>")),
        "/docs/b/deep.html": html_route("Deep", "<p>" + FILLER + "</p>"),
        "/docs/private/secret.html": html_route("Secret", "<p>" + FILLER + "</p>"),
        "/other/x.html": html_route("Other", "<p>" + FILLER + "</p>"),
        "/docs/file.pdf": (200, {"Content-Type": "application/pdf"}, b"%PDF-1.4 " + b"x" * 500),
        "/docs/redirect": (302, {"Location": "/docs/a.html"}, b""),
        "/docs/out-redirect": (302, {"Location": "/other/x.html"}, b""),
        "/docs/noindex.html": html_route("Noindex", "<p>" + FILLER + '</p><a href="/docs/after-noindex.html">x</a>', '<meta name="robots" content="noindex">'),
        "/docs/after-noindex.html": html_route("After noindex", "<p>" + FILLER + "</p>"),
        "/docs/nofollow.html": html_route("Nofollow", "<p>" + FILLER + '</p><a href="/docs/after-nofollow.html">x</a>', '<meta name="robots" content="nofollow">'),
        "/docs/after-nofollow.html": html_route("After nofollow", "<p>" + FILLER + "</p>"),
        "/docs/none.html": html_route("None", "<p>" + FILLER + '</p><a href="/docs/after-none.html">x</a>', '<meta name="robots" content="none">'),
        "/docs/after-none.html": html_route("After none", "<p>" + FILLER + "</p>"),
        "/docs/thin.html": html_route("Thin", "<p>short</p>"),
        **{f"/docs/chain{n}": (302, {"Location": f"/docs/chain{n + 1}"}, b"") for n in range(7)},
        "/docs/chain7": (302, {"Location": "/docs/a.html"}, b""),
    }


class SiteFileTests(unittest.TestCase):
    def test_a_site_file_is_read_with_its_defaults(self):
        text = (
            "# a comment\nmidman-web-sites 1\n\n# another\n"
            "id: one\nstart: https://Example.org/docs/index.html\nstart: https://example.org/guide/\n"
            "allow: https://example.org/docs/\nallow: https://example.org/guide/\n"
            "license: CC-BY-4.0\nlicense-url: https://example.org/license\npages: 50\ndelay: 2.5\n\n"
            "id: two\nstart: http://example.net/\nallow: http://example.net/\nlicense: MIT\nlicense-url: http://example.net/l\n"
        )
        one, two = crawl.parse_sites(text)
        self.assertEqual(one.id, "one")
        self.assertEqual(one.start, ("https://example.org/docs/index.html", "https://example.org/guide/"))
        self.assertEqual(one.allow, ("https://example.org/docs/", "https://example.org/guide/"))
        self.assertEqual((one.pages, one.delay, one.license), (50, 2.5, "CC-BY-4.0"))
        self.assertEqual((two.pages, two.delay), (crawl.DEFAULT_PAGES, crawl.MIN_DELAY))
        self.assertEqual(crawl.parse_sites("midman-web-sites 1\n"), [])

    def test_a_site_file_with_a_mistake_is_refused_with_the_reason(self):
        ok = "id: a\nstart: https://e.org/d/\nallow: https://e.org/d/\nlicense: MIT\nlicense-url: https://e.org/l\n"
        cases = [
            ("", "the first line"),
            ("id: a\n", "the first line"),
            ("midman-web-sites 1\n\nid: a\nbogus: 1\n", "not a field"),
            ("midman-web-sites 1\n\nid: a\nlicense\n", "not a field"),
            ("midman-web-sites 1\n\nid: a\nstart:\n", "not a field"),
            ("midman-web-sites 1\n\nid: a\nstart: https://e.org/d/\n", "has no `allow`"),
            ("midman-web-sites 1\n\n" + ok + "\nid: b\n", "has no `start`"),
            ("midman-web-sites 1\n\n" + ok + "\n" + ok, "listed twice"),
            ("midman-web-sites 1\n\n" + ok + "pages: 5\npages: 6\n", "given twice"),
            ("midman-web-sites 1\n\n" + ok.replace("id: a", "id: A b"), "not a site id"),
            ("midman-web-sites 1\n\n" + ok.replace("start: https://e.org/d/", "start: ftp://e.org/d/"), "http or https"),
            ("midman-web-sites 1\n\n" + ok.replace("allow: https://e.org/d/", "allow: https://e.org/d"), "ending in /"),
            ("midman-web-sites 1\n\n" + ok.replace("allow: https://e.org/d/", "allow: https://e.org/d/?q=1"), "ending in /"),
            ("midman-web-sites 1\n\n" + ok.replace("allow: https://e.org/d/", "allow: https://e.org/other/"), "not under any `allow`"),
            ("midman-web-sites 1\n\n" + ok.replace("license-url: https://e.org/l", "license-url: nope"), "license-url"),
            ("midman-web-sites 1\n\n" + ok + "pages: 0\n", "from 1 to 5000"),
            ("midman-web-sites 1\n\n" + ok + "pages: 5001\n", "from 1 to 5000"),
            ("midman-web-sites 1\n\n" + ok + "pages: many\n", "whole number"),
            ("midman-web-sites 1\n\n" + ok + "delay: 0.5\n", "not below 1 second"),
            ("midman-web-sites 1\n\n" + ok + "delay: soon\n", "number of seconds"),
        ]
        for text, wanted in cases:
            with self.assertRaises(crawl.SiteError, msg=text) as ctx:
                crawl.parse_sites(text)
            self.assertIn(wanted, str(ctx.exception), text)
        self.assertEqual(len(crawl.parse_sites("midman-web-sites 1\n\n" + ok + "pages: 5000\ndelay: 1\n")), 1)
        self.assertEqual(crawl.parse_sites("midman-web-sites 1\n\n" + ok + "pages: 1\n")[0].pages, 1)

    def test_urls_are_normalised_and_scope_stops_at_a_directory_boundary(self):
        n = crawl.normalize_url
        self.assertEqual(n("HTTP://Example.ORG:80/a/b#frag"), "http://example.org/a/b")
        self.assertEqual(n("https://example.org"), "https://example.org/")
        self.assertEqual(n("https://example.org:8443/x?q=1"), "https://example.org:8443/x?q=1")
        self.assertEqual(n("../c", "https://example.org/a/b/d"), "https://example.org/a/c")
        self.assertEqual(n("/x", "https://example.org/a/"), "https://example.org/x")
        for bad in ("mailto:a@b.c", "javascript:void(0)", "ftp://e.org/x", "", "http://", "http://e.org:99999/"):
            self.assertIsNone(n(bad), bad)
        allow = ("https://e.org/docs/",)
        self.assertTrue(crawl.in_scope("https://e.org/docs/a", allow))
        self.assertTrue(crawl.in_scope("https://e.org/docs/", allow))
        self.assertFalse(crawl.in_scope("https://e.org/docs", allow))
        self.assertFalse(crawl.in_scope("https://e.org/docs-old/a", allow))
        self.assertFalse(crawl.in_scope("https://e.org:81/docs/a", allow))
        self.assertFalse(crawl.in_scope("http://e.org/docs/a", allow))


class LicenseGateTests(unittest.TestCase):
    def site(self, license_id):
        return crawl.parse_sites(
            "midman-web-sites 1\n\nid: a\nstart: https://e.org/d/\nallow: https://e.org/d/\n"
            f"license: {license_id}\nlicense-url: https://e.org/l\n"
        )[0]

    def test_the_lists_are_those_of_the_rust_policy(self):
        with open(os.path.join(HERE, "..", "crates", "midman-data", "src", "license.rs"), encoding="utf-8") as handle:
            rust = handle.read()
        for name in ("PERMISSIVE", "WEAK_COPYLEFT", "DOCUMENTATION"):
            body = re.search(r"pub const " + name + r": &\[&str\] = &\[(.*?)\];", rust, re.S).group(1)
            self.assertEqual(tuple(re.findall(r'"([^"]+)"', body)), getattr(crawl, name), name)
        self.assertEqual(len(crawl.ACCEPTED), len(crawl.PERMISSIVE) + len(crawl.WEAK_COPYLEFT) + len(crawl.DOCUMENTATION))

    def test_every_accepted_license_passes_and_the_others_do_not(self):
        for license_id in crawl.ACCEPTED:
            crawl.check_license(self.site(license_id))
        for license_id in ("CC-BY-SA-4.0", "CC-BY-NC-4.0", "CC-BY-ND-4.0", "GFDL-1.3-or-later", "GPL-3.0-only", "NONE", "unknown", "mit", "CC-BY-2.5"):
            with self.assertRaises(crawl.SiteError, msg=license_id) as ctx:
                crawl.check_license(self.site(license_id))
            self.assertIn("is not accepted", str(ctx.exception))
            self.assertIn(license_id, str(ctx.exception))

    def test_a_testing_site_is_crawled_only_in_a_test_run(self):
        site = self.site(crawl.TESTING_LICENSE)
        with self.assertRaises(crawl.SiteError) as ctx:
            crawl.check_license(site)
        self.assertIn("only crawled with --testing", str(ctx.exception))
        crawl.check_license(site, testing=True)
        # --testing does not let any other license through.
        with self.assertRaises(crawl.SiteError):
            crawl.check_license(self.site("CC-BY-SA-4.0"), testing=True)

    def test_gate_splits_accepted_from_refused(self):
        sites = [self.site("MIT"), self.site("NONE")]
        accepted, refused = crawl.gate(sites, False)
        self.assertEqual([s.license for s in accepted], ["MIT"])
        self.assertEqual(len(refused), 1)


class PageTextTests(unittest.TestCase):
    def test_a_page_becomes_markdown_text(self):
        html = (
            "<html><head><title> My  Page </title><script>var x = '<b>';</script><style>p{}</style></head><body>"
            "<nav><a href='/nav'>Navigation</a></nav><h1>Title</h1><p>First   paragraph\nwith <b>bold</b> and <code>code</code>.</p>"
            "<h2>Sub</h2><ul><li>one</li><li>two <a href='/x'>link</a></li></ul>"
            "<pre>line 1\n  line 2</pre><p>Tom &amp; Jerry &lt;3</p>"
            "<table><tr><th>a</th><th>b</th></tr><tr><td>1</td><td>2</td></tr></table>"
            "<footer>Footer text</footer></body></html>"
        )
        title, text, links, robots = crawl.page_text(html)
        self.assertEqual(title, "My  Page")
        self.assertEqual(
            text,
            "# Title\n\nFirst paragraph with bold and `code`.\n\n## Sub\n\n- one\n- two link\n\n```\nline 1\n  line 2\n```\n\nTom & Jerry <3\n\na | b\n1 | 2",
        )
        self.assertEqual(links, ["/nav", "/x"], "links are taken from everywhere, text is not")
        self.assertEqual(robots, set())

    def test_robots_meta_and_nofollow_links(self):
        _, _, links, robots = crawl.page_text(
            '<meta name="ROBOTS" content="NoIndex, nofollow"><a href="/a" rel="nofollow">a</a><a href="/b" rel="noopener">b</a><a>c</a>'
        )
        self.assertEqual(robots, {"noindex", "nofollow"})
        self.assertEqual(links, ["/b"])

    def test_bodies_are_decoded_whatever_the_server_says(self):
        self.assertEqual(crawl.decode_body("é".encode("latin-1"), "text/html; charset=ISO-8859-1"), "é")
        self.assertEqual(crawl.decode_body("é".encode("utf-8"), "text/html"), "é")
        self.assertEqual(crawl.decode_body(b"\xff\xfe", "text/html; charset=nonsense"), "\ufffd\ufffd")
        self.assertEqual(crawl.decode_body(b"a", None), "a")

    def test_file_names_are_safe_and_different_for_different_urls(self):
        taken = {}
        p = lambda url: crawl.page_path(url, taken)  # noqa: E731
        self.assertEqual(p("https://e.org/"), "index.md")
        self.assertEqual(p("https://e.org/docs/"), "docs/index.md")
        self.assertEqual(p("https://e.org/docs/a.html"), "docs/a.md")
        self.assertEqual(p("https://e.org/docs/b.HTM"), "docs/b.md")
        self.assertEqual(p("https://e.org/docs/c.pdf"), "docs/c.pdf.md")
        self.assertTrue(re.fullmatch(r"docs/a_q[0-9a-f]{8}\.md", p("https://e.org/docs/a.html?x=1")))
        self.assertEqual(p("https://e.org/a b/ü.html"), "a_b/_.md")
        for hostile in ("https://e.org/../../etc/passwd", "https://e.org/a/%2e%2e/b", "https://e.org/%2e%2e/%2e%2e/x", "https://e.org/./x"):
            name = crawl.page_path(hostile, {})
            self.assertFalse(name.startswith("/") or ".." in name.split("/") or "" in name.split("/"), (hostile, name))
        # Two URLs that make the same name get different files; the same URL gets the same one.
        taken = {}
        first = crawl.page_path("https://e.org/x y", taken)
        second = crawl.page_path("https://e.org/x_y", taken)
        self.assertEqual(first, "x_y.md")
        self.assertNotEqual(first, second)
        self.assertEqual(crawl.page_path("https://e.org/x y", taken), first)
        self.assertEqual(len({first, second}), 2)
        self.assertEqual(len(crawl.page_path("https://e.org/" + "a" * 500, {}).split("/")[-1]), 83)


class ThrottleTests(unittest.TestCase):
    def test_requests_to_a_host_are_a_delay_apart_and_hosts_do_not_wait_for_each_other(self):
        t = FakeTime()
        th = t.throttle()
        th.wait("a", 1.0)
        self.assertEqual(t.sleeps, [], "the first request does not wait")
        th.wait("b", 1.0)
        self.assertEqual(t.sleeps, [])
        th.wait("a", 1.0)
        self.assertEqual(t.sleeps, [1.0])
        t.now += 0.4
        th.wait("a", 1.0)
        self.assertEqual([round(s, 6) for s in t.sleeps], [1.0, 0.6])
        t.now += 5
        th.wait("a", 1.0)
        self.assertEqual(len(t.sleeps), 2, "after a long pause there is no wait")
        t.now += 1.0
        th.wait("a", 1.0)
        self.assertEqual(len(t.sleeps), 2, "exactly the delay later is late enough")
        th.wait("a", 3.0)
        self.assertEqual(t.sleeps[-1], 3.0)


class RobotsTests(unittest.TestCase):
    def robots(self, routes):
        fx = Fixture(routes)
        self.addCleanup(fx.close)
        t = FakeTime()
        return fx, crawl.Robots(crawl.Fetcher(), t.throttle()), t

    def test_the_rules_are_obeyed_and_read_once_for_each_host(self):
        fx, robots, _ = self.robots({"/robots.txt": (200, {}, b"User-agent: *\nDisallow: /private/\nCrawl-delay: 3\n\nUser-agent: midman-ai-crawl\nDisallow: /mine/\n")})
        self.assertTrue(robots.allowed(fx.base + "/private/x"), "the rules for our own name apply")
        self.assertFalse(robots.allowed(fx.base + "/mine/x"))
        self.assertTrue(robots.allowed(fx.base + "/docs/"))
        self.assertEqual(fx.paths(), ["/robots.txt"])
        self.assertIsNone(robots.crawl_delay(fx.base + "/"))

    def test_a_crawl_delay_is_read(self):
        fx, robots, _ = self.robots({"/robots.txt": (200, {}, b"User-agent: *\nCrawl-delay: 7\n")})
        self.assertEqual(robots.crawl_delay(fx.base + "/"), 7.0)

    def test_a_missing_file_allows_everything_and_an_unreadable_one_nothing(self):
        for status, allowed in ((404, True), (410, True), (401, False), (403, False), (500, False), (503, False), (429, False)):
            fx, robots, _ = self.robots({"/robots.txt": (status, {}, b"User-agent: *\nDisallow: /\n")})
            self.assertEqual(robots.allowed(fx.base + "/docs/"), allowed, status)
        # A 404 body with rules in it is not read as rules.
        fx, robots, _ = self.robots({"/robots.txt": (404, {}, b"User-agent: *\nDisallow: /\n")})
        self.assertTrue(robots.allowed(fx.base + "/x"))

    def test_no_answer_allows_nothing(self):
        t = FakeTime()
        robots = crawl.Robots(crawl.Fetcher(timeout=2), t.throttle())
        self.assertFalse(robots.allowed("http://127.0.0.1:1/docs/"))

    def test_a_redirect_of_robots_txt_is_followed_inside_the_origin_only(self):
        fx, robots, _ = self.robots({"/robots.txt": (301, {"Location": "/rules.txt"}, b""), "/rules.txt": (200, {}, b"User-agent: *\nDisallow: /no/\n")})
        self.assertFalse(robots.allowed(fx.base + "/no/x"))
        self.assertTrue(robots.allowed(fx.base + "/yes/x"))
        elsewhere = Fixture({"/robots.txt": (200, {}, b"User-agent: *\nAllow: /\n")})
        self.addCleanup(elsewhere.close)
        fx, robots, _ = self.robots({"/robots.txt": (301, {"Location": elsewhere.base + "/robots.txt"}, b"")})
        self.assertFalse(robots.allowed(fx.base + "/x"), "rules of another origin are not ours")
        self.assertEqual(elsewhere.log, [], "and it is not even asked")
        fx, robots, _ = self.robots({"/robots.txt": (301, {"Location": "/robots.txt"}, b"")})
        self.assertFalse(robots.allowed(fx.base + "/x"), "a redirect that never ends allows nothing")

    def test_reading_robots_txt_is_a_request_and_waits_like_one(self):
        fx, robots, t = self.robots({"/robots.txt": (200, {}, b"")})
        robots.throttle.wait(f"127.0.0.1:{fx.port}", 1.0)
        robots.allowed(fx.base + "/x")
        self.assertEqual(t.sleeps, [1.0])


class FetcherTests(unittest.TestCase):
    def test_the_user_agent_is_sent_and_an_error_status_is_an_answer(self):
        fx = Fixture({"/ok": (200, {"X-Thing": "1"}, b"hello"), "/gone": (410, {}, b"bye")})
        self.addCleanup(fx.close)
        fetcher = crawl.Fetcher()
        reply = fetcher.get(fx.base + "/ok")
        self.assertEqual((reply.status, reply.body, reply.headers["x-thing"]), (200, b"hello", "1"))
        self.assertEqual(fetcher.get(fx.base + "/gone").status, 410)
        self.assertEqual(fetcher.get(fx.base + "/nothing").status, 404)
        self.assertEqual({agent for _, agent in fx.log}, {crawl.USER_AGENT})
        self.assertIn("MidManStudio/midman-ai", crawl.USER_AGENT)

    def test_a_redirect_is_returned_and_not_followed(self):
        fx = Fixture({"/a": (302, {"Location": "/b"}, b""), "/b": (200, {}, b"b")})
        self.addCleanup(fx.close)
        reply = crawl.Fetcher().get(fx.base + "/a")
        self.assertEqual((reply.status, reply.headers["location"]), (302, "/b"))
        self.assertEqual(fx.paths(), ["/a"])

    def test_no_answer_is_a_fetch_error_and_a_big_body_is_cut_one_byte_over_the_limit(self):
        with self.assertRaises(crawl.FetchError):
            crawl.Fetcher(timeout=2).get("http://127.0.0.1:1/")
        fx = Fixture({"/big": (200, {}, b"x" * (crawl.MAX_PAGE_BYTES + 100))})
        self.addCleanup(fx.close)
        self.assertEqual(len(crawl.Fetcher().get(fx.base + "/big").body), crawl.MAX_PAGE_BYTES + 1)


class CrawlTests(unittest.TestCase):
    def setUp(self):
        self.fx = Fixture({})
        self.fx.routes.update({k: v for k, v in make_site_routes().items()})
        # The index links to a second host name for the same server.
        index = self.fx.routes["/docs/"]
        self.fx.routes["/docs/"] = (index[0], index[1], index[2].replace(b"PORT", str(self.fx.port).encode()))
        self.addCleanup(self.fx.close)
        self.out = tempfile.TemporaryDirectory()
        self.addCleanup(self.out.cleanup)
        self.time = FakeTime()

    def crawl(self, extra="", **kwargs):
        site = crawl.parse_sites(site_text(self.fx.base, extra, **kwargs))[0]
        return crawl.crawl_site(site, crawl.Fetcher(), self.time.throttle(), self.out.name)

    def test_the_pages_that_may_be_kept_are_kept_and_nothing_else_is_asked_for(self):
        report = self.crawl()
        kept = sorted(report.files)
        queried = [n for n in kept if n.startswith("docs/a_q")]
        self.assertEqual(len(queried), 1, "the page with a query is a page of its own")
        self.assertEqual(
            [n for n in kept if n not in queried],
            ["docs/a.md", "docs/after-noindex.md", "docs/b/deep.md", "docs/b/index.md", "docs/index.md", "docs/nofollow.md", "docs/x.xhtml.md"],
        )
        asked = self.fx.paths()
        for never in ("/docs/private/secret.html", "/other/x.html", "/docs/after-nofollow.html"):
            self.assertNotIn(never, asked)
        self.assertEqual(asked.count("/robots.txt"), 1)
        self.assertEqual({agent for _, agent in self.fx.log}, {crawl.USER_AGENT})
        self.assertEqual(report.requests, len(asked) - 1, "robots.txt is not counted as a page request")
        self.assertEqual(report.skipped["robots.txt"], 1)
        self.assertEqual(report.skipped["outside the allowed prefixes"], 2)
        self.assertEqual(report.skipped["status 404"], 1)
        self.assertEqual(report.skipped["not HTML"], 1)
        self.assertEqual(report.skipped["bad or endless redirect"], 1, "a chain of redirects is cut after five")
        self.assertIn("/docs/chain5", asked)
        self.assertNotIn("/docs/chain6", asked)
        self.assertEqual(report.skipped["noindex"], 2, "noindex and none")
        self.assertEqual(report.skipped["too little text"], 1)
        self.assertEqual(report.errors, [])

    def test_a_redirect_inside_the_site_is_followed_and_one_out_of_it_is_not(self):
        report = self.crawl()
        asked = self.fx.paths()
        self.assertIn("/docs/redirect", asked)
        self.assertEqual(asked.count("/docs/a.html"), 1, "the page is fetched once however it is reached")
        self.assertNotIn("/other/x.html", asked)
        self.assertEqual(sum(1 for n in report.files if n == "docs/a.md"), 1)

    def test_noindex_is_not_kept_but_its_links_are_followed_and_nofollow_is_the_other_way(self):
        report = self.crawl()
        self.assertNotIn("docs/noindex.md", report.files)
        self.assertIn("docs/after-noindex.md", report.files)
        self.assertIn("docs/nofollow.md", report.files)
        self.assertNotIn("docs/after-nofollow.md", report.files)
        self.assertNotIn("docs/none.md", report.files)
        self.assertNotIn("docs/after-none.md", report.files, "`none` is noindex and nofollow")

    def test_a_kept_page_has_its_url_its_title_and_its_text(self):
        self.crawl()
        with open(os.path.join(self.out.name, "fixture", "docs", "a.md"), encoding="utf-8") as handle:
            text = handle.read()
        self.assertTrue(text.startswith(f"<!-- url: {self.fx.base}/docs/a.html -->\n\n# Page A\n\n## Heading\n\n"), text[:200])
        self.assertIn("```\nfn main() {}\n```", text)
        self.assertTrue(text.endswith("\n") and not text.endswith("\n\n"))
        with open(os.path.join(self.out.name, "fixture", "docs", "index.md"), encoding="utf-8") as handle:
            index = handle.read()
        self.assertEqual(index.split("\n")[2], "# Docs", "the page's own h1 is the title")
        self.assertEqual(index.count("# Docs"), 1, "the title is not written again when the page starts with a heading")

    def test_requests_to_the_host_are_never_closer_than_the_crawl_delay_of_robots_txt(self):
        report = self.crawl()
        # robots.txt says 2 seconds; the site file says 1: the larger wins. One robots.txt and
        # every request after it waited.
        self.assertGreaterEqual(self.time.now - 1000.0, 2.0 * (report.requests))
        self.assertTrue(all(abs(s - 2.0) < 1e-6 for s in self.time.sleeps), self.time.sleeps)
        self.assertEqual(len(self.time.sleeps), report.requests)

    def test_the_site_delay_is_used_when_robots_txt_has_none_and_the_floor_is_one_second(self):
        self.fx.routes["/robots.txt"] = (200, {}, b"User-agent: *\nDisallow: /docs/private/\n")
        self.crawl("delay: 1.5\n")
        self.assertTrue(all(abs(s - 1.5) < 1e-6 for s in self.time.sleeps), self.time.sleeps)
        self.fx.log.clear()
        self.time.sleeps.clear()
        self.fx.routes["/robots.txt"] = (200, {}, b"User-agent: *\nCrawl-delay: 0.1\n")
        self.crawl()
        self.assertTrue(all(abs(s - 1.0) < 1e-6 for s in self.time.sleeps), self.time.sleeps)

    def test_the_page_limit_stops_the_crawl_and_a_refusing_robots_txt_stops_it_at_once(self):
        report = self.crawl("pages: 3\n")
        self.assertEqual(report.pages, 3)
        self.assertLessEqual(len(self.fx.paths()), 3 * crawl.REQUESTS_PER_PAGE + 10)
        self.fx.log.clear()
        self.fx.routes["/robots.txt"] = (403, {}, b"")
        other = tempfile.TemporaryDirectory()
        self.addCleanup(other.cleanup)
        site = crawl.parse_sites(site_text(self.fx.base))[0]
        report = crawl.crawl_site(site, crawl.Fetcher(), self.time.throttle(), other.name)
        self.assertEqual((report.pages, self.fx.paths()), (0, ["/robots.txt"]))
        self.assertEqual(report.digest, "")

    def test_a_server_that_does_not_answer_is_an_error_in_the_report(self):
        site = crawl.parse_sites(
            "midman-web-sites 1\n\nid: dead\nstart: http://127.0.0.1:1/d/\nallow: http://127.0.0.1:1/d/\nlicense: MIT\nlicense-url: http://x.org/l\n"
        )[0]
        report = crawl.crawl_site(site, crawl.Fetcher(timeout=2), self.time.throttle(), self.out.name)
        self.assertEqual(report.pages, 0)
        self.assertEqual(report.skipped["robots.txt"], 1, "an unreadable robots.txt allows nothing")

    def test_the_digest_is_the_same_for_the_same_pages_and_changes_with_a_page(self):
        first = self.crawl()
        again = self.crawl()
        self.assertEqual(first.digest, again.digest)
        self.assertRegex(first.digest, r"^[0-9a-f]{64}$")
        self.fx.routes["/docs/b/deep.html"] = html_route("Deep", "<p>" + FILLER + " changed</p>")
        self.assertNotEqual(self.crawl().digest, first.digest)

    def test_the_digest_does_not_depend_on_the_order_the_pages_are_listed_in(self):
        report = self.crawl()
        root = os.path.join(self.out.name, "fixture")
        self.assertEqual(crawl.site_digest(root, report.files), crawl.site_digest(root, list(reversed(report.files))))
        self.assertNotEqual(crawl.site_digest(root, report.files), crawl.site_digest(root, report.files[:-1]))

    def test_the_manifest_and_the_summary(self):
        report = self.crawl()
        text = crawl.manifest_text([report], "2026-11-17")
        self.assertEqual(
            text,
            "midman-web-manifest 1\n\n"
            f"id: fixture\nurl: {self.fx.base}/docs/\nlicense: MIT\nlicense-url: {self.fx.base}/license\n"
            f"fetched: 2026-11-17\npages: {report.pages}\nbytes: {report.bytes}\nsha256: {report.digest}\ncategory: docs\n",
        )
        total = sum(os.path.getsize(os.path.join(self.out.name, "fixture", n)) for n in report.files)
        self.assertEqual(report.bytes, total)
        summary = crawl.summary_markdown([report], ["site `x`: refused"], False)
        self.assertIn("| `fixture` | MIT |", summary)
        self.assertIn("1 robots.txt", summary)
        self.assertIn("- site `x`: refused", summary)
        self.assertIn("(testing: nothing here is data)", crawl.summary_markdown([report], [], True))


class LimitTests(unittest.TestCase):
    def test_a_page_of_exactly_the_limits_is_kept_and_one_byte_over_is_not(self):
        def sized(total):
            head, tail = b"<html><body><p>", b"</p></body></html>"
            return (200, {"Content-Type": "text/html"}, head + b"x" * (total - len(head) - len(tail)) + tail)

        index = "".join(f'<a href="/d/{n}.html">{n}</a>' for n in ("exact200", "short199", "big", "toobig"))
        fx = Fixture(
            {
                "/robots.txt": (404, {}, b""),
                "/d/": html_route("Index", index),
                "/d/exact200.html": html_route("E", "<p>" + "y" * crawl.MIN_TEXT + "</p>"),
                "/d/short199.html": html_route("S", "<p>" + "y" * (crawl.MIN_TEXT - 1) + "</p>"),
                "/d/big.html": sized(crawl.MAX_PAGE_BYTES),
                "/d/toobig.html": sized(crawl.MAX_PAGE_BYTES + 1),
            }
        )
        self.addCleanup(fx.close)
        out = tempfile.TemporaryDirectory()
        self.addCleanup(out.cleanup)
        site = crawl.parse_sites(site_text(fx.base, prefix="/d/"))[0]
        report = crawl.crawl_site(site, crawl.Fetcher(), FakeTime().throttle(), out.name)
        self.assertEqual(sorted(report.files), ["d/big.md", "d/exact200.md"])
        self.assertEqual(report.skipped["too little text"], 2, "the index has only links, and 199 characters")
        self.assertEqual(report.skipped["too large"], 1)


class CommandTests(unittest.TestCase):
    def setUp(self):
        self.fx = Fixture(make_site_routes())
        self.addCleanup(self.fx.close)
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.sites = os.path.join(self.dir.name, "sites.txt")
        self.out = os.path.join(self.dir.name, "out")
        self.manifest = os.path.join(self.dir.name, "manifest.txt")

    def write_sites(self, text):
        with open(self.sites, "w", encoding="utf-8") as handle:
            handle.write(text)

    def run_main(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = crawl.main(argv)
        return code, out.getvalue(), err.getvalue()

    def run_cmd(self, **kwargs):
        args = type("Args", (), {"sites": self.sites, "out": self.out, "manifest": self.manifest, "site": [], "testing": False, "summary": None})()
        for key, value in kwargs.items():
            setattr(args, key, value)
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = crawl.cmd_run(args, crawl.Fetcher(), FakeTime().throttle())
        return code, out.getvalue(), err.getvalue()

    def test_check_applies_the_gate_without_the_network(self):
        self.write_sites(site_text(self.fx.base) + "\nid: bad\nstart: https://e.org/d/\nallow: https://e.org/d/\nlicense: CC-BY-SA-4.0\nlicense-url: https://e.org/l\n")
        code, out, _ = self.run_main(["check", "--sites", self.sites])
        self.assertEqual(code, 1)
        self.assertIn("ok       fixture  MIT  up to 100 pages", out)
        self.assertIn("refused  site `bad`: the license `CC-BY-SA-4.0` is not accepted", out)
        self.assertEqual(self.fx.log, [])
        self.write_sites(site_text(self.fx.base))
        self.assertEqual(self.run_main(["check", "--sites", self.sites])[0], 0)
        self.write_sites("nonsense")
        code, _, err = self.run_main(["check", "--sites", self.sites])
        self.assertEqual(code, 2)
        self.assertIn("the first line", err)
        self.assertEqual(self.run_main(["check", "--sites", os.path.join(self.dir.name, "nope")])[0], 2)

    def test_run_crawls_accepted_sites_writes_the_manifest_and_refuses_the_rest(self):
        self.write_sites(site_text(self.fx.base, "pages: 4\n") + "\nid: bad\nstart: http://127.0.0.1:1/d/\nallow: http://127.0.0.1:1/d/\nlicense: NONE\nlicense-url: https://e.org/l\n")
        summary = os.path.join(self.dir.name, "summary.md")
        code, out, err = self.run_cmd(summary=summary)
        self.assertEqual(code, 1, "a refused site makes the run fail, after the others were done")
        self.assertIn("fixture: 4 pages", out)
        self.assertIn("refused  site `bad`", err)
        with open(self.manifest, encoding="utf-8") as handle:
            manifest = handle.read()
        self.assertTrue(manifest.startswith("midman-web-manifest 1\n\nid: fixture\n"))
        self.assertNotIn("id: bad", manifest)
        self.assertEqual(manifest.count("id: "), 1)
        with open(summary, encoding="utf-8") as handle:
            self.assertIn("### Refused", handle.read())
        self.assertTrue(os.path.isdir(os.path.join(self.out, "fixture")))
        self.assertFalse(os.path.exists(os.path.join(self.out, "bad")))

    def test_a_refused_site_is_not_touched_at_all(self):
        self.write_sites(site_text(self.fx.base, license_id="CC-BY-NC-4.0"))
        code, _, _ = self.run_cmd()
        self.assertEqual(code, 1)
        self.assertEqual(self.fx.log, [], "not even robots.txt was asked for")
        self.assertFalse(os.path.exists(self.manifest))

    def test_site_selects_by_id_and_an_unknown_id_is_an_error(self):
        self.write_sites(site_text(self.fx.base))
        self.assertEqual(self.run_cmd(site=["nope"])[0], 2)
        self.assertEqual(self.fx.log, [])
        code, out, _ = self.run_cmd(site=["fixture"])
        self.assertEqual(code, 0)
        self.assertIn("fixture:", out)

    def test_testing_runs_a_site_with_no_license_and_writes_no_manifest(self):
        self.write_sites(site_text(self.fx.base, license_id=crawl.TESTING_LICENSE))
        self.assertEqual(self.run_cmd()[0], 1, "without --testing it is refused")
        self.assertEqual(self.fx.log, [])
        code, out, _ = self.run_cmd(testing=True)
        self.assertEqual(code, 0)
        self.assertIn("fixture:", out)
        self.assertFalse(os.path.exists(self.manifest), "a test run is never in the manifest")
        self.assertTrue(os.path.isdir(os.path.join(self.out, "fixture")))


if __name__ == "__main__":
    unittest.main()
