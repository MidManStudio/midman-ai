#!/usr/bin/env python3
# ============================================================================
# NOTICE: Full documentation, design decisions, and fix history for this file
# live in docs/ci-and-workflows.md, section "crawl.py"
# ============================================================================
"""Fetches the pages of documentation sites that state a permissive license, as text.

    crawl.py check --sites FILE [--testing]
    crawl.py run --sites FILE --out DIR --manifest FILE [--site ID ...] [--testing]
                 [--summary FILE]

FILE lists the sites (`data/web-sites.txt`). `check` reads it and applies the license gate
without touching the network. `run` crawls each site that passes the gate: it reads
`robots.txt` and obeys it (and its Crawl-delay), makes at most one request a second to a host,
stays inside the `allow` prefixes of the site (a redirect out of them is not followed), stops
at the page limit, and writes each page it keeps as Markdown text under DIR/<site>/. The
manifest records, for each site, where and under which license it was read, when, how many
pages and bytes, and a digest of the text. `--testing` is for trying the crawler on sites that
state no license: such a site is written under DIR, gets no manifest entry, and is never data.
Standard library only; no JavaScript is run.
"""
import argparse
import collections
import datetime
import hashlib
import html.parser
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import urllib.robotparser

USER_AGENT = (
    "midman-ai-crawl (https://github.com/MidManStudio/midman-ai; "
    "open an issue there to ask us to stop)"
)
ROBOTS_TOKEN = "midman-ai-crawl"
SITES_HEADER = "midman-web-sites 1"
MANIFEST_HEADER = "midman-web-manifest 1"
TESTING_LICENSE = "TESTING-ONLY"

# Never faster than this, whatever a site file or a robots.txt says.
MIN_DELAY = 1.0
MAX_PAGES = 5000
DEFAULT_PAGES = 100
MAX_PAGE_BYTES = 2_000_000
MAX_REDIRECTS = 5
TIMEOUT = 20
# A page with less text than this is not kept (its links are still followed).
MIN_TEXT = 200
# Requests allowed per page of the limit: pages that are not kept and redirects cost some.
REQUESTS_PER_PAGE = 4

ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
SITE_FIELDS = {"id", "start", "allow", "license", "license-url", "pages", "delay"}
MULTI_FIELDS = {"start", "allow"}

# The license lists of `crates/midman-data/src/license.rs`; a test reads that file and fails
# if these differ from it. A site is crawled for its documentation, so the documentation
# licenses are accepted too, as the data policy does for a source's docs.
PERMISSIVE = (
    "0BSD",
    "Apache-2.0",
    "BlueOak-1.0.0",
    "BSD-1-Clause",
    "BSD-2-Clause",
    "BSD-3-Clause",
    "BSD-3-Clause-Clear",
    "BSL-1.0",
    "CC0-1.0",
    "curl",
    "HPND",
    "ISC",
    "Libpng",
    "MIT",
    "MIT-0",
    "NCSA",
    "PSF-2.0",
    "Python-2.0",
    "Unicode-3.0",
    "Unicode-DFS-2016",
    "Unlicense",
    "UPL-1.0",
    "WTFPL",
    "X11",
    "Zlib",
)

WEAK_COPYLEFT = (
    "LGPL-2.0-only",
    "LGPL-2.0-or-later",
    "LGPL-2.1-only",
    "LGPL-2.1-or-later",
    "LGPL-3.0-only",
    "LGPL-3.0-or-later",
    "MPL-1.0",
    "MPL-1.1",
    "MPL-2.0",
    "MPL-2.0-no-copyleft-exception",
)

DOCUMENTATION = (
    "CC-BY-3.0",
    "CC-BY-4.0",
)
ACCEPTED = frozenset(PERMISSIVE + WEAK_COPYLEFT + DOCUMENTATION)


class SiteError(Exception):
    """A site file or a site that cannot be used, with the reason."""


class FetchError(Exception):
    """A request that got no answer."""


# ---------------------------------------------------------------------------------------
# The list of sites
# ---------------------------------------------------------------------------------------

Site = collections.namedtuple("Site", "id start allow license license_url pages delay")


def normalize_url(url, base=None):
    """The URL without its fragment, with the scheme and host in lower case and a path; or
    `None` if it is not an http or https URL."""
    try:
        joined = urllib.parse.urljoin(base, url) if base else url
        parts = urllib.parse.urlsplit(joined.strip())
    except ValueError:
        return None
    if parts.scheme.lower() not in ("http", "https") or not parts.hostname:
        return None
    try:
        port = parts.port
    except ValueError:
        return None
    host = parts.hostname.lower()
    if ":" in host:
        host = f"[{host}]"
    default = 80 if parts.scheme.lower() == "http" else 443
    netloc = host if port in (None, default) else f"{host}:{port}"
    return urllib.parse.urlunsplit(
        (parts.scheme.lower(), netloc, parts.path or "/", parts.query, "")
    )


def in_scope(url, allow):
    """Whether `url` is under one of the `allow` prefixes (each ends with a slash)."""
    return any(url.startswith(prefix) for prefix in allow)


def parse_sites(text):
    """Reads a site file. Blocks of `key: value` lines, separated by blank lines, under the
    header `midman-web-sites 1`; lines that start with `#` are comments."""
    lines = [line.rstrip() for line in text.splitlines() if not line.lstrip().startswith("#")]
    while lines and not lines[0].strip():
        lines.pop(0)
    if not lines or lines[0].strip() != SITES_HEADER:
        raise SiteError(f"the first line must be `{SITES_HEADER}`")
    blocks, current = [], []
    for line in lines[1:]:
        if line.strip():
            current.append(line)
        elif current:
            blocks.append(current)
            current = []
    if current:
        blocks.append(current)
    sites, seen = [], set()
    for block in blocks:
        fields = {}
        for line in block:
            key, sep, value = line.partition(":")
            key, value = key.strip(), value.strip()
            if not sep or key not in SITE_FIELDS or not value:
                raise SiteError(f"not a field of a site: {line!r}")
            if key in MULTI_FIELDS:
                fields.setdefault(key, []).append(value)
            elif key in fields:
                raise SiteError(f"`{key}` is given twice in one site: {line!r}")
            else:
                fields[key] = value
        site = build_site(fields)
        if site.id in seen:
            raise SiteError(f"the site `{site.id}` is listed twice")
        seen.add(site.id)
        sites.append(site)
    return sites


def build_site(fields):
    """A `Site` from the fields of a block, checked."""
    for key in ("id", "start", "allow", "license", "license-url"):
        if key not in fields:
            raise SiteError(f"a site has no `{key}`: {fields.get('id', fields)}")
    site_id = fields["id"]
    if not ID_RE.match(site_id):
        raise SiteError(f"`{site_id}` is not a site id (lower case letters, digits, . _ -)")
    where = f"site `{site_id}`"
    starts = [normalize_url(u) for u in fields["start"]]
    if None in starts:
        raise SiteError(f"{where}: `start` must be http or https URLs")
    allow = []
    for prefix in fields["allow"]:
        norm = normalize_url(prefix)
        if norm is None or not norm.endswith("/") or urllib.parse.urlsplit(norm).query:
            raise SiteError(f"{where}: `allow` must be an http(s) URL of a directory, ending in /: {prefix}")
        allow.append(norm)
    for start in starts:
        if not in_scope(start, allow):
            raise SiteError(f"{where}: the start {start} is not under any `allow` prefix")
    if normalize_url(fields["license-url"]) is None:
        raise SiteError(f"{where}: `license-url` must be the http(s) URL where the license was read")
    try:
        pages = int(fields.get("pages", DEFAULT_PAGES))
    except ValueError:
        raise SiteError(f"{where}: `pages` must be a whole number") from None
    if not 1 <= pages <= MAX_PAGES:
        raise SiteError(f"{where}: `pages` must be from 1 to {MAX_PAGES}")
    try:
        delay = float(fields.get("delay", MIN_DELAY))
    except ValueError:
        raise SiteError(f"{where}: `delay` must be a number of seconds") from None
    if delay < MIN_DELAY:
        raise SiteError(f"{where}: `delay` is not below {MIN_DELAY:g} second")
    return Site(site_id, tuple(starts), tuple(allow), fields["license"], fields["license-url"], pages, delay)


def check_license(site, testing=False):
    """Raises `SiteError` unless the site's license is on the lists or the run is a test run
    of a site marked for testing."""
    if site.license == TESTING_LICENSE:
        if not testing:
            raise SiteError(f"site `{site.id}`: `{TESTING_LICENSE}` sites are only crawled with --testing")
        return
    if site.license not in ACCEPTED:
        raise SiteError(
            f"site `{site.id}`: the license `{site.license}` is not accepted (a share-alike, "
            "non-commercial or no-derivatives license, or none, is never accepted)"
        )


# ---------------------------------------------------------------------------------------
# Fetching, politely
# ---------------------------------------------------------------------------------------

Response = collections.namedtuple("Response", "status headers body url")


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


class Fetcher:
    """Makes requests with the project's User-Agent and does not follow redirects."""

    def __init__(self, user_agent=USER_AGENT, timeout=TIMEOUT):
        self.user_agent = user_agent
        self.timeout = timeout
        self.opener = urllib.request.build_opener(_NoRedirect)

    def get(self, url):
        request = urllib.request.Request(
            url, headers={"User-Agent": self.user_agent, "Accept": "text/html,text/plain;q=0.8"}
        )
        try:
            with self.opener.open(request, timeout=self.timeout) as reply:
                body = reply.read(MAX_PAGE_BYTES + 1)
                return Response(reply.status, _lower(reply.headers), body, url)
        except urllib.error.HTTPError as err:
            try:
                body = err.read(MAX_PAGE_BYTES + 1)
            except OSError:
                body = b""
            return Response(err.code, _lower(err.headers), body, url)
        except (urllib.error.URLError, OSError, ValueError) as err:
            raise FetchError(f"{url}: {err}") from err


def _lower(headers):
    return {key.lower(): value for key, value in headers.items()}


class Throttle:
    """Waits so that two requests to one host are at least `delay` seconds apart."""

    def __init__(self, clock=time.monotonic, sleep=time.sleep):
        self.clock = clock
        self.sleep = sleep
        self.last = {}

    def wait(self, host, delay):
        now = self.clock()
        last = self.last.get(host)
        if last is not None and now - last < delay:
            self.sleep(delay - (now - last))
        self.last[host] = self.clock()


class Robots:
    """What each host's robots.txt allows. A missing file (404, 410) allows everything; one
    that cannot be read (401, 403, any other answer, no answer) allows nothing."""

    def __init__(self, fetcher, throttle, delay=MIN_DELAY):
        self.fetcher = fetcher
        self.throttle = throttle
        self.delay = delay
        self.parsers = {}

    def _parser(self, url):
        parts = urllib.parse.urlsplit(url)
        origin = f"{parts.scheme}://{parts.netloc}"
        if origin not in self.parsers:
            self.parsers[origin] = self._read(origin)
        return self.parsers[origin]

    def _read(self, origin):
        parser = urllib.robotparser.RobotFileParser()
        target = f"{origin}/robots.txt"
        for _ in range(MAX_REDIRECTS + 1):
            self.throttle.wait(urllib.parse.urlsplit(origin).netloc, self.delay)
            try:
                reply = self.fetcher.get(target)
            except FetchError:
                parser.disallow_all = True
                return parser
            if 300 <= reply.status < 400 and reply.headers.get("location"):
                target = normalize_url(reply.headers["location"], target)
                if target is None or not target.startswith(origin + "/"):
                    parser.disallow_all = True
                    return parser
                continue
            if reply.status == 200:
                parser.parse(reply.body.decode("utf-8", errors="replace").splitlines())
            elif reply.status in (404, 410):
                parser.parse([])
            else:
                parser.disallow_all = True
            return parser
        parser.disallow_all = True
        return parser

    def allowed(self, url):
        return self._parser(url).can_fetch(ROBOTS_TOKEN, url)

    def crawl_delay(self, url):
        delay = self._parser(url).crawl_delay(ROBOTS_TOKEN)
        return float(delay) if delay is not None else None


# ---------------------------------------------------------------------------------------
# Pages as text
# ---------------------------------------------------------------------------------------

SKIP_TAGS = {"script", "style", "noscript", "svg", "template", "nav", "header", "footer", "aside", "form", "button", "select"}
BLOCK_TAGS = {"p", "div", "section", "article", "main", "ul", "ol", "table", "tr", "hr", "blockquote", "dl", "dt", "dd", "figure", "details", "summary"}
HEADINGS = {f"h{n}": n for n in range(1, 7)}


class PageParser(html.parser.HTMLParser):
    """Takes the title, the text (as Markdown), the links and the robots meta of a page."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.title = ""
        self.links = []
        self.robots = set()
        self.parts = []
        self.skip = 0
        self.in_title = False
        self.in_pre = 0
        self.heading = 0
        self.cell = False

    # -- helpers
    def _newline(self, count=1):
        text = "".join(self.parts)
        if not text:
            return
        have = len(text) - len(text.rstrip("\n"))
        if have < count:
            self.parts.append("\n" * (count - have))

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "a" and attrs.get("href") and "nofollow" not in (attrs.get("rel") or "").lower().split():
            self.links.append(attrs["href"])
        if tag == "meta" and (attrs.get("name") or "").lower() == "robots":
            self.robots.update(t.strip().lower() for t in (attrs.get("content") or "").split(","))
        if tag == "title":
            self.in_title = True
        if tag in SKIP_TAGS:
            self.skip += 1
            return
        if self.skip:
            return
        if tag in HEADINGS:
            self._newline(2)
            self.heading = HEADINGS[tag]
            self.parts.append("#" * self.heading + " ")
        elif tag == "pre":
            self._newline(2)
            self.in_pre += 1
            self.parts.append("```\n")
        elif tag == "li":
            self._newline()
            self.parts.append("- ")
        elif tag == "br":
            self.parts.append("\n")
        elif tag == "code" and not self.in_pre:
            self.parts.append("`")
        elif tag in ("td", "th"):
            if self.cell:
                self.parts.append(" | ")
            self.cell = True
        elif tag == "tr":
            self._newline()
            self.cell = False
        elif tag in BLOCK_TAGS:
            self._newline(2)

    def handle_endtag(self, tag):
        if tag == "title":
            self.in_title = False
        if tag in SKIP_TAGS:
            self.skip = max(0, self.skip - 1)
            return
        if self.skip:
            return
        if tag in HEADINGS:
            self.heading = 0
            self._newline(2)
        elif tag == "pre":
            self.in_pre = max(0, self.in_pre - 1)
            self._newline()
            self.parts.append("```")
            self._newline(2)
        elif tag == "li":
            self._newline()
        elif tag == "code" and not self.in_pre:
            self.parts.append("`")
        elif tag == "tr":
            self._newline()
        elif tag in BLOCK_TAGS:
            self._newline(2)

    def handle_data(self, data):
        if self.in_title:
            self.title += data
            return
        if self.skip:
            return
        if self.in_pre:
            self.parts.append(data)
            return
        text = re.sub(r"\s+", " ", data)
        if not text.strip():
            if self.parts and not "".join(self.parts[-1:]).endswith((" ", "\n")):
                self.parts.append(" ")
            return
        previous = "".join(self.parts[-1:])
        if previous.endswith(("\n", " ")) or not previous:
            text = text.lstrip()
        self.parts.append(text)

    def text(self):
        body = "".join(self.parts)
        body = re.sub(r"[ \t]+\n", "\n", body)
        body = re.sub(r"\n{3,}", "\n\n", body)
        return body.strip()


def decode_body(body, content_type):
    """The text of a page: the charset the server gave, else UTF-8, never an error."""
    match = re.search(r"charset=([\w.-]+)", content_type or "", re.I)
    for charset in ([match.group(1)] if match else []) + ["utf-8"]:
        try:
            return body.decode(charset, errors="replace")
        except LookupError:
            continue
    return body.decode("utf-8", errors="replace")


def page_text(html_text):
    """`(title, markdown, links, robots)` of an HTML page."""
    parser = PageParser()
    parser.feed(html_text)
    parser.close()
    return parser.title.strip(), parser.text(), parser.links, parser.robots


def page_path(url, taken):
    """A file name for a URL, relative to the site's directory, made only of safe characters,
    different for different URLs (`taken` maps the names already used to their URLs)."""
    parts = urllib.parse.urlsplit(url)
    segments = [s for s in parts.path.split("/") if s]
    if not parts.path.endswith("/") and segments:
        segments[-1] = re.sub(r"\.(html?|md|txt)$", "", segments[-1], flags=re.I)
    if not segments or parts.path.endswith("/"):
        segments.append("index")
    clean = []
    for segment in segments:
        segment = re.sub(r"[^A-Za-z0-9._-]", "_", urllib.parse.unquote(segment))[:80]
        clean.append("_" if segment in ("", ".", "..") else segment)
    if parts.query:
        clean[-1] += "_q" + hashlib.sha1(parts.query.encode()).hexdigest()[:8]
    name = "/".join(clean) + ".md"
    if taken.get(name, url) != url:
        name = "/".join(clean) + "-" + hashlib.sha1(url.encode()).hexdigest()[:8] + ".md"
    taken[name] = url
    return name


# ---------------------------------------------------------------------------------------
# Crawling a site
# ---------------------------------------------------------------------------------------

class Report:
    """What happened to a site."""

    def __init__(self, site):
        self.site = site
        self.files = []
        self.bytes = 0
        self.requests = 0
        self.skipped = collections.Counter()
        self.errors = []
        self.digest = ""

    @property
    def pages(self):
        return len(self.files)


def site_digest(out_dir, files):
    """One digest of the names and the text of the pages."""
    sha = hashlib.sha256()
    for name in sorted(files):
        with open(os.path.join(out_dir, name), "rb") as handle:
            data = handle.read()
        sha.update(name.encode() + b"\0" + str(len(data)).encode() + b"\0" + data)
    return sha.hexdigest()


def crawl_site(site, fetcher, throttle, out_dir):
    """Crawls one site into `out_dir/<id>/` and returns its `Report`."""
    report = Report(site)
    robots = Robots(fetcher, throttle, site.delay)
    root = os.path.join(out_dir, site.id)
    queue = collections.deque(site.start)
    seen = set(site.start)
    taken = {}
    hops = collections.Counter()
    budget = site.pages * REQUESTS_PER_PAGE + 10
    while queue and report.pages < site.pages and report.requests < budget:
        url = queue.popleft()
        if not in_scope(url, site.allow):
            report.skipped["outside the allowed prefixes"] += 1
            continue
        if not robots.allowed(url):
            report.skipped["robots.txt"] += 1
            continue
        host = urllib.parse.urlsplit(url).netloc
        throttle.wait(host, max(site.delay, robots.crawl_delay(url) or 0.0))
        report.requests += 1
        try:
            reply = fetcher.get(url)
        except FetchError as err:
            report.errors.append(str(err))
            continue
        if 300 <= reply.status < 400:
            target = normalize_url(reply.headers.get("location", ""), url) if reply.headers.get("location") else None
            hops[target] = hops[url] + 1 if target else 0
            if target is None or hops[target] > MAX_REDIRECTS:
                report.skipped["bad or endless redirect"] += 1
            elif target not in seen:
                seen.add(target)
                queue.appendleft(target)
            continue
        if reply.status != 200:
            report.skipped[f"status {reply.status}"] += 1
            continue
        kind = reply.headers.get("content-type", "").split(";")[0].strip().lower()
        if kind not in ("text/html", "application/xhtml+xml"):
            report.skipped["not HTML"] += 1
            continue
        if len(reply.body) > MAX_PAGE_BYTES:
            report.skipped["too large"] += 1
            continue
        title, text, links, meta = page_text(decode_body(reply.body, reply.headers.get("content-type")))
        if "nofollow" not in meta and "none" not in meta:
            for link in links:
                target = normalize_url(link, url)
                if target and target not in seen:
                    seen.add(target)
                    queue.append(target)
        if "noindex" in meta or "none" in meta:
            report.skipped["noindex"] += 1
            continue
        if len(text) < MIN_TEXT:
            report.skipped["too little text"] += 1
            continue
        name = page_path(url, taken)
        data = f"<!-- url: {url} -->\n\n" + (f"# {title}\n\n" if title and not text.startswith("# ") else "") + text + "\n"
        path = os.path.join(root, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(data)
        report.files.append(name)
        report.bytes += len(data.encode("utf-8"))
    report.digest = site_digest(root, report.files) if report.files else ""
    return report


# ---------------------------------------------------------------------------------------
# The manifest and the summary
# ---------------------------------------------------------------------------------------

def manifest_text(reports, fetched):
    """The web manifest: one block for each crawled site."""
    out = [MANIFEST_HEADER, ""]
    for report in reports:
        site = report.site
        out += [
            f"id: {site.id}",
            f"url: {site.start[0]}",
            f"license: {site.license}",
            f"license-url: {site.license_url}",
            f"fetched: {fetched}",
            f"pages: {report.pages}",
            f"bytes: {report.bytes}",
            f"sha256: {report.digest}",
            "category: docs",
            "",
        ]
    return "\n".join(out)


def summary_markdown(reports, refused, testing):
    """A table for the job summary."""
    out = ["## midman-ai web crawl" + (" (testing: nothing here is data)" if testing else ""), ""]
    out += ["| Site | License | Pages | Bytes | Requests | Skipped | Errors |", "|---|---|---|---|---|---|---|"]
    for r in reports:
        skipped = ", ".join(f"{n} {why}" for why, n in sorted(r.skipped.items())) or "none"
        out.append(f"| `{r.site.id}` | {r.site.license} | {r.pages} | {r.bytes} | {r.requests} | {skipped} | {len(r.errors)} |")
    if refused:
        out += ["", "### Refused", ""] + [f"- {why}" for why in refused]
    return "\n".join(out) + "\n"


def load_sites(path, wanted=None):
    with open(path, encoding="utf-8") as handle:
        sites = parse_sites(handle.read())
    if wanted:
        unknown = sorted(set(wanted) - {s.id for s in sites})
        if unknown:
            raise SiteError("not in the site file: " + ", ".join(unknown))
        sites = [s for s in sites if s.id in wanted]
    return sites


def gate(sites, testing):
    """`(accepted, refused reasons)`."""
    accepted, refused = [], []
    for site in sites:
        try:
            check_license(site, testing)
            accepted.append(site)
        except SiteError as err:
            refused.append(str(err))
    return accepted, refused


def cmd_check(args):
    try:
        sites = load_sites(args.sites)
    except (SiteError, OSError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 2
    accepted, refused = gate(sites, args.testing)
    for site in accepted:
        print(f"ok       {site.id}  {site.license}  up to {site.pages} pages")
    for why in refused:
        print(f"refused  {why}")
    return 1 if refused else 0


def cmd_run(args, fetcher=None, throttle=None):
    try:
        sites = load_sites(args.sites, args.site)
    except (SiteError, OSError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 2
    accepted, refused = gate(sites, args.testing)
    fetcher = fetcher or Fetcher()
    throttle = throttle or Throttle()
    reports = []
    for site in accepted:
        report = crawl_site(site, fetcher, throttle, args.out)
        reports.append(report)
        print(f"{site.id}: {report.pages} pages, {report.bytes} bytes, {report.requests} requests")
        for message in report.errors[:5]:
            print(f"  error: {message}")
    if reports and not args.testing:
        today = datetime.date.today().isoformat()
        with open(args.manifest, "w", encoding="utf-8") as handle:
            handle.write(manifest_text(reports, today))
    if args.summary:
        with open(args.summary, "a", encoding="utf-8") as handle:
            handle.write(summary_markdown(reports, refused, args.testing))
    for why in refused:
        print(f"refused  {why}", file=sys.stderr)
    return 1 if refused else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("check", help="read the site file and apply the license gate")
    check.add_argument("--sites", required=True)
    check.add_argument("--testing", action="store_true")
    run = sub.add_parser("run", help="crawl the sites that pass the gate")
    run.add_argument("--sites", required=True)
    run.add_argument("--out", required=True)
    run.add_argument("--manifest", required=True)
    run.add_argument("--site", action="append", default=[])
    run.add_argument("--testing", action="store_true")
    run.add_argument("--summary")
    args = parser.parse_args(argv)
    return cmd_check(args) if args.command == "check" else cmd_run(args)


if __name__ == "__main__":
    sys.exit(main())
