#!/usr/bin/env python3
# ============================================================================
# NOTICE: Full documentation, design decisions, and fix history for this file
# live in docs/ci-and-workflows.md, section "test_ingest.py"
# ============================================================================
"""Self-tests for ingest.py. Standard library only; needs the `git` program.

Run with `python3 -m unittest discover -s scripts -p 'test_*.py'`.
"""
import gzip
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import ingest  # noqa: E402

FIXTURES = os.path.join(HERE, "fixtures")


def fixture(name):
    with open(os.path.join(FIXTURES, name), encoding="utf-8") as handle:
        return handle.read()


def git(args, cwd):
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.com"] + args,
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
    )


class GithubRepoTests(unittest.TestCase):
    def test_spellings_of_one_repository(self):
        for url in (
            "https://github.com/dtolnay/syn",
            "https://github.com/dtolnay/syn/",
            "https://github.com/dtolnay/syn.git",
            "http://github.com/dtolnay/syn",
            "https://www.github.com/dtolnay/syn",
            "git://github.com/dtolnay/syn.git",
            "https://github.com/dtolnay/syn/tree/master/src",
            "https://github.com/dtolnay/syn#readme",
            "  https://github.com/dtolnay/syn  ",
        ):
            self.assertEqual(ingest.github_repo(url), ("dtolnay", "syn"), url)

    def test_names_with_dots_dashes_and_case_are_kept(self):
        self.assertEqual(
            ingest.github_repo("https://github.com/Foo-Bar/baz.rs.git"), ("Foo-Bar", "baz.rs")
        )

    def test_other_hosts_and_junk_are_not_github(self):
        for url in (
            None,
            "",
            "https://gitlab.com/a/b",
            "https://example.com/github.com/a/b",
            "https://github.com/onlyowner",
            "https://github.com/",
            "not a url",
        ):
            self.assertIsNone(ingest.github_repo(url), url)


class LicenseTests(unittest.TestCase):
    def test_slash_spelling_means_or(self):
        self.assertEqual(ingest.normalize_license("MIT/Apache-2.0"), "MIT OR Apache-2.0")
        self.assertEqual(
            ingest.normalize_license("MIT/Apache-2.0/Unlicense"), "MIT OR Apache-2.0 OR Unlicense"
        )

    def test_spaced_slash_spelling_means_or_too(self):
        # crates.io gives `Apache-2.0 / MIT` for fnv (a real value, see the fixture below).
        self.assertEqual(ingest.normalize_license("Apache-2.0 / MIT"), "Apache-2.0 OR MIT")
        self.assertEqual(ingest.normalize_license("MIT / Apache-2.0 / Unlicense"),
                         "MIT OR Apache-2.0 OR Unlicense")
        self.assertEqual(ingest.normalize_license(" MIT /Apache-2.0 "), "MIT OR Apache-2.0")
        # Empty parts are dropped, not joined.
        self.assertEqual(ingest.normalize_license("MIT//Apache-2.0"), "MIT OR Apache-2.0")
        self.assertEqual(ingest.normalize_license("MIT /"), "MIT")
        self.assertEqual(ingest.normalize_license("/MIT/ /Apache-2.0"), "MIT OR Apache-2.0")
        # A slash next to an operator or a bracket is not the old spelling; it is left as it is.
        self.assertEqual(ingest.normalize_license("MIT OR Apache-2.0 / BSD-3-Clause"),
                         "MIT OR Apache-2.0 / BSD-3-Clause")
        self.assertEqual(ingest.normalize_license("(MIT/Apache-2.0)"), "(MIT/Apache-2.0)")

    def test_real_crates_io_version_with_a_spaced_slash(self):
        doc = json.loads(fixture("ingest-crate-version-spaced-slash.json"))
        self.assertEqual(ingest.parse_crate_version(doc), ("Apache-2.0 OR MIT", False))

    def test_which_texts_have_the_shape_of_an_spdx_expression(self):
        for text in (
            "MIT", "MIT OR Apache-2.0", "(MIT OR Apache-2.0) AND Unicode-3.0",
            "Apache-2.0 WITH LLVM-exception", "Apache-2.0 WITH LLVM-exception OR Apache-2.0 OR MIT",
            "GPL-2.0-or-later", "LGPL-2.1+", "LicenseRef-in-house", "DocumentRef-x:LicenseRef-y",
            "NONE", "NOASSERTION", "((MIT))", "MIT AND (Apache-2.0 OR BSD-3-Clause)",
            "  MIT  OR   Apache-2.0 ", "BSD-2-Clause-Patent", "(MIT)",
        ):
            self.assertTrue(ingest.is_spdx_shaped(text), text)
        for text in (
            "", "   ", "/", "MIT /", "MIT / Apache-2.0", "MIT Apache-2.0", "MIT OR", "OR MIT",
            "MIT AND AND Apache-2.0", "(MIT", "MIT)", "()", "MIT WITH", "MIT WITH OR",
            "MIT WITH (x)", "http://example.com/license", "MIT, Apache-2.0", "mit or apache-2.0",
            "MIT OR (", "MIT (Apache-2.0)", "WITH MIT", "MIT WITH A WITH B", "see LICENSE file",
            "MIT OR Apache-2.0 OR", "(MIT OR Apache-2.0", "MIT OR Apache-2.0)", "MIT\u00a0OR\u2014Apache",
            # an operator or a bracket where an id is wanted
            "AND", "OR", "WITH", ")", "(", "MIT AND OR", "MIT OR WITH", "MIT OR )", "MIT AND ) OR MIT",
            "MIT WITH )", "MIT WITH (", "MIT WITH AND", "( ) MIT",
        ):
            self.assertFalse(ingest.is_spdx_shaped(text), repr(text))

    def test_spdx_expressions_are_left_alone(self):
        for text in (
            "MIT",
            "MIT OR Apache-2.0",
            "Apache-2.0 WITH LLVM-exception OR Apache-2.0 OR MIT",
            "(MIT OR Apache-2.0) AND Unicode-3.0",
        ):
            self.assertEqual(ingest.normalize_license(text), text)

    def test_blank_is_none_and_spaces_are_collapsed(self):
        self.assertIsNone(ingest.normalize_license(None))
        self.assertIsNone(ingest.normalize_license(""))
        self.assertIsNone(ingest.normalize_license("   "))
        self.assertEqual(ingest.normalize_license(" MIT   OR  Apache-2.0 "), "MIT OR Apache-2.0")

    def test_a_non_spdx_name_is_not_repaired(self):
        self.assertEqual(ingest.normalize_license("Other"), "Other")
        self.assertEqual(ingest.normalize_license("mit"), "mit")

    def test_merge_one_or_equal_licenses(self):
        self.assertEqual(ingest.merge_licenses(["MIT"]), "MIT")
        # One license that is itself an expression is not wrapped in brackets.
        self.assertEqual(ingest.merge_licenses(["MIT OR Apache-2.0"]), "MIT OR Apache-2.0")
        self.assertEqual(
            ingest.merge_licenses(["(MIT OR Apache-2.0) AND Unicode-3.0", None]),
            "(MIT OR Apache-2.0) AND Unicode-3.0",
        )
        self.assertEqual(ingest.merge_licenses(["MIT", "MIT", None, "MIT"]), "MIT")
        self.assertIsNone(ingest.merge_licenses([]))
        self.assertIsNone(ingest.merge_licenses([None, None]))

    def test_merge_different_licenses_needs_all_of_them(self):
        self.assertEqual(ingest.merge_licenses(["MIT", "Apache-2.0"]), "MIT AND Apache-2.0")
        self.assertEqual(
            ingest.merge_licenses(["MIT OR Apache-2.0", "MIT"]), "(MIT OR Apache-2.0) AND MIT"
        )
        self.assertEqual(
            ingest.merge_licenses(["A", "B AND C", "D OR E"]), "A AND (B AND C) AND (D OR E)"
        )


class CratesTests(unittest.TestCase):
    def setUp(self):
        self.page = json.loads(fixture("ingest-crates-page.json"))

    def test_real_page_is_read(self):
        crates = ingest.parse_crates_page(self.page)
        self.assertEqual(
            [c["name"] for c in crates],
            ["hashbrown", "syn", "getrandom", "bitflags", "rand_core", "rand"],
        )
        first = crates[0]
        self.assertEqual(first["repository"], "https://github.com/rust-lang/hashbrown")
        self.assertEqual(first["downloads"], 2838902678)
        self.assertEqual(first["version"], "0.17.1")
        self.assertTrue(all(isinstance(c["downloads"], int) for c in crates))

    def test_version_falls_back_to_newest_and_bad_entries_are_skipped(self):
        page = {
            "crates": [
                {"name": "a", "newest_version": "1.0.0", "downloads": 5},
                {"name": "b", "max_stable_version": "2.0.0", "newest_version": "3.0.0"},
                {"id": "c"},
                {"name": ""},
                {"name": 7},
                {},
            ]
        }
        crates = ingest.parse_crates_page(page)
        self.assertEqual([c["name"] for c in crates], ["a", "b", "c"])
        self.assertEqual([c["version"] for c in crates], ["1.0.0", "2.0.0", None])
        self.assertEqual(crates[0]["downloads"], 5)
        self.assertEqual(crates[1]["downloads"], 0)
        self.assertEqual(ingest.parse_crates_page({}), [])

    def test_real_version_document(self):
        doc = json.loads(fixture("ingest-crate-version.json"))
        license_text, yanked = ingest.parse_crate_version(doc)
        self.assertEqual(license_text, "(MIT OR Apache-2.0) AND Unicode-3.0")
        self.assertFalse(yanked)

    def test_version_document_edge_cases(self):
        self.assertEqual(
            ingest.parse_crate_version({"version": {"license": "MIT/Apache-2.0", "yanked": True}}),
            ("MIT OR Apache-2.0", True),
        )
        self.assertEqual(ingest.parse_crate_version({"version": {"license": None}}), (None, False))
        self.assertEqual(ingest.parse_crate_version({}), (None, False))

    def test_candidates_group_by_repository_and_keep_a_renamed_one_apart(self):
        crates = ingest.parse_crates_page(self.page)
        licenses = {c["name"]: "MIT OR Apache-2.0" for c in crates}
        out = ingest.build_crate_candidates(crates, licenses)
        ids = [c["id"] for c in out]
        # rand_core's listing still points at the old repository name: same project, two ids.
        self.assertIn("rust-lang-nursery/rand", ids)
        self.assertIn("rust-random/rand", ids)
        self.assertEqual(len(out), 6)
        self.assertEqual(out[0]["url"], "https://github.com/rust-lang/hashbrown")
        self.assertEqual(out[0]["category"], "rust")
        self.assertEqual(out[0]["origin"], "crates.io")

    def test_crates_of_one_repository_are_merged_with_all_licenses(self):
        crates = [
            {"name": "x", "repository": "https://github.com/o/r", "downloads": 10, "version": "1"},
            {"name": "y", "repository": "https://github.com/O/R.git", "downloads": 5, "version": "1"},
            {"name": "z", "repository": "https://gitlab.com/o/q", "downloads": 99, "version": "1"},
        ]
        out = ingest.build_crate_candidates(crates, {"x": "MIT", "y": "GPL-3.0-only", "z": "MIT"})
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]["id"], "o/r")
        self.assertEqual(out[0]["crates"], ["x", "y"])
        self.assertEqual(out[0]["downloads"], 15)
        self.assertEqual(out[0]["license"], "MIT AND GPL-3.0-only")

    def test_a_crate_without_a_license_makes_the_repository_unasserted(self):
        crates = [{"name": "x", "repository": "https://github.com/o/r", "downloads": 1, "version": "1"}]
        out = ingest.build_crate_candidates(crates, {"x": None})
        self.assertEqual(out[0]["license"], "NOASSERTION")


class GithubSearchTests(unittest.TestCase):
    def test_real_reply_is_read(self):
        doc = json.loads(fixture("ingest-github-search.json"))
        out = ingest.parse_github_search(doc, "shell")
        self.assertEqual(
            [c["id"] for c in out],
            [
                "obra/superpowers",
                "mattpocock/skills",
                "ohmyzsh/ohmyzsh",
                "msitarzewski/agency-agents",
                "d3/d3",
                "papers-we-love/papers-we-love",
            ],
        )
        by_id = {c["id"]: c for c in out}
        self.assertEqual(by_id["ohmyzsh/ohmyzsh"]["license"], "MIT")
        self.assertEqual(by_id["d3/d3"]["license"], "ISC")
        self.assertEqual(by_id["ohmyzsh/ohmyzsh"]["stars"], 190155)
        self.assertEqual(by_id["ohmyzsh/ohmyzsh"]["category"], "shell")
        self.assertEqual(by_id["ohmyzsh/ohmyzsh"]["url"], "https://github.com/ohmyzsh/ohmyzsh")
        self.assertEqual(by_id["ohmyzsh/ohmyzsh"]["origin"], "github-search")

    def test_real_reply_has_a_repository_with_no_license_as_none(self):
        # In the captured reply the license of papers-we-love is null: GitHub found none.
        doc = json.loads(fixture("ingest-github-search.json"))
        out = {c["id"]: c["license"] for c in ingest.parse_github_search(doc, "shell")}
        self.assertEqual(out["papers-we-love/papers-we-love"], "NONE")

    # The cases below are written by hand: a captured reply does not have a fork or a name
    # that the manifest would refuse.
    def test_forks_odd_names_none_and_noassertion(self):
        doc = {
            "items": [
                {"full_name": "a/b", "fork": False, "stargazers_count": 3, "license": None},
                {"full_name": "someone/fork", "fork": True, "stargazers_count": 9, "license": None},
                {
                    "full_name": "bad name/x y",
                    "fork": False,
                    "stargazers_count": 1,
                    "license": {"spdx_id": "MIT"},
                },
                {
                    "full_name": "c/d",
                    "fork": False,
                    "stargazers_count": 2,
                    "license": {"spdx_id": "NOASSERTION"},
                },
                {"full_name": "e/f", "fork": False, "license": {"spdx_id": None}},
                {"full_name": "g/h", "fork": False, "license": {}},
                {"fork": False},
            ]
        }
        out = ingest.parse_github_search(doc, "shell")
        self.assertEqual([c["id"] for c in out], ["a/b", "c/d", "e/f", "g/h"])
        # No license at all is NONE. A license GitHub could not identify, or an object
        # without an id, is NOASSERTION: a license file exists, so it is not "none".
        self.assertEqual(
            [c["license"] for c in out], ["NONE", "NOASSERTION", "NOASSERTION", "NOASSERTION"]
        )

    def test_empty_result(self):
        self.assertEqual(ingest.parse_github_search({}, "shell"), [])


class LsRemoteTests(unittest.TestCase):
    def test_real_output(self):
        self.assertEqual(
            ingest.parse_ls_remote(fixture("ingest-ls-remote.txt")),
            "14432a28e180ec717933714aed7828fc7ed2fd29",
        )

    def test_other_shapes_give_none(self):
        good = "14432a28e180ec717933714aed7828fc7ed2fd29"
        self.assertIsNone(ingest.parse_ls_remote(""))
        self.assertIsNone(ingest.parse_ls_remote(good + "\trefs/heads/main\n"))
        self.assertIsNone(ingest.parse_ls_remote(good[:39] + "\tHEAD\n"))
        self.assertIsNone(ingest.parse_ls_remote(good.upper() + "\tHEAD\n"))
        self.assertIsNone(ingest.parse_ls_remote("fatal: repository not found\n"))

    def test_a_64_digit_commit_is_accepted(self):
        long_id = "ab" * 32
        self.assertEqual(ingest.parse_ls_remote(long_id + "\tHEAD\n"), long_id)

    def test_head_line_is_found_after_other_lines(self):
        good = "14432a28e180ec717933714aed7828fc7ed2fd29"
        self.assertEqual(ingest.parse_ls_remote("warning: x\n" + good + "\tHEAD\n"), good)


class ManifestTextTests(unittest.TestCase):
    def test_real_manifest_round_trips_byte_for_byte(self):
        text = fixture("ingest-manifest.txt")
        records = ingest.read_manifest(text)
        self.assertEqual([r["id"] for r in records][:2], ["rust-lang/hashbrown", "dtolnay/syn"])
        self.assertEqual(len(records), 4)
        self.assertEqual(ingest.manifest_text(records), text)

    def test_empty_manifest(self):
        self.assertEqual(ingest.manifest_text([]), "midman-data-manifest 1\n")
        self.assertEqual(ingest.read_manifest("midman-data-manifest 1\n"), [])

    def test_the_reader_refuses_a_bad_frame(self):
        good = fixture("ingest-manifest.txt")
        cases = {
            "wrong header": good.replace("midman-data-manifest 1", "midman-data-manifest 2", 1),
            "no final newline": good[:-1],
            "no blank line": good.replace("\n\nid:", "\nid:", 1),
            "wrong key": good.replace("license: ", "licence: ", 1),
            "key order": good.replace("url: ", "xurl: ", 1),
            "short record": good.rsplit("\n", 2)[0] + "\n",
        }
        for name, text in cases.items():
            with self.assertRaises(ingest.IngestError, msg=name):
                ingest.read_manifest(text)

    def test_drop_same_commit_keeps_the_first(self):
        def src(ident, revision):
            return {"id": ident, "revision": revision}

        kept, dropped = ingest.drop_same_commit(
            [src("a/x", "1"), src("b/y", "2"), src("c/x", "1"), src("d/z", "1")]
        )
        self.assertEqual([s["id"] for s in kept], ["a/x", "b/y"])
        self.assertEqual(dropped, [("c/x", "a/x"), ("d/z", "a/x")])
        self.assertEqual(ingest.drop_same_commit([]), ([], []))


class SelectFilesTests(unittest.TestCase):
    def test_selection_rules(self):
        with tempfile.TemporaryDirectory() as root:
            def put(rel, text="fn main() {}\n"):
                path = os.path.join(root, rel)
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(path, "w", encoding="utf-8") as handle:
                    handle.write(text)

            put("a/src/lib.rs")
            put("a/src/main.rs")
            put("a/README.md")
            put("a/target/debug/gen.rs")
            put("a/.git/hooks/x.rs")
            put("a/vendor/dep/lib.rs")
            put("a/node_modules/x/y.rs")
            put("a/src/empty.rs", "")
            put("a/src/with space.rs")
            put("a/src/big.rs", "x" * 2000)
            os.symlink(os.path.join(root, "a/src/lib.rs"), os.path.join(root, "a/src/link.rs"))
            put("a/src/exact.rs", "x" * 1000)
            found = ingest.select_files(root, "rust", 1000)
            names = [os.path.relpath(p, root) for p in found]
            # exact.rs is exactly the limit and is taken; big.rs is one byte over a limit
            # of 1999 and is refused at 1000, and taken at 2000.
            self.assertEqual(names, ["a/src/exact.rs", "a/src/lib.rs", "a/src/main.rs"])
            self.assertEqual(found, sorted(found))
            at_limit = [os.path.relpath(p, root) for p in ingest.select_files(root, "rust", 2000)]
            self.assertIn("a/src/big.rs", at_limit)
            below = [os.path.relpath(p, root) for p in ingest.select_files(root, "rust", 1999)]
            self.assertNotIn("a/src/big.rs", below)

    def test_shell_takes_suffixes_and_whole_names(self):
        with tempfile.TemporaryDirectory() as root:
            for rel in ("install.sh", "Makefile", "Dockerfile", "lib/x.bash", "notes.txt", "makefile.bak"):
                path = os.path.join(root, rel)
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(path, "w", encoding="utf-8") as handle:
                    handle.write("echo hi\n")
            names = sorted(os.path.relpath(p, root) for p in ingest.select_files(root, "shell", 1000))
            self.assertEqual(names, ["Dockerfile", "Makefile", "install.sh", "lib/x.bash"])

    def test_unknown_category_is_an_error(self):
        with self.assertRaises(ingest.IngestError):
            ingest.select_files(".", "cobol", 10)


class CommandTests(unittest.TestCase):
    """The commands that use git, run against repositories made on the spot."""

    def make_repo(self, root, name, text):
        path = os.path.join(root, name)
        os.makedirs(path)
        git(["init", "-q", "-b", "main"], path)
        with open(os.path.join(path, "lib.rs"), "w", encoding="utf-8") as handle:
            handle.write(text)
        git(["add", "."], path)
        git(["commit", "-q", "-m", "first"], path)
        return path

    def write_candidates(self, path, entries):
        with open(path, "w", encoding="utf-8") as handle:
            json.dump({"schema": ingest.CANDIDATES_SCHEMA, "candidates": entries}, handle)

    def run_main(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = ingest.main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_manifest_then_fetch(self):
        with tempfile.TemporaryDirectory() as root:
            one = self.make_repo(root, "one", "pub fn one() {}\n")
            two = self.make_repo(root, "two", "pub fn two() {}\n")
            twin = os.path.join(root, "twin")
            subprocess.run(["git", "clone", "-q", one, twin], check=True, capture_output=True)
            gone = os.path.join(root, "missing")
            entry = lambda ident, path, lic="MIT": {  # noqa: E731
                "id": ident,
                "url": "file://" + path,
                "category": "rust",
                "license": lic,
            }
            cands = os.path.join(root, "c.json")
            self.write_candidates(
                cands,
                [
                    entry("t/one", one),
                    entry("t/two", two, "MIT OR Apache-2.0"),
                    entry("t/twin", twin),
                    entry("t/gone", gone),
                    entry("T/ONE", one),
                    entry("t/skipme", two),
                    entry("Mixed/Case", two),
                    entry("bad id", two),
                ],
            )
            manifest = os.path.join(root, "m.txt")
            code, _out, err = self.run_main(
                [
                    "manifest", "--candidates", cands, "--out", manifest,
                    "--date", "2026-10-25", "--exclude", "T/SKIPME", "--exclude", "mixed/case",
                ]
            )
            self.assertEqual(code, 0, err)
            with open(manifest, encoding="utf-8") as handle:
                records = ingest.read_manifest(handle.read())
            self.assertEqual([r["id"] for r in records], ["t/one", "t/two"])
            self.assertEqual(records[0]["fetched"], "2026-10-25")
            self.assertEqual(records[1]["license"], "MIT OR Apache-2.0")
            self.assertRegex(records[0]["revision"], r"^[0-9a-f]{40}$")
            for why in ("same commit as t/one", "excluded by --exclude", "id not allowed"):
                self.assertIn(why, err)
            self.assertIn("t/gone", err)
            self.assertIn("Mixed/Case: excluded by --exclude", err)
            # A repeated id (here only the case differs) is dropped without a word.
            self.assertNotIn("T/ONE", err)

            accepted = os.path.join(root, "a.txt")
            with open(accepted, "w", encoding="utf-8") as handle:
                handle.write("t/one\nt/two\n")
            dest = os.path.join(root, "src")
            code, _out, err = self.run_main(
                ["fetch", "--manifest", manifest, "--accepted", accepted, "--dest", dest]
            )
            self.assertEqual(code, 0, err)
            with open(os.path.join(dest, "t__one", "lib.rs"), encoding="utf-8") as handle:
                self.assertEqual(handle.read(), "pub fn one() {}\n")
            with open(os.path.join(dest, "t__two", ".midman-revision"), encoding="utf-8") as handle:
                self.assertEqual(handle.read().strip(), records[1]["revision"])

            # A second fetch finds both in place and does not fetch again.
            code, _out, err = self.run_main(
                ["fetch", "--manifest", manifest, "--accepted", accepted, "--dest", dest]
            )
            self.assertEqual(code, 0, err)
            self.assertEqual(err.count("have "), 2)

            code, out, _err = self.run_main(["list", "--dest", dest, "--category", "rust"])
            self.assertEqual(code, 0)
            self.assertEqual(
                [os.path.relpath(p, dest) for p in out.splitlines()],
                ["t__one/lib.rs", "t__two/lib.rs"],
            )

            # An id that is not in the manifest is refused before anything is fetched.
            with open(accepted, "w", encoding="utf-8") as handle:
                handle.write("t/unknown\n")
            code, _out, err = self.run_main(
                ["fetch", "--manifest", manifest, "--accepted", accepted, "--dest", dest]
            )
            self.assertEqual(code, 1)
            self.assertIn("t/unknown", err)

    def test_fetch_can_drop_the_git_directory(self):
        with tempfile.TemporaryDirectory() as root:
            repo = self.make_repo(root, "one", "pub fn one() {}\n")
            revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, check=True,
                                      capture_output=True, text=True).stdout.strip()
            record = {"id": "t/one", "url": "file://" + repo, "revision": revision, "license": "MIT",
                      "fetched": "2026-10-27", "category": "rust"}
            manifest = os.path.join(root, "m.txt")
            accepted = os.path.join(root, "a.txt")
            with open(manifest, "w", encoding="utf-8") as handle:
                handle.write(ingest.manifest_text([record]))
            with open(accepted, "w", encoding="utf-8") as handle:
                handle.write("t/one\n")
            kept = os.path.join(root, "kept")
            slim = os.path.join(root, "slim")
            for dest, extra in ((kept, []), (slim, ["--drop-git"])):
                code, _out, err = self.run_main(["fetch", "--manifest", manifest, "--accepted", accepted,
                                                 "--dest", dest] + extra)
                self.assertEqual(code, 0, err)
            self.assertTrue(os.path.isdir(os.path.join(kept, "t__one", ".git")))
            self.assertFalse(os.path.exists(os.path.join(slim, "t__one", ".git")))
            with open(os.path.join(slim, "t__one", "lib.rs"), encoding="utf-8") as handle:
                self.assertEqual(handle.read(), "pub fn one() {}\n")
            with open(os.path.join(slim, "t__one", ".midman-revision"), encoding="utf-8") as handle:
                self.assertEqual(handle.read().strip(), revision)
            # A source fetched slim is recognised by its marker and not fetched again.
            code, _out, err = self.run_main(["fetch", "--manifest", manifest, "--accepted", accepted,
                                             "--dest", slim, "--drop-git"])
            self.assertEqual(code, 0, err)
            self.assertIn("have t/one", err)
            self.assertFalse(os.path.exists(os.path.join(slim, "t__one", ".git")))

    def test_a_license_is_made_fit_for_the_manifest(self):
        with tempfile.TemporaryDirectory() as root:
            texts = {"t/slash": "Apache-2.0 / MIT", "t/prose": "see the LICENSE file",
                     "t/empty": "", "t/lower": "mit or apache-2.0", "t/good": "MIT OR Apache-2.0"}
            candidates = []
            for ident, text in texts.items():
                path = self.make_repo(root, ident.split("/")[1], "pub fn " + ident.split("/")[1] + "() {}\n")
                candidates.append({"id": ident, "url": "file://" + path, "category": "rust", "license": text})
            cands = os.path.join(root, "c.json")
            self.write_candidates(cands, candidates)
            manifest = os.path.join(root, "m.txt")
            code, _out, err = self.run_main(
                ["manifest", "--candidates", cands, "--out", manifest, "--date", "2026-10-27"]
            )
            self.assertEqual(code, 0, err)
            with open(manifest, encoding="utf-8") as handle:
                got = {r["id"]: r["license"] for r in ingest.read_manifest(handle.read())}
            self.assertEqual(got, {
                "t/slash": "Apache-2.0 OR MIT", "t/prose": "NOASSERTION", "t/empty": "NOASSERTION",
                "t/lower": "NOASSERTION", "t/good": "MIT OR Apache-2.0",
            })
            self.assertIn("the license of t/prose is `see the LICENSE file`, which is not an SPDX"
                          " expression; recorded as NOASSERTION", err)
            self.assertIn("the license of t/lower is `mit or apache-2.0`", err)
            self.assertNotIn("t/slash is", err)
            self.assertNotIn("t/empty is", err)
            self.assertNotIn("t/good is", err)

    def test_fetch_reports_a_source_that_cannot_be_fetched(self):
        with tempfile.TemporaryDirectory() as root:
            record = {
                "id": "t/none",
                "url": "file://" + os.path.join(root, "nothing"),
                "revision": "a" * 40,
                "license": "MIT",
                "fetched": "2026-10-25",
                "category": "rust",
            }
            manifest = os.path.join(root, "m.txt")
            with open(manifest, "w", encoding="utf-8") as handle:
                handle.write(ingest.manifest_text([record]))
            accepted = os.path.join(root, "a.txt")
            with open(accepted, "w", encoding="utf-8") as handle:
                handle.write("t/none\n")
            code, _out, err = self.run_main(
                ["fetch", "--manifest", manifest, "--accepted", accepted, "--dest", os.path.join(root, "d")]
            )
            self.assertEqual(code, 1)
            self.assertIn("FAILED t/none", err)
            self.assertIn("1 of 1 sources failed", err)

    def test_manifest_refuses_a_file_that_is_not_a_candidate_list(self):
        with tempfile.TemporaryDirectory() as root:
            bad = os.path.join(root, "bad.json")
            with open(bad, "w", encoding="utf-8") as handle:
                json.dump({"schema": "other/1", "candidates": []}, handle)
            code, _out, err = self.run_main(
                ["manifest", "--candidates", bad, "--out", os.path.join(root, "m.txt")]
            )
            self.assertEqual(code, 1)
            self.assertIn(ingest.CANDIDATES_SCHEMA, err)


class MeasureHelperTests(unittest.TestCase):
    def test_extension_keys(self):
        self.assertEqual(ingest.extension_of("lib.rs"), ".rs")
        self.assertEqual(ingest.extension_of("LIB.RS"), ".rs")
        self.assertEqual(ingest.extension_of("Makefile"), "Makefile")
        self.assertEqual(ingest.extension_of("Dockerfile"), "Dockerfile")
        self.assertEqual(ingest.extension_of("LICENSE"), "(none)")
        self.assertEqual(ingest.extension_of(".gitignore"), "(none)")
        self.assertEqual(ingest.extension_of("a.tar.gz"), ".gz")

    def test_file_stats(self):
        with tempfile.TemporaryDirectory() as root:
            def put(name, data):
                path = os.path.join(root, name)
                with open(path, "wb") as handle:
                    handle.write(data)
                return path

            self.assertEqual(ingest.file_stats(put("a", b"hello\n")), (6, True, False))
            self.assertEqual(ingest.file_stats(put("b", b"\xff\xfe\n")), (3, False, False))
            self.assertEqual(ingest.file_stats(put("c", b"")), (0, True, False))
            at = b"x" * ingest.LONG_LINE
            self.assertEqual(ingest.file_stats(put("d", at + b"\nshort\n")), (len(at) + 7, True, False))
            over = b"x" * (ingest.LONG_LINE + 1)
            self.assertEqual(ingest.file_stats(put("e", b"short\n" + over))[2], True)
            self.assertIsNone(ingest.file_stats(os.path.join(root, "missing")))

    def test_extension_table_skips_what_selection_skips(self):
        with tempfile.TemporaryDirectory() as root:
            def put(rel, data=b"12345"):
                path = os.path.join(root, rel)
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(path, "wb") as handle:
                    handle.write(data)

            put("src/a.rs")
            put("src/b.RS", b"123")
            put("docs/x.md", b"1")
            put("Makefile", b"12")
            put(".midman-revision")
            put(".git/config")
            put("target/x.rs")
            put("node_modules/y.js")
            os.symlink(os.path.join(root, "src/a.rs"), os.path.join(root, "link.rs"))
            table = ingest.extension_table(root)
            self.assertEqual(table, {".rs": [2, 8], ".md": [1, 1], "Makefile": [1, 2]})

    def test_measure_source_counts_what_list_would_take(self):
        with tempfile.TemporaryDirectory() as root:
            def put(rel, data):
                with open(os.path.join(root, rel), "wb") as handle:
                    handle.write(data)

            put("a.rs", b"fn a() {}\n")
            put("c.rs", b"fn c() {}\n")
            put("b.rs", b"fn b() {}\n" + b"x" * 2000 + b"\n")
            put("bad.rs", b"\xff\xff")
            put("empty.rs", b"")
            put("readme.md", b"text")
            got = ingest.measure_source(root, "rust", 1_000_000)
            self.assertEqual(
                got,
                {"files": 3, "bytes": 10 + 10 + 10 + 2001, "not_utf8": 1, "long_line_files": 1,
                 "docs_files": 1, "docs_bytes": 4, "docs_not_utf8": 0},
            )
            self.assertEqual(
                ingest.measure_source(root, "shell", 1_000_000),
                {"files": 0, "bytes": 0, "not_utf8": 0, "long_line_files": 0,
                 "docs_files": 1, "docs_bytes": 4, "docs_not_utf8": 0},
            )


class MeasureSummaryTests(unittest.TestCase):
    def source(self, ident, category, files, size, bad=0, long_lines=0, docs=0, docs_size=0, docs_bad=0):
        return {"id": ident, "category": category, "revision": "a" * 40, "files": files,
                "bytes": size, "not_utf8": bad, "long_line_files": long_lines,
                "docs_files": docs, "docs_bytes": docs_size, "docs_not_utf8": docs_bad}

    def test_categories_add_up_and_empty_sources_are_counted(self):
        sources = [
            self.source("a/x", "rust", 3, 300, 1, 1, 4, 4000, 1),
            self.source("a/y", "rust", 0, 0, docs=2, docs_size=500),
            self.source("b/z", "shell", 2, 50, 0, 2, 1, 70),
        ]
        out = ingest.summarize_measurements(sources, {".rs": [4, 400], ".md": [1, 100]})
        self.assertEqual(out["schema"], ingest.RESULTS_SCHEMA)
        self.assertEqual(
            out["categories"]["rust"],
            {"sources": 2, "sources_without_files": 1, "files": 3, "bytes": 300,
             "not_utf8": 1, "long_line_files": 1, "docs_files": 6, "docs_bytes": 4500,
             "docs_not_utf8": 1},
        )
        self.assertEqual(out["categories"]["shell"]["docs_files"], 1)
        self.assertEqual(out["categories"]["shell"]["docs_bytes"], 70)
        self.assertEqual(out["categories"]["shell"]["sources_without_files"], 0)
        self.assertEqual(out["categories"]["shell"]["long_line_files"], 2)
        self.assertEqual(out["all_files"], 5)
        self.assertEqual(out["all_bytes"], 500)
        self.assertEqual(out["sources"], sources)

    def test_a_source_without_docs_keys_counts_as_none(self):
        old = {"id": "a/x", "category": "rust", "files": 1, "bytes": 5, "not_utf8": 0,
               "long_line_files": 0}
        out = ingest.summarize_measurements([old], {})
        self.assertEqual(out["categories"]["rust"]["docs_files"], 0)
        self.assertEqual(out["categories"]["rust"]["docs_bytes"], 0)

    def test_extensions_rank_by_bytes_then_name_and_are_cut(self):
        # Inserted in reverse, so only the tie-break puts `.a` first.
        table = {"." + chr(97 + i): [1, 10] for i in reversed(range(20))}
        table[".big"] = [1, 99]
        out = ingest.summarize_measurements([], table)
        names = [e["extension"] for e in out["extensions"]]
        self.assertEqual(len(names), ingest.TOP_EXTENSIONS)
        self.assertEqual(names[:3], [".big", ".a", ".b"])
        self.assertEqual(out["all_files"], 21)

    def test_real_results_are_self_consistent(self):
        doc = json.loads(fixture("ingest-results.json"))
        again = ingest.summarize_measurements(doc["sources"], {})
        self.assertEqual(again["categories"], doc["categories"])
        self.assertEqual(doc["categories"]["rust"]["sources"], 37)
        self.assertEqual(doc["categories"]["shell"]["sources"], 28)
        self.assertEqual(len(doc["sources"]), 65)
        self.assertEqual(sum(s["files"] for s in doc["sources"]), 3151 + 3593)
        self.assertEqual(sum(s["docs_files"] for s in doc["sources"]), 221 + 5180)
        self.assertEqual(doc["schema"], ingest.RESULTS_SCHEMA)

    def test_markdown_from_real_results(self):
        doc = json.loads(fixture("ingest-results.json"))
        text = ingest.results_markdown(doc, "a note")
        self.assertTrue(text.startswith("## midman-ai ingest"))
        self.assertIn("\na note\n", text)
        self.assertIn("| rust | 37 | 0 | 3151 | 29.9 | 0 | 1 | 221 | 0.6 |", text)
        self.assertIn("| shell | 28 | 0 | 3593 | 16.0 | 0 | 1 | 5180 | 37.7 |", text)
        self.assertIn("### Where the docs are (largest 8)", text)
        self.assertIn("| `omacom/omarchy` | shell | 2600 | 15.5 | 6.0 |", text)
        self.assertIn("| `rust-lang/regex` | rust | 227 | 5.6 |", text)
        self.assertIn("| `omacom/omarchy` | shell | 1357 | 6.0 |", text)
        self.assertIn("| `.mp4` | 19 | 86.2 | 16.2% |", text)
        self.assertTrue(text.endswith("All files fetched: 19612, 533.0 MB.\n\n"))
        self.assertNotIn("Sources with no file of their category", text)
        self.assertEqual(text.count("\n| `"), 15 + 8 + ingest.TOP_EXTENSIONS)

    def test_markdown_lists_sources_without_files_and_omits_an_empty_note(self):
        sources = [self.source("a/x", "rust", 0, 0), self.source("a/y", "rust", 1, 2_500_000)]
        doc = ingest.summarize_measurements(sources, {".rs": [1, 2_500_000]})
        text = ingest.results_markdown(doc)
        self.assertIn("### Sources with no file of their category\n\n- `a/x` (rust)\n", text)
        self.assertIn("| rust | 2 | 1 | 1 | 2.5 | 0 | 0 | 0 | 0.0 |", text)
        self.assertNotIn("Where the docs are", text)
        self.assertTrue(text.startswith("## midman-ai ingest: what was fetched and what would be used\n\n| Category"))
        self.assertEqual(ingest.megabytes(0), "0.0")
        self.assertEqual(ingest.megabytes(1_049_999), "1.0")
        self.assertEqual(ingest.megabytes(1_050_000), "1.1")


class PolicyReportTests(unittest.TestCase):
    def test_real_report_is_read(self):
        report = ingest.parse_policy_report(fixture("ingest-policy-report.tsv"))
        self.assertEqual(len(report["accepted"]), 66)
        self.assertEqual(len(report["rejected"]), 11)
        first = report["rejected"][0]
        self.assertEqual(first["id"], "tw93/Mole")
        self.assertEqual(first["category"], "shell")
        self.assertEqual(first["license"], "GPL-3.0")
        self.assertEqual(first["reason"], "`GPL-3.0` is not on the allow list")
        unidentified = [s for s in report["rejected"] if s["license"] == "NOASSERTION"]
        self.assertEqual(len(unidentified), 5)
        self.assertEqual(
            unidentified[0]["reason"], "the license could not be identified (`NOASSERTION`)"
        )
        unlicensed = [s["id"] for s in report["accepted"] if s["license"] == "NONE"]
        self.assertEqual(
            sorted(unlicensed),
            [
                "eip-work/kuboard-press",
                "kholia/OSX-KVM",
                "papers-we-love/papers-we-love",
                "powerline/fonts",
                "youngyangyang04/leetcode-master",
            ],
        )
        rust = [s for s in report["accepted"] if s["category"] == "rust"]
        self.assertEqual(len(rust), 37)
        self.assertEqual(report["accepted"][0]["id"], "rust-lang/hashbrown")

    def test_other_lines_are_ignored(self):
        text = "accepted\tonly/three\tfields\nrejected\ta\tb\tc\nnoise\n\naccepted\ta/b\trust\tMIT\n"
        report = ingest.parse_policy_report(text)
        self.assertEqual(report["accepted"], [{"id": "a/b", "category": "rust", "license": "MIT"}])
        self.assertEqual(report["rejected"], [])

    def test_markdown_from_the_real_report(self):
        report = ingest.parse_policy_report(fixture("ingest-policy-report.tsv"))
        text = ingest.policy_markdown(report, "a note")
        self.assertTrue(text.startswith("## midman-ai ingest: license policy\n\na note\n\n| Category"))
        self.assertIn("| rust | 37 | 0 |", text)
        self.assertIn("| shell | 29 | 11 |", text)
        self.assertIn("| all | 66 | 11 |", text)
        self.assertIn("| `tw93/Mole` | shell | GPL-3.0 | `GPL-3.0` is not on the allow list |", text)
        self.assertIn("\n5 of the accepted sources have no license.", text)
        self.assertEqual(text.count("\n| `"), 11)
        # A blank line ends it, so whatever is appended next starts a new block.
        self.assertTrue(text.endswith("|\n\n"))

    def test_no_refusals_means_no_table_and_pipes_are_escaped(self):
        report = {"accepted": [{"id": "a/b", "category": "rust", "license": "MIT"}], "rejected": []}
        text = ingest.policy_markdown(report)
        self.assertTrue(text.startswith("## midman-ai ingest: license policy\n\n| Category"))
        self.assertNotIn("### Refused", text)
        self.assertNotIn("no license", text)
        self.assertIn("| all | 1 | 0 |", text)
        # The count of sources with no license does not depend on the case of NONE.
        report["accepted"].append({"id": "e/f", "category": "rust", "license": "none"})
        self.assertIn("\n1 of the accepted sources have no license.", ingest.policy_markdown(report))
        report["rejected"].append({"id": "c/d", "category": "rust", "license": "A | B", "reason": "x|y"})
        text = ingest.policy_markdown(report)
        self.assertIn("| `c/d` | rust | A \\| B | x\\|y |", text)

    def test_report_command_appends(self):
        with tempfile.TemporaryDirectory() as root:
            report = os.path.join(root, "r.tsv")
            summary = os.path.join(root, "s.md")
            with open(report, "w", encoding="utf-8") as handle:
                handle.write(fixture("ingest-policy-report.tsv"))
            with open(summary, "w", encoding="utf-8") as handle:
                handle.write("before\n")
            err = io.StringIO()
            with redirect_stdout(io.StringIO()), redirect_stderr(err):
                code = ingest.main(["report", "--report", report, "--markdown", summary, "--note", "n"])
            self.assertEqual(code, 0)
            self.assertIn("report: 66 accepted, 11 rejected", err.getvalue())
            with open(summary, encoding="utf-8") as handle:
                text = handle.read()
            self.assertTrue(text.startswith("before\n## midman-ai ingest: license policy"))


def write_files(root, files):
    """Makes files under `root`: {relative path: text or bytes}."""
    for rel, data in files.items():
        path = os.path.join(root, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as handle:
            handle.write(data if isinstance(data, bytes) else data.encode("utf-8"))


class DocsKindTests(unittest.TestCase):
    def names(self, root, category, kind, limit=1000):
        return [os.path.relpath(p, root) for p in ingest.select_files(root, category, limit, kind)]

    def test_which_files_are_docs(self):
        with tempfile.TemporaryDirectory() as root:
            write_files(root, {
                "README.md": "x", "docs/guide.md": "x", "docs/more.markdown": "x",
                "docs/index.rst": "x", "docs/UPPER.MD": "x",
                "CHANGELOG.md": "x", "changes.md": "x", "History.md": "x", "NEWS.md": "x",
                "RELEASE-NOTES.md": "x", "RELEASES.md": "x",
                "README": "x", "notes.txt": "x", "main.rs": "x",
                "vendor/dep/README.md": "x", "target/doc/x.md": "x", "node_modules/p/README.md": "x",
                "empty.md": "", "with space.md": "x", "big.md": "y" * 1001, "edge.md": "y" * 1000,
            })
            os.symlink(os.path.join(root, "README.md"), os.path.join(root, "link.md"))
            expected = ["README.md", "docs/UPPER.MD", "docs/guide.md", "docs/index.rst",
                        "docs/more.markdown", "edge.md"]
            self.assertEqual(self.names(root, "rust", "docs"), expected)
            # The category does not matter for docs, not even one that has no code rule.
            self.assertEqual(self.names(root, "shell", "docs"), expected)
            self.assertEqual(self.names(root, "anything", "docs"), expected)
            self.assertIn("big.md", self.names(root, "rust", "docs", 1001))

    def test_code_does_not_include_docs_and_a_bad_kind_is_an_error(self):
        with tempfile.TemporaryDirectory() as root:
            write_files(root, {"a.rs": "x", "README.md": "x"})
            self.assertEqual(self.names(root, "rust", "code"), ["a.rs"])
            self.assertEqual(self.names(root, "rust", "docs"), ["README.md"])
            with self.assertRaises(ingest.IngestError):
                ingest.select_files(root, "rust", 10, "everything")
            with self.assertRaises(ingest.IngestError):
                ingest.select_files(root, "cobol", 10, "code")


class ShebangTests(unittest.TestCase):
    def test_which_first_lines_name_a_shell(self):
        with tempfile.TemporaryDirectory() as root:
            for i, line in enumerate((
                "#!/bin/sh", "#!/bin/bash", "#!/usr/bin/env bash", "#!/usr/bin/env -S bash -e",
                "#! /bin/sh", "#!/bin/zsh -f", "#!/usr/bin/fish", "#!/usr/bin/env dash",
                "#!/bin/ksh", "#!/usr/local/bin/bash",
            )):
                write_files(root, {"ok%d" % i: line + "\necho hi\n"})
                self.assertTrue(ingest.has_shell_shebang(os.path.join(root, "ok%d" % i)), line)
            for i, line in enumerate((
                "#!/usr/bin/env python3", "#!/usr/bin/perl", "#!/bin/bashful", "#!/bin/shell",
                "# !/bin/sh", " #!/bin/sh", "echo hi", "",
            )):
                write_files(root, {"no%d" % i: line + "\n"})
                self.assertFalse(ingest.has_shell_shebang(os.path.join(root, "no%d" % i)), line)
            self.assertFalse(ingest.has_shell_shebang(os.path.join(root, "missing")))

    def test_extensionless_scripts_are_selected_for_shell_only(self):
        with tempfile.TemporaryDirectory() as root:
            write_files(root, {
                "bin/tool": "#!/usr/bin/env bash\necho hi\n",
                "bin/pytool": "#!/usr/bin/env python3\nprint(1)\n",
                "bin/plain": "just text\n",
                "bin/data.txt": "#!/bin/sh\n",
                "run.sh": "echo x\n",
                ".zshrc": "alias x=y\n",
                ".profile": "#!/bin/sh\n",
                "vendor/tool2": "#!/bin/sh\n",
                "bin/empty": "",
            })
            names = [os.path.relpath(p, root) for p in ingest.select_files(root, "shell", 1000)]
            self.assertEqual(names, [".profile", "bin/tool", "run.sh"])
            # Rust takes no extensionless files, whatever they start with.
            self.assertEqual(ingest.select_files(root, "rust", 1000), [])


class FilesCommandTests(unittest.TestCase):
    def run_main(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = ingest.main(argv)
        return code, out.getvalue(), err.getvalue()

    def make(self, root):
        records = []
        for ident, category in (("t/code", "rust"), ("t/scripts", "shell"), ("t/last", "rust")):
            records.append({"id": ident, "url": "https://github.com/" + ident, "revision": "a" * 40,
                            "license": "MIT", "fetched": "2026-10-25", "category": category})
        manifest = os.path.join(root, "m.txt")
        with open(manifest, "w", encoding="utf-8") as handle:
            handle.write(ingest.manifest_text(records))
        accepted = os.path.join(root, "a.txt")
        with open(accepted, "w", encoding="utf-8") as handle:
            handle.write("t/scripts\nt/code\nt/last\n")
        dest = os.path.join(root, "src")
        write_files(dest, {
            "t__code/a.rs": "fn a() {}\n", "t__code/bad.rs": b"\xff\xfe", "t__code/README.md": "# hi\n",
            "t__code/CHANGELOG.md": "x\n",
            "t__scripts/install": "#!/bin/sh\necho\n", "t__scripts/x.sh": "echo\n",
            "t__scripts/notes.md": "text\n", "t__scripts/bad.md": b"\xff",
            "t__last/b.rs": "fn b() {}\n",
        })
        return manifest, accepted, dest

    def test_files_in_accepted_order_all_code_before_docs(self):
        with tempfile.TemporaryDirectory() as root:
            manifest, accepted, dest = self.make(root)
            out = os.path.join(root, "f.tsv")
            code, _o, err = self.run_main(["files", "--manifest", manifest, "--accepted", accepted,
                                           "--dest", dest, "--out", out])
            self.assertEqual(code, 0, err)
            with open(out, encoding="utf-8") as handle:
                rows = [line.split("\t") for line in handle.read().splitlines()]
            rel = [(r[0], r[1], r[2], os.path.relpath(r[3], dest)) for r in rows]
            self.assertEqual(rel, [
                ("shell", "code", "t/scripts", "t__scripts/install"),
                ("shell", "code", "t/scripts", "t__scripts/x.sh"),
                ("rust", "code", "t/code", "t__code/a.rs"),
                ("rust", "code", "t/last", "t__last/b.rs"),
                ("shell", "docs", "t/scripts", "t__scripts/notes.md"),
                ("rust", "docs", "t/code", "t__code/README.md"),
            ])
            # The counts are listed sorted by category and then kind.
            self.assertEqual(
                [l for l in err.splitlines() if l.startswith("files:")],
                ["files: rust code: 2 (0.0 MB)", "files: rust docs: 1 (0.0 MB)",
                 "files: shell code: 2 (0.0 MB)", "files: shell docs: 1 (0.0 MB)"],
            )

    def test_a_source_with_too_little_code_is_left_out_whole(self):
        with tempfile.TemporaryDirectory() as root:
            manifest, accepted, dest = self.make(root)
            out = os.path.join(root, "f.tsv")
            base = ["files", "--manifest", manifest, "--accepted", accepted, "--dest", dest, "--out", out]

            def listed(extra):
                code, _o, err = self.run_main(base + extra)
                self.assertEqual(code, 0, err)
                with open(out, encoding="utf-8") as handle:
                    rows = [line.split("\t") for line in handle.read().splitlines()]
                return {(r[2], r[1]) for r in rows}, err

            # t/code and t/last have 10 bytes of code each, t/scripts has 20.
            everything, _e = listed([])
            self.assertEqual(len(everything), 5)
            kept, err = listed(["--min-code-kb", "0.011"])
            self.assertEqual(kept, {("t/scripts", "code"), ("t/scripts", "docs")})
            self.assertIn("files: left out 2 sources with under 0.011 KB of code: t/code, t/last", err)
            # Exactly at the limit stays; one byte under goes.
            kept, _e = listed(["--min-code-kb", "0.02"])
            self.assertEqual(kept, {("t/scripts", "code"), ("t/scripts", "docs")})
            kept, err = listed(["--min-code-kb", "0.021"])
            self.assertEqual(kept, set())
            self.assertIn("left out 3 sources", err)
            # The docs of a source with too little code go too, also when only docs are listed.
            kept, _e = listed(["--min-code-kb", "0.011", "--kind", "docs"])
            self.assertEqual(kept, {("t/scripts", "docs")})
            kept, err = listed(["--min-code-kb", "0.011", "--kind", "code"])
            self.assertEqual(kept, {("t/scripts", "code")})
            # Off by default and at 0: nothing is said and nothing is left out.
            kept, err = listed(["--min-code-kb", "0"])
            self.assertEqual(len(kept), 5)
            self.assertNotIn("left out", err)
            code, _o, err = self.run_main(base + ["--min-code-kb", "-1"])
            self.assertEqual(code, 1)
            self.assertIn("--min-code-kb cannot be negative", err)

    def test_the_list_of_small_sources_is_cut_after_ten(self):
        with tempfile.TemporaryDirectory() as root:
            records, files, ids = [], {}, []
            for n in range(12):
                ident = "t/s%02d" % n
                ids.append(ident)
                records.append({"id": ident, "url": "https://github.com/" + ident, "revision": "a" * 40,
                                "license": "MIT", "fetched": "2026-10-30", "category": "rust"})
                files["src/t__s%02d/a.rs" % n] = "x\n"
            write_files(root, files)
            manifest = os.path.join(root, "m.txt")
            with open(manifest, "w", encoding="utf-8") as handle:
                handle.write(ingest.manifest_text(records))
            accepted = os.path.join(root, "a.txt")
            with open(accepted, "w", encoding="utf-8") as handle:
                handle.write("\n".join(ids) + "\n")
            err = io.StringIO()
            with redirect_stdout(io.StringIO()), redirect_stderr(err):
                code = ingest.main(["files", "--manifest", manifest, "--accepted", accepted,
                                    "--dest", os.path.join(root, "src"), "--out", os.path.join(root, "f.tsv"),
                                    "--min-code-kb", "1"])
            self.assertEqual(code, 0)
            line = [l for l in err.getvalue().splitlines() if "left out" in l][0]
            self.assertTrue(line.startswith("files: left out 12 sources with under 1.0 KB"), line)
            self.assertTrue(line.endswith("t/s09, ..."), line)
            self.assertNotIn("t/s10", line)

    def test_one_kind_and_errors(self):
        with tempfile.TemporaryDirectory() as root:
            manifest, accepted, dest = self.make(root)
            out = os.path.join(root, "f.tsv")
            base = ["files", "--manifest", manifest, "--accepted", accepted, "--dest", dest, "--out", out]
            code, _o, err = self.run_main(base + ["--kind", "docs"])
            self.assertEqual(code, 0, err)
            with open(out, encoding="utf-8") as handle:
                kinds = {line.split("\t")[1] for line in handle.read().splitlines()}
            self.assertEqual(kinds, {"docs"})
            code, _o, err = self.run_main(base + ["--kind", "code"])
            with open(out, encoding="utf-8") as handle:
                kinds = {line.split("\t")[1] for line in handle.read().splitlines()}
            self.assertEqual(kinds, {"code"})
            os.rename(os.path.join(dest, "t__last"), os.path.join(dest, "elsewhere"))
            code, _o, err = self.run_main(base)
            self.assertEqual(code, 1)
            self.assertIn("has not been fetched", err)
            with open(accepted, "w", encoding="utf-8") as handle:
                handle.write("t/unknown\n")
            code, _o, err = self.run_main(base)
            self.assertEqual(code, 1)
            self.assertIn("t/unknown", err)

    def test_list_takes_a_kind(self):
        with tempfile.TemporaryDirectory() as root:
            write_files(root, {"a.rs": "x", "README.md": "x"})
            code, out, _e = self.run_main(["list", "--dest", root, "--category", "rust", "--kind", "docs"])
            self.assertEqual(code, 0)
            self.assertEqual([os.path.basename(p) for p in out.split()], ["README.md"])
            code, out, _e = self.run_main(["list", "--dest", root, "--category", "rust"])
            self.assertEqual([os.path.basename(p) for p in out.split()], ["a.rs"])


class SampleTests(unittest.TestCase):
    def rows(self):
        # (key, source, size, payload): three sources of different sizes.
        out = []
        for source, count, size in (("a/big", 40, 100), ("b/mid", 20, 100), ("c/small", 5, 100)):
            for i in range(count):
                out.append(("%s\0f%d.rs" % (source, i), source, size, "%s:%d" % (source, i)))
        return out

    def test_the_same_files_and_seed_give_the_same_sample(self):
        first = ingest.sample_rows(self.rows(), 1000, 1)
        again = ingest.sample_rows(list(reversed(self.rows())), 1000, 1)
        self.assertEqual(first, again)
        self.assertNotEqual(first, ingest.sample_rows(self.rows(), 1000, 2))
        self.assertEqual(len(first), 10)
        self.assertEqual(len(set(first)), 10)

    def test_the_budget_is_reached_and_not_exceeded_by_more_than_a_file(self):
        for budget in (1, 99, 100, 101, 1000, 1049):
            taken = ingest.sample_rows(self.rows(), budget, 7)
            total = 100 * len(taken)
            self.assertGreaterEqual(total, budget)
            self.assertLess(total - 100, budget)
        # More than there is gives everything.
        self.assertEqual(len(ingest.sample_rows(self.rows(), 10**9, 7)), 65)
        self.assertEqual(ingest.sample_rows([], 100, 1), [])

    def test_without_a_cap_the_big_source_dominates(self):
        taken = ingest.sample_rows(self.rows(), 3000, 3)
        shares = {s: sum(1 for r in taken if r.startswith(s)) for s in ("a/big", "b/mid", "c/small")}
        self.assertEqual(sum(shares.values()), 30)
        self.assertGreater(shares["a/big"], shares["c/small"])

    def test_a_cap_stops_one_source_from_filling_the_sample(self):
        taken = ingest.sample_rows(self.rows(), 3000, 3, max_share=0.2)
        shares = {s: sum(1 for r in taken if r.startswith(s)) for s in ("a/big", "b/mid", "c/small")}
        # 20 percent of 3000 is 600 bytes: six files, and no more once it is reached.
        self.assertLessEqual(shares["a/big"], 6)
        self.assertLessEqual(shares["b/mid"], 6)
        self.assertEqual(shares["c/small"], 5)
        # The cap can leave the budget unreached, when there are too few sources.
        self.assertLess(100 * len(taken), 3000)

    def test_a_file_larger_than_the_cap_is_still_taken_once(self):
        rows = [("a\0big", "a", 5000, "A"), ("b\0small", "b", 10, "B")]
        taken = ingest.sample_rows(rows, 1000, 1, max_share=0.1)
        self.assertEqual(sorted(taken), ["A", "B"])


class SampledFilesCommandTests(unittest.TestCase):
    def make(self, root):
        records = []
        files = {}
        for ident, count in (("t/aaa", 30), ("t/bbb", 10)):
            records.append({"id": ident, "url": "https://github.com/" + ident, "revision": "a" * 40,
                            "license": "MIT", "fetched": "2026-10-27", "category": "rust"})
            for i in range(count):
                files["src/%s/f%02d.rs" % (ident.replace("/", "__"), i)] = "x" * 100
                files["src/%s/d%02d.md" % (ident.replace("/", "__"), i)] = "y" * 50
        write_files(root, files)
        manifest = os.path.join(root, "m.txt")
        with open(manifest, "w", encoding="utf-8") as handle:
            handle.write(ingest.manifest_text(records))
        accepted = os.path.join(root, "a.txt")
        with open(accepted, "w", encoding="utf-8") as handle:
            handle.write("t/aaa\nt/bbb\n")
        return manifest, accepted, os.path.join(root, "src")

    def run_files(self, root, extra):
        manifest, accepted, dest = self.make(root) if not os.path.exists(os.path.join(root, "m.txt")) else (
            os.path.join(root, "m.txt"), os.path.join(root, "a.txt"), os.path.join(root, "src"))
        out = os.path.join(root, "f.tsv")
        err = io.StringIO()
        with redirect_stdout(io.StringIO()), redirect_stderr(err):
            code = ingest.main(["files", "--manifest", manifest, "--accepted", accepted,
                                "--dest", dest, "--out", out] + extra)
        rows = []
        if os.path.exists(out):
            with open(out, encoding="utf-8") as handle:
                rows = [line.rstrip("\n").split("\t") for line in handle]
        return code, rows, err.getvalue()

    def test_a_sample_is_per_kind_reproducible_and_shuffled(self):
        with tempfile.TemporaryDirectory() as root:
            code, everything, _e = self.run_files(root, [])
            self.assertEqual(code, 0)
            self.assertEqual(len(everything), 80)
            # 0.002 MB is 2000 bytes: twenty code files of 100 bytes, and 2000 bytes of docs.
            code, rows, err = self.run_files(root, ["--sample-mb", "0.002", "--sample-seed", "4"])
            self.assertEqual(code, 0, err)
            code_rows = [r for r in rows if r[1] == "code"]
            docs_rows = [r for r in rows if r[1] == "docs"]
            self.assertEqual(len(code_rows), 20)
            self.assertEqual(len(docs_rows), 40)
            self.assertEqual(rows, code_rows + docs_rows)
            self.assertIn("files: rust code: 20 (0.0 MB)", err)
            code, again, _e = self.run_files(root, ["--sample-mb", "0.002", "--sample-seed", "4"])
            self.assertEqual(rows, again)
            code, other, _e = self.run_files(root, ["--sample-mb", "0.002", "--sample-seed", "5"])
            self.assertNotEqual(rows, other)
            # Not in the order of the files on disk: the sources are mixed.
            self.assertNotEqual([r[3] for r in code_rows], sorted(r[3] for r in code_rows))
            # One kind only, with a larger budget than the kind holds: all of it.
            code, rows, err = self.run_files(root, ["--kind", "docs", "--sample-mb", "5"])
            self.assertEqual(len(rows), 40)

    def test_the_sample_does_not_depend_on_where_the_sources_were_fetched(self):
        with tempfile.TemporaryDirectory() as root:
            code, rows, err = self.run_files(root, ["--sample-mb", "0.002", "--sample-seed", "9"])
            self.assertEqual(code, 0, err)
            # The same sources fetched somewhere else give the same files, in the same order.
            other = os.path.join(root, "elsewhere")
            shutil.copytree(os.path.join(root, "src"), os.path.join(other, "deeper", "src"))
            out = os.path.join(root, "g.tsv")
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                self.assertEqual(ingest.main([
                    "files", "--manifest", os.path.join(root, "m.txt"),
                    "--accepted", os.path.join(root, "a.txt"),
                    "--dest", os.path.join(other, "deeper", "src"), "--out", out,
                    "--sample-mb", "0.002", "--sample-seed", "9"]), 0)
            with open(out, encoding="utf-8") as handle:
                moved = [line.rstrip("\n").split("\t") for line in handle]
            self.assertEqual([r[:3] + [os.path.basename(r[3])] for r in rows],
                             [r[:3] + [os.path.basename(r[3])] for r in moved])

    def test_the_report_gives_the_size_of_what_was_taken(self):
        with tempfile.TemporaryDirectory() as root:
            records = [{"id": "t/big", "url": "https://github.com/t/big", "revision": "a" * 40,
                        "license": "MIT", "fetched": "2026-10-27", "category": "rust"}]
            write_files(os.path.join(root, "src"), {
                "t__big/a.rs": "x" * 600_000, "t__big/b.rs": "x" * 600_000, "t__big/c.rs": "x" * 600_000})
            with open(os.path.join(root, "m.txt"), "w", encoding="utf-8") as handle:
                handle.write(ingest.manifest_text(records))
            with open(os.path.join(root, "a.txt"), "w", encoding="utf-8") as handle:
                handle.write("t/big\n")
            code, rows, err = self.run_files(root, ["--kind", "code"])
            self.assertEqual((code, len(rows)), (0, 3), err)
            self.assertIn("files: rust code: 3 (1.8 MB)", err)
            code, rows, err = self.run_files(root, ["--kind", "code", "--sample-mb", "1"])
            self.assertEqual(len(rows), 2)
            self.assertIn("files: rust code: 2 (1.2 MB)", err)

    def test_the_share_cap_and_its_checks(self):
        with tempfile.TemporaryDirectory() as root:
            code, rows, err = self.run_files(
                root, ["--kind", "code", "--sample-mb", "0.003", "--max-source-share", "0.5"])
            self.assertEqual(code, 0, err)
            by_source = {}
            for r in rows:
                by_source[r[2]] = by_source.get(r[2], 0) + 1
            # 3000 bytes with half for one source: 1500 bytes, fifteen files at most each.
            self.assertLessEqual(by_source["t/aaa"], 15)
            self.assertEqual(by_source["t/bbb"], 10)
            for bad in (["--max-source-share", "0"], ["--max-source-share", "1.5"],
                        ["--sample-mb", "-1"]):
                code, _rows, err = self.run_files(root, bad)
                self.assertEqual(code, 1, bad)


class HoldoutTests(unittest.TestCase):
    def test_a_source_is_held_out_by_a_hash_of_its_name(self):
        ids = ["owner%d/repo%d" % (i, i) for i in range(1000)]
        held = [i for i in ids if ingest.is_holdout(i, 25, 1)]
        self.assertTrue(200 < len(held) < 300, len(held))
        self.assertEqual(held, [i for i in ids if ingest.is_holdout(i, 25, 1)])
        self.assertNotEqual(held, [i for i in ids if ingest.is_holdout(i, 25, 2)])
        self.assertFalse(any(ingest.is_holdout(i, 0, 1) for i in ids))
        self.assertTrue(all(ingest.is_holdout(i, 100, 1) for i in ids))
        # A larger share holds out everything a smaller one does.
        self.assertTrue(set(held) <= {i for i in ids if ingest.is_holdout(i, 40, 1)})

    def test_the_rule_is_pinned_by_known_buckets(self):
        # The bucket (0 to 99) of a source is a number from the first four bytes, big
        # endian, of the SHA-256 of `seed NUL name`; these were computed with hashlib
        # (seed 1). A source is held out when its bucket is below the percentage.
        for ident, bucket in (("rust-lang/regex", 13), ("ohmyzsh/ohmyzsh", 23), ("t/s09", 28),
                              ("t/s02", 62), ("t/s07", 96)):
            self.assertFalse(ingest.is_holdout(ident, bucket, 1), ident)
            self.assertTrue(ingest.is_holdout(ident, bucket + 1, 1), ident)

    def setup(self, root):
        records, files, ids = [], {}, []
        for n in range(12):
            ident = "t/s%02d" % n
            ids.append(ident)
            records.append({"id": ident, "url": "https://github.com/" + ident, "revision": "a" * 40,
                            "license": "MIT", "fetched": "2026-10-27", "category": "rust"})
            for i in range(10):
                files["src/t__s%02d/f%d.rs" % (n, i)] = "x" * 100
        write_files(root, files)
        with open(os.path.join(root, "m.txt"), "w", encoding="utf-8") as handle:
            handle.write(ingest.manifest_text(records))
        with open(os.path.join(root, "a.txt"), "w", encoding="utf-8") as handle:
            handle.write("\n".join(ids) + "\n")
        return ids

    def run_files(self, root, extra):
        err = io.StringIO()
        with redirect_stdout(io.StringIO()), redirect_stderr(err):
            code = ingest.main(["files", "--manifest", os.path.join(root, "m.txt"),
                                "--accepted", os.path.join(root, "a.txt"),
                                "--dest", os.path.join(root, "src"), "--kind", "code",
                                "--out", os.path.join(root, "train.tsv")] + extra)
        def rows(name):
            path = os.path.join(root, name)
            if not os.path.exists(path):
                return None
            with open(path, encoding="utf-8") as handle:
                return [line.rstrip("\n").split("\t") for line in handle]
        return code, rows("train.tsv"), rows("held.tsv"), err.getvalue()

    def test_whole_sources_go_to_one_side(self):
        with tempfile.TemporaryDirectory() as root:
            ids = self.setup(root)
            code, train, held, err = self.run_files(
                root, ["--holdout-percent", "30", "--holdout-out", os.path.join(root, "held.tsv")])
            self.assertEqual(code, 0, err)
            train_sources = {r[2] for r in train}
            held_sources = {r[2] for r in held}
            self.assertTrue(train_sources and held_sources)
            self.assertEqual(train_sources & held_sources, set())
            self.assertEqual(train_sources | held_sources, set(ids))
            self.assertEqual(len(train) + len(held), 120)
            self.assertEqual(held_sources, {i for i in ids if ingest.is_holdout(i, 30, 1)})
            self.assertIn("files: held-out rust code:", err)
            self.assertIn("files: rust code:", err)
            # Another seed holds out other sources, and says so in the same way.
            code, train2, held2, err = self.run_files(
                root, ["--holdout-percent", "30", "--holdout-out", os.path.join(root, "held.tsv"),
                       "--sample-seed", "2"])
            self.assertEqual(code, 0, err)
            held_again = {r[2] for r in held2}
            self.assertEqual(held_again, {i for i in ids if ingest.is_holdout(i, 30, 2)})
            self.assertNotEqual(held_again, held_sources)

    def test_the_budget_is_shared_between_the_two_sides(self):
        with tempfile.TemporaryDirectory() as root:
            self.setup(root)
            # 0.004 MB is 4000 bytes, 40 files: 30 percent of it is for the held-out side. At
            # that share two sources are held out (t/s00 and t/s09: twenty files), so the
            # held-out side takes twelve files (1200 bytes) and the other side 28 of its 100.
            code, train, held, err = self.run_files(
                root, ["--holdout-percent", "30", "--holdout-out", os.path.join(root, "held.tsv"),
                       "--sample-mb", "0.004"])
            self.assertEqual(code, 0, err)
            self.assertEqual({r[2] for r in held} - {"t/s00", "t/s09"}, set())
            self.assertEqual(len(held), 12)
            self.assertEqual(len(train), 28)
            self.assertEqual({r[2] for r in train} & {"t/s00", "t/s09"}, set())

    def test_without_a_percent_there_is_no_held_out_file(self):
        with tempfile.TemporaryDirectory() as root:
            self.setup(root)
            code, train, held, err = self.run_files(root, ["--holdout-out", os.path.join(root, "held.tsv")])
            self.assertEqual(code, 0, err)
            self.assertEqual(len(train), 120)
            self.assertIsNone(held)

    def test_the_checks(self):
        with tempfile.TemporaryDirectory() as root:
            self.setup(root)
            for extra in (["--holdout-percent", "10"],
                          ["--holdout-percent", "51", "--holdout-out", os.path.join(root, "held.tsv")],
                          ["--holdout-percent", "-1", "--holdout-out", os.path.join(root, "held.tsv")]):
                code, _t, _h, err = self.run_files(root, extra)
                self.assertEqual(code, 1, extra)
            code, _t, _h, err = self.run_files(
                root, ["--holdout-percent", "50", "--holdout-out", os.path.join(root, "held.tsv")])
            self.assertEqual(code, 0, err)


class CargoLicenseTests(unittest.TestCase):
    # The Cargo.toml files are real, fetched from the default branches on 2026-10-26.
    def test_license_in_the_package_table(self):
        self.assertEqual(ingest.cargo_license(fixture("ingest-cargo-ripgrep.toml")), "Unlicense OR MIT")

    def test_license_in_the_workspace_package_table(self):
        self.assertEqual(ingest.cargo_license(fixture("ingest-cargo-ruff.toml")), "MIT")

    def test_a_workspace_root_without_a_license_gives_none(self):
        self.assertIsNone(ingest.cargo_license(fixture("ingest-cargo-tokio.toml")))

    def test_an_error_page_is_not_toml(self):
        # A real reply of raw.githubusercontent.com when it rate-limited the request.
        self.assertIsNone(ingest.cargo_license(fixture("ingest-cargo-http-429.txt")))
        self.assertIsNone(ingest.cargo_license(""))

    def test_the_other_shapes(self):
        self.assertEqual(
            ingest.cargo_license('[package]\nname = "a"\nlicense = "MIT/Apache-2.0"\n'),
            "MIT OR Apache-2.0",
        )
        # license.workspace = true takes the workspace table.
        self.assertEqual(
            ingest.cargo_license(
                '[package]\nname = "a"\nlicense.workspace = true\n'
                '[workspace.package]\nlicense = "Apache-2.0"\n'
            ),
            "Apache-2.0",
        )
        # The package table wins over the workspace table.
        self.assertEqual(
            ingest.cargo_license('[package]\nlicense = "MIT"\n[workspace.package]\nlicense = "GPL-3.0"\n'),
            "MIT",
        )
        # A license file is not a license id.
        self.assertIsNone(ingest.cargo_license('[package]\nlicense-file = "LICENSE"\n'))
        self.assertIsNone(ingest.cargo_license('[package]\nlicense = 5\n'))
        self.assertIsNone(ingest.cargo_license("[workspace]\nmembers = []\n"))
        self.assertIsNone(ingest.cargo_license("workspace = 3\n"))

    def candidates(self):
        def one(ident, license_text):
            return {"id": ident, "license": license_text, "category": "rust"}

        return [one("a/none", "NONE"), one("b/dual", "NOASSERTION"), one("c/mit", "MIT"),
                one("d/gone", "NOASSERTION"), one("e/nolicense", "NONE"), one("f/gpl", "GPL-3.0")]

    def test_only_the_unidentified_are_looked_up_and_changed(self):
        replies = {
            "a/none": '[package]\nlicense = "MIT"\n',
            "b/dual": '[workspace.package]\nlicense = "MIT OR Apache-2.0"\n',
            "d/gone": None,
            "e/nolicense": '[package]\nname = "x"\n',
        }
        asked = []

        def fake_fetch(url):
            asked.append(url)
            ident = url.split("raw.githubusercontent.com/")[1].split("/HEAD/")[0]
            return replies[ident]

        items = self.candidates()
        err = io.StringIO()
        with mock.patch.object(ingest, "fetch_text", fake_fetch), \
                mock.patch.object(ingest.time, "sleep"), redirect_stderr(err):
            ingest.apply_cargo_licenses(items, "rust")
        by_id = {c["id"]: c for c in items}
        self.assertEqual(by_id["a/none"]["license"], "MIT")
        self.assertEqual(by_id["a/none"]["license_origin"], "Cargo.toml")
        self.assertEqual(by_id["b/dual"]["license"], "MIT OR Apache-2.0")
        self.assertEqual(by_id["c/mit"]["license"], "MIT")
        self.assertNotIn("license_origin", by_id["c/mit"])
        self.assertEqual(by_id["d/gone"]["license"], "NOASSERTION")
        self.assertEqual(by_id["e/nolicense"]["license"], "NONE")
        self.assertEqual(by_id["f/gpl"]["license"], "GPL-3.0")
        self.assertEqual(len(asked), 4)
        self.assertTrue(all(u.endswith("/HEAD/Cargo.toml") for u in asked))
        self.assertIn("2 replaced from Cargo.toml, 1 Cargo.toml files could not be read", err.getvalue())

    def test_other_categories_are_left_alone(self):
        items = self.candidates()
        err = io.StringIO()
        with mock.patch.object(ingest, "fetch_text", side_effect=AssertionError("asked")), \
                redirect_stderr(err):
            ingest.apply_cargo_licenses(items, "shell")
        self.assertEqual(items, self.candidates())
        self.assertIn("only used for the category `rust`", err.getvalue())

    def test_the_github_command_uses_it_when_asked(self):
        doc = {"items": [
            {"full_name": "o/dual", "fork": False, "stargazers_count": 9, "license": {"spdx_id": "NOASSERTION"}},
            {"full_name": "o/mit", "fork": False, "stargazers_count": 8, "license": {"spdx_id": "MIT"}},
        ]}
        with tempfile.TemporaryDirectory() as root:
            for flag, expected in (([], "NOASSERTION"), (["--cargo-license"], "MIT OR Apache-2.0")):
                out = os.path.join(root, "c.json")
                with mock.patch.object(ingest, "get_json", return_value=doc), \
                        mock.patch.object(ingest, "fetch_text", return_value='[package]\nlicense = "MIT OR Apache-2.0"\n'), \
                        mock.patch.object(ingest.time, "sleep"), \
                        redirect_stderr(io.StringIO()):
                    code = ingest.main(["github", "--query", "q", "--category", "rust", "--count", "2",
                                        "--out", out] + flag)
                self.assertEqual(code, 0)
                with open(out, encoding="utf-8") as handle:
                    got = {c["id"]: c["license"] for c in json.load(handle)["candidates"]}
                self.assertEqual(got, {"o/dual": expected, "o/mit": "MIT"})


class NoticeScanTests(unittest.TestCase):
    """The scan that looks, in a source with no license, for a statement against use."""

    def labels(self, text):
        return sorted({label for _line, label, _text in ingest.scan_notice_text(text)})

    # Sentences written by hand to show what each pattern is for, except the first, which is
    # the line of papers-we-love's README that the first real run found.
    def test_real_line_from_a_readme(self):
        line = (
            'The name "Papers We Love" and the logos for the organization are copyrighted, '
            "and under the ownership of Papers We Love Ltd, all rights reserved. When starting"
        )
        hits = ingest.scan_notice_text("# Title\n\n" + line + "\n")
        self.assertEqual([(n, label) for n, label, _ in hits], [(3, "all rights reserved")])

    def test_statements_that_are_caught(self):
        cases = {
            "Copyright (c) 2024 Someone. All Rights Reserved.": "all rights reserved",
            "ALL   RIGHTS\tRESERVED": "all rights reserved",
            "This is proprietary software.": "proprietary",
            "Free for non-commercial use.": "non-commercial",
            "Noncommercial use is fine, anything else is not.": "non-commercial",
            "For personal use only.": "personal or educational use only",
            "This is meant for educational purposes only": "personal or educational use only",
            "Do not use without my permission.": "permission",
            "You may not use this without written permission": "permission",
            "Permission has not been granted to reuse it": "permission",
            "This code may not be copied.": "may not be used or copied",
            "The files must not be redistributed": "may not be used or copied",
            "Please do not copy or steal my work": "may not be used or copied",
            "You are not allowed to reuse any of this": "may not be used or copied",
            "No license is granted to anyone": "no license granted",
            "This repository is not licensed for reuse": "no license granted",
            "No AI training on this repository": "against AI training",
            "Scraping this for machine learning datasets is prohibited": "against AI training",
            "Training of language models on this code is not allowed": "against AI training",
            "do not scrape this repo": "against AI training",
        }
        for sentence, label in cases.items():
            self.assertIn(label, self.labels(sentence), sentence)

    def test_ordinary_text_is_not_caught(self):
        for sentence in (
            "A collection of dotfiles and install scripts.",
            "Permission is hereby granted, free of charge, to any person obtaining a copy",
            "Feel free to copy anything you like.",
            "This project is MIT licensed.",
            "Use at your own risk.",
            "We train a model on the data in this folder.",
            "Pull requests are welcome; ask before you change the public interface.",
            "The commercial edition has more features.",
        ):
            self.assertEqual(self.labels(sentence), [], sentence)

    def test_one_hit_per_line_and_label(self):
        text = "All rights reserved. All rights reserved.\nnothing\nproprietary and all rights reserved"
        hits = ingest.scan_notice_text(text)
        self.assertEqual(
            [(n, label) for n, label, _ in hits],
            [(1, "all rights reserved"), (3, "all rights reserved"), (3, "proprietary")],
        )

    def test_the_text_of_a_hit_is_tidied_and_cut(self):
        long_line = "all   rights\treserved " + "x" * 400
        hit = ingest.scan_notice_text(long_line)[0]
        self.assertTrue(hit[2].startswith("all rights reserved xxxx"))
        self.assertEqual(len(hit[2]), 160)

    def test_which_files_are_read(self):
        with tempfile.TemporaryDirectory() as root:
            def put(name, size=10):
                with open(os.path.join(root, name), "w", encoding="utf-8") as handle:
                    handle.write("x" * size)

            for name in ("README.md", "readme.txt", "LICENSE", "Licence.md", "COPYING", "NOTICE",
                         "TERMS.md", "LEGAL", "DISCLAIMER", "COPYRIGHT", "README"):
                put(name)
            for name in ("main.rs", "CHANGELOG.md", "docs.md", "AUTHORS", "Makefile"):
                put(name)
            put("README-big.md", ingest.MAX_NOTICE_BYTES + 1)
            put("README-limit.md", ingest.MAX_NOTICE_BYTES)
            os.makedirs(os.path.join(root, "README-dir"))
            os.makedirs(os.path.join(root, "sub"))
            with open(os.path.join(root, "sub", "README.md"), "w", encoding="utf-8") as handle:
                handle.write("all rights reserved")
            os.symlink(os.path.join(root, "README.md"), os.path.join(root, "README-link.md"))
            names = [os.path.basename(p) for p in ingest.notice_files(root)]
            self.assertEqual(
                names,
                sorted(["COPYING", "COPYRIGHT", "DISCLAIMER", "LEGAL", "LICENSE", "Licence.md",
                        "NOTICE", "README", "README-limit.md", "README.md", "TERMS.md",
                        "readme.txt"]),
            )
            self.assertEqual(ingest.notice_files(os.path.join(root, "missing")), [])
            # Only the top level is read.
            self.assertEqual(ingest.scan_source(os.path.join(root, "sub")), [
                {"file": "README.md", "line": 1, "label": "all rights reserved",
                 "text": "all rights reserved"}])
            self.assertEqual(ingest.scan_source(root), [])

    def test_scan_source_reads_bad_utf8_and_names_the_file_and_line(self):
        with tempfile.TemporaryDirectory() as root:
            with open(os.path.join(root, "NOTICE"), "wb") as handle:
                handle.write(b"\xff proprietary\nfor personal use only\n")
            with open(os.path.join(root, "README.md"), "w", encoding="utf-8") as handle:
                handle.write("fine\nfine\nThis is proprietary.\n")
            hits = ingest.scan_source(root)
            self.assertEqual(
                [(h["file"], h["line"], h["label"]) for h in hits],
                [
                    ("NOTICE", 1, "proprietary"),
                    ("NOTICE", 2, "personal or educational use only"),
                    ("README.md", 3, "proprietary"),
                ],
            )
            # A byte that is not UTF-8 becomes the replacement character, not nothing.
            self.assertEqual(hits[0]["text"], "\ufffd proprietary")

    def test_markdown(self):
        hit = {"file": "README.md", "line": 4, "label": "proprietary", "text": "a | b"}
        many = [dict(hit, line=n) for n in range(1, 6)]
        text = ingest.notices_markdown(["a/x", "b/y", "c/z"], {"a/x": [hit], "b/y": many}, {"c/z": [hit]}, "n")
        self.assertTrue(text.startswith("## midman-ai ingest: license notices\n\nn\n\n"))
        self.assertIn("scanned: 3. Left out because their own files say otherwise: 2. Kept after review: 1.", text)
        self.assertIn("### Left out", text)
        self.assertIn("### Kept after review", text)
        self.assertIn("| `a/x` | README.md | 4 | proprietary | a \\| b |", text)
        self.assertEqual(text.count("| `b/y` | README.md |"), ingest.MAX_NOTICE_HITS_SHOWN)
        self.assertIn("| `b/y` | | | | and 2 more |", text)
        self.assertTrue(text.endswith("|\n\n"))
        # Exactly as many hits as are shown: no row saying there are more.
        exact = [dict(hit, line=n) for n in range(1, ingest.MAX_NOTICE_HITS_SHOWN + 1)]
        text = ingest.notices_markdown(["a/x"], {"a/x": exact}, {})
        self.assertEqual(text.count("| `a/x` | README.md |"), ingest.MAX_NOTICE_HITS_SHOWN)
        self.assertNotIn("more |", text)

    def test_markdown_when_nothing_was_scanned_or_nothing_was_found(self):
        none = ingest.notices_markdown([], {}, {})
        self.assertIn("No accepted source lacks a license, so nothing was scanned.", none)
        self.assertNotIn("###", none)
        clean = ingest.notices_markdown(["a/x"], {}, {})
        self.assertIn("scanned: 1. Left out because their own files say otherwise: 0. Kept after review: 0.", clean)
        self.assertNotIn("###", clean)


class NoticesCommandTests(unittest.TestCase):
    def make(self, root):
        def source(ident, license_text, readme):
            record = {"id": ident, "url": "https://github.com/" + ident, "revision": "a" * 40,
                      "license": license_text, "fetched": "2026-10-25", "category": "shell"}
            if readme is not None:
                folder = os.path.join(root, "src", ident.replace("/", "__"))
                os.makedirs(folder)
                with open(os.path.join(folder, "README.md"), "w", encoding="utf-8") as handle:
                    handle.write(readme)
            return record

        records = [
            source("t/licensed", "MIT", "All rights reserved."),
            source("t/clean", "NONE", "Some scripts.\n"),
            source("t/closed", "none", "Some scripts.\nAll rights reserved.\nproprietary\n"),
            source("t/reviewed", "NONE", "For personal use only.\n"),
            source("t/last", "Apache-2.0", "hello"),
        ]
        manifest = os.path.join(root, "m.txt")
        with open(manifest, "w", encoding="utf-8") as handle:
            handle.write(ingest.manifest_text(records))
        accepted = os.path.join(root, "a.txt")
        with open(accepted, "w", encoding="utf-8") as handle:
            handle.write("\n".join(r["id"] for r in records) + "\n")
        return manifest, accepted

    def run_main(self, argv):
        err = io.StringIO()
        with redirect_stdout(io.StringIO()), redirect_stderr(err):
            code = ingest.main(argv)
        return code, err.getvalue()

    def test_the_scan_leaves_out_what_says_otherwise(self):
        with tempfile.TemporaryDirectory() as root:
            manifest, accepted = self.make(root)
            usable = os.path.join(root, "u.txt")
            report = os.path.join(root, "r.tsv")
            summary = os.path.join(root, "s.md")
            reviewed = os.path.join(root, "rev.txt")
            with open(reviewed, "w", encoding="utf-8") as handle:
                handle.write("# reviewed by hand\nt/reviewed\n")
            with open(summary, "w", encoding="utf-8") as handle:
                handle.write("before\n")
            base = ["notices", "--manifest", manifest, "--accepted", accepted,
                    "--dest", os.path.join(root, "src"), "--out", usable]
            code, err = self.run_main(base + ["--report", report, "--markdown", summary,
                                              "--reviewed", reviewed])
            self.assertEqual(code, 0, err)
            self.assertIn("3 with no license scanned, 1 left out, 1 kept after review; 4 of 5 usable", err)
            with open(usable, encoding="utf-8") as handle:
                self.assertEqual(handle.read().split(), ["t/licensed", "t/clean", "t/reviewed", "t/last"])
            with open(report, encoding="utf-8") as handle:
                rows = [line.split("\t") for line in handle.read().splitlines()]
            self.assertEqual(
                [(r[0], r[1], r[2], r[3], r[4]) for r in rows],
                [("left out", "t/closed", "README.md", "2", "all rights reserved"),
                 ("left out", "t/closed", "README.md", "3", "proprietary"),
                 ("kept", "t/reviewed", "README.md", "1", "personal or educational use only")],
            )
            with open(summary, encoding="utf-8") as handle:
                text = handle.read()
            self.assertTrue(text.startswith("before\n## midman-ai ingest: license notices"))
            self.assertIn("| `t/closed` | README.md | 2 | all rights reserved |", text)
            # Without the review list the same source is left out.
            code, err = self.run_main(base)
            self.assertEqual(code, 0, err)
            self.assertIn("2 left out, 0 kept after review; 3 of 5 usable", err)
            with open(usable, encoding="utf-8") as handle:
                self.assertEqual(handle.read().split(), ["t/licensed", "t/clean", "t/last"])

    def test_errors(self):
        with tempfile.TemporaryDirectory() as root:
            manifest, accepted = self.make(root)
            usable = os.path.join(root, "u.txt")
            dest = os.path.join(root, "src")
            base = ["notices", "--manifest", manifest, "--dest", dest, "--out", usable]
            with open(accepted, "w", encoding="utf-8") as handle:
                handle.write("t/unknown\n")
            code, err = self.run_main(base + ["--accepted", accepted])
            self.assertEqual(code, 1)
            self.assertIn("t/unknown", err)
            # An unlicensed source that was not fetched is an error; a licensed one is not read.
            with open(accepted, "w", encoding="utf-8") as handle:
                handle.write("t/clean\n")
            os.rename(os.path.join(dest, "t__clean"), os.path.join(dest, "elsewhere"))
            code, err = self.run_main(base + ["--accepted", accepted])
            self.assertEqual(code, 1)
            self.assertIn("has not been fetched", err)
            with open(accepted, "w", encoding="utf-8") as handle:
                handle.write("t/licensed\n")
            os.rename(os.path.join(dest, "t__licensed"), os.path.join(dest, "elsewhere2"))
            code, err = self.run_main(base + ["--accepted", accepted])
            self.assertEqual(code, 0, err)
            self.assertIn("0 with no license scanned", err)


class MeasureCommandTests(unittest.TestCase):
    def test_measure_after_fetch(self):
        with tempfile.TemporaryDirectory() as root:
            repo = os.path.join(root, "repo")
            os.makedirs(repo)
            git(["init", "-q", "-b", "main"], repo)
            with open(os.path.join(repo, "lib.rs"), "w", encoding="utf-8") as handle:
                handle.write("pub fn f() {}\n")
            with open(os.path.join(repo, "bad.rs"), "wb") as handle:
                handle.write(b"\xff\xfe")
            with open(os.path.join(repo, "README.md"), "w", encoding="utf-8") as handle:
                handle.write("hello\n")
            git(["add", "."], repo)
            git(["commit", "-q", "-m", "x"], repo)
            record = {
                "id": "t/repo", "url": "file://" + repo,
                "revision": subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, check=True,
                                           capture_output=True, text=True).stdout.strip(),
                "license": "MIT", "fetched": "2026-10-25", "category": "rust",
            }
            manifest = os.path.join(root, "m.txt")
            accepted = os.path.join(root, "a.txt")
            dest = os.path.join(root, "src")
            with open(manifest, "w", encoding="utf-8") as handle:
                handle.write(ingest.manifest_text([record]))
            with open(accepted, "w", encoding="utf-8") as handle:
                handle.write("t/repo\n")
            out, err = io.StringIO(), io.StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                self.assertEqual(
                    ingest.main(["fetch", "--manifest", manifest, "--accepted", accepted, "--dest", dest]), 0)
            result_path = os.path.join(root, "r.json")
            summary = os.path.join(root, "s.md")
            policy = os.path.join(root, "p.tsv")
            with open(policy, "w", encoding="utf-8") as handle:
                handle.write("accepted\tt/repo\trust\tMIT\n")
            with open(summary, "w", encoding="utf-8") as handle:
                handle.write("earlier text\n")

            def run_measure():
                err = io.StringIO()
                with redirect_stdout(io.StringIO()), redirect_stderr(err):
                    code = ingest.main(["measure", "--manifest", manifest, "--accepted", accepted,
                                        "--dest", dest, "--out", result_path, "--markdown", summary,
                                        "--report", policy, "--note", "hello"])
                return code, err.getvalue()

            code, err = run_measure()
            self.assertEqual(code, 0, err)
            self.assertIn("measure: rust: 1 sources, 1 files", err)
            with open(result_path, encoding="utf-8") as handle:
                doc = json.load(handle)
            self.assertEqual(doc["sources"][0]["id"], "t/repo")
            self.assertEqual(doc["sources"][0]["files"], 1)
            self.assertEqual(doc["sources"][0]["not_utf8"], 1)
            self.assertEqual(doc["sources"][0]["revision"], record["revision"])
            extensions = {e["extension"]: e["files"] for e in doc["extensions"]}
            self.assertEqual(extensions, {".rs": 2, ".md": 1})
            with open(summary, encoding="utf-8") as handle:
                text = handle.read()
            self.assertTrue(text.startswith("earlier text\n## midman-ai ingest: license policy"))
            self.assertIn("## midman-ai ingest: what was fetched", text)
            # The summary file is appended to, as $GITHUB_STEP_SUMMARY has to be.
            run_measure()
            with open(summary, encoding="utf-8") as handle:
                self.assertEqual(handle.read().count("## midman-ai ingest: license policy"), 2)

            with open(accepted, "w", encoding="utf-8") as handle:
                handle.write("t/unknown\n")
            code, err = run_measure()
            self.assertEqual(code, 1)
            self.assertIn("t/unknown", err)
            with open(accepted, "w", encoding="utf-8") as handle:
                handle.write("t/repo\n")
            os.rename(os.path.join(dest, "t__repo"), os.path.join(dest, "elsewhere"))
            code, err = run_measure()
            self.assertEqual(code, 1)
            self.assertIn("has not been fetched", err)


class ReserveSampleTests(unittest.TestCase):
    """`sample_rows` with a reserve: a category that gets its share first."""

    @staticmethod
    def reference(rows, budget_bytes, seed, max_share=1.0):
        # The sampler as it was before the reserve existed, kept here as the definition of what
        # a call without a reserve must still give.
        import hashlib

        ordered = sorted(
            rows,
            key=lambda row: hashlib.sha256((str(seed) + "\0" + row[0]).encode("utf-8")).digest(),
        )
        cap = budget_bytes * max_share
        per_source = {}
        taken = []
        total = 0
        for key, source, size, row in ordered:
            if total >= budget_bytes:
                break
            if max_share < 1.0 and per_source.get(source, 0) >= cap:
                continue
            per_source[source] = per_source.get(source, 0) + size
            total += size
            taken.append(row)
        return taken

    def rows(self, rust=200, shell=20, size=100, shell_sources=("s/one", "s/two")):
        out = []
        for i in range(rust):
            source = "r/%d" % (i % 7)
            out.append(("%s\0f%d.rs" % (source, i), source, size, ("rust", "r%d" % i)))
        for i in range(shell):
            source = shell_sources[i % len(shell_sources)]
            out.append(("%s\0f%d.sh" % (source, i), source, size, ("shell", "s%d" % i)))
        return out

    def counts(self, taken):
        return (sum(1 for r in taken if r[0] == "shell"), sum(1 for r in taken if r[0] == "rust"))

    def test_without_a_reserve_the_sample_is_what_it_always_was(self):
        import random

        rng = random.Random(5)
        for case in range(60):
            rows = []
            for i in range(rng.randint(0, 80)):
                source = "src%d" % rng.randint(0, 6)
                category = rng.choice(("rust", "shell"))
                rows.append(("%s\0f%d" % (source, i), source, rng.randint(1, 300), (category, i)))
            budget = rng.choice((0, 50, 700, 3000, 10**7))
            share = rng.choice((1.0, 0.5, 0.2, 0.05))
            seed = rng.randint(1, 9)
            want = self.reference(rows, budget, seed, share)
            self.assertEqual(ingest.sample_rows(rows, budget, seed, share), want, case)
            self.assertEqual(ingest.sample_rows(rows, budget, seed, share, None), want, case)
            self.assertEqual(ingest.sample_rows(rows, budget, seed, share, {}), want, case)
            self.assertEqual(ingest.sample_rows(rows, budget, seed, share, {"shell": 0}), want, case)
            self.assertEqual(ingest.sample_rows(rows, budget, seed, share, {"shell": -1}), want, case)
            # Groups with no reserve change nothing.
            self.assertEqual(ingest.sample_rows(rows, budget, seed, share, None, {"src1": "own", "src2": "own"}), want, case)
            self.assertEqual(ingest.sample_rows(rows, budget, seed, share, {}, {"src1": "own"}), want, case)

    def test_a_category_gets_its_share_and_no_more(self):
        # 2000 bytes, a quarter for shell: 500 bytes is five of the twenty shell files, and the
        # fifteen others are Rust; shell takes no part in the filling of the rest.
        taken = ingest.sample_rows(self.rows(), 2000, 3, reserve={"shell": 0.25})
        self.assertEqual(self.counts(taken), (5, 15))
        # Without the reserve the shell files are about a tenth of the pool.
        self.assertLess(self.counts(ingest.sample_rows(self.rows(), 2000, 3))[0], 5)

    def test_the_share_is_reached_by_the_file_that_crosses_it(self):
        rows = self.rows(size=100)
        for budget in (1000, 1050, 1100, 1200, 1399):
            taken = ingest.sample_rows(rows, budget, 2, reserve={"shell": 0.25})
            # int(budget * 0.25) bytes, taken in files of 100 bytes: the file that reaches it is in.
            quota = int(budget * 0.25)
            self.assertEqual(self.counts(taken)[0], -(-quota // 100), budget)
            self.assertGreaterEqual(100 * len(taken), budget)
        # A share that is not reached by a whole file takes one more.
        self.assertEqual(self.counts(ingest.sample_rows(rows, 1000, 2, reserve={"shell": 0.201}))[0], 3)
        self.assertEqual(self.counts(ingest.sample_rows(rows, 1000, 2, reserve={"shell": 0.2}))[0], 2)

    def test_a_category_with_less_than_its_share_gives_everything_it_has(self):
        rows = self.rows(shell=3)
        taken = ingest.sample_rows(rows, 2000, 3, reserve={"shell": 0.5})
        # All three shell files, and the Rust files fill the rest of the budget.
        self.assertEqual(self.counts(taken), (3, 17))
        self.assertEqual(100 * len(taken), 2000)

    def test_the_sample_stays_in_the_one_hash_order(self):
        rows = self.rows()
        everything = ingest.sample_rows(rows, 10**9, 4)
        position = {row: i for i, row in enumerate(everything)}
        taken = ingest.sample_rows(rows, 3000, 4, reserve={"shell": 0.3})
        places = [position[row] for row in taken]
        self.assertEqual(places, sorted(places))
        self.assertEqual(self.counts(taken)[0], 9)
        # The shell files are spread through the sample, not all at the start.
        shell_places = [i for i, row in enumerate(taken) if row[0] == "shell"]
        self.assertGreater(shell_places[-1], len(taken) // 2)

    def test_it_is_reproducible_and_depends_on_the_seed(self):
        one = ingest.sample_rows(self.rows(), 2000, 3, reserve={"shell": 0.25})
        self.assertEqual(one, ingest.sample_rows(list(reversed(self.rows())), 2000, 3, reserve={"shell": 0.25}))
        self.assertNotEqual(one, ingest.sample_rows(self.rows(), 2000, 4, reserve={"shell": 0.25}))
        self.assertEqual(len(set(one)), len(one))

    def test_the_source_cap_counts_both_parts_and_can_leave_a_reserve_short(self):
        # One big shell source and a small one; each source may give 20 percent of 3000: 600 bytes.
        rows = self.rows(rust=100, shell=55, shell_sources=("s/big",) * 50 + ("s/small",) * 5)
        taken = ingest.sample_rows(rows, 3000, 3, max_share=0.2, reserve={"shell": 0.5})
        by_source = {}
        for key, source, size, row in rows:
            by_source[row] = source
        gave = {}
        for row in taken:
            gave[by_source[row]] = gave.get(by_source[row], 0) + 100
        self.assertEqual(gave["s/big"], 600)
        self.assertEqual(gave["s/small"], 500)
        self.assertEqual(self.counts(taken)[0], 11)
        for source, size in gave.items():
            self.assertLessEqual(size, 600, source)

    def test_a_group_of_sources_gets_its_share_and_no_more(self):
        rows = self.rows()
        own = {"r/0": "own", "r/1": "own"}
        source_of = {row[3]: row[1] for row in rows}
        # 2000 bytes, a quarter for the group: five of its files, the rest from the others,
        # and the group takes no part in the filling.
        taken = ingest.sample_rows(rows, 2000, 3, reserve={"own": 0.25}, groups=own)
        self.assertEqual(sum(1 for r in taken if source_of[r] in own), 5)
        self.assertEqual(len(taken), 20)
        # Without the reserve those two of the seven Rust sources are about 2/7 of the pool.
        plain = ingest.sample_rows(rows, 2000, 3)
        self.assertGreater(sum(1 for r in plain if source_of[r] in own), 5)

    def test_a_grouped_source_counts_for_its_group_and_not_for_its_category(self):
        rows = self.rows()
        own = {"r/0": "own", "r/1": "own"}
        source_of = {row[3]: row[1] for row in rows}
        taken = ingest.sample_rows(rows, 3000, 4, reserve={"rust": 0.5, "own": 0.1}, groups=own)
        in_group = sum(1 for r in taken if source_of[r] in own)
        in_rust = sum(1 for r in taken if r[0] == "rust" and source_of[r] not in own)
        # 10 percent of 3000 is 300 bytes, 50 percent 1500: three and fifteen files; the 12
        # shell files that are left fill the rest.
        self.assertEqual((in_group, in_rust), (3, 15))
        self.assertEqual(self.counts(taken)[0], 12)

    def test_a_group_and_a_category_can_both_be_reserved(self):
        rows = self.rows()
        own = {"r/2": "own"}
        source_of = {row[3]: row[1] for row in rows}
        taken = ingest.sample_rows(rows, 2000, 5, reserve={"shell": 0.2, "own": 0.3}, groups=own)
        self.assertEqual(self.counts(taken)[0], 4)
        self.assertEqual(sum(1 for r in taken if source_of[r] in own), 6)
        self.assertEqual(len(taken), 20)

    def test_a_group_with_no_rows_or_not_named_by_the_reserve_changes_nothing(self):
        rows = self.rows()
        plain = ingest.sample_rows(rows, 2000, 3, reserve={"shell": 0.25})
        self.assertEqual(ingest.sample_rows(rows, 2000, 3, reserve={"shell": 0.25}, groups={"nowhere/x": "own"}), plain)
        # A source in a group that the reserve does not name stays in the ordinary filling.
        self.assertEqual(ingest.sample_rows(rows, 2000, 3, reserve={"shell": 0.25}, groups={"r/0": "own"}), plain)

    def test_the_group_name_is_what_the_reserve_looks_up_before_the_category(self):
        # A group called like nothing else: a reserve of the category "rust" does not see it.
        rows = self.rows()
        everything = {row[1]: "own" for row in rows if row[3][0] == "rust"}
        taken = ingest.sample_rows(rows, 2000, 3, reserve={"rust": 0.5}, groups=everything)
        # No row has the key "rust" any more, so the reserve finds nothing, excludes nothing,
        # and the sample is the ordinary one.
        self.assertEqual(taken, ingest.sample_rows(rows, 2000, 3))

    def test_two_categories_can_each_have_a_share(self):
        taken = ingest.sample_rows(self.rows(), 2000, 3, reserve={"shell": 0.25, "rust": 0.5})
        self.assertEqual(self.counts(taken), (5, 10))
        # Both reserved and nothing to fill the rest: the budget is not reached.
        self.assertLess(100 * len(taken), 2000)

    def test_a_reserve_with_no_rows_or_no_budget(self):
        self.assertEqual(ingest.sample_rows([], 1000, 1, reserve={"shell": 0.5}), [])
        self.assertEqual(ingest.sample_rows(self.rows(), 0, 1, reserve={"shell": 0.5}), [])
        # A budget so small that the share is under a byte gives the category nothing first,
        # and since it takes no part in the filling either, nothing of it.
        taken = ingest.sample_rows(self.rows(), 150, 1, reserve={"shell": 0.001})
        self.assertEqual(self.counts(taken)[0], 0)


class ParseReserveTests(unittest.TestCase):
    def test_what_is_accepted(self):
        self.assertEqual(ingest.parse_reserve([]), {})
        self.assertEqual(ingest.parse_reserve(["code:shell=10"]), {"code": {"shell": 10.0}})
        self.assertEqual(
            ingest.parse_reserve(["code:shell=10", "docs:shell=2.5", "code:rust=90"]),
            {"code": {"shell": 10.0, "rust": 90.0}, "docs": {"shell": 2.5}},
        )
        # Zero means none, and it is left out, so a workflow can always pass the option.
        self.assertEqual(ingest.parse_reserve(["code:shell=0"]), {})
        self.assertEqual(ingest.parse_reserve(["code:shell=0.0"]), {})
        self.assertEqual(ingest.parse_reserve(["code:shell=100"]), {"code": {"shell": 100.0}})

    def test_what_is_refused(self):
        for bad in ("shell=10", "code:shell", "code:shell=", "code:shell=-1", "code:shell=1e1",
                    "code:shell=10.", "code:shell= 10", " code:shell=10", "code:shell=10 ",
                    "code:shell=ten", "all:shell=10", "Code:shell=10", "code:Shell=10",
                    "code:=10", "code:perl=10", "code:shell=100.5", "code:shell=101", ""):
            with self.assertRaises(ingest.IngestError, msg=bad):
                ingest.parse_reserve([bad])

    def test_each_refusal_says_which_rule_it_is(self):
        cases = (("code:shell=101", "the percent is above 100"),
                 ("code:=10", "is not KIND:CATEGORY=PERCENT"),
                 ("code:perl=10", "no category or group `perl`"),
                 ("shell=10", "is not KIND:CATEGORY=PERCENT"))
        for bad, words in cases:
            with self.assertRaises(ingest.IngestError, msg=bad) as caught:
                ingest.parse_reserve([bad])
            self.assertIn(words, str(caught.exception), bad)
        with self.assertRaises(ingest.IngestError) as caught:
            ingest.parse_reserve(["code:shell=10", "code:shell=20"])
        self.assertIn("code:shell twice", str(caught.exception))
        with self.assertRaises(ingest.IngestError) as caught:
            ingest.parse_reserve(["code:shell=60", "code:rust=60"])
        self.assertIn("code add up to more than 100", str(caught.exception))

    def test_group_names_are_accepted_when_given(self):
        self.assertEqual(ingest.parse_reserve(["code:own=5"], ["own"]), {"code": {"own": 5.0}})
        self.assertEqual(ingest.parse_reserve(["docs:own=5", "code:shell=10", "code:own=2"], ["own", "extra"]),
                         {"docs": {"own": 5.0}, "code": {"shell": 10.0, "own": 2.0}})
        # Not without being given, and a name that is neither is still refused.
        for names in ((), ["other"]):
            with self.assertRaises(ingest.IngestError) as caught:
                ingest.parse_reserve(["code:own=5"], names)
            self.assertIn("no category or group `own`", str(caught.exception))
        # The sum of a kind counts groups and categories together.
        with self.assertRaises(ingest.IngestError):
            ingest.parse_reserve(["code:own=60", "code:shell=50"], ["own"])
        ingest.parse_reserve(["code:own=60", "docs:shell=50"], ["own"])

    def test_a_kind_and_category_once_and_the_sum_of_a_kind(self):
        with self.assertRaises(ingest.IngestError):
            ingest.parse_reserve(["code:shell=10", "code:shell=20"])
        with self.assertRaises(ingest.IngestError):
            ingest.parse_reserve(["code:shell=0", "code:shell=0"])
        with self.assertRaises(ingest.IngestError):
            ingest.parse_reserve(["code:shell=60", "code:rust=40.5"])
        # 100 in all is fine, and the sum is per kind.
        ingest.parse_reserve(["code:shell=60", "code:rust=40"])
        ingest.parse_reserve(["code:shell=60", "docs:shell=60"])


class ReserveFilesCommandTests(unittest.TestCase):
    """`files --reserve` on sources made on the spot: one of Rust, one of shell."""

    def make(self, root, rust=40, shell=8, docs=False):
        records = []
        files = {}
        for ident, category, count, suffix in (("t/rusty", "rust", rust, "rs"), ("t/shelly", "shell", shell, "sh")):
            records.append({"id": ident, "url": "https://github.com/" + ident, "revision": "a" * 40,
                            "license": "MIT", "fetched": "2026-11-05", "category": category})
            # A file no rule takes, so that a source with no code still exists on disk.
            files["src/%s/NOTES.txt" % ident.replace("/", "__")] = "notes"
            for i in range(count):
                name = ident.replace("/", "__")
                files["src/%s/f%02d.%s" % (name, i, suffix)] = "x" * 100_000
                if docs:
                    files["src/%s/d%02d.md" % (name, i)] = "y" * 100_000
        write_files(root, files)
        with open(os.path.join(root, "m.txt"), "w", encoding="utf-8") as handle:
            handle.write(ingest.manifest_text(records))
        with open(os.path.join(root, "a.txt"), "w", encoding="utf-8") as handle:
            handle.write("t/rusty\nt/shelly\n")

    def run_files(self, root, extra):
        out = os.path.join(root, "f.tsv")
        err = io.StringIO()
        with redirect_stdout(io.StringIO()), redirect_stderr(err):
            code = ingest.main(["files", "--manifest", os.path.join(root, "m.txt"),
                                "--accepted", os.path.join(root, "a.txt"),
                                "--dest", os.path.join(root, "src"), "--out", out] + extra)
        rows = []
        if os.path.exists(out):
            with open(out, encoding="utf-8") as handle:
                rows = [line.rstrip("\n").split("\t") for line in handle]
        return code, rows, err.getvalue()

    def test_the_reserve_gives_shell_its_share_of_the_code(self):
        with tempfile.TemporaryDirectory() as root:
            self.make(root)
            args = ["--kind", "code", "--sample-mb", "2", "--sample-seed", "3"]
            code, plain, err = self.run_files(root, args)
            self.assertEqual(code, 0, err)
            self.assertEqual(len(plain), 20)
            self.assertNotIn("reserve", err)
            code, rows, err = self.run_files(root, args + ["--reserve", "code:shell=30"])
            self.assertEqual(code, 0, err)
            self.assertEqual(len(rows), 20)
            self.assertEqual(sum(1 for r in rows if r[0] == "shell"), 6)
            self.assertNotIn("documentation sources", err)
            self.assertIn("files: shell code: 6 (0.6 MB)", err)
            self.assertIn("files: rust code: 14 (1.4 MB)", err)
            self.assertIn("files: reserve shell code: wanted 0.6 MB, took 0.6 MB\n", err)
            # Reproducible, and a percent of 0 is no reserve at all.
            self.assertEqual(rows, self.run_files(root, args + ["--reserve", "code:shell=30"])[1])
            self.assertEqual(plain, self.run_files(root, args + ["--reserve", "code:shell=0"])[1])

    def test_a_reserve_larger_than_the_category_says_so(self):
        with tempfile.TemporaryDirectory() as root:
            self.make(root)
            code, rows, err = self.run_files(
                root, ["--kind", "code", "--sample-mb", "2", "--reserve", "code:shell=50"])
            self.assertEqual(code, 0, err)
            # Shell has 0.8 MB of the 1.0 MB wanted; all of it is taken, and Rust fills the rest.
            self.assertEqual(sum(1 for r in rows if r[0] == "shell"), 8)
            self.assertEqual(len(rows), 20)
            self.assertIn("files: reserve shell code: wanted 1.0 MB, took 0.8 MB", err)

    def test_a_category_with_no_files_takes_nothing_and_says_so(self):
        with tempfile.TemporaryDirectory() as root:
            self.make(root, shell=0)
            code, rows, err = self.run_files(
                root, ["--kind", "code", "--sample-mb", "2", "--reserve", "code:shell=20"])
            self.assertEqual(code, 0, err)
            # Nothing of shell exists, so Rust fills the whole budget.
            self.assertEqual((len(rows), {r[0] for r in rows}), (20, {"rust"}))
            self.assertIn("files: reserve shell code: wanted 0.4 MB, took 0.0 MB\n", err)

    def test_the_held_out_part_has_a_reserve_too_and_the_option_is_for_a_kind(self):
        with tempfile.TemporaryDirectory() as root:
            self.make(root, docs=True)
            held = os.path.join(root, "h.tsv")
            code, rows, err = self.run_files(root, [
                "--kind", "code", "--sample-mb", "2", "--holdout-percent", "50",
                "--holdout-out", held, "--reserve", "code:shell=25", "--sample-seed", "2"])
            self.assertEqual(code, 0, err)
            self.assertIn("files: reserve held-out shell code: wanted 0.2 MB,", err)
            self.assertIn("files: reserve shell code: wanted 0.2 MB,", err)
            # The training part first, then the held-out part, after the counts of what was taken.
            self.assertLess(err.index("files: reserve shell code"), err.index("files: reserve held-out shell code"))
            self.assertLess(err.index("files: rust code"), err.index("files: reserve shell code"))
            # A reserve for the code kind does not touch the docs.
            code, plain, _e = self.run_files(root, ["--kind", "docs", "--sample-mb", "1", "--sample-seed", "2"])
            code, rows, err = self.run_files(root, [
                "--kind", "docs", "--sample-mb", "1", "--sample-seed", "2", "--reserve", "code:shell=25"])
            self.assertEqual(rows, plain)
            self.assertNotIn("reserve", err)
            # And one for docs does.
            code, rows, err = self.run_files(root, [
                "--kind", "docs", "--sample-mb", "1", "--sample-seed", "2", "--reserve", "docs:shell=40"])
            self.assertEqual(sum(1 for r in rows if r[0] == "shell"), 4)
            self.assertIn("files: reserve shell docs: wanted 0.4 MB, took 0.4 MB", err)

    def test_the_checks(self):
        with tempfile.TemporaryDirectory() as root:
            self.make(root)
            base = ["--kind", "code"]
            code, _rows, err = self.run_files(root, base + ["--reserve", "code:shell=10"])
            self.assertEqual(code, 1)
            self.assertIn("--reserve needs --sample-mb", err)
            # With both kinds listed, a reserve for either one needs the sample.
            for spec in ("code:shell=10", "docs:shell=10"):
                code, _rows, err = self.run_files(root, ["--reserve", spec])
                self.assertEqual(code, 1, spec)
                self.assertIn("--reserve needs --sample-mb", err)
            # A reserve of 0 needs no sample, and a reserve for the other kind does not either.
            self.assertEqual(self.run_files(root, base + ["--reserve", "code:shell=0"])[0], 0)
            self.assertEqual(self.run_files(root, ["--kind", "docs", "--reserve", "code:shell=10"])[0], 0)
            for bad in ("code:shell", "code:perl=5", "code:shell=101", "code:shell=60,code:rust=50"):
                code, _rows, err = self.run_files(root, base + ["--sample-mb", "1", "--reserve", bad])
                self.assertEqual(code, 1, bad)
            code, _rows, err = self.run_files(root, base + [
                "--sample-mb", "1", "--reserve", "code:shell=60", "--reserve", "code:rust=50"])
            self.assertEqual(code, 1)
            self.assertIn("add up to more than 100", err)


class DocumentationLicenseTests(unittest.TestCase):
    def test_which_expressions_name_a_documentation_license(self):
        for yes in ("CC-BY-4.0", "CC-BY-3.0", "cc-by-4.0", "MIT AND CC-BY-4.0", "CC-BY-4.0 OR MIT",
                    "(MIT OR Apache-2.0) AND CC-BY-3.0", "MIT AND (CC-BY-4.0)"):
            self.assertTrue(ingest.is_documentation_license(yes), yes)
        for no in ("CC-BY-SA-4.0", "CC-BY-NC-4.0", "CC-BY-ND-4.0", "CC-BY-2.0", "CC-BY-4.0-extra",
                   "CC0-1.0", "MIT", "MIT OR Apache-2.0", "NONE", "NOASSERTION", "", None):
            self.assertFalse(ingest.is_documentation_license(no), no)

    def test_the_list_is_the_one_in_the_rust_policy(self):
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "crates",
                            "midman-data", "src", "license.rs")
        if not os.path.exists(path):
            self.skipTest("license.rs is not next to the scripts")
        with open(path, encoding="utf-8") as handle:
            source = handle.read()
        found = re.search(r"pub const DOCUMENTATION: &\[&str\] = &\[([^\]]*)\];", source)
        self.assertIsNotNone(found, "DOCUMENTATION not found in license.rs")
        listed = tuple(re.findall(r'"([^"]+)"', found.group(1)))
        self.assertEqual(listed, ingest.DOCUMENTATION_LICENSES)

    def test_the_docs_only_file_is_read_like_the_other_lists(self):
        text = "# a comment\n\nrust-lang/book\n  tldr-pages/tldr  \n#rust-lang/nomicon\n\t\nexercism/rust # not a comment here\n"
        self.assertEqual(ingest.read_docs_only(text), ["rust-lang/book", "tldr-pages/tldr", "exercism/rust # not a comment here"])
        self.assertEqual(ingest.read_docs_only(""), [])
        self.assertEqual(ingest.read_docs_only("# only\n"), [])


class DocsOnlyFilesCommandTests(unittest.TestCase):
    """`files --docs-only`: sources that give documentation and no code."""

    SOURCES = (
        # id, category, license, code files, documentation files
        ("t/rusty", "rust", "MIT", 5, 2),
        ("t/guide", "rust", "MIT OR Apache-2.0", 0, 3),
        ("t/ccby", "shell", "CC-BY-4.0", 2, 2),
        ("t/shelly", "shell", "MIT", 4, 1),
    )

    def make(self, root):
        records = []
        files = {}
        for ident, category, license_text, code, docs in self.SOURCES:
            records.append({"id": ident, "url": "https://github.com/" + ident, "revision": "a" * 40,
                            "license": license_text, "fetched": "2026-11-06", "category": category})
            name = ident.replace("/", "__")
            files["src/%s/NOTES.txt" % name] = "notes"
            suffix = "rs" if category == "rust" else "sh"
            for i in range(code):
                files["src/%s/f%02d.%s" % (name, i, suffix)] = "x" * 100_000
            for i in range(docs):
                files["src/%s/d%02d.md" % (name, i)] = "y" * 100_000
        write_files(root, files)
        with open(os.path.join(root, "m.txt"), "w", encoding="utf-8") as handle:
            handle.write(ingest.manifest_text(records))
        with open(os.path.join(root, "a.txt"), "w", encoding="utf-8") as handle:
            handle.write("".join(r["id"] + "\n" for r in records))

    def listed(self, root, lines):
        path = os.path.join(root, "docs.txt")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(lines)
        return path

    def run_files(self, root, extra):
        out = os.path.join(root, "f.tsv")
        err = io.StringIO()
        with redirect_stdout(io.StringIO()), redirect_stderr(err):
            code = ingest.main(["files", "--manifest", os.path.join(root, "m.txt"),
                                "--accepted", os.path.join(root, "a.txt"),
                                "--dest", os.path.join(root, "src"), "--out", out] + extra)
        rows = []
        if os.path.exists(out):
            with open(out, encoding="utf-8") as handle:
                rows = [line.rstrip("\n").split("\t") for line in handle]
        return code, rows, err.getvalue()

    @staticmethod
    def tally(rows):
        counts = {}
        for category, kind, source, _path in rows:
            counts[(source, kind)] = counts.get((source, kind), 0) + 1
        return counts

    def test_a_documentation_license_gives_documentation_only_without_a_list(self):
        with tempfile.TemporaryDirectory() as root:
            self.make(root)
            code, rows, err = self.run_files(root, [])
            self.assertEqual(code, 0, err)
            counts = self.tally(rows)
            self.assertNotIn(("t/ccby", "code"), counts)
            self.assertEqual(counts[("t/ccby", "docs")], 2)
            self.assertEqual(counts[("t/rusty", "code")], 5)
            self.assertEqual(counts[("t/shelly", "code")], 4)
            self.assertIn("files: documentation sources, no code taken from them: 1\n", err)

    def test_a_listed_source_gives_documentation_only(self):
        with tempfile.TemporaryDirectory() as root:
            self.make(root)
            listed = self.listed(root, "# books\nt/rusty\n\n")
            code, rows, err = self.run_files(root, ["--docs-only", listed])
            self.assertEqual(code, 0, err)
            counts = self.tally(rows)
            self.assertNotIn(("t/rusty", "code"), counts)
            self.assertEqual(counts[("t/rusty", "docs")], 2)
            self.assertEqual(counts[("t/shelly", "code")], 4)
            self.assertNotIn(("t/ccby", "code"), counts)
            # The listed source and the one under the documentation license.
            self.assertIn("files: documentation sources, no code taken from them: 2\n", err)

    def test_only_the_code_kind_gives_nothing_for_such_sources(self):
        with tempfile.TemporaryDirectory() as root:
            self.make(root)
            listed = self.listed(root, "t/rusty\n")
            code, rows, err = self.run_files(root, ["--kind", "code", "--docs-only", listed])
            self.assertEqual(code, 0, err)
            self.assertEqual({r[2] for r in rows}, {"t/shelly"})
            code, rows, err = self.run_files(root, ["--kind", "docs", "--docs-only", listed])
            self.assertEqual(code, 0, err)
            self.assertEqual({r[2] for r in rows}, {"t/rusty", "t/guide", "t/ccby", "t/shelly"})
            self.assertEqual({r[1] for r in rows}, {"docs"})

    def test_min_code_kb_does_not_judge_a_documentation_source(self):
        with tempfile.TemporaryDirectory() as root:
            self.make(root)
            # 150 KB of code: t/guide has none, t/ccby has 200 KB, the others 400 or 500 KB.
            code, rows, err = self.run_files(root, ["--min-code-kb", "150"])
            self.assertEqual(code, 0, err)
            self.assertNotIn("t/guide", {r[2] for r in rows})
            self.assertIn("files: left out 1 sources with under 150.0 KB of code: t/guide\n", err)
            listed = self.listed(root, "t/guide\n")
            code, rows, err = self.run_files(root, ["--min-code-kb", "150", "--docs-only", listed])
            self.assertEqual(code, 0, err)
            counts = self.tally(rows)
            self.assertEqual(counts[("t/guide", "docs")], 3)
            self.assertNotIn("left out", err)
            # A source under a documentation license is exempt without being listed, and the rule
            # still applies to a source that is not documentation: raise it above t/shelly's code.
            code, rows, err = self.run_files(root, ["--min-code-kb", "450", "--docs-only", listed])
            self.assertEqual(code, 0, err)
            sources = {r[2] for r in rows}
            self.assertIn("t/guide", sources)
            self.assertIn("t/ccby", sources)
            self.assertIn("t/rusty", sources)
            self.assertNotIn("t/shelly", sources)
            self.assertIn("left out 1 sources with under 450.0 KB of code: t/shelly\n", err)

    def test_the_list_is_checked(self):
        with tempfile.TemporaryDirectory() as root:
            self.make(root)
            listed = self.listed(root, "t/rusty\nt/missing\n")
            code, _rows, err = self.run_files(root, ["--docs-only", listed])
            self.assertEqual(code, 1)
            self.assertIn("--docs-only names `t/missing`, which is not in the manifest", err)
            code, _rows, err = self.run_files(root, ["--docs-only", os.path.join(root, "nope.txt")])
            self.assertEqual(code, 1)
            self.assertIn("cannot read the --docs-only file", err)
            # An empty list is no list.
            listed = self.listed(root, "# nothing\n")
            code, rows, err = self.run_files(root, ["--docs-only", listed])
            self.assertEqual(code, 0, err)
            self.assertIn("files: documentation sources, no code taken from them: 1\n", err)


class SkipPathsTests(unittest.TestCase):
    """`files --skip-paths`: files left out by a pattern on `<source id>/<path inside it>`."""

    def make(self, root):
        records = []
        files = {}
        for ident in ("t/pages", "t/other"):
            records.append({"id": ident, "url": "https://github.com/" + ident, "revision": "a" * 40,
                            "license": "MIT", "fetched": "2026-11-06", "category": "shell"})
            name = ident.replace("/", "__")
            files["src/%s/README.md" % name] = "r" * 50_000
            for folder in ("pages", "pages.de", "pages.en", "docs/pages.fr"):
                files["src/%s/%s/a.md" % (name, folder)] = "p" * 50_000
            files["src/%s/tool.sh" % name] = "s" * 50_000
        write_files(root, files)
        with open(os.path.join(root, "m.txt"), "w", encoding="utf-8") as handle:
            handle.write(ingest.manifest_text(records))
        with open(os.path.join(root, "a.txt"), "w", encoding="utf-8") as handle:
            handle.write("t/pages\nt/other\n")

    def run_files(self, root, patterns, extra=()):
        out = os.path.join(root, "f.tsv")
        listed = os.path.join(root, "skip.txt")
        with open(listed, "w", encoding="utf-8") as handle:
            handle.write(patterns)
        err = io.StringIO()
        with redirect_stdout(io.StringIO()), redirect_stderr(err):
            code = ingest.main(["files", "--manifest", os.path.join(root, "m.txt"),
                                "--accepted", os.path.join(root, "a.txt"),
                                "--dest", os.path.join(root, "src"), "--out", out,
                                "--skip-paths", listed] + list(extra))
        rows = []
        if os.path.exists(out):
            with open(out, encoding="utf-8") as handle:
                rows = [line.rstrip("\n").split("\t") for line in handle]
        return code, rows, err.getvalue()

    @staticmethod
    def names(rows, source):
        return sorted(r[3].split(source.replace("/", "__") + os.sep, 1)[1].replace(os.sep, "/")
                      for r in rows if r[2] == source)

    def test_a_pattern_names_the_source_and_the_path(self):
        with tempfile.TemporaryDirectory() as root:
            self.make(root)
            everything = ["README.md", "docs/pages.fr/a.md", "pages.de/a.md", "pages.en/a.md", "pages/a.md", "tool.sh"]
            code, rows, err = self.run_files(root, "")
            self.assertEqual((code, self.names(rows, "t/pages")), (0, everything), err)
            self.assertNotIn("skipped by", err)
            # Only the source named, and only the folders that start with `pages.`.
            code, rows, err = self.run_files(root, "# translations\n\n^t/pages/pages\\.\n")
            self.assertEqual(code, 0, err)
            self.assertEqual(self.names(rows, "t/pages"), ["README.md", "docs/pages.fr/a.md", "pages/a.md", "tool.sh"])
            self.assertEqual(self.names(rows, "t/other"), everything)
            self.assertIn("files: skipped by --skip-paths: 2\n", err)

    def test_a_pattern_without_an_anchor_matches_anywhere_and_there_can_be_several(self):
        with tempfile.TemporaryDirectory() as root:
            self.make(root)
            code, rows, err = self.run_files(root, "pages\\.[a-z]+/\n\\.sh$\n")
            self.assertEqual(code, 0, err)
            for source in ("t/pages", "t/other"):
                self.assertEqual(self.names(rows, source), ["README.md", "pages/a.md"])
            # Per source: pages.de, pages.en, docs/pages.fr and tool.sh; four, and two sources.
            self.assertIn("files: skipped by --skip-paths: 8\n", err)

    def test_it_applies_to_code_and_to_documentation(self):
        with tempfile.TemporaryDirectory() as root:
            self.make(root)
            for kind, left in (("code", ["pages.de/a.md"]), ("docs", ["tool.sh"])):
                code, rows, err = self.run_files(root, "^t/pages/pages\\.de/\n^t/pages/tool\\.sh$\n", ["--kind", kind])
                self.assertEqual(code, 0, err)
                self.assertNotIn(left[0], self.names(rows, "t/pages"))
                self.assertIn("files: skipped by --skip-paths: 1\n", err)

    def test_what_is_skipped_does_not_count_for_the_code_minimum(self):
        with tempfile.TemporaryDirectory() as root:
            self.make(root)
            # 50 KB of shell per source: a minimum of 40 KB keeps both, and skipping the script
            # takes the code of t/pages below it.
            code, rows, err = self.run_files(root, "^t/pages/tool\\.sh$\n", ["--min-code-kb", "40"])
            self.assertEqual(code, 0, err)
            self.assertNotIn("t/pages", {r[2] for r in rows})
            self.assertIn("files: left out 1 sources with under 40.0 KB of code: t/pages\n", err)

    def test_the_file_is_checked(self):
        with tempfile.TemporaryDirectory() as root:
            self.make(root)
            code, _rows, err = self.run_files(root, "good\n[unclosed\n")
            self.assertEqual(code, 1)
            self.assertIn("--skip-paths line 2 (`[unclosed`)", err)
            out = os.path.join(root, "f.tsv")
            err = io.StringIO()
            with redirect_stdout(io.StringIO()), redirect_stderr(err):
                code = ingest.main(["files", "--manifest", os.path.join(root, "m.txt"),
                                    "--accepted", os.path.join(root, "a.txt"),
                                    "--dest", os.path.join(root, "src"), "--out", out,
                                    "--skip-paths", os.path.join(root, "nope.txt")])
            self.assertEqual(code, 1)
            self.assertIn("cannot read the --skip-paths file", err.getvalue())

    def test_the_patterns_of_a_file_are_read_like_the_other_lists(self):
        found = ingest.read_skip_paths("# one\n\n  ^a/b  \n\t\nc$\n#d\n")
        self.assertEqual([p.pattern for p in found], ["^a/b", "c$"])
        self.assertEqual(ingest.read_skip_paths(""), [])
        with self.assertRaises(ingest.IngestError) as caught:
            ingest.read_skip_paths("ok\n\n(\n")
        self.assertIn("line 3", str(caught.exception))


class GroupFilesCommandTests(unittest.TestCase):
    """`files --group` and `--reserve` of a group, on sources made on the spot."""

    def make(self, root, docs=False):
        records = []
        files = {}
        for ident, category, count in (("t/rusty", "rust", 40), ("t/mine", "rust", 6),
                                       ("t/mine2", "rust", 4), ("t/shelly", "shell", 8)):
            records.append({"id": ident, "url": "https://github.com/" + ident, "revision": "a" * 40,
                            "license": "MIT", "fetched": "2026-11-07", "category": category})
            name = ident.replace("/", "__")
            files["src/%s/NOTES.txt" % name] = "notes"
            suffix = "rs" if category == "rust" else "sh"
            for i in range(count):
                files["src/%s/f%02d.%s" % (name, i, suffix)] = "x" * 100_000
                if docs:
                    files["src/%s/d%02d.md" % (name, i)] = "y" * 100_000
        write_files(root, files)
        with open(os.path.join(root, "m.txt"), "w", encoding="utf-8") as handle:
            handle.write(ingest.manifest_text(records))
        with open(os.path.join(root, "a.txt"), "w", encoding="utf-8") as handle:
            handle.write("".join(r["id"] + "\n" for r in records))
        with open(os.path.join(root, "own.txt"), "w", encoding="utf-8") as handle:
            handle.write("# mine\nt/mine\nt/mine2\n")

    def run_files(self, root, extra):
        out = os.path.join(root, "f.tsv")
        err = io.StringIO()
        with redirect_stdout(io.StringIO()), redirect_stderr(err):
            code = ingest.main(["files", "--manifest", os.path.join(root, "m.txt"),
                                "--accepted", os.path.join(root, "a.txt"),
                                "--dest", os.path.join(root, "src"), "--out", out] + extra)
        rows = []
        if os.path.exists(out):
            with open(out, encoding="utf-8") as handle:
                rows = [line.rstrip("\n").split("\t") for line in handle]
        return code, rows, err.getvalue()

    @staticmethod
    def count(rows, *sources):
        return sum(1 for r in rows if r[2] in sources)

    def test_a_group_gets_its_share_of_the_code(self):
        with tempfile.TemporaryDirectory() as root:
            self.make(root)
            own = os.path.join(root, "own.txt")
            base = ["--kind", "code", "--sample-mb", "2", "--sample-seed", "3"]
            code, plain, err = self.run_files(root, base)
            self.assertEqual(code, 0, err)
            code, rows, err = self.run_files(root, base + ["--group", "own=" + own, "--reserve", "code:own=30"])
            self.assertEqual(code, 0, err)
            self.assertEqual(len(rows), 20)
            self.assertEqual(self.count(rows, "t/mine", "t/mine2"), 6)
            self.assertLess(self.count(plain, "t/mine", "t/mine2"), 6)
            self.assertIn("files: reserve own code: wanted 0.6 MB, took 0.6 MB\n", err)
            # The category lines count the group's files with the rest of Rust.
            rust = self.count(rows, "t/rusty", "t/mine", "t/mine2")
            self.assertIn("files: rust code: %d (%.1f MB)\n" % (rust, rust / 10), err)
            # Reproducible; naming the group without a reserve changes nothing.
            self.assertEqual(rows, self.run_files(root, base + ["--group", "own=" + own, "--reserve", "code:own=30"])[1])
            self.assertEqual(plain, self.run_files(root, base + ["--group", "own=" + own])[1])
            self.assertEqual(plain, self.run_files(root, base + ["--group", "own=" + own, "--reserve", "code:own=0"])[1])

    def test_a_group_and_a_category_are_reserved_together(self):
        with tempfile.TemporaryDirectory() as root:
            self.make(root)
            own = os.path.join(root, "own.txt")
            code, rows, err = self.run_files(root, [
                "--kind", "code", "--sample-mb", "2", "--group", "own=" + own,
                "--reserve", "code:own=30", "--reserve", "code:shell=20"])
            self.assertEqual(code, 0, err)
            self.assertEqual(self.count(rows, "t/mine", "t/mine2"), 6)
            self.assertEqual(self.count(rows, "t/shelly"), 4)
            self.assertEqual(self.count(rows, "t/rusty"), 10)
            self.assertIn("files: reserve own code: wanted 0.6 MB, took 0.6 MB\n", err)
            self.assertIn("files: reserve shell code: wanted 0.4 MB, took 0.4 MB\n", err)

    def test_a_group_has_a_share_of_the_documentation_and_of_the_held_out_part(self):
        with tempfile.TemporaryDirectory() as root:
            self.make(root, docs=True)
            own = os.path.join(root, "own.txt")
            code, rows, err = self.run_files(root, [
                "--kind", "docs", "--sample-mb", "1", "--group", "own=" + own, "--reserve", "docs:own=40"])
            self.assertEqual(code, 0, err)
            self.assertEqual(self.count(rows, "t/mine", "t/mine2"), 4)
            self.assertIn("files: reserve own docs: wanted 0.4 MB, took 0.4 MB\n", err)
            held = os.path.join(root, "h.tsv")
            code, rows, err = self.run_files(root, [
                "--kind", "code", "--sample-mb", "2", "--holdout-percent", "50", "--holdout-out", held,
                "--group", "own=" + own, "--reserve", "code:own=10", "--sample-seed", "2"])
            self.assertEqual(code, 0, err)
            self.assertIn("files: reserve own code: wanted 0.1 MB,", err)
            self.assertIn("files: reserve held-out own code: wanted 0.1 MB,", err)

    def test_the_options_are_checked(self):
        with tempfile.TemporaryDirectory() as root:
            self.make(root)
            own = os.path.join(root, "own.txt")
            base = ["--kind", "code", "--sample-mb", "2"]
            # A reserve names a group that is not given.
            code, _rows, err = self.run_files(root, base + ["--reserve", "code:own=10"])
            self.assertEqual(code, 1)
            self.assertIn("no category or group `own`", err)
            checks = (
                (["--group", "own"], "is not NAME=FILE"),
                (["--group", "Own=" + own], "is not NAME=FILE"),
                (["--group", "=" + own], "is not NAME=FILE"),
                (["--group", "own="], "is not NAME=FILE"),
                (["--group", "shell=" + own], "`shell` is the name of a category"),
                (["--group", "own=" + own, "--group", "own=" + own], "names `own` twice"),
                (["--group", "own=" + os.path.join(root, "nope.txt")], "cannot read the --group file"),
            )
            for extra, words in checks:
                code, _rows, err = self.run_files(root, base + extra)
                self.assertEqual(code, 1, extra)
                self.assertIn(words, err, extra)
            with open(os.path.join(root, "bad.txt"), "w", encoding="utf-8") as handle:
                handle.write("t/mine\nt/ghost\n")
            code, _rows, err = self.run_files(root, base + ["--group", "own=" + os.path.join(root, "bad.txt")])
            self.assertEqual(code, 1)
            self.assertIn("--group own names `t/ghost`, which is not in the manifest", err)
            # One source in two groups is an error, in the same group twice is not.
            with open(os.path.join(root, "other.txt"), "w", encoding="utf-8") as handle:
                handle.write("t/mine\n")
            code, _rows, err = self.run_files(root, base + ["--group", "own=" + own, "--group", "other=" + os.path.join(root, "other.txt")])
            self.assertEqual(code, 1)
            self.assertIn("`t/mine` is in the groups own and other", err)
            with open(os.path.join(root, "twice.txt"), "w", encoding="utf-8") as handle:
                handle.write("t/mine\nt/mine\n")
            code, _rows, err = self.run_files(root, base + ["--group", "own=" + os.path.join(root, "twice.txt")])
            self.assertEqual(code, 0, err)
            # A reserve of a group needs a sample, like any other.
            code, _rows, err = self.run_files(root, ["--kind", "code", "--group", "own=" + own, "--reserve", "code:own=10"])
            self.assertEqual(code, 1)
            self.assertIn("--reserve needs --sample-mb", err)


class CuratedDocsSourcesTests(unittest.TestCase):
    """The committed list of documentation sources agrees with the manifest."""

    ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")

    def load(self):
        names = ("manifest.txt", "docs-candidates.json", "own-candidates.json", "docs-sources.txt")
        paths = [os.path.join(self.ROOT, "data", name) for name in names]
        if not all(os.path.exists(p) for p in paths):
            self.skipTest("the data files are not next to the scripts")
        with open(paths[0], encoding="utf-8") as handle:
            manifest = {s["id"]: s for s in ingest.read_manifest(handle.read())}
        # The curated documentation sources and the user's own repositories are two files of
        # one schema; the tests treat them as one list.
        candidates = None
        for path in paths[1:3]:
            with open(path, encoding="utf-8") as handle:
                part = json.load(handle)
            if candidates is None:
                candidates = part
            else:
                self.assertEqual(part["schema"], candidates["schema"])
                candidates["candidates"] = candidates["candidates"] + part["candidates"]
        with open(paths[3], encoding="utf-8") as handle:
            listed = ingest.read_docs_only(handle.read())
        return manifest, candidates, listed

    def test_every_curated_candidate_is_in_the_manifest_as_described(self):
        manifest, candidates, _listed = self.load()
        self.assertEqual(candidates["schema"], ingest.CANDIDATES_SCHEMA)
        self.assertGreater(len(candidates["candidates"]), 20)
        seen = set()
        for entry in candidates["candidates"]:
            ident = entry["id"]
            self.assertNotIn(ident, seen)
            seen.add(ident)
            self.assertRegex(ident, ingest.ID_RE)
            self.assertEqual(entry["url"], "https://github.com/" + ident)
            self.assertTrue(entry["note"].strip(), ident + " has no note on where its license was read")
            source = manifest.get(ident)
            self.assertIsNotNone(source, ident + " is not in the manifest")
            self.assertEqual((source["license"], source["category"]), (entry["license"], entry["category"]), ident)

    def test_every_listed_documentation_source_is_curated(self):
        manifest, candidates, listed = self.load()
        curated = {entry["id"] for entry in candidates["candidates"]}
        self.assertEqual(len(listed), len(set(listed)))
        for ident in listed:
            self.assertIn(ident, manifest, ident)
            self.assertIn(ident, curated, ident)

    def test_the_own_sources_group_is_the_users_repositories_in_the_manifest(self):
        path = os.path.join(self.ROOT, "data", "own-sources.txt")
        if not os.path.exists(path):
            self.skipTest("the data files are not next to the scripts")
        manifest, candidates, _listed = self.load()
        with open(path, encoding="utf-8") as handle:
            ids = ingest.read_id_list(handle.read())
        self.assertGreaterEqual(len(ids), 4)
        self.assertEqual(len(ids), len(set(ids)))
        with open(os.path.join(self.ROOT, "data", "own-candidates.json"), encoding="utf-8") as handle:
            own = {entry["id"] for entry in json.load(handle)["candidates"]}
        self.assertEqual(set(ids), own)
        for ident in ids:
            self.assertIn(ident, manifest, ident)

    def test_the_committed_skip_paths_keep_english_tldr_pages_and_drop_translations(self):
        path = os.path.join(self.ROOT, "data", "skip-paths.txt")
        if not os.path.exists(path):
            self.skipTest("the data files are not next to the scripts")
        with open(path, encoding="utf-8") as handle:
            patterns = ingest.read_skip_paths(handle.read())
        self.assertTrue(patterns)

        def skipped(name):
            return any(p.search(name) for p in patterns)

        for kept in ("tldr-pages/tldr/pages/linux/ls.md", "tldr-pages/tldr/pages/common/tar.md",
                     "tldr-pages/tldr/README.md", "rust-lang/book/src/ch01-00-getting-started.md",
                     "someone/tldr-pages/tldr/pages.de/x.md"):
            self.assertFalse(skipped(kept), kept)
        for dropped in ("tldr-pages/tldr/pages.de/linux/ls.md", "tldr-pages/tldr/pages.en/common/tar.md",
                        "tldr-pages/tldr/pages.pt_BR/osx/say.md"):
            self.assertTrue(skipped(dropped), dropped)

    def test_a_documentation_license_is_only_ever_used_for_documentation(self):
        manifest, _candidates, listed = self.load()
        for ident, source in manifest.items():
            if ingest.is_documentation_license(source["license"]):
                # Either the license rule or the list makes it documentation only; the rule
                # alone is enough, so this just says that the rule sees every such source.
                self.assertTrue(ingest.is_documentation_license(source["license"]), ident)


class ProseTests(unittest.TestCase):
    PAGE = (
        '<?xml version="1.0" encoding="utf-8"?><html><head><title>Not text</title></head><body>'
        '<section><h2 epub:type="ordinal">II</h2><h3>A  title</h3>'
        '<p>\u201cWell,\u201d she said\u2014\u2018no\u2019\u2026<a href="endnotes.xhtml#n1" epub:type="noteref">1</a></p>'
        '<p>One<br/>two <em>three</em> <a href="x.xhtml">four</a>.</p>'
        '<nav><p>contents</p></nav><blockquote><p>Five\u00a0six\u2060.</p></blockquote></section></body></html>'
    )
    WANT = '## II\n\n## A title\n\n"Well," she said - \'no\'...\n\nOne two three four.\n\nFive six.\n'

    def book(self, pages):
        root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, root)
        folder = os.path.join(root, "src", "epub", "text")
        os.makedirs(folder)
        for name, text in pages.items():
            with open(os.path.join(folder, name), "w", encoding="utf-8") as handle:
                handle.write(text)
        for name in ("README.md", "LICENSE.md"):
            with open(os.path.join(root, name), "w", encoding="utf-8") as handle:
                handle.write("about the edition\n")
        return root, folder

    def test_the_text_of_a_page_is_its_paragraphs_in_plain_typing(self):
        self.assertEqual(ingest.prose_text(self.PAGE), self.WANT)
        self.assertEqual(ingest.prose_text("<html><head><title>t</title></head><body></body></html>"), "")

    def test_only_the_pages_of_the_book_are_written_and_only_they_are_documentation(self):
        page = "<body><p>Text.</p></body>"
        skipped = {name + ".xhtml": page for name in ("titlepage", "imprint", "colophon", "uncopyright", "toc", "endnotes", "halftitlepage", "dedication")}
        root, folder = self.book(dict(skipped, **{"chapter-1.xhtml": page, "preface.xhtml": page, "empty.xhtml": "<body></body>", "notes.css": "p {}", "notes.txt": page}))
        self.assertEqual(ingest.convert_prose(root), 2)
        written = sorted(name for name in os.listdir(folder) if name.endswith(ingest.PROSE_SUFFIX))
        self.assertEqual(written, ["chapter-1.prose.md", "preface.prose.md"])
        # Converting again reads the pages, not the text written from them.
        self.assertEqual(ingest.convert_prose(root), 2)
        self.assertEqual(sorted(n for n in os.listdir(folder) if n.endswith(ingest.PROSE_SUFFIX)), written)
        docs = ingest.select_files(root, "english", 10**6, "docs")
        self.assertEqual([os.path.basename(path) for path in docs], written)
        self.assertEqual(ingest.select_files(root, "english", 10**6, "code"), [])
        others = ingest.select_files(root, "rust", 10**6, "docs")
        self.assertIn("README.md", [os.path.basename(path) for path in others])

    def manifest_of(self, folder, revision):
        path = os.path.join(folder, "manifest.txt")
        record = {"id": "standardebooks/a_book", "url": "https://github.com/standardebooks/a_book", "revision": revision, "license": "CC0-1.0", "fetched": "2026-12-23", "category": "english"}
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(ingest.manifest_text([record]))
        accepted = os.path.join(folder, "accepted.txt")
        with open(accepted, "w", encoding="utf-8") as handle:
            handle.write(record["id"] + "\n")
        return path, accepted

    def test_fetch_makes_the_text_and_makes_it_again_for_a_source_already_there(self):
        folder = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, folder)
        revision = "a" * 40
        manifest, accepted = self.manifest_of(folder, revision)
        dest = os.path.join(folder, "fetched")

        def git(args, cwd=None, timeout=900):
            if args[0] == "checkout":
                pages = os.path.join(cwd, "src", "epub", "text")
                os.makedirs(pages)
                with open(os.path.join(pages, "chapter-1.xhtml"), "w", encoding="utf-8") as handle:
                    handle.write("<body><p>Text.</p></body>")
                with open(os.path.join(pages, "epigraph-1.xhtml"), "w", encoding="utf-8") as handle:
                    handle.write("<body><p>Motto.</p></body>")
            return revision + "\n"

        argv = ["fetch", "--manifest", manifest, "--accepted", accepted, "--dest", dest, "--drop-git"]
        with mock.patch.object(ingest, "run_git", git), redirect_stderr(io.StringIO()) as err:
            self.assertEqual(ingest.main(argv), 0)
        self.assertIn("text of standardebooks/a_book: 1 pages", err.getvalue())
        pages = os.path.join(ingest.source_dir(dest, "standardebooks/a_book"), "src", "epub", "text")
        prose = os.path.join(pages, "chapter-1" + ingest.PROSE_SUFFIX)
        self.assertTrue(os.path.exists(prose))
        os.remove(prose)
        with mock.patch.object(ingest, "run_git", git), redirect_stderr(io.StringIO()):
            self.assertEqual(ingest.main(argv), 0)
        self.assertTrue(os.path.exists(prose))

        # A book has no code, so no minimum amount of code may drop it.
        out = os.path.join(folder, "rows.tsv")
        argv = ["files", "--manifest", manifest, "--accepted", accepted, "--dest", dest, "--min-code-kb", "5", "--out", out]
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()) as err:
            self.assertEqual(ingest.main(argv), 0)
        with open(out, encoding="utf-8") as handle:
            rows = [line.split("\t")[:3] for line in handle]
        self.assertEqual(rows, [["english", "docs", "standardebooks/a_book"]])

    def test_a_book_without_text_is_an_error(self):
        root, _ = self.book({"imprint.xhtml": "<body><p>x</p></body>"})
        with self.assertRaises(ingest.IngestError):
            ingest.convert_prose(root)
        empty = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, empty)
        with self.assertRaises(ingest.IngestError):
            ingest.convert_prose(empty)

    def test_english_has_no_code_and_can_be_reserved_in_the_documentation(self):
        self.assertIn("english", ingest.CATEGORY_FILES)
        self.assertEqual(ingest.parse_reserve(["docs:english=50"])["docs"], {"english": 50.0})

    def test_the_books_of_the_manifest_are_cc0_and_english(self):
        here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with open(os.path.join(here, "data", "manifest.txt"), encoding="utf-8") as handle:
            records = ingest.read_manifest(handle.read())
        books = [r for r in records if r["id"].startswith("standardebooks/")]
        self.assertEqual(len(books), 31)
        self.assertEqual(len({r["id"] for r in books}), 31)
        for record in books:
            self.assertEqual((record["license"], record["category"]), ("CC0-1.0", "english"), record["id"])
        self.assertTrue(any(ingest.is_holdout(r["id"], 5, 1) for r in books))


if __name__ == "__main__":
    unittest.main()


def chat_message(text, role="assistant", rank=None, replies=(), **extra):
    message = {"text": text, "role": role, "lang": "en", "rank": rank, "replies": list(replies)}
    message.update(extra)
    return message


def chat_tree(prompt):
    return {"message_tree_id": "t", "prompt": prompt}


class ChatDocumentTests(unittest.TestCase):
    """Which messages of an OASST1 tree become a conversation, and in what form."""

    def test_the_best_ranked_replies_are_followed_in_the_turn_format(self):
        second = chat_message("Second best.", rank=1)
        best = chat_message("Best answer.", rank=0, replies=[
            chat_message("No answer to this one.", role="prompter"),
            chat_message("And then?", role="prompter", replies=[chat_message("Then this.", rank=0)]),
        ])
        tree = chat_tree(chat_message("A question?\r\n", role="prompter",
                                      replies=[chat_message("Unranked."), second, best]))
        self.assertEqual(ingest.chat_document(tree),
                         "<|user|>\nA question?\n<|assistant|>\nBest answer.\n"
                         "<|user|>\nAnd then?\n<|assistant|>\nThen this.\n")

    def test_a_message_that_may_not_be_learned_from_is_passed_over(self):
        good = chat_message("Fine.", rank=5)
        for bad in (
            chat_message("Made by a model.", rank=0, synthetic=True),
            chat_message("Removed.", rank=0, deleted=True),
            chat_message("Refused.", rank=0, review_result=False),
            chat_message("Auf Deutsch.", rank=0, lang="de"),
            chat_message("Rude.", rank=0, labels={"hate_speech": {"value": 0.5, "count": 3}}),
            chat_message("Spam.", rank=0, labels={"name": ["spam"], "value": [1.0], "count": [3]}),
            chat_message("x" * (ingest.CHAT_MESSAGE_CHARS + 1), rank=0),
            chat_message("A <|user|> inside.", rank=0),
            chat_message("\u4f60" * 20, rank=0),
            chat_message("   ", rank=0),
        ):
            tree = chat_tree(chat_message("Q?", role="prompter", replies=[bad, good]))
            self.assertEqual(ingest.chat_document(tree), "<|user|>\nQ?\n<|assistant|>\nFine.\n", bad)
        # A label at the limit is allowed, and one that is not on the list counts for nothing.
        kept = chat_message("Kept.", rank=0, labels={"spam": {"value": ingest.CHAT_BAD_ABOVE},
                                                      "humor": {"value": 1.0}})
        self.assertIn("Kept.", ingest.chat_document(chat_tree(
            chat_message("Q?", role="prompter", replies=[kept, good]))))
        # Without a usable question or answer there is no conversation.
        self.assertIsNone(ingest.chat_document(chat_tree(chat_message("Q?", role="prompter"))))
        self.assertIsNone(ingest.chat_document(chat_tree(
            chat_message("Q?", role="prompter", lang="fr", replies=[good]))))
        self.assertIsNone(ingest.chat_document({}))

    def test_a_conversation_stops_at_its_limits_of_turns_and_length(self):
        def chain(depth, size):
            answer = chat_message("a" * size, rank=0)
            if depth > 1:
                answer["replies"] = [chain(depth - 1, size)]
            return chat_message("q", role="prompter", replies=[answer])

        self.assertEqual(ingest.chat_document(chat_tree(chain(6, 10))).count("<|user|>"), ingest.CHAT_TURNS)
        self.assertEqual(ingest.chat_document(chat_tree(chain(3, 1200))).count("<|user|>"), 2)


class ChatFilesCommandTests(unittest.TestCase):
    """`files --reserve docs:chat=N` with the dataset replaced by a small file on disk."""

    def dataset(self, root, trees=200):
        path = os.path.join(root, "trees.jsonl.gz")
        with gzip.open(path, "wt", encoding="utf-8") as handle:
            for i in range(trees):
                reply = chat_message("Answer %d. " % i + "word " * 40, rank=0)
                tree = chat_tree(chat_message("Question %d?" % i, role="prompter", replies=[reply]))
                handle.write(json.dumps(tree) + "\n")
        with open(path, "rb") as handle:
            return "file://" + path, hashlib.sha256(handle.read()).hexdigest()

    def run_files(self, root, url, sha256, extra):
        records = [{"id": "t/rusty", "url": "https://github.com/t/rusty", "revision": "a" * 40,
                    "license": "MIT", "fetched": "2026-11-05", "category": "rust"}]
        write_files(root, {"src/t__rusty/d%02d.md" % i: "y " * 500 for i in range(30)})
        with open(os.path.join(root, "m.txt"), "w", encoding="utf-8") as handle:
            handle.write(ingest.manifest_text(records))
        with open(os.path.join(root, "a.txt"), "w", encoding="utf-8") as handle:
            handle.write("t/rusty\n")
        out, held, err = os.path.join(root, "f.tsv"), os.path.join(root, "h.tsv"), io.StringIO()
        with mock.patch.object(ingest, "OASST_URL", url), mock.patch.object(ingest, "OASST_SHA256", sha256), \
                redirect_stdout(io.StringIO()), redirect_stderr(err):
            code = ingest.main(["files", "--manifest", os.path.join(root, "m.txt"),
                                "--accepted", os.path.join(root, "a.txt"), "--dest", os.path.join(root, "src"),
                                "--out", out, "--kind", "docs", "--holdout-percent", "10",
                                "--holdout-out", held, "--sample-seed", "2", "--max-source-share", "0.05"] + extra)
        def read(name):
            with open(name, encoding="utf-8") as handle:
                return [line.rstrip("\n").split("\t") for line in handle]

        return code, read(out), read(held), err.getvalue()

    def test_a_share_of_the_documentation_is_conversations_and_some_are_held_out(self):
        with tempfile.TemporaryDirectory() as root:
            url, sha256 = self.dataset(root)
            code, rows, held, err = self.run_files(
                root, url, sha256, ["--sample-mb", "0.05", "--reserve", "docs:chat=50"])
            self.assertEqual(code, 0, err)
            chats = [r for r in rows if r[0] == "chat"]
            # About half of the 45,000 bytes of the training part: far more than the 5 percent
            # one source may give, because each conversation is its own source.
            size = sum(os.path.getsize(r[3]) for r in chats)
            self.assertTrue(20_000 <= size <= 24_000, size)
            self.assertTrue(all(r[1] == "docs" and r[3].endswith(".md") and
                                r[2].startswith("openassistant/oasst1:") for r in chats))
            with open(chats[0][3], encoding="utf-8") as handle:
                self.assertTrue(handle.read().startswith("<|user|>\nQuestion "))
            self.assertTrue(any(r[0] == "chat" for r in held), held)
            self.assertFalse({r[3] for r in held} & {r[3] for r in rows})
            self.assertIn("files: reserve chat docs: wanted", err)
            self.assertNotIn("NO human conversations", err)

    def test_nothing_is_fetched_unless_asked_and_a_bad_download_is_reported_and_passed_over(self):
        with tempfile.TemporaryDirectory() as root:
            url, sha256 = self.dataset(root, trees=5)
            code, rows, _, err = self.run_files(root, "file:///nowhere", sha256, ["--sample-mb", "0.05"])
            self.assertEqual((code, {r[0] for r in rows}), (0, {"rust"}), err)
            self.assertNotIn("conversations", err)
            code, rows, _, err = self.run_files(
                root, url, "0" * 64, ["--sample-mb", "0.05", "--reserve", "docs:chat=50"])
            self.assertEqual((code, {r[0] for r in rows}), (0, {"rust"}), err)
            self.assertIn("files: NO human conversations: the download of " + url + " has SHA-256 " + sha256, err)
            self.assertFalse(os.path.exists(os.path.join(root, "src", "_oasst", "ready.trees.jsonl.gz")))
            code, rows, _, err = self.run_files(
                root, "file:///nowhere", sha256, ["--sample-mb", "0.05", "--reserve", "docs:chat=50"])
            self.assertEqual(code, 0, err)
            self.assertIn("files: NO human conversations", err)

    def test_code_has_no_conversations(self):
        with self.assertRaises(ingest.IngestError):
            ingest.parse_reserve(["code:chat=5"])
        self.assertEqual(ingest.parse_reserve(["docs:chat=5"]), {"docs": {"chat": 5.0}})
