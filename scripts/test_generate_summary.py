#!/usr/bin/env python3
# ============================================================================
# NOTICE: Full documentation, design decisions, and fix history for this file
# live in docs/ci-and-workflows.md, section "test_generate_summary.py"
# ============================================================================
"""Self-tests for generate_summary.py. Standard library only.

Run with `python3 -m unittest discover -s scripts -p 'test_*.py'`.
"""
import io
import os
import re
import sys
import tempfile
import unittest
from contextlib import redirect_stderr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import generate_summary as gs  # noqa: E402

LOG = (
    "generate: preset smoke, 139072 parameters, vocabulary 600, room for 128 tokens\n"
    "generate: prompt of 6 tokens\n"
    "generate: sample 1: 60 new tokens (the limit of new tokens); first token after 0.00 s, "
    "then 20044 tokens/s; cache 65 KiB\n"
)


def fences(markdown):
    """The lines that are only backticks followed by an optional word."""
    return [line for line in markdown.splitlines() if re.fullmatch(r"`{3,}[a-z]*", line)]


class FenceTests(unittest.TestCase):
    def test_a_plain_text_gets_three_backticks(self):
        self.assertEqual(gs.fence_for("hello"), "```")
        self.assertEqual(gs.fence_for(""), "```")

    def test_the_fence_is_longer_than_any_run_in_the_text(self):
        self.assertEqual(gs.fence_for("a ` b"), "```")
        self.assertEqual(gs.fence_for("a `` b"), "```")
        self.assertEqual(gs.fence_for("a ``` b"), "````")
        self.assertEqual(gs.fence_for("x ```` y ` z"), "`````")

    def test_block_ends_with_one_newline_and_keeps_the_text(self):
        self.assertEqual(gs.block("a\nb"), "```text\na\nb\n```\n")
        self.assertEqual(gs.block("a\nb\n"), "```text\na\nb\n```\n")

    def test_text_with_a_fence_cannot_close_the_block(self):
        text = "before\n```\nnot code\n```\nafter\n"
        out = gs.block(text)
        lines = out.splitlines()
        self.assertEqual(lines[0], "````text")
        self.assertEqual(lines[-1], "````")
        self.assertEqual(len(fences(out)), 4)  # two of the text, two of the block (3 and 4 long)


class ModelLineTests(unittest.TestCase):
    def test_the_model_line_is_found_without_its_prefix(self):
        self.assertEqual(
            gs.model_line(LOG), "preset smoke, 139072 parameters, vocabulary 600, room for 128 tokens"
        )

    def test_no_model_line(self):
        self.assertIsNone(gs.model_line("generate: prompt of 6 tokens\n"))
        self.assertIsNone(gs.model_line(""))


class RenderTests(unittest.TestCase):
    def test_the_summary_has_the_run_the_model_the_settings_the_text_and_the_numbers(self):
        md = gs.render("fn main() {}\n", LOG, "42160346315", "temperature 0.8, seed 1")
        self.assertIn("## midman-ai Generate", md)
        self.assertIn("Train run 42160346315", md)
        self.assertIn("(preset smoke, 139072 parameters", md)
        self.assertIn("Settings: temperature 0.8, seed 1.", md)
        self.assertIn("### Text", md)
        self.assertIn("fn main() {}", md)
        self.assertIn("### Numbers", md)
        self.assertIn("then 20044 tokens/s", md)
        self.assertLess(md.index("### Text"), md.index("### Numbers"))

    def test_without_a_model_line_the_parentheses_are_left_out(self):
        md = gs.render("x", "generate: prompt of 6 tokens\n", "7", "s")
        self.assertIn("A model from Train run 7. Settings: s.", md)
        self.assertNotIn("()", md)

    def test_empty_text_says_so(self):
        for empty in ("", "  \n\n"):
            md = gs.render(empty, LOG, "7", "s")
            self.assertIn("The model wrote nothing.", md)
            self.assertNotIn("```text\n\n```", md.split("### Numbers")[0])

    def test_an_empty_log_says_so(self):
        md = gs.render("x", "", "7", "s")
        self.assertIn("(the example printed nothing)", md)

    def test_long_text_is_cut_and_says_so(self):
        md = gs.render("a" * (gs.MAX_TEXT_CHARS + 50), LOG, "7", "s")
        self.assertIn("Only the first 200,000 characters are shown", md)
        shown = re.search(r"^a+$", md, re.MULTILINE).group(0)
        self.assertEqual(len(shown), gs.MAX_TEXT_CHARS)
        exact = gs.render("a" * gs.MAX_TEXT_CHARS, LOG, "7", "s")
        self.assertNotIn("Only the first", exact)

    def test_backticks_in_the_text_do_not_break_the_blocks(self):
        md = gs.render("x\n```\ny\n", LOG, "7", "s")
        self.assertIn("````text", md)
        self.assertEqual(md.count("````text"), 1)


class MainTests(unittest.TestCase):
    def run_main(self, text, log):
        with tempfile.TemporaryDirectory() as tmp:
            paths = {}
            for name, content in (("text", text), ("log", log)):
                if content is not None:
                    paths[name] = os.path.join(tmp, name)
                    with open(paths[name], "wb") as handle:
                        handle.write(content)
                else:
                    paths[name] = os.path.join(tmp, "missing-" + name)
            out = os.path.join(tmp, "summary.md")
            with open(out, "w", encoding="utf-8") as handle:
                handle.write("earlier\n")
            err = io.StringIO()
            with redirect_stderr(err):
                status = gs.main(
                    ["--text", paths["text"], "--log", paths["log"], "--run-id", "9",
                     "--settings", "seed 1", "--out", out]
                )
            with open(out, encoding="utf-8") as handle:
                return status, handle.read(), err.getvalue()

    def test_it_appends_to_the_summary_file(self):
        status, summary, err = self.run_main(b"hello", LOG.encode())
        self.assertEqual((status, err), (0, ""))
        self.assertTrue(summary.startswith("earlier\n## midman-ai Generate"))
        self.assertIn("hello", summary)

    def test_bytes_that_are_not_utf8_are_replaced_not_fatal(self):
        status, summary, _ = self.run_main(b"ok \xff\xfe end", LOG.encode())
        self.assertEqual(status, 0)
        self.assertIn("ok \ufffd\ufffd end", summary)

    def test_a_missing_file_is_one_line_and_status_1_and_writes_nothing(self):
        for text, log in ((None, LOG.encode()), (b"x", None)):
            status, summary, err = self.run_main(text, log)
            self.assertEqual(status, 1)
            self.assertEqual(summary, "earlier\n")
            self.assertTrue(err.startswith("generate_summary: "), err)
            self.assertEqual(len(err.strip().splitlines()), 1)


if __name__ == "__main__":
    unittest.main()
