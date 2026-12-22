#!/usr/bin/env python3
# ============================================================================
# NOTICE: Full documentation, design decisions, and fix history for this file
# live in docs/ci-and-workflows.md, section "test_train_settings.py"
# ============================================================================
"""Self-tests for train_settings.py. Standard library only.

Run with `python3 -m unittest discover -s scripts -p 'test_*.py'`.
"""
import io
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

import chain  # noqa: E402
import train_settings as ts  # noqa: E402

ROOT = os.path.join(HERE, "..")
WORKFLOW = os.path.join(ROOT, ".github", "workflows", "train.yml")
LAUNCHER = os.path.join(ROOT, ".github", "workflows", "train-from-settings.yml")
SETTINGS = os.path.join(ROOT, "configs", "train-settings.txt")
MODELS = os.path.join(ROOT, "configs", "models")

GOOD = """# a comment

preset = mini
vocab = 4096
steps = 48000
fast_math = true
reserve = code:shell=10 code:own=5 docs:own=5
min_code_kb = 0
"""


def need(path):
    if not os.path.exists(path):
        raise unittest.SkipTest("%s is not next to the scripts" % os.path.basename(path))
    with open(path, encoding="utf-8") as handle:
        return handle.read()


def defaults():
    return ts.read_defaults(need(WORKFLOW))


def resolved(**changes):
    """Every input resolved from GOOD, with some values changed (as a dict of name to value)."""
    values = {name: value for name, value, _ in ts.resolve(ts.parse_file(GOOD), defaults())}
    values.update(changes)
    return values


def problems_of(**changes):
    return ts.check(resolved(**changes), defaults())[0]


class Repo(unittest.TestCase):
    """A scratch repository with the manifest, the workflow and a settings file."""

    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dir, True)
        os.makedirs(os.path.join(self.dir, "data"))
        os.makedirs(os.path.join(self.dir, "configs"))
        with open(os.path.join(self.dir, "data", "manifest.txt"), "w", encoding="utf-8") as handle:
            handle.write("x\n")
        shutil.copy(WORKFLOW, os.path.join(self.dir, "train.yml"))
        self.summary = os.path.join(self.dir, "summary.md")

    def write(self, text, name="configs/train-settings.txt"):
        with open(os.path.join(self.dir, name), "w", encoding="utf-8") as handle:
            handle.write(text)

    def run_main(self, *extra, env=None):
        argv = ["--file", "configs/train-settings.txt", "--workflow", os.path.join(self.dir, "train.yml"),
                "--root", self.dir, "--markdown", self.summary] + list(extra)
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            status = ts.main(argv, {"GITHUB_REPOSITORY": "MidManStudio/midman-ai", "GITHUB_REF_NAME": "main"} if env is None else env)
        return status, out.getvalue(), err.getvalue()

    def summary_text(self):
        with open(self.summary, encoding="utf-8") as handle:
            return handle.read()


class ParseTests(unittest.TestCase):
    def test_comments_blank_lines_and_spaces_are_skipped(self):
        values = ts.parse_file(GOOD)
        self.assertEqual(list(values), ["preset", "vocab", "steps", "fast_math", "reserve", "min_code_kb"])
        self.assertEqual(values["vocab"], "4096")

    def test_the_value_is_everything_after_the_first_equals_sign(self):
        self.assertEqual(ts.parse_file("reserve=code:shell=10 docs:own=5")["reserve"], "code:shell=10 docs:own=5")

    def test_a_hash_after_a_value_is_part_of_the_value(self):
        self.assertEqual(ts.parse_file("reserve = run #3")["reserve"], "run #3")

    def test_one_pair_of_matching_quotes_is_taken_off(self):
        self.assertEqual(ts.parse_file('preset = "mini"')["preset"], "mini")
        self.assertEqual(ts.parse_file("preset = 'mini'")["preset"], "mini")
        self.assertEqual(ts.parse_file("reserve = \"a'")["reserve"], "\"a'")
        self.assertEqual(ts.parse_file('reserve = "')["reserve"], '"')

    def test_an_empty_value_is_a_value(self):
        self.assertEqual(ts.parse_file("preset = mini\nreserve =")["reserve"], "")

    def test_an_unknown_name_is_named_with_a_suggestion(self):
        with self.assertRaises(ts.SettingsError) as raised:
            ts.parse_file("presets = mini")
        self.assertIn("line 1", str(raised.exception))
        self.assertIn("`presets`", str(raised.exception))
        self.assertIn("did you mean `preset`", str(raised.exception))

    def test_a_name_in_capitals_is_unknown(self):
        with self.assertRaises(ts.SettingsError) as raised:
            ts.parse_file("PRESET = mini")
        self.assertIn("did you mean `preset`", str(raised.exception))

    def test_a_line_without_an_equals_sign_is_an_error(self):
        with self.assertRaises(ts.SettingsError) as raised:
            ts.parse_file("preset mini")
        self.assertIn("has no `=`", str(raised.exception))

    def test_a_name_set_twice_names_both_lines(self):
        with self.assertRaises(ts.SettingsError) as raised:
            ts.parse_file("preset = mini\n\nvocab = 1\npreset = tiny")
        self.assertIn("line 4", str(raised.exception))
        self.assertIn("first on line 1", str(raised.exception))

    def test_all_the_mistakes_are_listed_together(self):
        with self.assertRaises(ts.SettingsError) as raised:
            ts.parse_file("a = 1\npreset mini\npreset = x\npreset = y")
        self.assertEqual(len(raised.exception.problems), 3)

    def test_a_file_that_sets_nothing_is_refused(self):
        for text in ("", "# only a comment\n\n"):
            with self.assertRaises(ts.SettingsError) as raised:
                ts.parse_file(text)
            self.assertIn("sets nothing", str(raised.exception))


class DefaultsTests(unittest.TestCase):
    def test_the_defaults_cover_exactly_the_inputs_of_chain(self):
        self.assertEqual(list(defaults()), list(chain.INPUTS))

    def test_values_options_and_empty_defaults_are_read(self):
        found = defaults()
        self.assertEqual(found["preset"], ("tiny", ()))
        self.assertEqual(found["vocab"], ("4096", ()))
        self.assertEqual(found["max_lr"], ("2e-3", ()))
        self.assertEqual(found["manifest"], ("data/manifest.txt", ()))
        self.assertEqual(found["fast_math"], ("false", ("false", "true")))
        self.assertEqual(found["reserve"], ("", ()))
        self.assertEqual(found["resume_run_id"], ("", ()))
        self.assertEqual(found["anneal_steps"], ("0", ()))

    def test_a_workflow_without_inputs_is_refused(self):
        with self.assertRaises(ts.SettingsError):
            ts.read_defaults("on:\n  workflow_dispatch:\n")

    def test_an_input_the_script_does_not_know_is_refused(self):
        text = need(WORKFLOW).replace("      seed:\n", "      seeds:\n", 1)
        with self.assertRaises(ts.SettingsError) as raised:
            ts.read_defaults(text)
        self.assertIn("extra: seeds", str(raised.exception))
        self.assertIn("missing: seed;", str(raised.exception))

    def test_the_presets_are_the_files_of_configs_models(self):
        if not os.path.isdir(MODELS):
            self.skipTest("configs/models is not next to the scripts")
        stems = {name[:-5] for name in os.listdir(MODELS) if name.endswith(".toml")}
        self.assertEqual(stems, set(ts.PRESETS))


class CheckTests(unittest.TestCase):
    def test_the_good_file_has_no_problems_and_no_warnings(self):
        self.assertEqual(ts.check(resolved(), defaults()), ([], []))

    def test_whole_numbers_must_be_ascii_digits(self):
        for bad in ("", "12x", "-1", "1.5", "\u0663", " ", "1e3"):
            self.assertTrue(problems_of(steps=bad), bad)
        self.assertEqual(problems_of(steps="7"), [])

    def test_the_lower_limits_of_whole_numbers(self):
        self.assertTrue(problems_of(steps="0"))
        self.assertTrue(problems_of(minutes="0"))
        self.assertTrue(problems_of(batch="0"))
        self.assertTrue(problems_of(eval_batches="0"))
        self.assertEqual(problems_of(seed="0"), [])
        self.assertEqual(problems_of(threads="0"), [])
        self.assertEqual(problems_of(min_code_kb="0"), [])
        self.assertEqual(problems_of(code_mb="0"), [])

    def test_holdout_percent_is_1_to_50(self):
        self.assertTrue(problems_of(holdout_percent="0"))
        self.assertTrue(problems_of(holdout_percent="51"))
        self.assertEqual(problems_of(holdout_percent="1"), [])
        self.assertEqual(problems_of(holdout_percent="50"), [])

    def test_auto_continue_is_0_to_the_chain_limit(self):
        self.assertEqual(problems_of(auto_continue="0"), [])
        self.assertEqual(problems_of(auto_continue=str(chain.MAX_CHAIN)), [])
        self.assertTrue(problems_of(auto_continue=str(chain.MAX_CHAIN + 1)))

    def test_the_learning_rate_is_a_positive_plain_number(self):
        for good in ("2e-3", "0.002", "1E-4", ".5", "3"):
            self.assertEqual(problems_of(max_lr=good), [], good)
        for bad in ("0", "0.0", "-1e-3", "inf", "nan", "1_0", "2e", "abc", ""):
            self.assertTrue(problems_of(max_lr=bad), bad)

    def test_the_source_share_is_above_0_and_at_most_1(self):
        self.assertEqual(problems_of(max_source_share="1"), [])
        self.assertEqual(problems_of(max_source_share="0.05"), [])
        self.assertTrue(problems_of(max_source_share="0"))
        self.assertTrue(problems_of(max_source_share="1.01"))

    def test_the_fim_rate_is_0_to_1_and_zero_is_spelled_zero(self):
        self.assertEqual(problems_of(fim_rate="0"), [])
        self.assertEqual(problems_of(fim_rate="1"), [])
        self.assertEqual(problems_of(fim_rate="0.5"), [])
        self.assertTrue(problems_of(fim_rate="1.1"))
        self.assertTrue(problems_of(fim_rate="-0.1"))
        found = problems_of(fim_rate="0.0")
        self.assertEqual(len(found), 1)
        self.assertIn("write 0 exactly", found[0])

    def test_choices_must_be_true_or_false(self):
        for name in ("fast_math", "quality_filter", "near_dup"):
            self.assertEqual(problems_of(**{name: "true"}), [])
            self.assertEqual(problems_of(**{name: "false"}), [])
            for bad in ("yes", "True", "1", ""):
                self.assertTrue(problems_of(**{name: bad}), (name, bad))

    def test_the_preset_must_be_known(self):
        for preset in ts.PRESETS:
            self.assertEqual(problems_of(preset=preset), [], preset)
        found = problems_of(preset="giant")
        self.assertEqual(len(found), 1)
        self.assertIn("giant", found[0])

    def test_the_manifest_must_be_a_path_inside_the_repository(self):
        for bad in ("", "/etc/passwd", "../x.txt", "data/../../x", "a b.txt", "data\\..\\x"):
            self.assertTrue(problems_of(manifest=bad), repr(bad))
        self.assertEqual(problems_of(manifest="data/manifest.txt"), [])

    def test_the_manifest_must_exist_when_a_root_is_given(self):
        with tempfile.TemporaryDirectory() as root:
            self.assertTrue(ts.check(resolved(), defaults(), root)[0])
            os.makedirs(os.path.join(root, "data"))
            with open(os.path.join(root, "data", "manifest.txt"), "w", encoding="utf-8") as handle:
                handle.write("x")
            self.assertEqual(ts.check(resolved(), defaults(), root)[0], [])

    def test_the_reserve_follows_the_rules_of_ingest(self):
        self.assertEqual(problems_of(reserve=""), [])
        self.assertEqual(problems_of(reserve="code:shell=10 docs:own=5"), [])
        self.assertTrue(problems_of(reserve="code:shell=60 code:own=50"))
        self.assertTrue(problems_of(reserve="code:nothing=5"))
        self.assertTrue(problems_of(reserve="shell=10"))
        self.assertTrue(problems_of(reserve="code:shell=10 code:shell=5"))

    def test_the_in_house_corpus_is_a_code_share_of_at_most_ninety_percent(self):
        self.assertEqual(problems_of(reserve="code:synth=50 code:shell=5 code:own=5 docs:own=5"), [])
        self.assertEqual(problems_of(reserve="code:synth=0"), [])
        self.assertEqual(problems_of(reserve="code:synth=90"), [])
        self.assertEqual(len(problems_of(reserve="code:synth=91")), 1)
        self.assertEqual(len(problems_of(reserve="code:synth=100")), 1)
        self.assertEqual(len(problems_of(reserve="docs:synth=10")), 1)
        self.assertEqual(len(problems_of(reserve="code:synth=x")), 1)
        self.assertEqual(len(problems_of(reserve="code:synth=")), 1)
        self.assertEqual(len(problems_of(reserve="code:synth=-5")), 1)
        self.assertEqual(len(problems_of(reserve="code:synth=10 code:synth=20")), 1)
        # The other words are still checked, whatever the share of the in-house corpus is.
        self.assertTrue(problems_of(reserve="code:synth=50 code:nothing=5"))
        self.assertTrue(problems_of(reserve="code:synth=50 code:shell=60 code:own=50"))
        # The in-house share does not count against the sample's own reserves.
        self.assertEqual(problems_of(reserve="code:synth=90 code:shell=60 code:own=40"), [])

    def test_the_share_of_requests_is_from_0_to_100(self):
        self.assertEqual(problems_of(request_percent="0"), [])
        self.assertEqual(problems_of(request_percent="100"), [])
        for wrong in ("101", "-1", "x", ""):
            self.assertTrue(problems_of(request_percent=wrong), wrong)

    def test_the_resume_id_is_a_run_id_and_not_a_run_number(self):
        self.assertEqual(problems_of(resume_run_id=""), [])
        self.assertEqual(problems_of(resume_run_id="45737836181"), [])
        self.assertEqual(problems_of(resume_run_id="123456789"), [])
        self.assertTrue(problems_of(resume_run_id="12345678"))
        self.assertTrue(problems_of(resume_run_id="#14"))
        self.assertTrue(problems_of(resume_run_id="latest"))
        self.assertTrue(problems_of(resume_run_id="45737836181x"))
        self.assertTrue(problems_of(resume_run_id="abcdefghij"))
        self.assertTrue(problems_of(resume_run_id="\u0661\u0662\u0663\u0664\u0665\u0666\u0667\u0668\u0669"))

    def test_a_decay_needs_a_run_to_finish(self):
        self.assertEqual(problems_of(anneal_steps="0"), [])
        self.assertEqual(problems_of(anneal_steps="3000", resume_run_id="45737836181"), [])
        found = problems_of(anneal_steps="3000")
        self.assertEqual(len(found), 1)
        self.assertIn("resume_run_id is empty", found[0])
        # A value that is not a number is one mistake, not two.
        for bad in ("x", "-1", "1.5", ""):
            found = problems_of(anneal_steps=bad, resume_run_id="45737836181")
            self.assertEqual(len(found), 1, bad)
            self.assertIn("anneal_steps", found[0])

    def test_more_than_300_minutes_is_a_warning_not_a_problem(self):
        problems, warnings = ts.check(resolved(minutes="300"), defaults())
        self.assertEqual((problems, warnings), ([], []))
        problems, warnings = ts.check(resolved(minutes="301"), defaults())
        self.assertEqual(problems, [])
        self.assertEqual(len(warnings), 1)
        self.assertIn("301", warnings[0])

    def test_every_mistake_is_reported_not_only_the_first(self):
        found = problems_of(steps="x", preset="giant", fast_math="maybe", holdout_percent="99")
        self.assertEqual(len(found), 4)


class ResolveTests(unittest.TestCase):
    def test_every_input_is_there_in_the_order_of_the_workflow(self):
        rows = ts.resolve(ts.parse_file(GOOD), defaults())
        self.assertEqual([name for name, _, _ in rows], list(chain.INPUTS))

    def test_the_source_of_each_value(self):
        rows = {name: (value, source) for name, value, source in ts.resolve(ts.parse_file(GOOD), defaults())}
        self.assertEqual(rows["preset"], ("mini", "file"))
        self.assertEqual(rows["seed"], ("1", "default"))
        self.assertEqual(rows["manifest"], ("data/manifest.txt", "default"))

    def test_the_launcher_replaces_the_resume_id_of_the_file(self):
        values = ts.parse_file(GOOD + "resume_run_id = 111111111\n")
        rows = {name: (value, source) for name, value, source in ts.resolve(values, defaults(), "222222222")}
        self.assertEqual(rows["resume_run_id"], ("222222222", "launcher"))
        rows = {name: (value, source) for name, value, source in ts.resolve(values, defaults())}
        self.assertEqual(rows["resume_run_id"], ("111111111", "file"))

    def test_the_options_pass_every_input_as_name_equals_value(self):
        rows = ts.resolve(ts.parse_file(GOOD), defaults())
        found = ts.options(rows)
        self.assertEqual(len(found), 2 * len(chain.INPUTS))
        self.assertEqual(found[0::2], ["-f"] * len(chain.INPUTS))
        pairs = [item.split("=", 1) for item in found[1::2]]
        self.assertEqual([name for name, _ in pairs], list(chain.INPUTS))
        self.assertIn(["reserve", "code:shell=10 code:own=5 docs:own=5"], pairs)
        self.assertIn(["resume_run_id", ""], pairs)

    def test_the_planned_tokens(self):
        self.assertEqual(ts.planned_tokens({"steps": "48000", "batch": "8", "seq": "256"}), 98304000)
        self.assertIsNone(ts.planned_tokens({"steps": "x", "batch": "8", "seq": "256"}))

    def test_the_table_has_a_line_for_every_input(self):
        lines = ts.table(ts.resolve(ts.parse_file(GOOD), defaults()))
        self.assertEqual(len(lines), len(chain.INPUTS))
        self.assertTrue(any(line.endswith("(file)") and line.startswith("preset") for line in lines))


class MainTests(Repo):
    def test_a_check_starts_nothing_and_shows_the_command(self):
        self.write(GOOD)
        with mock.patch("chain.start") as start:
            status, out, err = self.run_main()
        self.assertEqual((status, err), (0, ""))
        start.assert_not_called()
        self.assertIn("preset", out)
        self.assertIn("checked, nothing started", out)
        self.assertIn("gh workflow run train.yml --repo MidManStudio/midman-ai --ref main", out)
        self.assertIn("Checked only", self.summary_text())

    def test_dispatch_starts_one_run_with_every_input(self):
        self.write(GOOD)
        with mock.patch("chain.start") as start:
            status, out, err = self.run_main("--dispatch")
        self.assertEqual((status, err), (0, ""))
        start.assert_called_once()
        argv = start.call_args[0][0]
        self.assertEqual(argv[:8], ["gh", "workflow", "run", "train.yml", "--repo", "MidManStudio/midman-ai", "--ref", "main"])
        self.assertEqual(argv[8:], ts.options(ts.resolve(ts.parse_file(GOOD), defaults())))
        self.assertIn("-f", argv)
        self.assertIn("preset=mini", argv)
        self.assertIn("started Train", out)
        text = self.summary_text()
        self.assertIn("Started Train on `main`", text)
        self.assertIn("https://github.com/MidManStudio/midman-ai/actions/workflows/train.yml", text)

    def test_the_server_address_comes_from_the_environment(self):
        self.write(GOOD)
        env = {"GITHUB_REPOSITORY": "a/b", "GITHUB_REF_NAME": "dev", "GITHUB_SERVER_URL": "https://example.test"}
        with mock.patch("chain.start"):
            status, out, _ = self.run_main("--dispatch", env=env)
        self.assertEqual(status, 0)
        self.assertIn("https://example.test/a/b/actions/workflows/train.yml", out)

    def test_a_decay_is_passed_with_the_resume_id_of_the_launcher(self):
        self.write(GOOD + "anneal_steps = 3000\n")
        with mock.patch("chain.start") as start:
            status, _, err = self.run_main("--dispatch", "--resume-run-id", "45737836181")
        self.assertEqual((status, err), (0, ""))
        argv = start.call_args[0][0]
        self.assertIn("anneal_steps=3000", argv)
        self.assertIn("resume_run_id=45737836181", argv)
        # Without a run to finish nothing is started.
        with mock.patch("chain.start") as start:
            status, _, err = self.run_main("--dispatch")
        self.assertEqual(status, 1)
        start.assert_not_called()
        self.assertIn("resume_run_id is empty", err)

    def test_the_resume_id_of_the_launcher_is_passed(self):
        self.write(GOOD)
        with mock.patch("chain.start") as start:
            status, _, _ = self.run_main("--dispatch", "--resume-run-id", "45737836181")
        self.assertEqual(status, 0)
        self.assertIn("resume_run_id=45737836181", start.call_args[0][0])

    def test_a_bad_value_starts_nothing_and_every_mistake_is_in_the_summary(self):
        self.write(GOOD + "holdout_percent = 99\nfim_rate = 0.0\n")
        with mock.patch("chain.start") as start:
            status, out, err = self.run_main("--dispatch")
        self.assertEqual(status, 1)
        start.assert_not_called()
        self.assertIn("train_settings:", err)
        self.assertIn("holdout_percent", err)
        self.assertEqual(out, "")
        text = self.summary_text()
        self.assertIn("Nothing was started", text)
        self.assertIn("holdout_percent is 99", text)
        self.assertIn("write 0 exactly", text)
        self.assertIn("| preset | `mini` | file |", text)

    def test_a_mistake_of_the_file_itself_is_in_the_summary(self):
        self.write("presets = mini\n")
        with mock.patch("chain.start") as start:
            status, _, err = self.run_main("--dispatch")
        self.assertEqual(status, 1)
        start.assert_not_called()
        self.assertIn("did you mean `preset`", err)
        self.assertIn("did you mean `preset`", self.summary_text())

    def test_a_missing_file_is_an_error(self):
        status, _, err = self.run_main()
        self.assertEqual(status, 1)
        self.assertIn("cannot read the settings file", err)

    def test_a_file_outside_the_repository_is_refused(self):
        outside = tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False)
        self.addCleanup(os.unlink, outside.name)
        outside.write(GOOD)
        outside.close()
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            status = ts.main(["--file", outside.name, "--workflow", os.path.join(self.dir, "train.yml"), "--root", self.dir], {})
        self.assertEqual(status, 1)
        self.assertIn("outside the repository", err.getvalue())

    def test_a_path_that_climbs_out_of_the_repository_is_refused(self):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            status = ts.main(["--file", "../escape.txt", "--workflow", os.path.join(self.dir, "train.yml"), "--root", self.dir], {})
        self.assertEqual(status, 1)
        self.assertIn("outside the repository", err.getvalue())

    def test_a_missing_workflow_is_an_error(self):
        self.write(GOOD)
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            status = ts.main(["--file", "configs/train-settings.txt", "--workflow", os.path.join(self.dir, "none.yml"), "--root", self.dir], {})
        self.assertEqual(status, 1)
        self.assertIn("cannot read the workflow", err.getvalue())

    def test_dispatch_needs_a_repository_and_a_branch(self):
        self.write(GOOD)
        with mock.patch("chain.start") as start:
            status, _, err = self.run_main("--dispatch", env={})
        self.assertEqual(status, 1)
        start.assert_not_called()
        self.assertIn("repository and the branch", err)

    def test_a_check_without_a_repository_still_works(self):
        self.write(GOOD)
        status, out, _ = self.run_main(env={})
        self.assertEqual(status, 0)
        self.assertIn("OWNER/NAME", out)

    def test_a_failed_start_is_an_error_with_the_message_of_gh(self):
        self.write(GOOD)
        failed = subprocess.CompletedProcess([], 1, stdout="", stderr="HTTP 403: Resource not accessible")
        with mock.patch("chain.subprocess.run", return_value=failed) as run, mock.patch("chain.time.sleep"):
            status, _, err = self.run_main("--dispatch")
        self.assertEqual(status, 1)
        self.assertEqual(run.call_count, chain.TRIES)
        self.assertIn("Resource not accessible", err)
        self.assertIn("Nothing was started", self.summary_text())

    def test_a_start_that_works_the_second_time_is_a_success(self):
        self.write(GOOD)
        failed = subprocess.CompletedProcess([], 1, stdout="", stderr="try later")
        worked = subprocess.CompletedProcess([], 0, stdout="", stderr="")
        with mock.patch("chain.subprocess.run", side_effect=[failed, worked]) as run, mock.patch("chain.time.sleep"):
            status, _, _ = self.run_main("--dispatch")
        self.assertEqual(status, 0)
        self.assertEqual(run.call_count, 2)

    def test_the_summary_escapes_a_pipe_and_shows_an_empty_value(self):
        self.write(GOOD.replace("min_code_kb = 0", "min_code_kb = a | b"))
        self.run_main()
        text = self.summary_text()
        self.assertIn("`a \\| b`", text)
        self.assertIn("| resume_run_id | (empty) | default |", text)
        self.assertIn("98,304,000 tokens", text)

    def test_the_summary_shows_a_warning(self):
        self.write(GOOD + "minutes = 340\n")
        status, out, _ = self.run_main()
        self.assertEqual(status, 0)
        self.assertIn("warning: minutes is 340", out)
        self.assertIn("Warning: minutes is 340", self.summary_text())

    def test_without_markdown_nothing_is_written(self):
        self.write(GOOD)
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            status = ts.main(["--file", "configs/train-settings.txt", "--workflow", os.path.join(self.dir, "train.yml"),
                              "--root", self.dir], {})
        self.assertEqual(status, 0)
        self.assertFalse(os.path.exists(self.summary))

    def test_a_summary_that_cannot_be_written_is_an_error(self):
        self.write(GOOD)
        status, _, err = self.run_main("--markdown", os.path.join(self.dir, "nodir", "s.md"))
        self.assertEqual(status, 1)
        self.assertIn("cannot write the summary", err)

    def test_the_script_runs_as_a_program(self):
        self.write(GOOD)
        done = subprocess.run(
            [sys.executable, os.path.join(HERE, "train_settings.py"), "--file", "configs/train-settings.txt",
             "--workflow", os.path.join(self.dir, "train.yml"), "--root", self.dir],
            capture_output=True, text=True, check=False, cwd=self.dir)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("checked, nothing started", done.stdout)
        done = subprocess.run([sys.executable, os.path.join(HERE, "train_settings.py")], capture_output=True, text=True, check=False)
        self.assertEqual(done.returncode, 2)


class RepositoryFilesTests(unittest.TestCase):
    """The files of the repository that the script and the launcher depend on."""

    def test_the_settings_file_of_the_repository_passes_the_check(self):
        text = need(SETTINGS)
        values = ts.parse_file(text)
        rows = ts.resolve(values, defaults())
        problems, _ = ts.check({name: value for name, value, _ in rows}, defaults(), ROOT)
        self.assertEqual(problems, [])

    def test_the_settings_file_names_every_input_set_or_commented(self):
        text = need(SETTINGS)
        names = set()
        for line in text.splitlines():
            found = re.match(r"^#? ?([a-z_]+) =", line)
            if found:
                names.add(found.group(1))
        for name in chain.INPUTS:
            self.assertIn(name, names, "configs/train-settings.txt does not mention `%s`" % name)

    def test_the_commented_defaults_are_the_defaults_of_the_workflow(self):
        text = need(SETTINGS)
        found = defaults()
        for line in text.splitlines():
            match = re.match(r"^# ([a-z_]+) = ?(.*)$", line)
            if match and match.group(1) in found and not line.startswith("# - "):
                self.assertEqual(match.group(2), found[match.group(1)][0], match.group(1))

    def test_the_launcher_passes_the_inputs_as_environment_variables_only(self):
        text = need(LAUNCHER)
        for number, line in enumerate(text.splitlines(), 1):
            if "${{ inputs." in line or "${{ github." in line:
                if line.lstrip().startswith("#"):
                    continue
                self.assertRegex(line, r"^      [A-Z_]+: \$\{\{ (inputs\.[a-z_]+|github\.token) \}\}$", "line %d" % number)

    def test_the_launcher_can_start_a_workflow_and_checks_out_without_credentials(self):
        text = need(LAUNCHER)
        self.assertIn("actions: write", text)
        self.assertIn("persist-credentials: false", text)
        self.assertIn("scripts/train_settings.py", text)
        self.assertIn("default: configs/train-settings.txt", text)
        self.assertEqual(len(re.findall(r"^      [a-z_]+:$", text, re.M)), 3)


if __name__ == "__main__":
    unittest.main()
