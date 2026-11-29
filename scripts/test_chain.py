#!/usr/bin/env python3
# ============================================================================
# NOTICE: Full documentation, design decisions, and fix history for this file
# live in docs/ci-and-workflows.md, section "test_chain.py"
# ============================================================================
"""Self-tests for chain.py. Standard library only.

Run with `python3 -m unittest discover -s scripts -p 'test_*.py'`.
"""
import io
import os
import re
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import chain  # noqa: E402

FIXTURES = os.path.join(HERE, "fixtures")
WORKFLOW = os.path.join(HERE, "..", ".github", "workflows", "train.yml")

# What `train` wrote for Train run 11 (2026-11-05): the Base preset, stopped on its time budget
# at step 81 of 2000 after 165,888 tokens. The format is the real one of summary.txt.
STOPPED = "steps 81\ntotal_steps 2000\ntokens 165888\nfinished false\n"
# A run that stopped before its first step, written by hand in the same format.
NO_STEP = "steps 0\ntotal_steps 2000\ntokens 0\nfinished false\n"


def settings(**changes):
    """The environment of a job: every input of the workflow, under its name in capitals."""
    env = {
        "BASELINE_NOTE": "long run, 1 of 4", "MANIFEST": "data/manifest.txt", "PRESET": "tiny",
        "VOCAB": "4096", "MINUTES": "300", "STEPS": "2000", "BATCH": "8", "SEQ": "256",
        "MAX_LR": "2e-3", "SEED": "1", "CODE_MB": "200", "DOCS_MB": "30",
        "MAX_SOURCE_SHARE": "0.05", "HOLDOUT_PERCENT": "5", "EVAL_BATCHES": "64", "THREADS": "0",
        "FAST_MATH": "true", "FIM_RATE": "0", "QUALITY_FILTER": "true", "NEAR_DUP": "true",
        "MIN_CODE_KB": "100", "RESERVE": "code:shell=10 code:own=5 docs:own=5", "AUTO_CONTINUE": "3",
        "RESUME_RUN_ID": "41179163062", "ANNEAL_STEPS": "3000",
        # Not settings; the job has them and the script must not read them as inputs.
        "GITHUB_REPOSITORY": "MidManStudio/midman-ai", "GITHUB_REF_NAME": "main",
    }
    env.update(changes)
    return env


def read_summary(text):
    import train_summary

    return train_summary.parse_summary(text)


def options_of(argv_tail):
    """`-f a=b -f c=d` as a list of (name, value)."""
    assert len(argv_tail) % 2 == 0
    pairs = []
    for flag, item in zip(argv_tail[0::2], argv_tail[1::2]):
        assert flag == "-f", flag
        name, _sep, value = item.partition("=")
        pairs.append((name, value))
    return pairs


class PlanTests(unittest.TestCase):
    def test_a_run_that_stopped_starts_the_next_one_with_the_same_settings(self):
        result = chain.plan(settings(), read_summary(STOPPED), "42009734159")
        self.assertEqual(result[0], "start")
        pairs = options_of(result[2])
        self.assertEqual([name for name, _v in pairs], list(chain.INPUTS))
        got = dict(pairs)
        env = settings()
        for name in chain.INPUTS:
            if name in ("resume_run_id", "auto_continue"):
                continue
            self.assertEqual(got[name], env[name.upper()], name)
        # It resumes this run (not the one this run itself resumed), with one link fewer.
        self.assertEqual(got["resume_run_id"], "42009734159")
        self.assertEqual(got["auto_continue"], "2")
        # A decay is continued with the same number of steps, so that the state's decay and the
        # run's agree (the state refuses another number).
        self.assertEqual(got["anneal_steps"], "3000")
        self.assertIn("step 81 of 2000", result[1])
        self.assertIn("resumes run 42009734159", result[1])
        self.assertIn("2 more", result[1])

    def test_the_last_link_starts_a_run_that_starts_none(self):
        result = chain.plan(settings(AUTO_CONTINUE="1"), read_summary(STOPPED), "7")
        self.assertEqual(dict(options_of(result[2]))["auto_continue"], "0")
        self.assertIn("0 more", result[1])

    def test_nothing_is_started_when_it_is_off_or_the_run_finished(self):
        for value in ("0", "00", " 0 "):
            result = chain.plan(settings(AUTO_CONTINUE=value), read_summary(STOPPED), "7")
            self.assertEqual(result[0], "off", value)
        env = settings()
        del env["AUTO_CONTINUE"]
        self.assertEqual(chain.plan(env, read_summary(STOPPED), "7")[0], "off")
        with open(os.path.join(FIXTURES, "train-run-summary.txt"), encoding="utf-8") as handle:
            done = read_summary(handle.read())
        result = chain.plan(settings(), done, "7")
        self.assertEqual(result[0], "finished")
        self.assertIn("finished at step 100 of 100", result[1])
        # Off wins over everything else, even a setting that is missing.
        self.assertEqual(chain.plan({"AUTO_CONTINUE": "0"}, read_summary(NO_STEP), "7")[0], "off")

    def test_a_bad_count_is_an_error(self):
        for value in ("abc", "-1", "1.5", "", "21", "100", "\u0662", "1e1", "0x2"):
            with self.assertRaises(chain.ChainError, msg=value):
                chain.plan(settings(AUTO_CONTINUE=value), read_summary(STOPPED), "7")
        # The most a chain may have is allowed.
        chain.plan(settings(AUTO_CONTINUE="20"), read_summary(STOPPED), "7")

    def test_a_missing_setting_is_named(self):
        for name in chain.INPUTS:
            if name in ("resume_run_id", "auto_continue"):
                continue
            env = settings()
            del env[name.upper()]
            with self.assertRaises(chain.ChainError, msg=name) as caught:
                chain.plan(env, read_summary(STOPPED), "7")
            self.assertIn(name.upper(), str(caught.exception))

    def test_a_run_that_did_no_step_is_not_continued(self):
        with self.assertRaises(chain.ChainError) as caught:
            chain.plan(settings(), read_summary(NO_STEP), "7")
        self.assertIn("step 0", str(caught.exception))
        # One step is enough.
        chain.plan(settings(), read_summary("steps 1\ntotal_steps 5\ntokens 2048\nfinished false\n"), "7")

    def test_values_are_passed_as_they_are(self):
        env = settings(BASELINE_NOTE="a note; with 'quotes' and \"more\" = signs\nand a line", FIM_RATE="")
        pairs = dict(options_of(chain.plan(env, read_summary(STOPPED), "7")[2]))
        self.assertEqual(pairs["baseline_note"], env["BASELINE_NOTE"])
        self.assertEqual(pairs["fim_rate"], "")

    def test_the_command_line(self):
        argv = chain.command("train.yml", "MidManStudio/midman-ai", "main", ["-f", "a=1"])
        self.assertEqual(argv, ["gh", "workflow", "run", "train.yml", "--repo", "MidManStudio/midman-ai",
                                "--ref", "main", "-f", "a=1"])


class StartTests(unittest.TestCase):
    def done(self, code, out="", err=""):
        return mock.Mock(returncode=code, stdout=out, stderr=err)

    def test_it_runs_the_command_once_when_it_works(self):
        with mock.patch.object(chain.subprocess, "run", return_value=self.done(0)) as run, \
                mock.patch.object(chain.time, "sleep") as sleep:
            chain.start(["gh", "x"])
        self.assertEqual(run.call_count, 1)
        self.assertEqual(run.call_args.args[0], ["gh", "x"])
        self.assertEqual(sleep.call_count, 0)

    def test_it_tries_again_and_gives_up_with_the_message(self):
        with mock.patch.object(chain.subprocess, "run", return_value=self.done(1, "", "HTTP 502 bad gateway\n")) as run, \
                mock.patch.object(chain.time, "sleep") as sleep:
            with self.assertRaises(chain.ChainError) as caught:
                chain.start(["gh", "x"])
        self.assertEqual(run.call_count, chain.TRIES)
        self.assertEqual(sleep.call_count, chain.TRIES - 1)
        sleep.assert_called_with(chain.PAUSE)
        # A pause of a few seconds at least: a second try at once meets the same error.
        self.assertGreaterEqual(chain.PAUSE, 5)
        self.assertIn("HTTP 502 bad gateway", str(caught.exception))
        self.assertIn("3 tries", str(caught.exception))

    def test_a_second_try_that_works_is_enough(self):
        answers = [self.done(1, "", "HTTP 500"), self.done(0)]
        with mock.patch.object(chain.subprocess, "run", side_effect=answers) as run, \
                mock.patch.object(chain.time, "sleep"):
            chain.start(["gh", "x"])
        self.assertEqual(run.call_count, 2)

    def test_the_error_stream_comes_before_the_output(self):
        with mock.patch.object(chain.subprocess, "run", return_value=self.done(1, "the output", "the error")), \
                mock.patch.object(chain.time, "sleep"):
            with self.assertRaises(chain.ChainError) as caught:
                chain.start(["gh"])
        self.assertIn("the error", str(caught.exception))
        self.assertNotIn("the output", str(caught.exception))

    def test_the_message_falls_back_to_the_output_and_the_status(self):
        with mock.patch.object(chain.subprocess, "run", return_value=self.done(1, "only stdout", "")), \
                mock.patch.object(chain.time, "sleep"):
            with self.assertRaises(chain.ChainError) as caught:
                chain.start(["gh"])
        self.assertIn("only stdout", str(caught.exception))
        with mock.patch.object(chain.subprocess, "run", return_value=self.done(4, "", "")), \
                mock.patch.object(chain.time, "sleep"):
            with self.assertRaises(chain.ChainError) as caught:
                chain.start(["gh"])
        self.assertIn("status 4", str(caught.exception))

    def test_a_missing_program_is_an_error_at_once(self):
        with mock.patch.object(chain.subprocess, "run", side_effect=FileNotFoundError("gh")) as run, \
                mock.patch.object(chain.time, "sleep") as sleep:
            with self.assertRaises(chain.ChainError) as caught:
                chain.start(["gh"])
        self.assertEqual(run.call_count, 1)
        self.assertEqual(sleep.call_count, 0)
        self.assertIn("GitHub CLI", str(caught.exception))


class CommandTests(unittest.TestCase):
    def run_main(self, root, summary, env, extra=()):
        run_dir = os.path.join(root, "run-out")
        os.makedirs(run_dir, exist_ok=True)
        if summary is not None:
            with open(os.path.join(run_dir, "summary.txt"), "w", encoding="utf-8") as handle:
                handle.write(summary)
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = chain.main(["--run-dir", run_dir, "--run-id", "42009734159"] + list(extra), env=env)
        return code, out.getvalue(), err.getvalue()

    def test_it_starts_the_next_run_and_says_so_in_the_summary(self):
        with tempfile.TemporaryDirectory() as root:
            note = os.path.join(root, "summary.md")
            with open(note, "w", encoding="utf-8") as handle:
                handle.write("before\n")
            with mock.patch.object(chain.subprocess, "run", return_value=mock.Mock(returncode=0, stdout="", stderr="")) as run:
                code, out, err = self.run_main(root, STOPPED, settings(), ["--markdown", note])
            self.assertEqual((code, err), (0, ""), err)
            self.assertEqual(run.call_count, 1)
            argv = run.call_args.args[0]
            self.assertEqual(argv[:8], ["gh", "workflow", "run", "train.yml", "--repo", "MidManStudio/midman-ai",
                                        "--ref", "main"])
            self.assertIn("resume_run_id=42009734159", argv)
            self.assertIn("auto_continue=2", argv)
            self.assertIn("step 81 of 2000", out)
            with open(note, encoding="utf-8") as handle:
                text = handle.read()
            self.assertTrue(text.startswith("before\n### Auto-continue\n\nThis run stopped on the time budget at step 81 of 2000"))
            self.assertTrue(text.endswith(".\n"))

    def test_the_workflow_and_the_place_can_be_given(self):
        with tempfile.TemporaryDirectory() as root:
            with mock.patch.object(chain.subprocess, "run", return_value=mock.Mock(returncode=0, stdout="", stderr="")) as run:
                code, _o, err = self.run_main(root, STOPPED, settings(), [
                    "--workflow", "other.yml", "--repo", "a/b", "--ref", "dev"])
            self.assertEqual(code, 0, err)
            self.assertEqual(run.call_args.args[0][:8], [
                "gh", "workflow", "run", "other.yml", "--repo", "a/b", "--ref", "dev"])

    def test_nothing_is_run_or_written_when_there_is_nothing_to_start(self):
        with tempfile.TemporaryDirectory() as root:
            note = os.path.join(root, "summary.md")
            for summary, env in ((STOPPED, settings(AUTO_CONTINUE="0")),
                                 ("steps 100\ntotal_steps 100\ntokens 1\nfinished true\n", settings())):
                with mock.patch.object(chain.subprocess, "run", side_effect=AssertionError("must not run")):
                    code, out, err = self.run_main(root, summary, env, ["--markdown", note])
                self.assertEqual((code, err), (0, ""))
                self.assertIn("auto-continue:", out)
                self.assertFalse(os.path.exists(note))

    def test_a_dry_run_prints_the_command_and_runs_nothing(self):
        with tempfile.TemporaryDirectory() as root:
            note = os.path.join(root, "summary.md")
            with mock.patch.object(chain.subprocess, "run", side_effect=AssertionError("must not run")):
                code, out, err = self.run_main(root, STOPPED, settings(), ["--dry-run", "--markdown", note])
            self.assertEqual((code, err), (0, ""))
            self.assertIn("gh workflow run train.yml --repo MidManStudio/midman-ai --ref main", out)
            # Quoted so that it can be pasted: the note has spaces and a comma.
            self.assertIn("'baseline_note=long run, 1 of 4'", out)
            self.assertFalse(os.path.exists(note))

    def test_failures_are_one_line_and_exit_1(self):
        with tempfile.TemporaryDirectory() as root:
            with mock.patch.object(chain.subprocess, "run", side_effect=AssertionError("must not run")):
                code, _o, err = self.run_main(root, None, settings())
                self.assertEqual(code, 1)
                self.assertTrue(err.startswith("chain: "))
                self.assertIn("summary.txt", err)
                code, _o, err = self.run_main(root, "steps many\n", settings())
                self.assertEqual(code, 1)
                self.assertIn("summary.txt", err)
                code, _o, err = self.run_main(root, STOPPED, settings(AUTO_CONTINUE="x"))
                self.assertEqual(code, 1)
                self.assertIn("AUTO_CONTINUE", err)
                code, _o, err = self.run_main(root, NO_STEP, settings())
                self.assertEqual(code, 1)
                env = settings()
                del env["GITHUB_REPOSITORY"]
                code, _o, err = self.run_main(root, STOPPED, env)
                self.assertEqual(code, 1)
                self.assertIn("--repo", err)
                env = settings()
                del env["GITHUB_REF_NAME"]
                code, _o, err = self.run_main(root, STOPPED, env)
                self.assertEqual(code, 1)
            note = os.path.join(root, "summary.md")
            with mock.patch.object(chain.subprocess, "run", return_value=mock.Mock(returncode=1, stdout="", stderr="HTTP 403")), \
                    mock.patch.object(chain.time, "sleep"):
                code, _o, err = self.run_main(root, STOPPED, settings(), ["--markdown", note])
            self.assertEqual(code, 1)
            self.assertIn("HTTP 403", err)
            # A chain that could not continue says nothing of having continued.
            self.assertFalse(os.path.exists(note))


class WorkflowTests(unittest.TestCase):
    """The script and `train.yml` must agree on the inputs: the chain passes on every one."""

    def workflow_text(self):
        if not os.path.exists(WORKFLOW):
            self.skipTest("train.yml is not next to the scripts")
        with open(WORKFLOW, encoding="utf-8") as handle:
            return handle.read()

    def inputs(self, text):
        lines = text.splitlines()
        start = lines.index("    inputs:")
        names = []
        for line in lines[start + 1:]:
            if line and not line.startswith("      "):
                break
            found = re.match(r"^      ([a-z_]+):$", line)
            if found:
                names.append(found.group(1))
        return names

    def test_the_script_passes_on_exactly_the_inputs_of_the_workflow(self):
        names = self.inputs(self.workflow_text())
        self.assertGreater(len(names), 20)
        self.assertEqual(sorted(names), sorted(chain.INPUTS))
        self.assertEqual(len(chain.INPUTS), len(set(chain.INPUTS)))
        # GitHub allows 25 inputs for a manual run.
        self.assertLessEqual(len(names), 25)

    def test_every_input_reaches_the_job_under_its_name_in_capitals(self):
        text = self.workflow_text()
        for name in chain.INPUTS:
            line = "      %s: ${{ inputs.%s }}" % (name.upper(), name)
            self.assertTrue(line in text, "train.yml has no line `%s`" % line.strip())

    def test_the_test_environment_has_what_the_job_has(self):
        env = settings()
        for name in chain.INPUTS:
            self.assertIn(name.upper(), env, name)


if __name__ == "__main__":
    unittest.main()
