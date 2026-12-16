#!/usr/bin/env python3
# ============================================================================
# NOTICE: Full documentation, design decisions, and fix history for this file
# live in docs/ci-and-workflows.md, section "test_workflow_steps.py"
# ============================================================================
"""Self-tests for workflow_steps.py. Needs PyYAML, as the script does.

Run with `python3 -m unittest discover -s scripts -p 'test_*.py'`.
"""
import io
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(__file__))
import workflow_steps as ws

WORKFLOW = """
name: t
on:
  workflow_dispatch:
    inputs:
      mode:
        description: a choice
        default: fast
        type: choice
        options: [fast, slow]
      count:
        description: a number
        default: '3'
env:
  TOP: top-${{ inputs.count }}
jobs:
  work:
    env:
      MODE: ${{ inputs.mode }}
    steps:
      - uses: actions/checkout@v7
      - id: one
        name: First
        run: |
          echo "one $MODE $TOP"
          echo "FROM_ONE=hello" >> "$GITHUB_ENV"
          echo "KEY=value" >> "$GITHUB_OUTPUT"
          echo "step one summary" >> "$GITHUB_STEP_SUMMARY"
      - id: two
        name: Second
        run: echo "two $FROM_ONE ${{ steps.one.outputs.KEY }} ${{ github.run_id }}-${{ github.run_number }}" > two.txt
      - id: bad
        run: exit 7
      - id: after
        run: echo ran > after.txt
"""


class Base(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.path = os.path.join(self.dir.name, "wf.yml")
        self.work = os.path.join(self.dir.name, "work")
        os.mkdir(self.work)
        self.write(WORKFLOW)

    def write(self, text):
        with open(self.path, "w") as f:
            f.write(text)

    def run_main(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        code = ws.main(["--workflow", self.path, "--job", "work", "--workdir", self.work] + list(argv), out, err)
        return code, out.getvalue(), err.getvalue()

    def file(self, name):
        path = os.path.join(self.work, name)
        if not os.path.exists(path):
            return None
        with open(path) as f:
            return f.read()


class InputTests(Base):
    def test_the_defaults_come_from_the_workflow_and_an_override_changes_one(self):
        workflow = ws.load_workflow(self.path)
        self.assertEqual(ws.resolve_inputs(workflow, {}), {"mode": "fast", "count": "3"})
        self.assertEqual(ws.resolve_inputs(workflow, {"count": "9"}), {"mode": "fast", "count": "9"})
        self.assertEqual(ws.resolve_inputs(workflow, {"mode": "slow"})["mode"], "slow")

    def test_an_unknown_input_and_a_value_that_is_not_an_option_are_refused_with_the_choices(self):
        workflow = ws.load_workflow(self.path)
        with self.assertRaisesRegex(ws.WorkflowError, "no input `nope` .*count, mode"):
            ws.resolve_inputs(workflow, {"nope": "1"})
        with self.assertRaisesRegex(ws.WorkflowError, "input `mode` is `medium`, not one of fast, slow"):
            ws.resolve_inputs(workflow, {"mode": "medium"})

    def test_an_input_without_a_default_is_an_empty_text(self):
        self.write("on:\n  workflow_dispatch:\n    inputs:\n      x:\n        description: d\njobs: {}\n")
        self.assertEqual(ws.resolve_inputs(ws.load_workflow(self.path), {}), {"x": ""})


class EnvFileTests(unittest.TestCase):
    def test_lines_with_equals_signs_in_the_value_and_blocks_are_read(self):
        text = "A=1\n\nB=x=y\nC<<EOF\nline one\nline two\nEOF\nD=4\n"
        self.assertEqual(ws.parse_env_file(text), {"A": "1", "B": "x=y", "C": "line one\nline two", "D": "4"})
        self.assertEqual(ws.parse_env_file(""), {})
        self.assertEqual(ws.parse_env_file("no equals sign here\n"), {})


class RunTests(Base):
    def test_steps_run_in_order_with_the_environment_the_outputs_and_the_numbers_filled_in(self):
        code, out, err = self.run_main("--steps", "one,two", "--run-id", "5", "--run-number", "9")
        self.assertEqual((code, err), (0, ""))
        self.assertIn("one fast top-3", out)
        self.assertIn("=== step one exit 0 ===", out)
        self.assertEqual(self.file("two.txt"), "two hello value 5-9\n")
        # The summary the steps wrote is kept.
        self.assertEqual(self.file("step-summary.md"), "step one summary\n")

    def test_an_input_override_reaches_the_environment_of_the_steps(self):
        code, out, _ = self.run_main("--steps", "one", "--input", "mode=slow", "--input", "count=12")
        self.assertEqual(code, 0)
        self.assertIn("one slow top-12", out)

    def test_the_first_failing_step_stops_the_run_and_is_named_with_its_exit_code(self):
        code, out, err = self.run_main("--steps", "one,bad,after")
        self.assertEqual(code, 1)
        self.assertIn("the step `bad` failed with exit code 7", err)
        self.assertIn("=== step bad exit 7 ===", out)
        self.assertIsNone(self.file("after.txt"))

    def test_a_failing_stage_of_a_pipe_fails_the_step_as_it_does_on_the_runner(self):
        self.write(WORKFLOW.replace("run: exit 7", "run: |\n          false | cat\n          echo not-reached > reached.txt"))
        code, _, err = self.run_main("--steps", "bad")
        self.assertEqual(code, 1)
        self.assertIsNone(self.file("reached.txt"))

    def test_a_step_that_stops_on_an_error_inside_its_script_fails_too(self):
        self.write(WORKFLOW.replace("run: exit 7", "run: |\n          false\n          echo not-reached > reached.txt"))
        code, _, _ = self.run_main("--steps", "bad")
        self.assertEqual(code, 1)
        self.assertIsNone(self.file("reached.txt"))

    def test_a_block_in_the_environment_file_gives_a_later_step_a_value_of_several_lines(self):
        text = WORKFLOW.replace('echo "FROM_ONE=hello" >> "$GITHUB_ENV"', 'printf "FROM_ONE<<EOF\\nline a\\nline b\\nEOF\\n" >> "$GITHUB_ENV"')
        text = text.replace('echo "two $FROM_ONE', 'printf "two %s" "$FROM_ONE')
        self.write(text.replace('${{ github.run_number }}" > two.txt', '${{ github.run_number }}" > two.txt'))
        code, _, _ = self.run_main("--steps", "one,two")
        self.assertEqual(code, 0)
        self.assertTrue(self.file("two.txt").startswith("two line a\nline b"), self.file("two.txt"))

    def test_the_steps_run_in_the_working_directory_and_github_sees_it_as_the_workspace(self):
        self.write(WORKFLOW.replace('echo ran > after.txt', 'echo "$GITHUB_WORKSPACE $GITHUB_RUN_ID $GITHUB_SHA" > after.txt'))
        code, _, _ = self.run_main("--steps", "after", "--run-id", "77")
        self.assertEqual(code, 0)
        workspace, run_id, sha = self.file("after.txt").split()
        self.assertEqual((os.path.realpath(workspace), run_id), (os.path.realpath(self.work), "77"))
        self.assertEqual(sha, "local")

    def test_an_env_expression_in_a_step_is_the_value_the_environment_got_from_the_inputs(self):
        self.write(WORKFLOW.replace("run: exit 7", 'run: echo "${{ env.TOP }} ${{ env.MODE }}" > env.txt'))
        code, _, _ = self.run_main("--steps", "bad", "--input", "count=4")
        self.assertEqual(code, 0)
        self.assertEqual(self.file("env.txt"), "top-4 fast\n")

    def test_a_working_directory_that_is_not_one_is_a_usage_error(self):
        out, err = io.StringIO(), io.StringIO()
        code = ws.main(["--workflow", self.path, "--job", "work", "--workdir", os.path.join(self.dir.name, "nowhere"), "--steps", "one"], out, err)
        self.assertEqual(code, 2)
        self.assertIn("is not a directory", err.getvalue())


class PlanTests(Base):
    def test_a_step_is_refused_before_anything_runs_if_it_uses_an_expression_that_cannot_be_filled_in(self):
        self.write(WORKFLOW.replace("run: exit 7", 'run: echo "${{ matrix.os }}"').replace("echo ran > after.txt", "echo ran > after.txt"))
        code, out, err = self.run_main("--steps", "one,bad")
        self.assertEqual(code, 2)
        self.assertIn("uses `${{ matrix.os }}`, which this runner does not fill in", err)
        self.assertEqual(out, "")
        self.assertIsNone(self.file("step-summary.md"))

    def test_the_output_of_a_step_that_does_not_run_here_needs_step_output_to_name_it(self):
        self.write(WORKFLOW.replace("run: exit 7", 'run: echo "${{ steps.toolchain.outputs.version }}" > v.txt'))
        code, _, err = self.run_main("--steps", "bad")
        self.assertEqual(code, 2)
        self.assertIn("which no step before it here gives and `--step-output` does not name", err)
        code, _, _ = self.run_main("--steps", "bad", "--step-output", "toolchain.version=rustc 1.2.3")
        self.assertEqual(code, 0)
        self.assertEqual(self.file("v.txt"), "rustc 1.2.3\n")

    def test_the_output_of_a_later_step_cannot_be_used_by_an_earlier_one(self):
        self.write(WORKFLOW.replace('echo "one $MODE $TOP"', 'echo "${{ steps.two.outputs.KEY }}"'))
        code, _, err = self.run_main("--steps", "one,two")
        self.assertEqual(code, 2)
        self.assertIn("steps.two.outputs.KEY", err)

    def test_an_output_the_earlier_step_did_not_write_stops_the_run_at_the_step_that_wanted_it(self):
        self.write(WORKFLOW.replace('echo "KEY=value" >> "$GITHUB_OUTPUT"', "true"))
        code, _, err = self.run_main("--steps", "one,two")
        self.assertEqual(code, 1)
        self.assertIn("the step `two`: the expression `${{ steps.one.outputs.KEY }}` cannot be filled in here", err)
        self.assertIsNone(self.file("two.txt"))

    def test_a_step_that_uses_an_action_an_unknown_id_and_a_wrong_order_are_refused(self):
        self.write(WORKFLOW.replace("      - uses: actions/checkout@v7\n", "      - id: co\n        uses: actions/checkout@v7\n"))
        code, _, err = self.run_main("--steps", "co")
        self.assertEqual((code, "is not a `run` step (it uses `actions/checkout@v7`)" in err), (2, True))
        code, _, err = self.run_main("--steps", "one,nothing")
        self.assertEqual(code, 2)
        self.assertIn("no step with the id `nothing`", err)
        code, _, err = self.run_main("--steps", "two,one")
        self.assertEqual(code, 2)
        self.assertIn("the step `one` comes before an earlier one", err)
        code, _, err = self.run_main("--steps", "one,one")
        self.assertEqual(code, 2)

    def test_a_job_that_is_not_there_and_no_steps_are_usage_errors(self):
        code, _, err = self.run_main("--job", "nope", "--steps", "one")
        self.assertEqual((code, "no job `nope` (it has: work)" in err), (2, True))
        code, _, err = self.run_main()
        self.assertEqual((code, "--steps is required" in err), (2, True))

    def test_pairs_that_are_not_name_equals_value_are_refused(self):
        code, _, err = self.run_main("--steps", "one", "--input", "count")
        self.assertEqual((code, "`count` is not NAME=VALUE" in err), (2, True))
        code, _, err = self.run_main("--steps", "one", "--step-output", "novalue=1")
        self.assertEqual((code, "--step-output `novalue` is not ID.KEY=VALUE" in err), (2, True))

    def test_a_workflow_that_cannot_be_read_is_a_usage_error(self):
        out, err = io.StringIO(), io.StringIO()
        code = ws.main(["--workflow", os.path.join(self.dir.name, "none.yml"), "--job", "work", "--steps", "one"], out, err)
        self.assertEqual((code, "cannot read the workflow" in err.getvalue()), (2, True))

    def test_the_list_gives_the_inputs_and_every_step(self):
        code, out, _ = self.run_main("--list")
        self.assertEqual(code, 0)
        for want in ("input mode = 'fast'", "input count = '3'", "step one: First", "step two: Second", "step bad: ", "(uses actions/checkout@v7)"):
            self.assertIn(want, out)

    def test_the_known_expressions_are_exactly_these(self):
        for ok in ("inputs.a_b", "env.X1", "github.run_id", "github.run_number", "github.sha", "github.workspace", "steps.a.outputs.b"):
            self.assertTrue(ws.check_supported(ok), ok)
        for bad in ("secrets.X", "github.token", "matrix.os", "steps.a.outcome", "inputs", "env", "github.actor", "needs.x.result"):
            self.assertFalse(ws.check_supported(bad), bad)


class TrainWorkflowTests(unittest.TestCase):
    """The workflow this runner is for: its data steps must stay runnable by it."""

    STEPS = ["policy", "fetch", "notices", "corpus", "filter", "synth", "tokenizer", "shards"]
    PATH = os.path.join(os.path.dirname(__file__), "..", ".github", "workflows", "train.yml")

    def test_the_data_steps_of_the_train_workflow_use_only_what_the_runner_fills_in(self):
        workflow = ws.load_workflow(self.PATH)
        steps, env, context = ws.plan(workflow, "train", self.STEPS, {}, {"toolchain.version": "rustc"})
        self.assertEqual([s["id"] for s in steps], self.STEPS)
        # The environment of the job is filled in from the defaults of the inputs.
        self.assertTrue(env, "the job has an environment")
        self.assertNotIn("${{", " ".join(env.values()))
        # Every input has a default text, so that a run needs to say only what it changes.
        inputs = ws.dispatch_inputs(workflow)
        self.assertGreaterEqual(len(inputs), 20)
        self.assertTrue(all(isinstance(spec["default"], str) for spec in inputs.values()))

    def test_the_inputs_a_gpu_run_would_change_exist_in_the_train_workflow(self):
        inputs = ws.dispatch_inputs(ws.load_workflow(self.PATH))
        for name in ("manifest", "vocab", "seq", "code_mb", "docs_mb", "reserve", "holdout_percent", "seed", "fim_rate", "quality_filter", "near_dup", "min_code_kb", "max_source_share"):
            self.assertIn(name, inputs)


if __name__ == "__main__":
    unittest.main()
