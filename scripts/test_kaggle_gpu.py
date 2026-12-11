#!/usr/bin/env python3
# ============================================================================
# NOTICE: Full documentation, design decisions, and fix history for this file
# live in docs/ci-and-workflows.md, section "test_kaggle_gpu.py"
# ============================================================================
"""Self-tests for kaggle_gpu.py. Standard library only.

Run with `python3 -m unittest discover -s scripts -p 'test_*.py'`.
"""
import ast
import io
import json
import os
import subprocess
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stdout

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kaggle_gpu  # noqa: E402


def read_json(path):
    with open(path) as f:
        return json.load(f)


def run_script(script, results, out_dir, raise_on=None):
    """Runs the Kaggle script with `subprocess.run` replaced: returns the commands it ran.

    `results` maps a word in a command to the exit code it gets (default 0)."""
    commands = []

    def fake_run(cmd, **kwargs):
        commands.append(cmd)
        if raise_on and raise_on in cmd:
            raise OSError("no such thing")
        code = next((c for word, c in results.items() if word in cmd), 0)
        return types.SimpleNamespace(returncode=code)

    real = subprocess.run
    subprocess.run = fake_run
    os.environ["MIDMAN_OUT"] = out_dir
    try:
        with redirect_stdout(io.StringIO()):
            exec(compile(script, "kaggle-script", "exec"), {"__name__": "__main__"})
    finally:
        subprocess.run = real
        del os.environ["MIDMAN_OUT"]
    return commands


class MetadataTests(unittest.TestCase):
    def test_the_kernel_is_a_private_gpu_script_with_internet(self):
        meta = kaggle_gpu.kernel_metadata("someone", "midman-gpu-probe", "probe")
        self.assertEqual(meta["id"], "someone/midman-gpu-probe")
        self.assertEqual(meta["code_file"], "script.py")
        self.assertEqual(meta["kernel_type"], "script")
        self.assertEqual(meta["language"], "python")
        for key in ("is_private", "enable_gpu", "enable_internet"):
            self.assertEqual(meta[key], "true", key)
        self.assertEqual(meta["dataset_sources"], [])

    def test_the_kernel_names_its_card_so_it_does_not_get_the_default_p100(self):
        # The first run on Kaggle sat in the queue for an hour with only `enable_gpu` set.
        self.assertEqual(kaggle_gpu.DEFAULT_ACCELERATOR, "NvidiaTeslaT4")
        meta = kaggle_gpu.kernel_metadata("someone", "midman-gpu-probe", "probe")
        self.assertEqual(meta["accelerator"], "NvidiaTeslaT4")
        other = kaggle_gpu.kernel_metadata("someone", "midman-gpu-probe", "probe", "NvidiaL4")
        self.assertEqual(other["accelerator"], "NvidiaL4")
        self.assertEqual(other["enable_gpu"], "true", "an older command line reads this one")


class StatusTests(unittest.TestCase):
    def test_states_are_read_in_the_old_and_the_new_format(self):
        parse = kaggle_gpu.parse_status
        self.assertEqual(parse('a/b has status "KernelWorkerStatus.COMPLETE"'), "COMPLETE")
        self.assertEqual(parse('a/b has status "running"'), "RUNNING")
        self.assertEqual(parse('a/b has status "KernelWorkerStatus.CANCEL_ACKNOWLEDGED"'), "CANCEL_ACKNOWLEDGED")
        self.assertEqual(parse("a/b has status queued"), "QUEUED")
        self.assertIsNone(parse("401 Unauthorized"))
        self.assertIsNone(parse(""))

    def test_wait_polls_until_a_finished_state_and_says_only_what_changed(self):
        states = iter(["QUEUED", "RUNNING", "RUNNING", "COMPLETE"])
        polls = []

        def status(kernel):
            polls.append(kernel)
            return 0, 'x has status "%s"' % next(states)

        args = types.SimpleNamespace(kernel="u/k", timeout_minutes=10, poll_seconds=5)
        sleeps = []
        out = io.StringIO()
        with redirect_stdout(out):
            code = kaggle_gpu.wait(args, status=status, sleep=sleeps.append, clock=iter(range(0, 1000, 1)).__next__)
        self.assertEqual(code, 0)
        self.assertEqual(len(polls), 4)
        self.assertEqual(sleeps, [5, 5, 5])
        self.assertEqual(out.getvalue().splitlines(), ["kernel u/k: QUEUED", "kernel u/k: RUNNING", "kernel u/k: COMPLETE"])

    def test_wait_returns_1_for_an_error_or_a_cancel_and_2_for_a_timeout(self):
        args = types.SimpleNamespace(kernel="u/k", timeout_minutes=1, poll_seconds=1)
        for state, want in (("ERROR", 1), ("CANCEL_ACKNOWLEDGED", 1)):
            with redirect_stdout(io.StringIO()):
                code = kaggle_gpu.wait(args, status=lambda k, s=state: (0, 'has status "%s"' % s), sleep=lambda s: None)
            self.assertEqual(code, want, state)
        ticks = iter([0, 10, 30, 61, 62, 63])
        out = io.StringIO()
        with redirect_stdout(out):
            code = kaggle_gpu.wait(args, status=lambda k: (0, 'has status "RUNNING"'), sleep=lambda s: None, clock=ticks.__next__)
        self.assertEqual(code, 2)
        self.assertIn("still RUNNING after 1 minutes", out.getvalue())
        self.assertNotIn("never left the queue", out.getvalue())

    def test_a_timeout_in_the_queue_says_where_to_look_and_stop_it(self):
        args = types.SimpleNamespace(kernel="u/k", timeout_minutes=1, poll_seconds=1)
        ticks = iter([0, 10, 61, 62])
        out = io.StringIO()
        with redirect_stdout(out):
            code = kaggle_gpu.wait(args, status=lambda k: (0, 'has status "QUEUED"'), sleep=lambda s: None, clock=ticks.__next__)
        self.assertEqual(code, 2)
        self.assertIn("still QUEUED after 1 minutes", out.getvalue())
        self.assertIn("never left the queue", out.getvalue())
        self.assertIn("https://www.kaggle.com/code/u/k", out.getvalue())

    def test_a_failing_status_command_is_shown_and_polled_again(self):
        answers = iter([(1, "network down"), (0, 'has status "COMPLETE"')])
        out = io.StringIO()
        args = types.SimpleNamespace(kernel="u/k", timeout_minutes=5, poll_seconds=1)
        with redirect_stdout(out):
            code = kaggle_gpu.wait(args, status=lambda k: next(answers), sleep=lambda s: None, clock=iter(range(100)).__next__)
        self.assertEqual(code, 0)
        self.assertIn("the status command failed: network down", out.getvalue())


class ScriptTests(unittest.TestCase):
    def test_the_generated_script_is_python_with_the_values_quoted(self):
        script = kaggle_gpu.kernel_script("https://github.com/a/b", "abc123", "--shapes mini_up")
        ast.parse(script)
        self.assertIn('REPO = "https://github.com/a/b"', script)
        self.assertIn('REF = "abc123"', script)
        self.assertIn('PROBE_ARGS = "--shapes mini_up"', script)
        tricky = kaggle_gpu.kernel_script('x"; rm -rf /; "', "r", "")
        ast.parse(tricky)
        self.assertNotIn('REPO = "x"; rm', tricky)

    def test_a_good_run_builds_with_cuda_runs_the_probe_and_writes_status(self):
        script = kaggle_gpu.kernel_script("https://github.com/a/b", "abc123", "--min-ms 50")
        with tempfile.TemporaryDirectory() as out:
            commands = run_script(script, {}, out)
            status = read_json(os.path.join(out, "status.json"))
        self.assertTrue(status["ok"])
        self.assertEqual((status["stage"], status["probe_exit"]), ("done", 0))
        joined = "\n".join(commands)
        order = [joined.index(w) for w in ("nvidia-smi", "rustup", "git clone --depth 1 https://github.com/a/b", "git fetch --depth 1 origin abc123", "cargo build --release --locked -p midman-gpu --features cuda", "midman-gpu probe --json --min-ms 50")]
        self.assertEqual(order, sorted(order))
        self.assertIn("/probe.json", commands[-2])
        self.assertTrue(commands[-2].startswith("cd repo && ./target/release/midman-gpu probe"))
        # The training step runs after the probe, with its own arguments and its own file.
        self.assertTrue(commands[-1].startswith("cd repo && ./target/release/midman-gpu step --json --preset mini --batch 8 --seq 256 --steps 20"), commands[-1])
        self.assertTrue(commands[-1].endswith("/step.json"))
        self.assertEqual(status["step_exit"], 0)

    def test_the_step_arguments_are_the_ones_given_and_the_step_runs_whatever_the_probe_said(self):
        script = kaggle_gpu.kernel_script("https://github.com/a/b", "abc123", "", "--preset small --steps 5")
        ast.parse(script)
        self.assertIn('STEP_ARGS = "--preset small --steps 5"', script)
        with tempfile.TemporaryDirectory() as out:
            commands = run_script(script, {"probe --json": 1}, out)
            status = read_json(os.path.join(out, "status.json"))
        self.assertTrue(commands[-1].startswith("cd repo && ./target/release/midman-gpu step --json --preset small --steps 5"), commands[-1])
        self.assertEqual((status["ok"], status["probe_exit"], status["step_exit"]), (False, 1, 0))
        with tempfile.TemporaryDirectory() as out:
            run_script(script, {"step --json": 1}, out)
            status = read_json(os.path.join(out, "status.json"))
        self.assertEqual((status["ok"], status["probe_exit"], status["step_exit"]), (False, 0, 1))
        self.assertEqual(kaggle_gpu.DEFAULT_STEP_ARGS, "--preset mini --batch 8 --seq 256 --steps 20")

    def test_a_failed_step_stops_the_steps_after_it_but_still_writes_status(self):
        script = kaggle_gpu.kernel_script("https://github.com/a/b", "abc123")
        with tempfile.TemporaryDirectory() as out:
            commands = run_script(script, {"cargo build": 101}, out)
            status = read_json(os.path.join(out, "status.json"))
        self.assertFalse(status["ok"])
        self.assertIsNone(status["probe_exit"])
        self.assertIn("stopped at build", status["notes"])
        self.assertFalse(any("probe --json" in c for c in commands))
        self.assertFalse(any("step --json" in c for c in commands))
        self.assertIsNone(status["step_exit"])

    def test_a_probe_that_exits_nonzero_is_not_ok_and_a_crash_is_written_down(self):
        script = kaggle_gpu.kernel_script("https://github.com/a/b", "abc123")
        with tempfile.TemporaryDirectory() as out:
            run_script(script, {"probe --json": 3}, out)
            status = read_json(os.path.join(out, "status.json"))
            self.assertEqual((status["ok"], status["probe_exit"]), (False, 3))
            run_script(script, {}, out, raise_on="nvidia-smi")
            status = read_json(os.path.join(out, "status.json"))
            self.assertFalse(status["ok"])
            self.assertEqual(status["stage"], "done")
            self.assertTrue(any(n.startswith("exception:") for n in status["notes"]))

    def test_prepare_writes_the_two_files_and_refuses_what_a_shell_should_not_get(self):
        with tempfile.TemporaryDirectory() as d:
            argv = ["prepare", "--dir", d, "--username", "someone", "--repo", "https://github.com/a/b", "--ref", "abc123", "--args", "--shapes mini_up,square_1024"]
            with redirect_stdout(io.StringIO()):
                self.assertEqual(kaggle_gpu.main(argv), 0)
            meta = read_json(os.path.join(d, "kernel-metadata.json"))
            self.assertEqual(meta["id"], "someone/midman-gpu-probe")
            self.assertEqual(meta["accelerator"], "NvidiaTeslaT4", "the default card is named")
            with open(os.path.join(d, "script.py")) as f:
                text = f.read()
                ast.parse(text)
            self.assertIn('STEP_ARGS = "--preset mini --batch 8 --seq 256 --steps 20"', text)
            with redirect_stdout(io.StringIO()):
                self.assertEqual(kaggle_gpu.main(argv + ["--step-args", "--preset tiny --steps 3"]), 0)
            with open(os.path.join(d, "script.py")) as f:
                self.assertIn('STEP_ARGS = "--preset tiny --steps 3"', f.read())
            for bad in (["--ref", "a b"], ["--ref", "a;b"], ["--repo", "x$(id)"], ["--args", "--shapes x;rm"], ["--step-args", "--steps 3;rm"]):
                full = [a for a in argv]
                if bad[0] in full:
                    i = full.index(bad[0])
                    full[i + 1] = bad[1]
                else:
                    full += bad
                with self.assertRaises(SystemExit) as raised, redirect_stdout(io.StringIO()), open(os.devnull, "w") as quiet:
                    old, sys.stderr = sys.stderr, quiet
                    try:
                        kaggle_gpu.main(full)
                    finally:
                        sys.stderr = old
                self.assertEqual(raised.exception.code, 2, bad)


class AcceleratorFlagTests(unittest.TestCase):
    BASE = ["--username", "someone", "--repo", "https://github.com/a/b", "--ref", "abc123"]

    def prepare(self, extra):
        with tempfile.TemporaryDirectory() as d:
            argv = ["prepare", "--dir", d] + self.BASE + extra
            with redirect_stdout(io.StringIO()):
                code = kaggle_gpu.main(argv)
            return code, read_json(os.path.join(d, "kernel-metadata.json"))

    def refused(self, extra):
        with tempfile.TemporaryDirectory() as d:
            argv = ["prepare", "--dir", d] + self.BASE + extra
            with self.assertRaises(SystemExit) as raised, redirect_stdout(io.StringIO()), open(os.devnull, "w") as quiet:
                old, sys.stderr = sys.stderr, quiet
                try:
                    kaggle_gpu.main(argv)
                finally:
                    sys.stderr = old
            self.assertEqual(raised.exception.code, 2, extra)
            self.assertEqual(os.listdir(d), [], "nothing is written for a refused card")

    def test_another_card_can_be_asked_for(self):
        code, meta = self.prepare(["--accelerator", "NvidiaL4"])
        self.assertEqual((code, meta["accelerator"]), (0, "NvidiaL4"))

    def test_the_p100_is_refused_with_its_reason_and_so_is_anything_that_is_not_a_card_id(self):
        self.refused(["--accelerator", "NvidiaTeslaP100"])
        for bad in ("T4", "nvidiaTeslaT4", "NvidiaTeslaT4;rm", "Nvidia T4", "", "Nvidia-L4"):
            self.refused(["--accelerator", bad])


class SummaryTests(unittest.TestCase):
    PROBE = {
        "schema": 1, "command": "probe", "ok": True,
        "device": {"name": "Tesla T4", "capability_major": 7, "capability_minor": 5},
        "rows": [
            {"shape": "mini_up", "kernel": "naive", "ms": 0.5, "gflops": 400.0, "error": 1e-6, "correct": True},
            {"shape": "mini_up", "kernel": "regtile", "ms": 0.2, "gflops": 1500.0, "error": 2e-6, "correct": True},
        ],
        "best": [{"shape": "mini_up", "kernel": "regtile", "gflops": 1500.0, "cpu_gflops": 20.0, "speedup": 75.0}],
    }

    STEP = {
        "schema": 1, "command": "step", "ok": True, "device": "Tesla T4",
        "model": {"preset": "mini", "parameters": 3443136, "vocab": 4096, "layers": 6, "d_model": 192, "heads": 6, "kv_heads": 6},
        "batch": {"sequences": 8, "tokens_each": 256, "tokens": 2048},
        "check": {
            "loss_cpu": 8.3, "loss_gpu": 8.3001, "loss_step": 8.3002, "loss_difference": 1e-5,
            "norm_cpu": 2.0, "norm_gpu": 2.0005, "norm_difference": 8e-5,
            "worst_gradient": "blocks.0.attn.q_proj.weight", "worst_gradient_difference": 5e-4,
            "losses_agree": True, "norms_agree": True, "gradients_agree": True, "trains": True,
        },
        "timing": {"steps": 20, "seconds": 1.5, "ms_per_step": 75.0, "tokens_per_second": 27306.7, "gflops_estimate": 564.2, "first_loss": 8.3, "last_loss": 2.1},
    }
    PROFILE = {
        "steps": 3, "ms_per_step": 250.0, "other_ms_per_step": 68.0, "matmul_gflops": 122.88,
        "kernels": [
            {"kernel": "matmul", "launches_per_step": 100.0, "ms_per_step": 100.0, "share": 40.0, "us_per_launch": 1000.0},
            {"kernel": "attn_fwd", "launches_per_step": 12.0, "ms_per_step": 60.0, "share": 24.0, "us_per_launch": 5000.0},
        ],
    }
    GOOD_STATUS = {"stage": "done", "ok": True, "probe_exit": 0, "step_exit": 0, "notes": []}

    def write(self, d, status, probe, step=None):
        if status is not None:
            with open(os.path.join(d, "status.json"), "w") as f:
                json.dump(status, f)
        if probe is not None:
            with open(os.path.join(d, "probe.json"), "w") as f:
                f.write(json.dumps(probe) + "\n")
        if step is not None:
            with open(os.path.join(d, "step.json"), "w") as f:
                f.write(json.dumps(step) + "\n")

    def summary(self, status, probe, step=None):
        with tempfile.TemporaryDirectory() as d:
            self.write(d, status, probe, step)
            out = io.StringIO()
            with redirect_stdout(out):
                code = kaggle_gpu.summarize(types.SimpleNamespace(out=d))
        return code, out.getvalue()

    def test_a_good_probe_gives_a_table_with_the_speedup_and_exit_0(self):
        code, text = self.summary({"stage": "done", "ok": True, "probe_exit": 0, "notes": []}, self.PROBE)
        self.assertEqual(code, 0)
        self.assertIn("Device: **Tesla T4** (compute capability 7.5)", text)
        self.assertIn("| mini_up | regtile | 1500 | 20.0 | 75x |", text)
        self.assertIn("| mini_up | naive | 0.500 | 400 | 1.0e-06 |", text)

    def test_the_training_step_is_reported_with_its_checks_its_timing_and_its_verdict(self):
        code, text = self.summary(self.GOOD_STATUS, self.PROBE, self.STEP)
        self.assertEqual(code, 0, text)
        for want in (
            "probe exit code: `0`; training step exit code: `0`",
            "## Training step on the card",
            "**mini**, 3443136 parameters (vocabulary 4096, 6 layers, width 192, 6 heads, 6 key/value heads); batch 8 x 256 = 2048 tokens.",
            "| loss before the step | 8.30000 | 8.30010 | 1.0e-05 | yes |",
            "| gradient norm | 2.00000 | 2.00050 | 8.0e-05 | yes |",
            "| worst gradient (blocks.0.attn.q_proj.weight) | | | 5.0e-04 | yes |",
            "Timing: 20 steps in 1.500 s: **75.0 ms a step, 27307 tokens/s, about 564 GFLOP/s**",
            "Loss on the same batch every step: 8.3000 -> 2.1000.",
            "Result: **right**.",
        ):
            self.assertIn(want, text)
        self.assertNotIn("DID NOT FALL", text)
        self.assertNotIn("| NO |", text)
        # The probe's tables are still there, before the step's.
        self.assertLess(text.index("| mini_up | regtile"), text.index("## Training step"))

    def test_the_profile_says_where_a_steps_time_goes_when_there_is_one(self):
        step = dict(self.STEP, profile=self.PROFILE)
        code, text = self.summary(self.GOOD_STATUS, self.PROBE, step)
        self.assertEqual(code, 0, text)
        for want in (
            "Where a step's time goes (3 steps, each launch followed by a wait: 250.0 ms a step here, against 75.0 ms without the waits):",
            "| kernel | launches a step | ms a step | share | us a launch |",
            "| matmul | 100.0 | 100.00 | 40.0% | 1000.0 |",
            "| attn_fwd | 12.0 | 60.00 | 24.0% | 5000.0 |",
            "| (host and gaps) | | 68.00 | 27.2% | |",
            "The matmul launches alone run at about 123 GFLOP/s by the same estimate.",
        ):
            self.assertIn(want, text)
        # The table comes after the timing and before the verdict.
        self.assertLess(text.index("Timing: "), text.index("Where a step's time goes"))
        self.assertLess(text.index("Where a step's time goes"), text.index("Result: **right**"))
        # No profile (an old result, 0 steps, no kernels): no table, and nothing breaks.
        for profile in (None, {}, dict(self.PROFILE, steps=0), dict(self.PROFILE, kernels=[])):
            step = dict(self.STEP, profile=profile) if profile is not None else self.STEP
            code, text = self.summary(self.GOOD_STATUS, self.PROBE, step)
            self.assertEqual(code, 0)
            self.assertNotIn("Where a step's time goes", text)
        # Without a rate, no rate line; without a time for the step, no division by zero.
        step = dict(self.STEP, profile=dict(self.PROFILE, matmul_gflops=None, ms_per_step=0))
        code, text = self.summary(self.GOOD_STATUS, self.PROBE, step)
        self.assertNotIn("The matmul launches alone", text)
        self.assertIn("| (host and gaps) | | 68.00 | 0.0% | |", text)

    def test_a_wrong_step_an_error_or_a_missing_result_are_said_and_give_exit_1(self):
        wrong = json.loads(json.dumps(self.STEP))
        wrong["ok"] = False
        wrong["check"].update({"gradients_agree": False, "worst_gradient_difference": 0.5, "trains": False})
        code, text = self.summary(dict(self.GOOD_STATUS, ok=False, step_exit=1), self.PROBE, wrong)
        self.assertEqual(code, 1)
        self.assertIn("Result: **WRONG**.", text)
        self.assertIn("(DID NOT FALL)", text)
        self.assertIn("| 5.0e-01 | NO |", text)
        error = {"schema": 1, "command": "step", "ok": False, "error": {"kind": "environment", "message": "NVRTC refused the training kernels"}}
        code, text = self.summary(dict(self.GOOD_STATUS, ok=False, step_exit=3), self.PROBE, error)
        self.assertEqual(code, 1)
        self.assertIn("The step gave an error: `NVRTC refused the training kernels`.", text)
        code, text = self.summary(dict(self.GOOD_STATUS, ok=False, step_exit=101), self.PROBE, None)
        self.assertEqual(code, 1)
        self.assertIn("There is no step result (exit code `101`", text)

    def test_the_step_file_decides_even_when_the_status_says_everything_went_well(self):
        # The status is the kernel's own account (exit codes); the step's file is what it found.
        # A step that exited 0 but wrote a wrong verdict, an error, or nothing is not a good run.
        wrong = dict(self.STEP, ok=False)
        code, text = self.summary(self.GOOD_STATUS, self.PROBE, wrong)
        self.assertEqual(code, 1, text)
        self.assertIn("Result: **WRONG**.", text)
        error = {"schema": 1, "command": "step", "ok": False, "error": {"kind": "failed", "message": "boom"}}
        code, text = self.summary(self.GOOD_STATUS, self.PROBE, error)
        self.assertEqual(code, 1, text)
        self.assertIn("`boom`", text)
        code, text = self.summary(self.GOOD_STATUS, self.PROBE, None)
        self.assertEqual(code, 1, text)
        self.assertIn("There is no step result", text)

    def test_a_run_that_never_reached_the_step_has_no_step_section_and_is_not_blamed_for_it(self):
        old = {"stage": "done", "ok": True, "probe_exit": 0, "notes": []}
        code, text = self.summary(old, self.PROBE)
        self.assertEqual(code, 0)
        self.assertNotIn("Training step on the card", text)
        # The probe being right is not enough when the step was run and was wrong.
        code, _ = self.summary(dict(self.GOOD_STATUS, ok=False, step_exit=1), self.PROBE, dict(self.STEP, ok=False))
        self.assertEqual(code, 1)

    def test_a_wrong_kernel_a_failed_probe_or_missing_files_give_exit_1(self):
        wrong = json.loads(json.dumps(self.PROBE))
        wrong["ok"] = False
        wrong["rows"][1]["correct"] = False
        code, text = self.summary({"stage": "done", "ok": False, "probe_exit": 1, "notes": []}, wrong)
        self.assertEqual(code, 1)
        self.assertIn("WRONG", text)
        error = {"schema": 1, "command": "probe", "ok": False, "error": {"kind": "environment", "message": "no usable CUDA device"}}
        code, text = self.summary({"stage": "done", "ok": False, "probe_exit": 3, "notes": ["stopped at nothing"]}, error)
        self.assertEqual(code, 1)
        self.assertIn("no usable CUDA device", text)
        self.assertIn("stopped at nothing", text)
        code, text = self.summary({"stage": "build", "ok": False, "probe_exit": None, "notes": []}, None)
        self.assertEqual(code, 1)
        self.assertIn("no probe result", text)
        code, text = self.summary(None, None)
        self.assertEqual(code, 1)
        self.assertIn("No status.json", text)
        # status ok is needed as well as the probe's.
        code, _ = self.summary({"stage": "done", "ok": False, "probe_exit": 0, "notes": []}, self.PROBE)
        self.assertEqual(code, 1)

    def test_a_shape_without_a_cpu_number_shows_a_dash(self):
        probe = json.loads(json.dumps(self.PROBE))
        probe["best"] = [{"shape": "square_4096", "kernel": "regtile", "gflops": 2000.0}]
        code, text = self.summary({"stage": "done", "ok": True, "probe_exit": 0, "notes": []}, probe)
        self.assertEqual(code, 0)
        self.assertIn("| square_4096 | regtile | 2000 | - | - |", text)


if __name__ == "__main__":
    unittest.main()
