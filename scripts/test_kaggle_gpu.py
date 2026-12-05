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
        self.assertIn("/probe.json", commands[-1])
        self.assertTrue(commands[-1].startswith("cd repo && ./target/release/midman-gpu probe"))

    def test_a_failed_step_stops_the_steps_after_it_but_still_writes_status(self):
        script = kaggle_gpu.kernel_script("https://github.com/a/b", "abc123")
        with tempfile.TemporaryDirectory() as out:
            commands = run_script(script, {"cargo build": 101}, out)
            status = read_json(os.path.join(out, "status.json"))
        self.assertFalse(status["ok"])
        self.assertIsNone(status["probe_exit"])
        self.assertIn("stopped at build", status["notes"])
        self.assertFalse(any("probe --json" in c for c in commands))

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
                ast.parse(f.read())
            for bad in (["--ref", "a b"], ["--ref", "a;b"], ["--repo", "x$(id)"], ["--args", "--shapes x;rm"]):
                full = [a for a in argv]
                i = full.index(bad[0])
                full[i + 1] = bad[1]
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

    def write(self, d, status, probe):
        if status is not None:
            with open(os.path.join(d, "status.json"), "w") as f:
                json.dump(status, f)
        if probe is not None:
            with open(os.path.join(d, "probe.json"), "w") as f:
                f.write(json.dumps(probe) + "\n")

    def summary(self, status, probe):
        with tempfile.TemporaryDirectory() as d:
            self.write(d, status, probe)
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
