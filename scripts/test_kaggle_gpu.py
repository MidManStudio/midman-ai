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
import re
import shutil
import subprocess
import sys
import tempfile
import time
import types
import unittest
from contextlib import contextmanager, redirect_stderr, redirect_stdout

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
        # What `git ls-files` says: twenty-five Rust files; and `nvidia-smi -L`: two cards.
        if "nvidia-smi -L" in cmd:
            return types.SimpleNamespace(returncode=0, stdout="Warning: something else" + chr(10) + "GPU 0: Tesla T4 (UUID: GPU-aaa)" + chr(10) + "GPU 1: Tesla T4 (UUID: GPU-bbb)" + chr(10))
        return types.SimpleNamespace(returncode=code, stdout=chr(10).join("crates/x/src/f%d.rs" % i for i in range(25)))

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
        script = kaggle_gpu.kernel_script("https://github.com/a/b", "abc123", "--min-ms 50", train_args="")
        with tempfile.TemporaryDirectory() as out:
            commands = run_script(script, {}, out)
            status = read_json(os.path.join(out, "status.json"))
        self.assertTrue(status["ok"])
        self.assertEqual((status["stage"], status["probe_exit"]), ("done", 0))
        joined = "\n".join(commands)
        order = [joined.index(w) for w in ("nvidia-smi", "rustup", "git clone --depth 1 https://github.com/a/b", "git fetch --depth 1 origin abc123", "cargo build --release --locked -p midman-gpu --features cuda", "midman-gpu probe --json --min-ms 50")]
        self.assertEqual(order, sorted(order))
        self.assertIn("git fetch --depth 1 origin abc123 && git checkout FETCH_HEAD", joined)
        self.assertIn("/probe.json", commands[-2])
        self.assertTrue(commands[-2].startswith("cd repo && ./target/release/midman-gpu probe"))
        # The training step runs after the probe, with its own arguments and its own file.
        self.assertTrue(commands[-1].startswith("cd repo && ./target/release/midman-gpu step --json --preset mini --batch 8 --seq 256 --steps 20"), commands[-1])
        self.assertTrue(commands[-1].endswith("/step.json"))
        self.assertEqual(status["step_exit"], 0)

    def test_the_step_arguments_are_the_ones_given_and_the_step_runs_whatever_the_probe_said(self):
        script = kaggle_gpu.kernel_script("https://github.com/a/b", "abc123", "", "--preset small --steps 5", train_args="")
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


class TrainingRunScriptTests(unittest.TestCase):
    """The kernel's short training run (`midman-gpu train`), after the probe and the step."""

    def run_in_repo(self, results, script=None):
        """Runs the script in a directory with a `repo` folder; returns (commands, status, files)."""
        script = script or kaggle_gpu.kernel_script("https://github.com/a/b", "abc123")
        with tempfile.TemporaryDirectory() as work:
            os.mkdir(os.path.join(work, "repo"))
            out = os.path.join(work, "out")
            os.mkdir(out)
            here = os.getcwd()
            os.chdir(work)
            try:
                commands = run_script(script, results, out)
            finally:
                os.chdir(here)
            status = read_json(os.path.join(out, "status.json"))
            files = {}
            for name in ("train-files.txt", "held-files.txt"):
                path = os.path.join(work, "repo", name)
                if os.path.exists(path):
                    with open(path) as f:
                        text = f.read()
                    files[name] = text.split()
                    files["raw " + name] = text
        return commands, status, files

    def test_the_cards_on_the_machine_are_listed_in_the_status(self):
        _, status, _ = self.run_in_repo({})
        self.assertEqual(status["gpus"], ["GPU 0: Tesla T4", "GPU 1: Tesla T4"])

    def test_the_data_is_built_then_the_run_trains_stops_resumes_and_copies_its_logs(self):
        commands, status, files = self.run_in_repo({})
        self.assertTrue(status["ok"])
        self.assertEqual((status["train_skipped"], status["train_exit"], status["resume_exit"], status["train_enabled"]), (None, 0, 0, True))
        joined = "\n".join(commands)
        order = [joined.index(w) for w in (
            "midman-gpu step --json", "cargo build --release --locked -p midman-tokenizer --example train",
            "-p midman-data --example build_shards", "git ls-files '*.rs'", "examples/train --vocab 4096 --out tokenizer.txt",
            "build_shards --tokenizer tokenizer.txt --out shards/train", "--out shards/held",
            "midman-gpu train --shards shards/train --eval-shards shards/held --out run --preset mini", "--resume --anneal-steps 100", "cp repo/run/train.tsv", "cp repo/run/eval.tsv")]
        self.assertEqual(order, sorted(order))
        # The tokenizer is given the eight special tokens, in the order the vocabulary has them.
        tokenizer = next(c for c in commands if "examples/train --vocab" in c)
        specials = re.findall(r"--special '([^']+)'", tokenizer)
        self.assertEqual(specials, ["<|endoftext|>", "<|pad|>", "<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>", "<|command|>", "<|output|>", "<|exit_status|>"])
        self.assertIn("--list train-files.txt --eval-list held-files.txt", tokenizer)
        # One shard builder for the training files and one for the held-out files, each reading its list.
        shards = next(c for c in commands if "build_shards --tokenizer" in c)
        self.assertEqual(shards.count("--seq-len 256"), 2)
        self.assertIn("< train-files.txt", shards)
        self.assertIn("< held-files.txt", shards)

    def test_every_tenth_file_is_held_out_and_the_rest_train(self):
        _, status, files = self.run_in_repo({})
        listed = ["crates/x/src/f%d.rs" % i for i in range(25)]
        listed.sort()
        self.assertEqual(files["held-files.txt"], listed[9::10])
        self.assertEqual(files["train-files.txt"], [f for f in listed if f not in listed[9::10]])
        self.assertEqual(len(files["held-files.txt"]) + len(files["train-files.txt"]), 25)
        self.assertIn("training run data: 23 files, 2 of them held out", status["notes"])
        # One name on each line and a newline after the last, as the tools that read the lists expect.
        for name in ("train-files.txt", "held-files.txt"):
            self.assertTrue(files["raw " + name].endswith(chr(10)), name)
            self.assertEqual(files["raw " + name].count(chr(10)), len(files[name]), name)

    def test_the_two_phases_differ_in_their_budget_their_resume_and_their_files(self):
        commands, _, _ = self.run_in_repo({})
        first = next(c for c in commands if "midman-gpu train" in c and "--resume" not in c)
        second = next(c for c in commands if "midman-gpu train" in c and "--resume" in c)
        self.assertIn("--steps 2000 --minutes 0.25", first)
        self.assertTrue(first.endswith("--json > " + os.environ.get("MIDMAN_OUT", "") + "/train_a.json") or first.endswith("/train_a.json"), first)
        self.assertIn("--resume --anneal-steps 100 --json", second)
        self.assertNotIn("--minutes", second)
        self.assertTrue(second.endswith("/train_b.json"), second)
        # The same settings in both, or the saved run would not be accepted.
        common = kaggle_gpu.DEFAULT_TRAIN_ARGS
        self.assertIn(common, first)
        self.assertIn(common, second)
        self.assertEqual((kaggle_gpu.TRAIN_STEPS, kaggle_gpu.TRAIN_MINUTES, kaggle_gpu.TRAIN_DECAY), (2000, 0.25, 100))

    def test_the_sequence_the_run_asks_for_is_the_one_the_shards_are_built_with(self):
        self.assertIn("--seq 256", kaggle_gpu.DEFAULT_TRAIN_ARGS)
        script = kaggle_gpu.kernel_script("https://github.com/a/b", "abc123")
        self.assertEqual(script.count("--seq-len 256"), 2)
        self.assertIn("--preset mini", kaggle_gpu.DEFAULT_TRAIN_ARGS)
        self.assertIn("--vocab 4096", script)

    def test_a_data_stage_that_fails_stops_the_run_and_says_which(self):
        for word, stage in (
            ("-p midman-tokenizer --example train", "data build"),
            ("examples/train --vocab 4096", "data tokenizer"),
            ("build_shards --tokenizer", "data shards"),
        ):
            commands, status, _ = self.run_in_repo({word: 101})
            self.assertEqual(status["train_skipped"], stage, word)
            self.assertFalse(status["ok"], word)
            self.assertIsNone(status["train_exit"], word)
            self.assertFalse(any("midman-gpu train" in c for c in commands), word)
            # The probe and the step ran before it and are as they were.
            self.assertEqual((status["probe_exit"], status["step_exit"]), (0, 0))

    def test_a_phase_that_fails_makes_the_run_not_ok_and_the_other_phase_still_runs(self):
        commands, status, _ = self.run_in_repo({"--minutes 0.25": 3})
        self.assertEqual((status["train_exit"], status["resume_exit"], status["ok"]), (3, 0, False))
        commands, status, _ = self.run_in_repo({"--resume": 4})
        self.assertEqual((status["train_exit"], status["resume_exit"], status["ok"]), (0, 4, False))

    def test_the_logs_are_copied_whatever_the_phases_said(self):
        commands, _, _ = self.run_in_repo({"--minutes 0.25": 3})
        copies = [c for c in commands if c.startswith("cp repo/run/")]
        self.assertEqual(len(copies), 2)
        self.assertTrue(all("|| true" in c for c in copies))

    def test_no_training_arguments_means_no_training_run(self):
        script = kaggle_gpu.kernel_script("https://github.com/a/b", "abc123", train_args="")
        commands, status, files = self.run_in_repo({}, script)
        self.assertFalse(any("midman-gpu train" in c or "build_shards" in c or "git ls-files" in c for c in commands))
        self.assertEqual((status["train_enabled"], status["train_exit"], status["ok"]), (False, None, True))
        self.assertEqual(files, {})

    def test_the_training_arguments_are_quoted_into_the_script_and_a_flag_sets_them(self):
        script = kaggle_gpu.kernel_script("https://github.com/a/b", "abc123", train_args="--preset small --batch 4")
        ast.parse(script)
        self.assertIn('TRAIN_ARGS = "--preset small --batch 4"', script)
        tricky = kaggle_gpu.kernel_script("https://github.com/a/b", "abc123", train_args='x"; rm -rf /; "')
        ast.parse(tricky)
        self.assertNotIn('TRAIN_ARGS = "x"; rm', tricky)
        with tempfile.TemporaryDirectory() as d:
            argv = ["prepare", "--dir", d, "--username", "u", "--repo", "https://github.com/a/b", "--ref", "abc", "--train-args", "--preset tiny"]
            with redirect_stdout(io.StringIO()):
                self.assertEqual(kaggle_gpu.main(argv), 0)
            with open(os.path.join(d, "script.py")) as f:
                self.assertIn('TRAIN_ARGS = "--preset tiny"', f.read())
            with self.assertRaises(SystemExit) as raised, redirect_stdout(io.StringIO()), open(os.devnull, "w") as quiet:
                old, sys.stderr = sys.stderr, quiet
                try:
                    kaggle_gpu.main(["prepare", "--dir", d, "--username", "u", "--repo", "https://github.com/a/b", "--ref", "abc", "--train-args", "--x; rm -rf /"])
                finally:
                    sys.stderr = old
            self.assertEqual(raised.exception.code, 2)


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

    def test_the_time_of_a_steps_products_is_shown_against_the_steps_own_kernel(self):
        probe = dict(self.PROBE, step=[{"kernel": "train", "ms": 27.0}, {"kernel": "pipe44", "ms": 18.0}, {"kernel": "cublas", "ms": 9.0}], notes=["a note of the probe"])
        code, text = self.summary({"stage": "done", "ok": True, "probe_exit": 0, "notes": []}, probe)
        self.assertEqual(code, 0)
        self.assertIn("| train | 27.0 | 1.00x |", text)
        self.assertIn("| pipe44 | 18.0 | 1.50x |", text)
        self.assertIn("| cublas | 9.0 | 3.00x |", text)
        self.assertIn("- a note of the probe", text)
        self.assertLess(text.index("| train | 27.0"), text.index("| shape | best kernel"))

    def test_without_the_steps_own_kernel_there_is_no_ratio_and_without_times_no_table(self):
        _, text = self.summary({"stage": "done", "ok": True, "probe_exit": 0, "notes": []}, dict(self.PROBE, step=[{"kernel": "cublas", "ms": 9.0}]))
        self.assertIn("| cublas | 9.0 | - |", text)
        _, text = self.summary({"stage": "done", "ok": True, "probe_exit": 0, "notes": []}, self.PROBE)
        self.assertNotIn("The matrix products of one Mini training step", text)

    TRAIN_A = {"schema": 1, "command": "train", "ok": True, "device": "Tesla T4", "parameters": 3443136, "steps": 240, "total_steps": 2000,
               "tokens": 491520, "finished": False, "steps_taken": 240, "seconds": 15.2, "tokens_per_second": 32000.0, "last_loss": 4.5,
               "held_out": [{"name": "all", "loss": 5.1, "tokens": 16384}]}
    TRAIN_B = {"schema": 1, "command": "train", "ok": True, "device": "Tesla T4", "parameters": 3443136, "steps": 340, "total_steps": 340,
               "tokens": 696320, "finished": True, "steps_taken": 100, "seconds": 3.4, "tokens_per_second": 30000.0, "last_loss": 3.9,
               "held_out": [{"name": "all", "loss": 4.4, "tokens": 16384}]}
    TRAIN_STATUS = dict(GOOD_STATUS, train_enabled=True, train_skipped=None, train_exit=0, resume_exit=0)

    def train_summary(self, status, first, second, train_tsv="step\tloss\tgrad_norm\tlr\ttokens\tseconds\n10\t8.2\t1\t0.001\t20480\t1\n340\t3.9\t1\t0.0001\t696320\t20\n",
                      eval_tsv="step\teval_loss\ttokens\n100\t6.9\t16384\n340\t4.4\t16384\n"):
        with tempfile.TemporaryDirectory() as d:
            self.write(d, status, self.PROBE, self.STEP)
            for name, value in (("train_a.json", first), ("train_b.json", second)):
                if value is not None:
                    with open(os.path.join(d, name), "w") as f:
                        f.write("noise\n" + json.dumps(value) + "\n")
            for name, value in (("train.tsv", train_tsv), ("eval.tsv", eval_tsv)):
                if value is not None:
                    with open(os.path.join(d, name), "w") as f:
                        f.write(value)
            out = io.StringIO()
            with redirect_stdout(out):
                code = kaggle_gpu.summarize(types.SimpleNamespace(out=d))
        return code, out.getvalue()

    def test_the_summary_says_how_many_cards_the_machine_has_when_the_status_knows(self):
        code, text = self.summary(dict(self.GOOD_STATUS, gpus=["GPU 0: Tesla T4", "GPU 1: Tesla T4"]), self.PROBE, self.STEP)
        self.assertEqual(code, 0)
        self.assertIn("GPUs on the machine: 2 (Tesla T4, Tesla T4).", text)
        code, text = self.summary(dict(self.GOOD_STATUS, gpus=[]), self.PROBE, self.STEP)
        self.assertIn("GPUs on the machine: 0 listed.", text)
        code, text = self.summary(self.GOOD_STATUS, self.PROBE, self.STEP)
        self.assertNotIn("GPUs on the machine", text)

    def test_a_good_training_run_is_a_table_of_its_two_phases_and_exit_0(self):
        code, text = self.train_summary(self.TRAIN_STATUS, self.TRAIN_A, self.TRAIN_B)
        self.assertEqual(code, 0, text)
        for want in (
            "## Training run on the card",
            "| 1: stopped on its budget | 240 | 240 | 15.2 | 32000 | 4.500 | all 5.100 |",
            "| 2: resumed, decay of 100 steps | 100 | 340 | 3.4 | 30000 | 3.900 | all 4.400 |",
            "Training loss, first and last logged: 8.200 at step 10 -> 3.900 at step 340.",
            "Held-out loss, first and last: 6.900 at step 100 -> 4.400 at step 340.",
            "Result: **right**.",
            "training run exit codes: `0` and `0`",
        ):
            self.assertIn(want, text)
        self.assertLess(text.index("## Training step on the card"), text.index("## Training run on the card"))

    def test_a_run_that_asked_for_no_training_has_no_section_and_is_judged_as_before(self):
        code, text = self.summary(self.GOOD_STATUS, self.PROBE, self.STEP)
        self.assertEqual(code, 0)
        self.assertNotIn("Training run on the card", text)
        code, text = self.summary(dict(self.GOOD_STATUS, train_enabled=False), self.PROBE, self.STEP)
        self.assertEqual(code, 0)
        self.assertNotIn("Training run on the card", text)

    def test_each_way_a_training_run_can_be_wrong_is_said(self):
        good = (self.TRAIN_STATUS, self.TRAIN_A, self.TRAIN_B)
        cases = [
            ("the first phase finished", (good[0], dict(self.TRAIN_A, finished=True), good[2]), "the first phase finished instead of stopping on its time budget"),
            ("a first phase of a few steps", (good[0], dict(self.TRAIN_A, steps=19, steps_taken=19), dict(self.TRAIN_B, steps=119, total_steps=119)), "the first phase took only 19 steps"),
            ("a second phase that did not finish", (good[0], good[1], dict(self.TRAIN_B, finished=False)), "the second phase did not finish"),
            ("a second phase at another step", (good[0], good[1], dict(self.TRAIN_B, steps=339, total_steps=339)), "ended at step 339 of 339, not at 340"),
            ("a second phase whose total is not its step", (good[0], good[1], dict(self.TRAIN_B, total_steps=2000)), "ended at step 340 of 2000, not at 340"),
            ("an exit code", (dict(self.TRAIN_STATUS, resume_exit=2), good[1], good[2]), "an exit code was not 0 (first 0, second 2)"),
        ]
        for what, (status, first, second), message in cases:
            code, text = self.train_summary(status, first, second)
            self.assertEqual(code, 1, what)
            self.assertIn("Result: **WRONG**.", text, what)
            self.assertIn(message, text, what)
        code, text = self.train_summary(good[0], good[1], good[2], train_tsv="step\tloss\n10\t3.0\n340\t3.5\n")
        self.assertEqual(code, 1)
        self.assertIn("the training loss did not fall (3.000 -> 3.500)", text)
        # A loss that stood still did not fall, and one logged loss is no log.
        code, text = self.train_summary(good[0], good[1], good[2], train_tsv="step\tloss\n10\t3.0\n340\t3.0\n")
        self.assertEqual(code, 1)
        self.assertIn("the training loss did not fall (3.000 -> 3.000)", text)
        code, text = self.train_summary(good[0], good[1], good[2], train_tsv="step\tloss\n10\t3.0\n")
        self.assertEqual(code, 1)
        self.assertIn("the training loss did not fall (no log)", text)
        code, text = self.train_summary(good[0], good[1], good[2], eval_tsv="step\teval_loss\ttokens\n100\t4.0\t1\n340\t4.0\t1\n")
        self.assertEqual(code, 1)
        self.assertIn("the held-out loss did not fall (4.000 -> 4.000)", text)
        code, text = self.train_summary(good[0], good[1], good[2], train_tsv=None, eval_tsv=None)
        self.assertEqual(code, 1)
        self.assertIn("the training loss did not fall (no log)", text)
        self.assertIn("the held-out loss did not fall (no log)", text)

    def test_a_phase_with_no_result_or_an_error_is_said_and_not_ok(self):
        code, text = self.train_summary(dict(self.TRAIN_STATUS, train_exit=101), None, self.TRAIN_B)
        self.assertEqual(code, 1)
        self.assertIn("The first phase gave no result (exit code `101`; read the kernel log).", text)
        self.assertNotIn("The second phase gave no result", text)
        error = {"schema": 1, "command": "train", "ok": False, "error": {"kind": "environment", "message": "no cuda"}}
        code, text = self.train_summary(self.TRAIN_STATUS, self.TRAIN_A, error)
        self.assertEqual(code, 1)
        self.assertIn("The second phase gave an error: `no cuda`.", text)
        code, text = self.train_summary(self.TRAIN_STATUS, None, None)
        self.assertEqual(code, 1)
        self.assertIn("The first phase gave no result", text)
        self.assertIn("The second phase gave no result", text)

    def test_a_run_whose_data_stage_failed_says_which_and_is_not_ok(self):
        code, text = self.train_summary(dict(self.TRAIN_STATUS, train_skipped="data shards", train_exit=None, resume_exit=None, ok=False), None, None)
        self.assertEqual(code, 1)
        self.assertIn("The training run did not start: the stage `data shards` failed", text)
        self.assertNotIn("| phase |", text)

    def test_a_phase_without_a_last_loss_or_held_out_sets_has_dashes(self):
        first = {k: v for k, v in self.TRAIN_A.items() if k not in ("last_loss", "held_out")}
        code, text = self.train_summary(self.TRAIN_STATUS, first, self.TRAIN_B)
        self.assertEqual(code, 0, text)
        self.assertIn("| 1: stopped on its budget | 240 | 240 | 15.2 | 32000 | - | - |", text)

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


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@contextmanager
def environment(**values):
    """The environment variables changed for a while (None removes one)."""
    before = {name: os.environ.get(name) for name in values}

    def apply(wanted):
        for name, value in wanted.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value

    apply(values)
    try:
        yield
    finally:
        apply(before)


def put(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)


DATA = [("code_mb", "30"), ("reserve", "code:synth=50 code:own=5"), ("seq", "256")]
RUN = "--preset mini --steps 40 --batch 8 --seq 256"

# What the commands of a run that went well would have left in the repository.
MADE = {
    "held-sets.txt": "rust-code\nsynth-in\nset2\nNot_A_Name\n",
    "tokenizer.txt": "tok",
    "ingest-raw.txt": "raw",
    "policy-report.tsv": "p",
    "notices.tsv": "n",
    "corpus-report.txt": "c",
    "synth-report.txt": "synth",
    "filter-report.txt": "f",
    "filter-rejects.tsv": "r",
    "step-summary.md": "### corpus",
    "run-out/state.safetensors": "state",
    "run-out/weights.safetensors": "weights",
    "run-out/train.tsv": "t",
    "run-out/eval.tsv": "e",
    "run-out/eval-rust-code.tsv": "e",
    "run-out/summary.txt": "s",
    "shards/held-rust-code/0.mmtokens": "1",
    "shards/held/0.mmtokens": "all",
    "shards/train/0.mmtokens": "train",
    "data-src/big.rs": "fetched",
}


class TrainScriptTests(unittest.TestCase):
    def run_train(self, results=None, takes=None, made=MADE, raise_on=None, minutes=20, gpus=2, run=RUN):
        """Runs the training kernel's script with the commands faked: `results` maps a word of a
        command to its exit code, `takes` to the seconds it takes; `made` is what is in the
        repository afterwards. Returns (commands, status, out, work)."""
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        out, work = os.path.join(root.name, "out"), os.path.join(root.name, "work")
        os.makedirs(out)
        for name, text in made.items():
            put(os.path.join(work, "repo", name), text)
        script = kaggle_gpu.train_kernel_script("https://x/r.git", "abc123", DATA, run, minutes)
        now = [5000.0]
        commands = []

        def fake_run(cmd, **kwargs):
            commands.append(cmd)
            now[0] += next((s for word, s in (takes or {}).items() if word in cmd), 1)
            if raise_on and raise_on in cmd:
                raise OSError("no such thing")
            if cmd == "nvidia-smi -L":
                return types.SimpleNamespace(returncode=0, stdout="".join("GPU %d: Tesla T4 (UUID: u%d)\n" % (i, i) for i in range(gpus)))
            return types.SimpleNamespace(returncode=next((c for word, c in (results or {}).items() if word in cmd), 0), stdout="")

        real_run, real_time = subprocess.run, time.time
        subprocess.run, time.time = fake_run, lambda: now[0]
        try:
            with environment(MIDMAN_OUT=out, MIDMAN_WORK=work, PATH=os.environ["PATH"], LD_LIBRARY_PATH=os.environ.get("LD_LIBRARY_PATH")):
                with redirect_stdout(io.StringIO()):
                    exec(compile(script, "kaggle-train", "exec"), {"__name__": "__main__"})
        finally:
            subprocess.run, time.time = real_run, real_time
        return commands, read_json(os.path.join(out, "status.json")), out, work

    def command(self, commands, word):
        found = [c for c in commands if word in c]
        self.assertEqual(len(found), 1, (word, commands))
        return found[0]

    def test_the_data_is_made_by_the_train_workflows_steps_and_the_model_trained_on_it(self):
        commands, status, out, work = self.run_train()
        order = [commands.index(self.command(commands, w)) for w in ("sh.rustup.rs", "git clone", "cargo build", "import yaml", "workflow_steps.py", "midman-gpu train")]
        self.assertEqual(order, sorted(order))
        clone = self.command(commands, "git clone")
        self.assertTrue(clone.startswith("cd %s && " % work), clone)
        self.assertIn("git clone --depth 1 https://x/r.git repo && cd repo && git fetch --depth 1 origin abc123 && git checkout FETCH_HEAD", clone)
        self.assertIn("-p midman-gpu --features cuda", self.command(commands, "cargo build"))
        data = self.command(commands, "workflow_steps.py")
        self.assertTrue(data.startswith("cd %s/repo && timeout 180m python3 scripts/workflow_steps.py --workflow .github/workflows/train.yml " % work), data)
        self.assertIn("--steps policy,fetch,notices,corpus,filter,synth,tokenizer,shards ", data)
        self.assertIn("--input code_mb=30 --input 'reserve=code:synth=50 code:own=5' --input seq=256 ", data)
        self.assertIn('--step-output "toolchain.version=$(rustc --version)" --run-id kaggle --run-number 1 --workdir .', data)
        train = self.command(commands, "midman-gpu train")
        self.assertEqual(train, "cd %s/repo && ./target/release/midman-gpu train --shards shards/train --eval-shards shards/held --out run-out "
                                "--eval-set rust-code=shards/held-rust-code --eval-set synth-in=shards/held-synth-in --eval-set set2=shards/held-set2 "
                                "--preset mini --steps 40 --batch 8 --seq 256 --minutes 20 --json > %s/train.json" % (work, out))
        self.assertEqual((status["ok"], status["stage"], status["data_exit"], status["train_exit"], status["minutes"]), (True, "done", 0, 0, 20))
        self.assertEqual(status["ref"], "abc123")
        self.assertEqual(status["data_inputs"], [list(p) for p in DATA])
        self.assertEqual(status["gpus"], ["GPU 0: Tesla T4", "GPU 1: Tesla T4"])
        self.assertEqual(status["notes"][-1], "held-out set left out, not a name: 'Not_A_Name'")

    def test_only_the_results_are_kept_as_the_train_artifact_lays_them_out(self):
        _, status, out, _ = self.run_train()
        kept = sorted(os.path.relpath(os.path.join(d, n), out) for d, _, names in os.walk(out) for n in names)
        want = ["train-run/" + n for n in MADE if n not in ("step-summary.md", "shards/held/0.mmtokens", "shards/train/0.mmtokens", "data-src/big.rs")]
        self.assertEqual(kept, sorted(want + ["status.json", "step-summary.md"]))
        self.assertIn(["train-run/run-out/weights.safetensors", 7], status["files"])
        self.assertEqual(sorted(n for n, _ in status["files"]), sorted(want + ["step-summary.md"]))

    def test_a_failing_stage_stops_the_run_and_still_keeps_what_there_is(self):
        commands, status, out, _ = self.run_train(results={"workflow_steps.py": 1})
        self.assertFalse(any("midman-gpu train" in c for c in commands))
        self.assertEqual((status["ok"], status["data_exit"], status["train_exit"]), (False, 1, None))
        self.assertFalse(any("stopped after" in n for n in status["notes"]))
        self.assertTrue(os.path.isfile(os.path.join(out, "train-run", "ingest-raw.txt")))
        commands, status, _, _ = self.run_train(results={"cargo build": 101}, made={})
        self.assertFalse(any("workflow_steps.py" in c or "midman-gpu train" in c for c in commands))
        self.assertEqual((status["ok"], status["data_exit"]), (False, None))
        self.assertEqual(status["notes"][-1], "stopped at build")
        self.assertEqual(status["files"], [])
        _, status, out, _ = self.run_train(results={"midman-gpu train": 1})
        self.assertEqual((status["ok"], status["data_exit"], status["train_exit"]), (False, 0, 1))
        self.assertTrue(os.path.isfile(os.path.join(out, "train-run", "run-out", "train.tsv")))

    def test_a_run_for_more_cards_than_the_machine_has_stops_before_the_build(self):
        two = RUN + " --devices 2"
        for gpus, wanted in ((1, "the run needs 2 cards and this machine has 1"), (0, "the run needs 2 cards and this machine has 0")):
            commands, status, out, _ = self.run_train(gpus=gpus, run=two, made={})
            self.assertFalse(any(w in c for c in commands for w in ("sh.rustup.rs", "git clone", "cargo build", "workflow_steps.py", "midman-gpu train")), commands)
            self.assertEqual((status["ok"], status["data_exit"], status["train_exit"]), (False, None, None))
            self.assertEqual(status["notes"][-2:], [wanted, "stopped at gpus"])
        # Two cards are enough for two, and one card for a run of one (stated or not); the last flag counts.
        for gpus, run in ((2, two), (3, two), (1, RUN), (1, RUN + " --devices 1"), (0, RUN + " --devices 1"), (2, RUN + " --devices 4 --devices 2"), (0, RUN)):
            commands, status, _, _ = self.run_train(gpus=gpus, run=run)
            self.assertTrue(any("midman-gpu train" in c for c in commands), (gpus, run))
            self.assertTrue(status["ok"])
        commands, status, _, _ = self.run_train(gpus=2, run=RUN + " --devices 2 --devices 4")
        self.assertEqual(status["notes"][-2:], ["the run needs 4 cards and this machine has 2", "stopped at gpus"])

    def test_data_steps_that_take_too_long_are_stopped_and_it_is_said(self):
        commands, status, _, _ = self.run_train(results={"workflow_steps.py": 124})
        self.assertFalse(any("midman-gpu train" in c for c in commands))
        self.assertEqual((status["ok"], status["data_exit"]), (False, 124))
        self.assertIn("the data steps were stopped after 180 minutes", status["notes"])
        self.assertEqual(kaggle_gpu.DATA_MINUTES, 180)

    def test_an_exception_is_written_down_and_the_results_are_still_kept(self):
        _, status, out, _ = self.run_train(raise_on="workflow_steps.py")
        self.assertEqual((status["stage"], status["ok"]), ("done", False))
        self.assertIn("exception: OSError('no such thing')", status["notes"])
        self.assertTrue(os.path.isfile(os.path.join(out, "train-run", "tokenizer.txt")))

    def test_the_training_gets_what_is_left_of_the_session(self):
        # 720 minutes of session less 45 of margin is 675; the data takes all but a little.
        commands, status, _, _ = self.run_train(takes={"workflow_steps.py": 660 * 60}, minutes=600)
        self.assertEqual(status["minutes"], 15)
        self.assertIn("--minutes 15 --json", self.command(commands, "midman-gpu train"))
        self.assertIn("training budget cut to 15 minutes: the session ends at 720", status["notes"])
        commands, status, _, _ = self.run_train(takes={"workflow_steps.py": 675 * 60}, minutes=600)
        self.assertFalse(any("midman-gpu train" in c for c in commands))
        self.assertEqual((status["ok"], status["minutes"], status["train_exit"]), (False, None, None))
        self.assertIn("no time left in the session to train", status["notes"])
        _, status, _, _ = self.run_train(takes={"workflow_steps.py": 74 * 60}, minutes=600)
        self.assertEqual(status["minutes"], 600)
        self.assertFalse(any("cut" in n for n in status["notes"]))

    def test_the_edges_of_the_session_budget(self):
        # Six commands of one second come before the data steps. 674 minutes and 6 seconds in leaves one minute.
        commands, status, _, _ = self.run_train(takes={"workflow_steps.py": 674 * 60}, minutes=600)
        self.assertEqual(status["minutes"], 1)
        self.assertIn("--minutes 1 --json", self.command(commands, "midman-gpu train"))
        # Exactly the minutes asked for are left: nothing is cut and nothing is said.
        _, status, _, _ = self.run_train(takes={"workflow_steps.py": 75 * 60 - 6}, minutes=600)
        self.assertEqual(status["minutes"], 600)
        self.assertFalse(any("cut" in n for n in status["notes"]))
        _, status, _, _ = self.run_train(takes={"workflow_steps.py": 76 * 60 - 6}, minutes=600)
        self.assertEqual(status["minutes"], 599)
        self.assertIn("training budget cut to 599 minutes: the session ends at 720", status["notes"])

    def test_a_file_that_cannot_be_copied_is_noted_and_the_others_are_still_kept(self):
        real = shutil.copy

        def copy(path, target):
            if "weights" in path:
                raise OSError("disk full")
            return real(path, target)

        shutil.copy = copy
        try:
            _, status, out, _ = self.run_train()
        finally:
            shutil.copy = real
        self.assertIn("could not keep train-run/run-out/weights.safetensors: disk full", status["notes"])
        self.assertNotIn("train-run/run-out/weights.safetensors", [n for n, _ in status["files"]])
        self.assertTrue(os.path.isfile(os.path.join(out, "train-run", "run-out", "state.safetensors")))


class PrepareTrainTests(unittest.TestCase):
    def arguments(self, folder, *extra):
        return ["prepare-train", "--dir", folder, "--username", "someone", "--repo", "https://github.com/o/r.git", "--ref", "abc",
                "--preset", "mini", "--steps", "16000", "--batch", "8", "--seq", "256", "--minutes", "20"] + list(extra)

    def prepare(self, *extra):
        with tempfile.TemporaryDirectory() as folder:
            out = io.StringIO()
            with redirect_stdout(out):
                self.assertEqual(kaggle_gpu.main(self.arguments(folder, *extra)), 0)
            with open(os.path.join(folder, "script.py")) as f:
                script = f.read()
            values = {}
            for node in ast.parse(script).body:
                if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) in ("REPO", "REF", "DATA_INPUTS", "RUN_ARGS", "MINUTES"):
                    values[node.targets[0].id] = ast.literal_eval(node.value)
            return read_json(os.path.join(folder, "kernel-metadata.json")), values, out.getvalue()

    def refused(self, message, *extra):
        with tempfile.TemporaryDirectory() as folder:
            err = io.StringIO()
            with self.assertRaises(SystemExit) as raised, redirect_stderr(err), redirect_stdout(io.StringIO()):
                kaggle_gpu.main(self.arguments(folder, *extra))
            self.assertEqual(raised.exception.code, 2)
            self.assertIn(message, err.getvalue())
            self.assertEqual(os.listdir(folder), [], "a refused run writes nothing")

    def test_the_kernel_is_written_with_the_settings(self):
        meta, values, said = self.prepare("--data", "code_mb=30", "--data", "reserve=code:synth=50", "--seed", "7", "--max-lr", "0.003")
        self.assertEqual(meta["id"], "someone/midman-gpu-train")
        self.assertEqual(re.sub(r"[^a-z0-9]+", "-", meta["title"].lower()), "midman-gpu-train", "Kaggle makes the slug from the title")
        self.assertEqual(meta["accelerator"], "NvidiaTeslaT4")
        self.assertEqual(values["REPO"], "https://github.com/o/r.git")
        self.assertEqual(values["REF"], "abc")
        self.assertEqual(values["MINUTES"], 20)
        self.assertEqual(values["DATA_INPUTS"], [["code_mb", "30"], ["reserve", "code:synth=50"], ["seed", "7"], ["seq", "256"]])
        self.assertEqual(values["RUN_ARGS"], "--preset mini --steps 16000 --batch 8 --seq 256 --seed 7 --max-lr 0.003 --log-every 100 --eval-every 500 --eval-batches 16 --save-every 500")
        self.assertIn("data: code_mb=30; reserve=code:synth=50; seed=7; seq=256\n", said)
        self.assertIn("training: %s --minutes 20\n" % values["RUN_ARGS"], said)

    def test_the_further_settings_are_added_and_win(self):
        _, values, _ = self.prepare("--data", "code_mb=30", "--data-more", " code_mb=50 ; near_dup=true;; manifest=data/manifest.txt ",
                                    "--run-more", "--log-every 10 --clip 0.5 --warmup 0 --min-lr 1e-5 --weight-decay .05 --save-every 1 --eval-every 2 --eval-batches 3")
        self.assertEqual(values["DATA_INPUTS"], [["code_mb", "50"], ["manifest", "data/manifest.txt"], ["near_dup", "true"], ["seed", "1"], ["seq", "256"]])
        self.assertTrue(values["RUN_ARGS"].endswith("--save-every 500 --log-every 10 --clip 0.5 --warmup 0 --min-lr 1e-5 --weight-decay .05 --save-every 1 --eval-every 2 --eval-batches 3"), values["RUN_ARGS"])

    def test_bad_settings_are_refused_before_any_gpu_time(self):
        self.refused("--preset is `huge`", "--preset", "huge")
        for flag in ("--steps", "--batch", "--seq"):
            self.refused("%s is `0`, not a whole number of at least 1" % flag, flag, "0")
            self.refused("%s is `x;rm`" % flag, flag, "x;rm")
        self.refused("--seed is `-1`", "--seed=-1")
        self.refused("--max-lr is `fast`, not a number", "--max-lr", "fast")
        self.refused("--max-lr must be above zero", "--max-lr", "0.0")
        self.refused("--minutes is `0`", "--minutes", "0")
        self.refused("--minutes is `1.5`", "--minutes", "1.5")
        self.refused("--minutes is 661: at most 660", "--minutes", "661")
        self.refused("`--clip` has an odd word", "--run-more=--clip")
        for flag in ("--shards", "--out", "--minutes", "--resume", "--seq", "--preset", "--json", ";reboot"):
            self.refused("--run-more may not give `%s`" % flag, "--run-more", "%s 1" % flag)
        self.refused("--log-every is `0`", "--run-more", "--log-every 0")
        self.refused("--clip is `$(id)`, not a number", "--run-more", "--clip $(id)")
        self.refused("give `seq` as --seq", "--data", "seq=128")
        self.refused("give `seed` as --seed", "--data-more", "seed=2")
        self.refused("`code_mb` is not NAME=VALUE", "--data", "code_mb")
        self.refused("has characters it should not", "--data", "manifest=$(id)")
        self.refused("has characters it should not", "--data", "Code_mb=1")
        self.refused("code_mb is `lots`, not a number", "--data", "code_mb=lots")
        self.refused("docs_mb must be above zero", "--data", "docs_mb=0")
        self.refused("vocab is `100`, not a whole number of at least 264", "--data", "vocab=100")
        self.refused("is not KIND:NAME=PERCENT", "--data", "reserve=code:synth")
        for word in ("code:synth=91", "docs:synth=10", "code:synth=2.5"):
            self.refused("a whole number up to 90, not `%s`" % word, "--data", "reserve=code:own=5 " + word)
        self.refused("the workflow has no input `code_gb`", "--data", "code_gb=1")
        self.refused("not one of false, true", "--data", "quality_filter=maybe")
        self.refused("--repo has characters", "--repo", "x y")
        self.refused("--ref has characters", "--ref", "a;b")
        self.refused("is the GPU Kaggle gives when none is named", "--accelerator", "NvidiaTeslaP100")
        self.refused("is not a Kaggle GPU ID", "--accelerator", "gpu")
        self.refused("data steps cannot run", "--workflow", "/nowhere/train.yml")

    def test_the_edges_that_are_allowed(self):
        _, values, _ = self.prepare("--minutes", "660", "--seed", "0", "--data", "vocab=264", "--data", "reserve=code:synth=90 docs:own=2.5")
        self.assertEqual(values["MINUTES"], 660)
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
            args = ["prepare-train", "--dir", folder, "--username", "u", "--repo", "r", "--ref", "f", "--preset", "tiny", "--steps", "1", "--batch", "1", "--seq", "1", "--minutes", "1", "--max-lr", "1"]
            self.assertEqual(kaggle_gpu.main(args), 0)
        for preset in ("smoke", "tiny", "mini", "small", "plus", "base", "medium", "large"):
            with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
                self.assertEqual(kaggle_gpu.main(self.arguments(folder, "--preset", preset)), 0, preset)
        self.assertEqual(kaggle_gpu.PRESETS, ("smoke", "tiny", "mini", "small", "plus", "base", "medium", "large"))
        for number in ("1e-5", ".05", "5.", "2E+3", "0.003"):
            self.prepare("--max-lr", number)

    def test_the_number_of_cards_is_a_flag_of_the_run_and_must_divide_the_batch(self):
        _, values, _ = self.prepare("--batch", "8", "--run-more=--devices 2")
        self.assertTrue(values["RUN_ARGS"].endswith("--save-every 500 --devices 2"), values["RUN_ARGS"])
        for n in ("1", "2", "4", "8"):
            self.prepare("--batch", "8", "--run-more=--devices " + n)
        # No flag is one card: any batch will do.
        _, values, _ = self.prepare("--batch", "7")
        self.assertNotIn("--devices", values["RUN_ARGS"])
        self.refused("--batch 8 does not divide among --devices 3", "--batch", "8", "--run-more=--devices 3")
        self.refused("--batch 8 does not divide among --devices 5", "--batch", "8", "--run-more=--devices 5")
        self.refused("--devices is 16: at most 8", "--batch", "32", "--run-more=--devices 16")
        self.refused("--devices is 9: at most 8", "--batch", "9", "--run-more=--devices 9")
        self.refused("--devices is `0`", "--run-more=--devices 0")
        self.refused("--devices is `-1`", "--run-more=--devices -1")
        # The last one counts, as the trainer's does.
        _, values, _ = self.prepare("--batch", "8", "--run-more=--devices 3 --devices 2")
        self.assertTrue(values["RUN_ARGS"].endswith("--devices 3 --devices 2"))
        self.refused("--batch 8 does not divide among --devices 3", "--batch", "8", "--run-more=--devices 2 --devices 3")

    def test_the_most_cards_is_what_the_trainer_allows(self):
        with open(os.path.join(ROOT, "apps", "midman-gpu", "src", "parallel.rs")) as f:
            found = re.search(r"pub const MAX_DEVICES: usize = ([0-9]+);", f.read())
        self.assertEqual(int(found.group(1)), kaggle_gpu.MAX_DEVICES)

    def test_empty_and_odd_values_are_refused_not_crashed_on(self):
        self.refused("--steps is ``", "--steps", "")
        self.refused("--minutes is ``", "--minutes", "")
        self.refused("--seed is ``", "--seed=")
        self.refused("--max-lr is ``, not a number", "--max-lr", "")
        self.refused("--max-lr is `1e`, not a number", "--max-lr", "1e")
        self.refused("--max-lr is `1x`, not a number", "--max-lr", "1x")
        self.refused("--max-lr is `-1`, not a number", "--max-lr=-1")
        self.refused("--max-lr is `e5`, not a number", "--max-lr", "e5")
        self.refused("--warmup is `-1`", "--run-more=--warmup -1")
        self.refused("--clip is `1x`, not a number", "--run-more=--clip 1x")
        self.refused("vocab is `263`", "--data", "vocab=263")
        self.refused("vocab is ``", "--data", "vocab=")
        self.refused("docs_mb is `0.0`", "--data", "docs_mb=0.0") if False else self.refused("docs_mb must be above zero", "--data", "docs_mb=0.0")
        self.refused("code_mb must be above zero", "--data", "code_mb=0")
        self.refused("the reserve word `code:synth=50x` is not KIND:NAME=PERCENT", "--data", "reserve=code:synth=50x")
        self.refused("the reserve word `code:own=` is not KIND:NAME=PERCENT", "--data", "reserve=code:own=")
        self.refused("the reserve word `other:own=5` is not KIND:NAME=PERCENT", "--data", "reserve=other:own=5")

    def test_the_data_steps_are_all_of_the_train_workflows_steps_before_training(self):
        workflow = kaggle_gpu.workflow_steps.load_workflow(kaggle_gpu.TRAIN_WORKFLOW)
        ids = []
        for step in workflow["jobs"]["train"]["steps"]:
            if step.get("id") == "previous":
                break
            if "run" in step and step.get("id") not in (None, "toolchain"):
                ids.append(step["id"])
        self.assertEqual(ids, list(kaggle_gpu.DATA_STEPS))

    def test_the_trainers_flags_are_all_accounted_for(self):
        with open(os.path.join(ROOT, "apps", "midman-gpu", "src", "train.rs")) as f:
            usage = next(line for line in f if line.startswith("pub const USAGE"))
        ours = {"--preset", "--steps", "--batch", "--seq", "--seed", "--max-lr"}
        script = {"--shards", "--out", "--eval-shards", "--eval-set", "--minutes", "--resume", "--anneal-steps", "--json"}
        more = set(kaggle_gpu.RUN_MORE_WHOLE) | set(kaggle_gpu.RUN_MORE_NUMBER)
        self.assertEqual(set(re.findall(r"--[a-z-]+", usage)), ours | script | more)


class PushAndStateTests(unittest.TestCase):
    def push(self, code, text):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            result = kaggle_gpu.push(types.SimpleNamespace(dir="k"), run=lambda folder: (code, text))
        self.assertIn(text, out.getvalue())
        return result, err.getvalue()

    def test_a_refused_push_fails_although_the_command_line_exits_0(self):
        self.assertEqual(self.push(0, "Kernel version 3 successfully pushed.  Please check progress at https://x"), (0, ""))
        for code, text in ((0, "Kernel push error: Maximum batch GPU session count of 2 reached"), (1, "401 Unauthorized"), (1, "successfully pushed")):
            result, err = self.push(code, text)
            self.assertEqual(result, 1, text)
            self.assertIn("was not started", err)

    def test_push_and_state_call_the_kaggle_command_line(self):
        calls = []

        def fake_run(cmd, **kwargs):
            calls.append(cmd)
            return types.SimpleNamespace(returncode=0, stdout='u/k has status "KernelWorkerStatus.RUNNING"\n', stderr="note\n")

        real = subprocess.run
        subprocess.run = fake_run
        try:
            self.assertEqual(kaggle_gpu.kaggle_push("kaggle-kernel"), (0, 'u/k has status "KernelWorkerStatus.RUNNING"\nnote\n'))
            out = io.StringIO()
            with redirect_stdout(out):
                self.assertEqual(kaggle_gpu.main(["state", "--kernel", "u/k"]), 0)
        finally:
            subprocess.run = real
        self.assertEqual(out.getvalue(), "RUNNING\n")
        self.assertEqual(calls, [["kaggle", "kernels", "push", "-p", "kaggle-kernel"], ["kaggle", "kernels", "status", "u/k"]])

    def test_a_state_kaggle_does_not_give_is_unknown_with_its_reason(self):
        for code, text in ((1, "Cannot access kernel: Permission denied"), (0, "nothing to see"), (1, 'x has status "COMPLETE"')):
            out, err = io.StringIO(), io.StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                self.assertEqual(kaggle_gpu.state(types.SimpleNamespace(kernel="u/k"), status=lambda k, c=code, t=text: (c, t)), 0)
            self.assertEqual(out.getvalue(), "UNKNOWN\n")
            self.assertIn(text, err.getvalue())


RESULT = {"schema": 1, "command": "train", "ok": True, "device": "Tesla T4", "parameters": 3443136, "steps": 9000, "total_steps": 16000,
          "tokens": 18432000, "finished": False, "steps_taken": 9000, "seconds": 1200.0, "tokens_per_second": 15360.0}
GOOD = {"stage": "done", "ok": True, "ref": "0123456789abcdef", "gpus": ["GPU 0: Tesla T4", "GPU 1: Tesla T4"], "data_inputs": [["code_mb", "30"], ["seq", "256"]],
        "run_args": "--preset mini", "minutes_asked": 20, "minutes": 20, "data_exit": 0, "train_exit": 0, "files": [["train-run/tokenizer.txt", 3]], "notes": ["a note"]}
TRAIN_TSV = "step\tloss\tgrad_norm\tlr\ttokens\tseconds\n100\t5.5\t1\t0.002\t1\t1\n9000\t2.25\t1\t0.001\t2\t2\n"
EVAL_TSV = "step\teval_loss\ttokens\n500\t4.5\t1\n9000\t2.5\t1\n"


class TrainSummaryTests(unittest.TestCase):
    def summary(self, status=GOOD, result=RESULT, train=TRAIN_TSV, evals=None, weights=True, tokenizer=True, run_id="777"):
        with tempfile.TemporaryDirectory() as out:
            if status is not None:
                put(os.path.join(out, "status.json"), json.dumps(status))
            if result is not None:
                put(os.path.join(out, "train.json"), json.dumps(result) + "\n")
            run = os.path.join(out, "train-run", "run-out")
            if train is not None:
                put(os.path.join(run, "train.tsv"), train)
            for name, text in (evals if evals is not None else {"eval.tsv": EVAL_TSV, "eval-rust-code.tsv": EVAL_TSV.replace("2.5\t", "3.5\t")}).items():
                put(os.path.join(run, name), text)
            if weights:
                put(os.path.join(run, "weights.safetensors"), "w")
            if tokenizer:
                put(os.path.join(out, "train-run", "tokenizer.txt"), "t")
            said = io.StringIO()
            with redirect_stdout(said):
                code = kaggle_gpu.main(["train-summary", "--out", out, "--run-id", run_id])
            return code, said.getvalue()

    def test_a_good_run_says_what_it_did_and_how_to_try_the_model(self):
        code, text = self.summary()
        self.assertEqual(code, 0, text)
        for wanted in ("GPUs on the machine: 2 (Tesla T4, Tesla T4).", "Commit `0123456789ab`.", "- data: code_mb=30; seq=256",
                       "- training: `--preset mini`, budget 20 of the 20 minutes asked for", "- a note",
                       "The run **stopped on its time budget** at step 9000 of 16000 on Tesla T4: 3443136 parameters, 18432000 tokens seen; 9000 steps in 1200 s (15360 tokens/s).",
                       "Training loss, first and last logged: 5.500 at step 100 -> 2.250 at step 9000.",
                       "| all | 4.500 | 2.500 | 9000 |", "| rust-code | 4.500 | 3.500 | 9000 |",
                       "the run id `777`", "- `train-run/tokenizer.txt` (3 bytes)", "Result: **right**."):
            self.assertIn(wanted, text)
        code, text = self.summary(status=dict(GOOD, notes=["nvrtc candidates: ['/usr/local/cuda/lib64/libnvrtc.so']", "a note", "nvrtc candidates are not a note of its own"]))
        self.assertEqual(code, 0, text)
        self.assertIn("- a note\n", text)
        self.assertNotIn("nvrtc candidates:", text)
        self.assertIn("- nvrtc candidates are not a note of its own", text)
        code, text = self.summary(result=dict(RESULT, finished=True), run_id="")
        self.assertEqual(code, 0)
        self.assertIn("The run **finished** at step 9000", text)
        self.assertNotIn("run id", text)

    def wrong(self, *messages, **kwargs):
        code, text = self.summary(**kwargs)
        self.assertEqual(code, 1, text)
        self.assertIn("Result: **WRONG**.", text)
        for message in messages:
            self.assertIn(message, text)
        return text

    def test_the_held_out_table_has_the_whole_held_out_set_first_and_then_the_sets_by_name(self):
        # "abc" sorts before "all", and as file names "eval-abc-x.tsv" comes before "eval-abc.tsv".
        evals = {name: EVAL_TSV for name in ("eval-synth-in.tsv", "eval.tsv", "eval-rust-code.tsv", "eval-fim.tsv", "eval-abc.tsv", "eval-abc-x.tsv")}
        _, text = self.summary(evals=evals)
        rows = [line.split(" | ")[0][2:] for line in text.splitlines() if line.startswith("| ") and line.endswith(" | 9000 |")]
        self.assertEqual(rows, ["all", "abc", "abc-x", "fim", "rust-code", "synth-in"])

    def test_what_goes_wrong_is_said(self):
        text = self.wrong("- the data steps did not finish", status=dict(GOOD, data_exit=1, train_exit=None), result=None, weights=False)
        self.assertNotIn("did not end well", text)
        self.assertNotIn("run id", text)
        text = self.wrong("- the data steps did not finish", status=dict(GOOD, data_exit=None, train_exit=None, notes=["stopped at build"]), result=None, weights=False)
        self.assertIn("- stopped at build", text)
        self.wrong("- the training did not end well (exit code 3)", "- the trainer gave an error: `no usable CUDA device`",
                   status=dict(GOOD, train_exit=3), result={"ok": False, "error": {"message": "no usable CUDA device"}})
        self.wrong("- the trainer wrote no result", result=None)
        self.wrong("- there is no run-out/weights.safetensors", weights=False)
        self.wrong("- there is no tokenizer.txt", tokenizer=False)
        self.wrong("- there is no run-out/weights.safetensors and no tokenizer.txt", weights=False, tokenizer=False)
        self.wrong("- the training loss did not fall", train=TRAIN_TSV.replace("2.25", "5.5"))
        self.wrong("- the training loss did not fall", train=TRAIN_TSV.replace("2.25", "6.0"))
        code, text = self.summary(status=None)
        self.assertEqual(code, 1)
        self.assertIn("No status.json came back", text)

    def test_logs_that_are_short_or_missing_are_left_out(self):
        code, text = self.summary(train="step\tloss\n100\t5.5\n", evals={})
        self.assertEqual(code, 0, text)
        self.assertNotIn("Training loss", text)
        self.assertNotIn("held-out set", text)
        code, text = self.summary(evals={"eval.tsv": EVAL_TSV, "eval-rust-code.tsv": "step\teval_loss\ttokens\n"})
        self.assertEqual(code, 0, text)
        self.assertIn("| all | 4.500 | 2.500 | 9000 |", text)
        self.assertNotIn("rust-code", text)
        code, text = self.summary(train=None, evals={"eval.tsv": "step\teval_loss\ttokens\n"}, status=dict(GOOD, gpus=None, files=[]))
        self.assertEqual(code, 0, text)
        self.assertNotIn("held-out set", text)
        self.assertNotIn("GPUs on", text)
        self.assertNotIn("Files kept", text)


class OtherRunTests(unittest.TestCase):
    def summarize(self, status, **env):
        with tempfile.TemporaryDirectory() as out:
            put(os.path.join(out, "status.json"), json.dumps(status))
            said = io.StringIO()
            with environment(**env), redirect_stdout(said):
                code = kaggle_gpu.main(["summarize", "--out", out])
            return code, said.getvalue()

    def test_the_files_of_another_run_of_the_kernel_are_not_reported_as_this_ones(self):
        status = {"stage": "done", "ok": True, "run": "11.1", "probe_exit": 0, "notes": []}
        code, text = self.summarize(status, GITHUB_RUN_ID="12", GITHUB_RUN_ATTEMPT="1")
        self.assertEqual(code, 1)
        self.assertIn("another run of the kernel (`11.1`, not `12.1`)", text)
        code, text = self.summarize(status, GITHUB_RUN_ID="11", GITHUB_RUN_ATTEMPT="2")
        self.assertIn("not `11.2`", text)
        for env, run in (({"GITHUB_RUN_ID": "11", "GITHUB_RUN_ATTEMPT": "1"}, "11.1"), ({"GITHUB_RUN_ID": None, "GITHUB_RUN_ATTEMPT": None}, "11.1"), ({"GITHUB_RUN_ID": "12", "GITHUB_RUN_ATTEMPT": None}, "")):
            _, text = self.summarize(dict(status, run=run), **env)
            self.assertNotIn("another run", text)
            self.assertIn("no probe result", text)

    def test_the_probes_script_carries_the_run_that_prepared_it(self):
        for env, run in (({"GITHUB_RUN_ID": "99", "GITHUB_RUN_ATTEMPT": "3"}, "99.3"), ({"GITHUB_RUN_ID": "99", "GITHUB_RUN_ATTEMPT": None}, "99.1"), ({"GITHUB_RUN_ID": None, "GITHUB_RUN_ATTEMPT": None}, "")):
            with environment(**env), tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
                kaggle_gpu.main(["prepare", "--dir", folder, "--username", "u", "--slug", "s", "--title", "t", "--repo", "r", "--ref", "f"])
                with open(os.path.join(folder, "script.py")) as f:
                    script = f.read()
            self.assertIn('\nRUN = "%s"\n' % run, script)
        results = tempfile.TemporaryDirectory()
        self.addCleanup(results.cleanup)
        run_script(kaggle_gpu.kernel_script("r", "f", run="5.1"), {}, results.name)
        self.assertEqual(read_json(os.path.join(results.name, "status.json"))["run"], "5.1")


if __name__ == "__main__":
    unittest.main()
