# ============================================================================
# NOTICE: Full documentation, design decisions, and fix history for this file
# live in docs/ci-and-workflows.md, section "test_gpu_settings.py"
# ============================================================================
"""Tests for gpu_settings.py, on the repository's own workflows and settings file."""
import contextlib
import io
import os
import re
import shutil
import tempfile
import unittest

import chain
import gpu_settings as gs
import kaggle_gpu

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_FILE = os.path.join("configs", "gpu-train-settings.txt")


def read(*parts):
    with open(os.path.join(ROOT, *parts), encoding="utf-8") as handle:
        return handle.read()


class Case(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.root)
        for part in (".github/workflows", "configs", "data"):
            os.makedirs(os.path.join(self.root, part))
        for name in (".github/workflows/gpu-train.yml", ".github/workflows/train.yml", "data/manifest.txt", DEFAULT_FILE):
            shutil.copy(os.path.join(ROOT, name), os.path.join(self.root, name))
        self.started = []
        original = chain.start
        chain.start = self.started.append
        self.addCleanup(setattr, chain, "start", original)

    def run_on(self, text, *extra, env=None):
        with open(os.path.join(self.root, "configs", "s.txt"), "w", encoding="utf-8") as handle:
            handle.write(text)
        return self.run_file("configs/s.txt", *extra, env=env)

    def run_file(self, name, *extra, env=None):
        out, err = io.StringIO(), io.StringIO()
        argv = ["--file", name, "--root", self.root, "--markdown", os.path.join(self.root, "summary.md")]
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            status = gs.main(argv + list(extra), env=env or {})
        return status, out.getvalue(), err.getvalue()

    def summary(self):
        return read(self.root, "summary.md")


class DefaultFileTests(Case):
    def test_the_file_of_the_repository_passes_and_is_the_big_run(self):
        status, out, err = self.run_file(DEFAULT_FILE)
        self.assertEqual((status, err), (0, ""))
        for piece in ("-f mode=start", "-f preset=plus", "-f batch=16", "-f minutes=660", "-f code_mb=300", "-f docs_mb=60", "--devices 2", "--eval-every 2500", "-f data_more=request_percent=40"):
            self.assertIn(piece, out)
        self.assertIn("training: --preset plus --steps 95000 --batch 16", out)
        self.assertIn("request_percent=40; reserve=code:synth=8 code:shell=10 docs:english=65 docs:chat=10", out)
        self.assertEqual(self.started, [])
        self.assertIn("Checked only: nothing was started.", self.summary())

    def test_every_input_of_the_workflow_is_passed_with_its_default(self):
        status, out, _ = self.run_on("preset = tiny\n")
        self.assertEqual(status, 0)
        inputs = gs.read_inputs(read(".github", "workflows", "gpu-train.yml"))
        command = out.splitlines()[-1]
        for name, default in inputs.items():
            if name not in ("mode", "preset"):
                self.assertIn("%s=%s" % (name, default), command.replace("'", ""), name)
        self.assertIn("-f preset=tiny", command)


class ComposeTests(unittest.TestCase):
    DEFAULTS = {"mode": "status", "preset": "mini", "data_more": "", "run_more": ""}

    def compose(self, values, **defaults):
        return gs.compose(values, dict(self.DEFAULTS, **defaults))

    def test_mode_is_start_and_the_rows_say_where_each_value_is_from(self):
        rows, problems = self.compose({"preset": "tiny"})
        self.assertEqual(problems, [])
        self.assertEqual(rows, [("mode", "start", "launcher"), ("preset", "tiny", "file"), ("data_more", "", "default"), ("run_more", "", "default")])

    def test_devices_and_data_extras_are_added_to_what_is_there(self):
        rows, problems = self.compose({"devices": "2", "request_percent": "0", "manifest": "data/manifest.txt", "run_more": "--warmup 100", "data_more": "a=1"})
        self.assertEqual(problems, [])
        values = {name: (value, source) for name, value, source in rows}
        self.assertEqual(values["run_more"], ("--warmup 100 --devices 2", "file"))
        self.assertEqual(values["data_more"], ("a=1;manifest=data/manifest.txt;request_percent=0", "file"))
        only = {name: (value, source) for name, value, source in self.compose({"devices": "2"})[0]}
        self.assertEqual(only["run_more"], ("--devices 2", "file"))
        self.assertEqual(only["data_more"], ("", "default"))
        only = {name: (value, source) for name, value, source in self.compose({"request_percent": "0"})[0]}
        self.assertEqual(only["data_more"], ("request_percent=0", "file"))

    def test_a_setting_given_twice_in_two_ways_is_refused(self):
        _, problems = self.compose({"devices": "2", "run_more": "--devices 2"})
        self.assertIn("devices is set twice", " ".join(problems))
        _, problems = self.compose({"request_percent": "0", "data_more": "request_percent=5"})
        self.assertIn("request_percent is set twice", " ".join(problems))


class RefusalTests(Case):
    def refused(self, text, *words):
        status, out, err = self.run_on(text, "--dispatch", "--repo", "o/n", "--ref", "main")
        self.assertEqual(status, 1, out)
        for word in words:
            self.assertIn(word, err)
        self.assertEqual(self.started, [])
        self.assertIn("Nothing was started.", self.summary())

    def test_names(self):
        self.refused("batc = 8\n", "`batc` is not a setting of this file", "did you mean `batch`")
        self.refused("mode = collect\n", "`mode` is not a setting of this file")

    def test_values_of_the_run(self):
        self.refused("batch = 15\ndevices = 2\n", "does not divide")
        self.refused("preset = huge\n", "--preset is `huge`")
        self.refused("devices = 9\n", "at most")
        self.refused("minutes = 700\n", "--minutes is 700")
        self.refused("run_more = --batch 3\n", "may not give `--batch`")

    def test_values_of_the_data(self):
        self.refused("request_percent = 101\n", "request_percent is 101")
        self.refused("manifest = data/none.txt\n", "is not a file of the repository")
        self.refused("fim_rate = 2\n", "fim_rate")
        self.refused("reserve = code:synth=95\n", "up to 90")

    def test_the_file_must_be_inside_the_repository_and_there(self):
        status, _, err = self.run_file("../outside.txt")
        self.assertEqual(status, 1)
        self.assertIn("outside the repository", err)
        status, _, err = self.run_file("configs/none.txt")
        self.assertEqual(status, 1)
        self.assertIn("cannot read the settings file", err)


class DispatchTests(Case):
    def test_it_starts_gpu_train_with_every_input(self):
        status, out, err = self.run_file(DEFAULT_FILE, "--dispatch", env={"GITHUB_REPOSITORY": "o/n", "GITHUB_REF_NAME": "main"})
        self.assertEqual((status, err), (0, ""))
        (command,) = self.started
        self.assertEqual(command[:8], ["gh", "workflow", "run", "gpu-train.yml", "--repo", "o/n", "--ref", "main"])
        self.assertIn("mode=start", command)
        self.assertEqual(command.count("-f"), len(gs.read_inputs(read(".github", "workflows", "gpu-train.yml"))))
        self.assertIn("Started GPU train on `main`", out)

    def test_it_needs_the_repository_and_reports_a_failed_start(self):
        status, _, err = self.run_file(DEFAULT_FILE, "--dispatch")
        self.assertEqual(status, 1)
        self.assertIn("--repo and --ref", err)
        for half in (["--repo", "o/n"], ["--ref", "main"]):
            status, _, err = self.run_file(DEFAULT_FILE, "--dispatch", *half)
            self.assertEqual(status, 1, half)
            self.assertIn("--repo and --ref", err)
        self.assertEqual(self.started, [])

        def fail(command):
            raise chain.ChainError("gh said no")

        chain.start = fail
        status, _, err = self.run_file(DEFAULT_FILE, "--dispatch", "--repo", "o/n", "--ref", "main")
        self.assertEqual(status, 1)
        self.assertIn("gh said no", err)


class WorkflowTests(unittest.TestCase):
    def test_every_data_extra_is_an_input_of_train_yml_that_a_data_step_reads(self):
        import yaml

        workflow = yaml.safe_load(read(".github", "workflows", "train.yml"))
        inputs = gs.read_inputs(read(".github", "workflows", "train.yml"))
        steps = "\n".join(
            step.get("run", "") for step in workflow["jobs"]["train"]["steps"] if step.get("id") in kaggle_gpu.DATA_STEPS
        )
        for name in gs.DATA_EXTRAS:
            self.assertIn(name, inputs)
            self.assertTrue(re.search(r"\$\{?%s\b" % name.upper(), steps), name)

    def test_the_synth_step_passes_the_share_of_requests(self):
        text = read(".github", "workflows", "train.yml")
        self.assertIn('--request-percent "$REQUEST_PERCENT"', text)
        self.assertIn("REQUEST_PERCENT: ${{ inputs.request_percent }}", text)

    def test_the_launcher_only_dispatches_when_not_checking_and_may_dispatch(self):
        text = read(".github", "workflows", "gpu-train-from-settings.yml")
        self.assertIn('if [ "$CHECK_ONLY" != true ]; then\n            args+=(--dispatch)', text)
        self.assertIn("actions: write", text)
        self.assertIn("default: configs/gpu-train-settings.txt", text)


if __name__ == "__main__":
    unittest.main()
