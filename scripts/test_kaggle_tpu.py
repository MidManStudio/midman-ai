# ============================================================================
# NOTICE: Full documentation, design decisions, and fix history for this file
# live in docs/ci-and-workflows.md, section "test_kaggle_tpu.py"
# ============================================================================
"""Tests for kaggle_tpu.py and the TPU probe workflow."""
import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import kaggle_tpu as kt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run(argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = kt.main(argv)
    return code, out.getvalue(), err.getvalue()


class Case(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dir)

    def write(self, name, value):
        with open(os.path.join(self.dir, name), "w") as f:
            json.dump(value, f)


class PrepareTests(Case):
    ARGS = ["prepare", "--username", "u", "--slug", "midman-tpu-probe", "--repo", "https://x/y.git", "--ref", "a" * 40]

    def prepare(self, *extra):
        return run(self.ARGS + ["--dir", os.path.join(self.dir, "k")] + list(extra))

    def read(self, name):
        with open(os.path.join(self.dir, "k", name)) as f:
            return f.read()

    def test_the_kernel_asks_for_the_tpu_and_its_script_compiles(self):
        code, out, err = self.prepare("--gflop", "500", "--shapes", "small,square")
        self.assertEqual((code, err), (0, ""))
        metadata = json.loads(self.read("kernel-metadata.json"))
        self.assertEqual((metadata["enable_tpu"], metadata["enable_gpu"], metadata["machine_shape"]), ("true", "false", "TpuV5E8"))
        self.assertNotIn("accelerator", metadata)
        self.assertEqual(metadata["docker_image_pinning_type"], "latest")
        self.assertEqual(metadata["id"], "u/midman-tpu-probe")
        script = self.read("script.py")
        compile(script, "script.py", "exec")
        self.assertIn("PROBE_ARGS = '--gflop 500 --only small,square'", script)
        self.assertIn("REF = %r" % ("a" * 40), script)
        self.assertNotIn("%%", script)
        self.assertIn("cargo build --release --locked -p midman-tpu", script)

    def test_without_shapes_all_are_run(self):
        self.assertEqual(self.prepare()[0], 0)
        self.assertIn("PROBE_ARGS = '--gflop 2000'", self.read("script.py"))

    def test_values_that_could_reach_the_shell_are_refused_and_nothing_is_written(self):
        for extra in (["--gflop", "0"], ["--gflop", "2000000"], ["--gflop", "1; ls"], ["--shapes", "a b"], ["--shapes", "a,$(id)"]):
            code, _, err = self.prepare(*extra)
            self.assertEqual(code, 2, extra)
            self.assertIn("kaggle_tpu:", err)
            self.assertFalse(os.path.exists(os.path.join(self.dir, "k")), extra)


class KernelRunTests(Case):
    """The written kernel script run here, where there is no TPU."""

    def kernel(self, **env):
        script = os.path.join(self.dir, "script.py")
        with open(script, "w") as f:
            f.write(kt.kernel_script(os.path.join(self.dir, "no-repo"), "a" * 40, "--gflop 1", "1.1"))
        clean = {k: v for k, v in os.environ.items() if "TPU" not in k}
        clean.update({"MIDMAN_OUT": self.dir, "MIDMAN_WORK": os.path.join(self.dir, "work")}, **env)
        subprocess.run([sys.executable, script], env=clean, capture_output=True, timeout=120, check=True)
        with open(os.path.join(self.dir, "status.json")) as f:
            return json.load(f)

    def test_without_a_tpu_it_stops_at_once_and_says_what_the_machine_is(self):
        status = self.kernel()
        if status["machine"]["devices"] or status["plugin"]:
            self.skipTest("this machine has an accelerator")
        self.assertEqual((status["stage"], status["ok"]), ("no-tpu", False))
        self.assertGreater(status["machine"]["cpus"], 0)
        self.assertEqual(status["machine"]["tpu_variables"], [])
        text, ok = kt.summarize_report(self.dir, "1.1")
        self.assertFalse(ok)
        self.assertIn("without a TPU", text)
        self.assertIn("Machine: ", text)

    def test_a_tpu_without_the_library_gets_it_installed(self):
        # A stand-in pip that writes a `libtpu` package, so nothing is downloaded.
        fake = os.path.join(self.dir, "fake")
        os.makedirs(os.path.join(fake, "pip"))
        with open(os.path.join(fake, "pip", "__init__.py"), "w") as f:
            f.write("")
        with open(os.path.join(fake, "pip", "__main__.py"), "w") as f:
            f.write("import os, sys\n"
                    "assert sys.argv[1:] == ['install', '-q', 'libtpu'], sys.argv\n"
                    "folder = os.path.join(%r, 'libtpu')\n"
                    "os.makedirs(folder, exist_ok=True)\n"
                    "so = os.path.join(folder, 'libtpu.so')\n"
                    "open(so, 'w').close()\n"
                    "open(os.path.join(folder, '__init__.py'), 'w').write('def get_library_path():\\n    return %%r\\n' %% so)\n" % fake)
        status = self.kernel(TPU_NAME="stand-in", PYTHONPATH=fake)
        if "import libtpu" not in " ".join(status["notes"]):
            self.skipTest("this machine has libtpu already")
        self.assertEqual(status["machine"]["tpu_variables"], ["TPU_NAME"])
        self.assertEqual(status["plugin"], os.path.join(fake, "libtpu", "libtpu.so"))
        # It goes on to the build stages; the repository here does not exist.
        self.assertIn(status["stage"], ("rustup", "clone"))


class SummarizeTests(Case):
    REPORT = {"ok": True, "platform": "tpu", "api_major": 0, "api_minor": 9, "devices": 8,
              "results": [{"shape": "square", "rows": 4096, "inner": 4096, "cols": 4096, "precision": "fast", "gflops": 12345.6, "correct": True}]}

    def summary(self, status, report, run_id=""):
        if status is not None:
            self.write("status.json", status)
        if report is not None:
            self.write("probe.json", report)
        return kt.summarize_report(self.dir, run_id)

    def test_a_good_run_has_the_table_and_the_comparison(self):
        text, ok = self.summary({"ok": True, "stage": "done", "ref": "b" * 40, "probe_exit": 0, "run": "1.1", "notes": []}, self.REPORT, "1.1")
        self.assertTrue(ok)
        for piece in ("| square | 4096x4096x4096 | fast | 12346 | yes |", "8 device(s)", "about 1617 GFLOP/s", "Result: right.", "Commit bbbbbbbbbbbb."):
            self.assertIn(piece, text)

    def test_a_wrong_value_or_a_failed_stage_is_failed(self):
        bad = dict(self.REPORT, ok=False, results=[dict(self.REPORT["results"][0], correct=False)])
        text, ok = self.summary({"ok": False, "stage": "probe", "probe_exit": 1}, bad)
        self.assertFalse(ok)
        self.assertIn("**NO**", text)
        os.remove(os.path.join(self.dir, "probe.json"))
        text, ok = self.summary({"ok": False, "stage": "build", "notes": ["boom"]}, None)
        self.assertFalse(ok)
        self.assertIn("- boom", text)
        self.assertIn("Result: FAILED.", text)

    def test_a_kernel_that_failed_is_failed_even_with_a_good_report(self):
        text, ok = self.summary({"ok": False, "stage": "probe"}, self.REPORT)
        self.assertFalse(ok)
        self.assertIn("Result: FAILED.", text)

    def test_files_of_another_run_or_no_files_are_failed(self):
        text, ok = self.summary({"ok": True, "run": "1.1"}, self.REPORT, "2.1")
        self.assertFalse(ok)
        self.assertIn("another run", text)
        os.remove(os.path.join(self.dir, "status.json"))
        text, ok = kt.summarize_report(self.dir, "")
        self.assertFalse(ok)
        self.assertIn("no status.json", text)


class WorkflowTests(unittest.TestCase):
    def test_the_workflow_uses_the_two_scripts(self):
        with open(os.path.join(ROOT, ".github", "workflows", "tpu-probe.yml")) as f:
            text = f.read()
        for piece in ("kaggle_tpu.py prepare", "kaggle_gpu.py push", "kaggle_gpu.py wait", "kaggle_tpu.py summarize", "SLUG: midman-tpu-probe", '--shapes="$SHAPES"', "kaggle quota", "kaggle kernels pull"):
            self.assertIn(piece, text)


if __name__ == "__main__":
    unittest.main()
