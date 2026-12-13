#!/usr/bin/env python3
# ============================================================================
# NOTICE: Full documentation, design decisions, and fix history for this file
# live in docs/ci-and-workflows.md, section "test_kernel_check.py"
# ============================================================================
"""Self-tests for kernel_check.py. Standard library only.

Run with `python3 -m unittest discover -s scripts -p 'test_*.py'`.
"""
import io
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(__file__))
import kernel_check as kc

PTXAS = """ptxas info    : 0 bytes gmem
ptxas info    : Compiling entry function 'attn_bwd_dkv' for 'sm_75'
ptxas info    : Function properties for attn_bwd_dkv
    1024 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 255 registers, used 1 barriers, 1024 bytes cumulative stack size, 41984 bytes smem, 436 bytes cmem[0]
ptxas info    : Compiling entry function 'zero_f' for 'sm_75'
ptxas info    : Function properties for zero_f
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 8 registers, used 0 barriers, 376 bytes cmem[0]
ptxas info    : Compiling entry function 'attn_fwd' for 'sm_75'
ptxas info    : Function properties for attn_fwd
    512 bytes stack frame, 16 bytes spill stores, 4 bytes spill loads
ptxas info    : Used 171 registers, used 1 barriers, 512 bytes cumulative stack size, 54016 bytes smem, 412 bytes cmem[0]
"""


class ExtractTests(unittest.TestCase):
    def test_the_source_is_the_raw_string_of_ops_rs(self):
        text = 'const A: u32 = 1;\npub const SOURCE: &str = r#"\n__global__ void f() {}\n"#;\nconst B: u32 = 2;\n'
        self.assertEqual(kc.extract_source(text), "\n__global__ void f() {}\n")

    def test_a_file_without_the_string_or_with_one_that_does_not_end_is_refused(self):
        with self.assertRaisesRegex(ValueError, "no `pub const SOURCE"):
            kc.extract_source("fn main() {}")
        with self.assertRaisesRegex(ValueError, "does not end"):
            kc.extract_source('pub const SOURCE: &str = r#"abc')


class ParseTests(unittest.TestCase):
    def test_each_kernel_has_its_registers_shared_memory_spills_and_stack(self):
        kernels = kc.parse_ptxas(PTXAS)
        self.assertEqual([k["name"] for k in kernels], ["attn_bwd_dkv", "zero_f", "attn_fwd"])
        self.assertEqual(kernels[0], {"name": "attn_bwd_dkv", "registers": 255, "shared": 41984, "spilled": 0, "stack": 1024})
        self.assertEqual(kernels[1], {"name": "zero_f", "registers": 8, "shared": 0, "spilled": 0, "stack": 0})
        self.assertEqual(kernels[2], {"name": "attn_fwd", "registers": 171, "shared": 54016, "spilled": 20, "stack": 512})

    def test_text_before_the_first_kernel_and_nothing_at_all_are_fine(self):
        self.assertEqual(kc.parse_ptxas(""), [])
        self.assertEqual(kc.parse_ptxas("ptxas info : Used 5 registers, 1 bytes smem\n"), [])


class ProblemTests(unittest.TestCase):
    def test_too_much_shared_memory_and_spills_are_problems_and_the_limit_itself_is_not(self):
        kernels = kc.parse_ptxas(PTXAS)
        found = kc.problems(kernels)
        self.assertEqual(found, [
            "attn_fwd declares 54016 bytes of shared memory, a block may declare 49152",
            "attn_fwd spills 20 bytes of registers",
        ])
        at_limit = [{"name": "k", "registers": 1, "shared": 49152, "spilled": 0, "stack": 0}]
        self.assertEqual(kc.problems(at_limit), [])
        over = [{"name": "k", "registers": 1, "shared": 49153, "spilled": 0, "stack": 0}]
        self.assertEqual(len(kc.problems(over)), 1)
        self.assertEqual(kc.problems([]), [])


class ReportTests(unittest.TestCase):
    def test_the_report_lists_the_big_kernels_and_the_problems_and_hides_the_small_ones(self):
        kernels = kc.parse_ptxas(PTXAS)
        result = {"arch": "compute_75", "ok": False, "kernels": kernels, "problems": kc.problems(kernels), "log": "boom"}
        text = kc.report_text([result])
        self.assertIn("compute_75: PROBLEM", text)
        self.assertIn("attn_fwd", text)
        self.assertIn("  PROBLEM: attn_fwd declares 54016 bytes", text)
        self.assertNotIn("zero_f", text)
        self.assertTrue(text.index("attn_fwd ") < text.index("attn_bwd_dkv"))  # the most shared memory first
        self.assertIn("boom", text)
        good = {"arch": "compute_80", "ok": True, "kernels": [], "problems": [], "log": "noise"}
        self.assertEqual(kc.report_text([good]), "compute_80: ok\n")


class MainTests(unittest.TestCase):
    def run_main(self, argv):
        out, err = io.StringIO(), io.StringIO()
        return kc.main(argv, out, err), out.getvalue(), err.getvalue()

    def test_a_usage_error_is_exit_2_and_a_missing_library_or_program_is_exit_3(self):
        self.assertEqual(self.run_main([])[0], 2)
        with tempfile.NamedTemporaryFile("w", suffix=".rs") as f:
            f.write('pub const SOURCE: &str = r#"x"#;')
            f.flush()
            code, _, err = self.run_main(["--nvrtc", "/no/such/libnvrtc.so", "--ptxas", "/no/such/ptxas", "--ops", f.name])
            self.assertEqual(code, 3)
            self.assertIn("cannot load NVRTC", err)
        code, _, err = self.run_main(["--nvrtc", "x", "--ptxas", "y", "--ops", "/no/such/ops.rs"])
        self.assertEqual(code, 2)
        self.assertIn("kernel_check:", err)
        with tempfile.NamedTemporaryFile("w", suffix=".rs") as f:
            f.write("fn main() {}")
            f.flush()
            code, _, err = self.run_main(["--nvrtc", "x", "--ptxas", "y", "--ops", f.name])
            self.assertEqual(code, 2)
            self.assertIn("no `pub const SOURCE", err)

    def test_the_usage_line_names_every_flag(self):
        doc = kc.__doc__
        for flag in ("--nvrtc", "--ptxas", "--ops", "--arch", "--json"):
            self.assertIn(flag, doc)
        self.assertEqual(kc.SHARED_LIMIT, 49152)


if __name__ == "__main__":
    unittest.main()
