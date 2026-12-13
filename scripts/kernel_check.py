#!/usr/bin/env python3
# ============================================================================
# NOTICE: Full documentation, design decisions, and fix history for this file
# live in docs/ci-and-workflows.md, section "kernel_check.py"
# ============================================================================
"""Compiles the CUDA kernels of `midman-gpu` the way a card does, without a card.

    kernel_check.py --nvrtc LIBNVRTC.so --ptxas PTXAS [--ops FILE] [--arch compute_75]... [--json]

NVRTC compiles the kernel source (the `SOURCE` string of `apps/midman-gpu/src/ops.rs`, or the
file given with `--source`) to PTX for each architecture, and `ptxas -v` then compiles the PTX to
machine code, which is what the driver does when a module is loaded. Neither needs a GPU. It
prints, for each kernel, the registers, the shared memory (static) and the bytes spilled, and
exits 1 if NVRTC or ptxas refuses the source or a kernel declares more shared memory than a block
may (48 KiB), or spills registers. Exit 3 if the compiler libraries are not there; exit 2 for a
usage error.

The compilers come from PyPI (the wheels hold the same libraries as the CUDA toolkit):

    pip download nvidia-cuda-nvrtc-cu12 nvidia-cuda-nvcc-cu12 --no-deps -d wheels
    for w in wheels/*.whl; do python3 -m zipfile -e $w cuda; done
    chmod +x cuda/nvidia/cuda_nvcc/bin/ptxas

Standard library only (`ctypes` talks to NVRTC).
"""
import argparse
import ctypes
import json
import re
import subprocess
import sys

SHARED_LIMIT = 48 * 1024  # bytes of static shared memory a block may declare
SOURCE_START = 'pub const SOURCE: &str = r#"'
SOURCE_END = '"#;'


def extract_source(rust_text):
    """The kernel source: the raw string `SOURCE` of ops.rs."""
    start = rust_text.find(SOURCE_START)
    if start < 0:
        raise ValueError("no `pub const SOURCE: &str = r#\"` in the file")
    start += len(SOURCE_START)
    end = rust_text.find(SOURCE_END, start)
    if end < 0:
        raise ValueError("the SOURCE string does not end")
    return rust_text[start:end]


def parse_ptxas(text):
    """The kernels in ptxas's `-v` output: name, registers, shared bytes, spilled bytes, stack."""
    kernels = []
    current = None
    for line in text.splitlines():
        found = re.search(r"Compiling entry function '([^']+)'", line)
        if found:
            current = {"name": found.group(1), "registers": 0, "shared": 0, "spilled": 0, "stack": 0}
            kernels.append(current)
            continue
        if current is None:
            continue
        spill = re.search(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads", line)
        if spill:
            current["stack"] = int(spill.group(1))
            current["spilled"] = int(spill.group(2)) + int(spill.group(3))
        used = re.search(r"Used (\d+) registers", line)
        if used:
            current["registers"] = int(used.group(1))
            smem = re.search(r"(\d+) bytes smem", line)
            current["shared"] = int(smem.group(1)) if smem else 0
    return kernels


def problems(kernels):
    """What is wrong with the kernels: too much shared memory, spilled registers."""
    found = []
    for k in kernels:
        if k["shared"] > SHARED_LIMIT:
            found.append("%s declares %d bytes of shared memory, a block may declare %d" % (k["name"], k["shared"], SHARED_LIMIT))
        if k["spilled"] > 0:
            found.append("%s spills %d bytes of registers" % (k["name"], k["spilled"]))
    return found


def nvrtc_ptx(lib, source, arch):
    """(ptx, log) from NVRTC for one architecture; ptx is None if NVRTC refused."""
    prog = ctypes.c_void_p()
    if lib.nvrtcCreateProgram(ctypes.byref(prog), source.encode(), b"ops.cu", 0, None, None) != 0:
        return None, "nvrtcCreateProgram failed"
    options = (ctypes.c_char_p * 1)(("--gpu-architecture=" + arch).encode())
    result = lib.nvrtcCompileProgram(prog, 1, options)
    size = ctypes.c_size_t()
    lib.nvrtcGetProgramLogSize(prog, ctypes.byref(size))
    log = ctypes.create_string_buffer(size.value)
    lib.nvrtcGetProgramLog(prog, log)
    if result != 0:
        return None, log.value.decode(errors="replace")
    lib.nvrtcGetPTXSize(prog, ctypes.byref(size))
    ptx = ctypes.create_string_buffer(size.value)
    lib.nvrtcGetPTX(prog, ptx)
    return ptx.value, log.value.decode(errors="replace")


def check_arch(lib, ptxas, source, arch, workdir):
    """One architecture: {arch, ok, kernels, problems, log}."""
    ptx, log = nvrtc_ptx(lib, source, arch)
    if ptx is None:
        return {"arch": arch, "ok": False, "kernels": [], "problems": ["NVRTC refused the source"], "log": log}
    ptx_path = "%s/ops-%s.ptx" % (workdir, arch)
    with open(ptx_path, "wb") as f:
        f.write(ptx)
    sm = "sm_" + arch.split("_")[1]
    run = subprocess.run([ptxas, "-arch=" + sm, "-v", ptx_path, "-o", "%s/ops-%s.cubin" % (workdir, arch)], capture_output=True, text=True)
    kernels = parse_ptxas(run.stderr)
    found = problems(kernels)
    if run.returncode != 0:
        found.insert(0, "ptxas refused the PTX (exit %d)" % run.returncode)
    return {"arch": arch, "ok": not found, "kernels": kernels, "problems": found, "log": (log + run.stderr)[-4000:] if found else log}


def report_text(results):
    lines = []
    for r in results:
        lines.append("%s: %s" % (r["arch"], "ok" if r["ok"] else "PROBLEM"))
        for k in sorted(r["kernels"], key=lambda k: -k["shared"]):
            if k["shared"] or k["spilled"] or k["registers"] >= 128:
                lines.append("  %-16s %3d registers, %6d bytes of shared memory, %d spilled" % (k["name"], k["registers"], k["shared"], k["spilled"]))
        for p in r["problems"]:
            lines.append("  PROBLEM: " + p)
        if r["problems"] and r["log"]:
            lines.append(r["log"])
    return "\n".join(lines) + "\n"


def main(argv, out=sys.stdout, err=sys.stderr):
    parser = argparse.ArgumentParser(description="Compile the midman-gpu kernels with NVRTC and ptxas, without a GPU.")
    parser.add_argument("--nvrtc", required=True, help="path of libnvrtc.so")
    parser.add_argument("--ptxas", required=True, help="path of the ptxas program")
    parser.add_argument("--ops", default="apps/midman-gpu/src/ops.rs", help="ops.rs, with the SOURCE string")
    parser.add_argument("--source", help="a kernel source file instead of ops.rs")
    parser.add_argument("--arch", action="append", help="compute_75, compute_80, ... (default compute_75)")
    parser.add_argument("--workdir", default="/tmp", help="where the PTX and machine code files go")
    parser.add_argument("--json", action="store_true")
    try:
        args = parser.parse_args(argv)
    except SystemExit as e:
        return 2 if e.code else 0
    try:
        with open(args.source or args.ops) as f:
            text = f.read()
        source = text if args.source else extract_source(text)
    except (OSError, ValueError) as e:
        print("kernel_check: %s" % e, file=err)
        return 2
    try:
        lib = ctypes.CDLL(args.nvrtc)
    except OSError as e:
        print("kernel_check: cannot load NVRTC: %s" % e, file=err)
        return 3
    try:
        subprocess.run([args.ptxas, "--version"], capture_output=True, check=True)
    except (OSError, subprocess.CalledProcessError) as e:
        print("kernel_check: cannot run ptxas: %s" % e, file=err)
        return 3
    results = [check_arch(lib, args.ptxas, source, arch, args.workdir) for arch in (args.arch or ["compute_75"])]
    if args.json:
        print(json.dumps({"schema": "midman.kernel_check/1", "ok": all(r["ok"] for r in results), "results": results}), file=out)
    else:
        out.write(report_text(results))
    return 0 if all(r["ok"] for r in results) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
