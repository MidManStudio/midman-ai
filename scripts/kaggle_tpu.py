#!/usr/bin/env python3
# ============================================================================
# NOTICE: Full documentation, design decisions, and fix history for this file
# live in docs/ci-and-workflows.md, section "kaggle_tpu.py"
# ============================================================================
"""Runs `midman-tpu probe` on a free Kaggle TPU and reports what it did.

    kaggle_tpu.py prepare --dir DIR --username U --slug S --repo URL --ref SHA [--gflop N] [--shapes NAMES]
    kaggle_tpu.py summarize --out DIR

Starting and waiting for the kernel are `kaggle_gpu.py push` and `kaggle_gpu.py wait`.
"""
import argparse
import json
import os
import re
import sys

import kaggle_gpu

ACCELERATOR = "TpuV5E8"
# What one T4 ran the matrix products of a training step at (the GPU probe after drop d52).
T4_GFLOPS = 1617

SCRIPT_HEAD = r'''import glob
import importlib
import importlib.metadata
import json
import os
import subprocess
import time

OUT = os.environ.get("MIDMAN_OUT", "/kaggle/working")
WORK = os.environ.get("MIDMAN_WORK", "/tmp/midman")
REPO = %(repo)r
REF = %(ref)r
PROBE_ARGS = %(probe_args)r
status = {"stage": "start", "ok": False, "ref": REF, "run": %(run)r, "plugin": "", "probe_exit": None, "notes": []}
'''

SCRIPT_BODY = r'''
def machine_facts():
    """What the session is: enough to tell a TPU machine from an ordinary one."""
    facts = {"cpus": os.cpu_count()}
    try:
        with open("/proc/meminfo") as f:
            facts["memory_gb"] = round(int(f.readline().split()[1]) / 1048576)
    except (OSError, ValueError, IndexError):
        pass
    facts["devices"] = sorted(glob.glob("/dev/accel*") + glob.glob("/dev/vfio/[0-9]*"))
    facts["tpu_variables"] = sorted(name for name in os.environ if "TPU" in name)
    packages = {}
    for name in ("jax", "jaxlib", "libtpu", "torch", "torch_xla"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    facts["packages"] = packages
    return facts


def find_plugin():
    found = [os.environ.get("TPU_LIBRARY_PATH", "")]
    try:
        import libtpu
        found.append(libtpu.get_library_path())
    except Exception as err:
        status["notes"].append("import libtpu: %%s" %% err)
    for pattern in ("/usr/local/lib/python3*/*-packages/libtpu/libtpu.so", "/usr/lib/libtpu.so", "/lib/libtpu.so"):
        found += sorted(glob.glob(pattern))
    return next((path for path in found if path and os.path.exists(path)), "")


def main():
    os.makedirs(WORK, exist_ok=True)
    status["machine"] = machine_facts()
    status["plugin"] = find_plugin()
    if not status["plugin"]:
        facts = status["machine"]
        if not (facts["devices"] or facts["tpu_variables"]):
            status["stage"] = "no-tpu"
            return
        # A TPU without the library: Google publishes it as the package `libtpu`.
        if sh("python3 -m pip install -q libtpu", "libtpu"):
            return
        importlib.invalidate_caches()
        status["plugin"] = find_plugin()
    if not status["plugin"]:
        status["stage"] = "plugin"
        status["notes"].append("no libtpu.so on this machine")
        return
    if sh("command -v cargo || (curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal)", "rustup"):
        return
    os.environ["PATH"] = os.path.expanduser("~/.cargo/bin") + os.pathsep + os.environ["PATH"]
    repo = os.path.join(WORK, "repo")
    clone = "rm -rf %%s && git clone -q --depth 1 %%s %%s && cd %%s && git fetch -q --depth 1 origin %%s && git checkout -q FETCH_HEAD"
    if sh(clone %% (repo, REPO, repo, repo, REF), "clone"):
        return
    if sh("cd %%s && cargo build --release --locked -p midman-tpu" %% repo, "build"):
        return
    command = "cd %%s && ./target/release/midman-tpu probe --plugin %%s %%s --json > %%s 2> >(tee %%s >&2)"
    out = (os.path.join(OUT, "probe.json"), os.path.join(OUT, "probe.txt"))
    status["probe_exit"] = sh(command %% ((repo, status["plugin"], PROBE_ARGS) + out), "probe")
    status["ok"] = status["probe_exit"] == 0
    if status["ok"]:
        status["stage"] = "done"


try:
    main()
except Exception as err:
    status["notes"].append("the script failed: %%r" %% err)
save()
'''


class Refused(Exception):
    pass


def probe_args(gflop, shapes):
    """The extra arguments of the probe, checked: they go into a shell command."""
    if not re.fullmatch(r"[0-9]{1,6}(\.[0-9]+)?", gflop) or not 0 < float(gflop) <= 1e6:
        raise Refused("gflop is `%s`, not a number above 0 up to 1000000" % gflop)
    if shapes and not re.fullmatch(r"[a-z0-9-]+(,[a-z0-9-]+)*", shapes):
        raise Refused("shapes is `%s`: names separated by commas" % shapes)
    return "--gflop " + gflop + (" --only " + shapes if shapes else "")


def kernel_script(repo, ref, args, run):
    values = {"repo": repo, "ref": ref, "probe_args": args, "run": run}
    return (SCRIPT_HEAD + kaggle_gpu.KERNEL_HELPERS + SCRIPT_BODY) % values


def kernel_metadata(username, slug):
    """The GPU kernel's metadata, asking for the TPU instead."""
    metadata = kaggle_gpu.kernel_metadata(username, slug, slug.replace("-", " "))
    del metadata["accelerator"]
    # The pinning type keeps a CPU or GPU image from being used for the TPU machine
    # (Kaggle/kaggle-cli issue 1197).
    metadata.update({"enable_gpu": "false", "enable_tpu": "true", "machine_shape": ACCELERATOR, "docker_image_pinning_type": "latest"})
    return metadata


def prepare(args):
    script = kernel_script(args.repo, args.ref, probe_args(args.gflop, args.shapes), kaggle_gpu.this_run())
    os.makedirs(args.dir, exist_ok=True)
    with open(os.path.join(args.dir, "kernel-metadata.json"), "w") as f:
        json.dump(kernel_metadata(args.username, args.slug), f, indent=1)
    with open(os.path.join(args.dir, "script.py"), "w") as f:
        f.write(script)
    print("prepared %s/%s in %s (%s)" % (args.username, args.slug, args.dir, ACCELERATOR))
    return 0


def load(out_dir, name):
    try:
        with open(os.path.join(out_dir, name), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def summarize_report(out_dir, run):
    """`(markdown, ok)` of a kernel's output folder."""
    lines = ["### midman-ai TPU probe", ""]
    status = load(out_dir, "status.json")
    if not isinstance(status, dict):
        return "\n".join(lines + ["The kernel left no status.json: see the kernel log.", ""]), False
    if run and status.get("run") and status["run"] != run:
        return "\n".join(lines + ["These files are from another run of the kernel (the new one did not start).", ""]), False
    lines += ["Commit %s. Stage reached: %s; probe exit code: %s." % (str(status.get("ref"))[:12], status.get("stage"), status.get("probe_exit")), ""]
    lines += ["- " + str(note) for note in status.get("notes", [])]
    machine = status.get("machine")
    if isinstance(machine, dict):
        lines.append("Machine: %s CPUs, %s GB of memory, devices %s, TPU variables %s, packages %s." % (
            machine.get("cpus"), machine.get("memory_gb"), machine.get("devices") or "none",
            machine.get("tpu_variables") or "none", machine.get("packages") or "none"))
    if status.get("stage") == "no-tpu":
        lines += ["", "**Kaggle started the kernel without a TPU.** This happens: run the workflow again later. "
                  "If it keeps happening, open the kernel on Kaggle, pick the TPU under Settings, Accelerator, and check "
                  "that your account may use it."]
    report = load(out_dir, "probe.json")
    ok = False
    if isinstance(report, dict) and report.get("results"):
        ok = bool(status.get("ok")) and bool(report.get("ok"))
        lines += [
            "Platform `%s`, PJRT API %s.%s, %s device(s); one is used." % (report.get("platform"), report.get("api_major"), report.get("api_minor"), report.get("devices")),
            "",
            "| Shape | Sizes | Mode | GFLOP/s, one chip | Right |",
            "| --- | --- | --- | --- | --- |",
        ]
        for row in report["results"]:
            lines.append("| %s | %sx%sx%s | %s | %.0f | %s |" % (row["shape"], row["rows"], row["inner"], row["cols"], row["precision"], row["gflops"], "yes" if row["correct"] else "**NO**"))
        lines += ["", "For comparison, one T4 ran the matrix products of a training step at about %d GFLOP/s (the GPU probe)." % T4_GFLOPS]
    lines += ["", "Result: %s." % ("right" if ok else "FAILED"), ""]
    return "\n".join(lines), ok


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    for name in ("--dir", "--username", "--slug", "--repo", "--ref"):
        p.add_argument(name, required=True)
    p.add_argument("--gflop", default="2000")
    p.add_argument("--shapes", default="")
    p = sub.add_parser("summarize")
    p.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "prepare":
            return prepare(args)
        text, ok = summarize_report(args.out, kaggle_gpu.this_run())
        print(text)
        return 0 if ok else 1
    except Refused as err:
        print("kaggle_tpu: %s" % err, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
