#!/usr/bin/env python3
# ============================================================================
# NOTICE: Full documentation, design decisions, and fix history for this file
# live in docs/ci-and-workflows.md, section "kaggle_gpu.py"
# ============================================================================
"""Runs the GPU probe of `midman-gpu` on a free Kaggle GPU, from a GitHub workflow.

    kaggle_gpu.py prepare --dir DIR --username NAME --slug SLUG --repo URL --ref SHA [--args TEXT]
                          [--accelerator ID]
    kaggle_gpu.py wait --kernel NAME/SLUG [--timeout-minutes N] [--poll-seconds N]
    kaggle_gpu.py summarize --out DIR

`prepare` writes the two files `kaggle kernels push` needs into DIR: `kernel-metadata.json` (a
private script kernel with internet and the GPU ID, `NvidiaTeslaT4` unless told otherwise) and
`script.py`, which, on Kaggle, finds the
CUDA libraries, installs Rust, clones the repository at SHA, builds `midman-gpu` with the
`cuda` feature, runs `midman-gpu probe --json` (with the extra arguments TEXT) and writes
`probe.json`, `status.json` and its own log into /kaggle/working. `wait` polls
`kaggle kernels status` until the kernel is no longer queued or running. `summarize` reads
what `kaggle kernels output` downloaded into DIR and prints a Markdown report, and exits 0
only if the probe ran and every kernel's answer was right. The Kaggle command line does the
talking to Kaggle (it reads KAGGLE_USERNAME and KAGGLE_KEY or KAGGLE_API_TOKEN from the
environment). Standard library only.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time

# The GPU the kernel asks for. Kaggle's command line documents `enable_gpu` as deprecated and
# says the default GPU is then a P100, which is not usable with Kaggle's default image, so the
# kernel names the card.
DEFAULT_ACCELERATOR = "NvidiaTeslaT4"
# Refused with a reason: the card Kaggle gives when none is named.
UNUSABLE_ACCELERATORS = ("NvidiaTeslaP100",)

# What the kernel runs after the probe: the whole training step on the card, compared with the
# CPU model and timed (`midman-gpu step`), at the size of the Mini model's usual batch.
DEFAULT_STEP_ARGS = "--preset mini --batch 8 --seq 256 --steps 20"

# What the kernel runs after the step: a short real training (`midman-gpu train`) on the card, over
# the Rust sources of the repository itself (every tenth file held out), in two phases: the first
# stops on a time budget of a quarter of a minute (a stop, saved), the second resumes it and
# finishes it with a decay of 100 steps. The sequence length is that of the shards the kernel
# builds (256). An empty text turns the whole training run off.
DEFAULT_TRAIN_ARGS = (
    "--preset mini --batch 8 --seq 256 --seed 1 --max-lr 0.003 --warmup 20 "
    "--eval-every 100 --eval-batches 8 --save-every 100 --log-every 10"
)
# The steps of the schedule and the decay the phases use.
TRAIN_STEPS = 2000
TRAIN_MINUTES = 0.25
TRAIN_DECAY = 100

# The states `kaggle kernels status` reports in which the kernel is done.
FINISHED = ("COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED", "CANCEL_REQUESTED")


def kernel_metadata(username, slug, title, accelerator=DEFAULT_ACCELERATOR):
    """The `kernel-metadata.json` of a private GPU script kernel with internet access.

    `accelerator` is the ID of the card; `enable_gpu` stays for an older command line."""
    return {
        "id": "%s/%s" % (username, slug),
        "title": title,
        "code_file": "script.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": "true",
        "enable_gpu": "true",
        "accelerator": accelerator,
        "enable_internet": "true",
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
    }


# What runs on Kaggle. The three values at the top are filled in by `kernel_script`; the rest
# is plain Python with no other dependency. It never raises: whatever happens, it writes
# status.json and exits 0, so the log can be read even when a step failed.
SCRIPT = r'''
import glob, json, os, subprocess, sys, time

REPO = %(repo)s
REF = %(ref)s
PROBE_ARGS = %(args)s
STEP_ARGS = %(step_args)s
TRAIN_ARGS = %(train_args)s
OUT = os.environ.get("MIDMAN_OUT", "/kaggle/working")
status = {"stage": "start", "ok": False, "probe_exit": None, "step_exit": None, "train_enabled": bool(TRAIN_ARGS), "train_skipped": None, "train_exit": None, "resume_exit": None, "notes": []}


def save():
    with open(os.path.join(OUT, "status.json"), "w") as f:
        json.dump(status, f, indent=1)


def sh(cmd, stage):
    status["stage"] = stage
    save()
    print("$", cmd, flush=True)
    started = time.time()
    code = subprocess.run(cmd, shell=True, executable="/bin/bash").returncode
    print("-> exit %%d after %%.0f s" %% (code, time.time() - started), flush=True)
    return code


def find_nvrtc():
    """Makes `libnvrtc.so` findable: the loader of cudarc asks for that name."""
    patterns = [
        "/usr/local/cuda*/lib64/libnvrtc.so*",
        "/usr/local/cuda*/targets/*/lib/libnvrtc.so*",
        "/usr/lib/x86_64-linux-gnu/libnvrtc.so*",
        "/usr/local/lib/python3*/site-packages/nvidia/cuda_nvrtc/lib/libnvrtc.so*",
        "/opt/conda/lib/python3*/site-packages/nvidia/cuda_nvrtc/lib/libnvrtc.so*",
        "/usr/local/nvidia/lib64/libnvrtc.so*",
    ]
    found = sorted({p for pattern in patterns for p in glob.glob(pattern)})
    status["notes"].append("nvrtc candidates: %%s" %% found)
    real = [p for p in found if "builtins" not in os.path.basename(p)]
    if not real:
        return
    link_dir = "/tmp/nvrtc"
    os.makedirs(link_dir, exist_ok=True)
    link = os.path.join(link_dir, "libnvrtc.so")
    if not os.path.exists(link):
        os.symlink(real[0], link)
    dirs = [link_dir] + sorted({os.path.dirname(p) for p in found})
    os.environ["LD_LIBRARY_PATH"] = ":".join(dirs + [os.environ.get("LD_LIBRARY_PATH", "")])


def make_lists():
    """The Rust files of the repository, every tenth one held out, as the lists the tokenizer and
    the shard builder read."""
    listed = subprocess.run("cd repo && git ls-files '*.rs'", shell=True, capture_output=True, text=True)
    files = sorted(listed.stdout.split())
    held = files[9::10]
    taken = set(held)
    train = [f for f in files if f not in taken]
    for name, chosen in (("train-files.txt", train), ("held-files.txt", held)):
        with open("repo/" + name, "w") as f:
            f.write(chr(10).join(chosen) + chr(10))
    status["notes"].append("training run data: %%d files, %%d of them held out" %% (len(train), len(held)))
    return 0


# The data of the training run: the tokenizer and the shards, with the programs the Train workflow uses.
SPECIALS = " ".join("--special '" + t + "'" for t in ("<|endoftext|>", "<|pad|>", "<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>", "<|command|>", "<|output|>", "<|exit_status|>"))
DATA_STEPS = [
    ("data build", "cd repo && cargo build --release --locked -p midman-tokenizer --example train && cargo build --release --locked -p midman-data --example build_shards"),
    ("data lists", make_lists),
    ("data tokenizer", "cd repo && ./target/release/examples/train --vocab 4096 --out tokenizer.txt " + SPECIALS + " --list train-files.txt --eval-list held-files.txt"),
    ("data shards", "cd repo && mkdir -p shards/train shards/held && ./target/release/examples/build_shards --tokenizer tokenizer.txt --out shards/train --seq-len 256 --shard-tokens 4000000 < train-files.txt && ./target/release/examples/build_shards --tokenizer tokenizer.txt --out shards/held --seq-len 256 --shard-tokens 4000000 < held-files.txt"),
]
TRAIN_CMD = "cd repo && ./target/release/midman-gpu train --shards shards/train --eval-shards shards/held --out run " + TRAIN_ARGS


try:
    sh("nvidia-smi", "nvidia-smi")
    listing = subprocess.run("nvidia-smi -L", shell=True, capture_output=True, text=True)
    status["gpus"] = [line.split(" (UUID")[0] for line in listing.stdout.splitlines() if line.startswith("GPU ")]
    save()
    sh("nvcc --version; ls -d /usr/local/cuda* 2>/dev/null; ldconfig -p | grep -E 'libcuda|nvrtc'", "cuda libraries")
    find_nvrtc()
    os.environ["PATH"] = os.path.expanduser("~/.cargo/bin") + ":" + os.environ["PATH"]
    steps = [
        ("rustup", "curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain stable"),
        ("clone", "git clone --depth 1 " + REPO + " repo && cd repo && git fetch --depth 1 origin " + REF + " && git checkout FETCH_HEAD"),
        ("build", "cd repo && cargo build --release --locked -p midman-gpu --features cuda"),
    ]
    failed = None
    for stage, cmd in steps:
        if sh(cmd, stage) != 0:
            failed = stage
            break
    if failed is None:
        code = sh("cd repo && ./target/release/midman-gpu probe --json " + PROBE_ARGS + " > " + OUT + "/probe.json", "probe")
        status["probe_exit"] = code
        # The training step runs whether or not the probe was right: what each says is its own.
        step_code = sh("cd repo && ./target/release/midman-gpu step --json " + STEP_ARGS + " > " + OUT + "/step.json", "step")
        status["step_exit"] = step_code
        train_ok = True
        if TRAIN_ARGS:
            train_ok = False
            for stage, cmd in DATA_STEPS:
                code_data = cmd() if callable(cmd) else sh(cmd, stage)
                if code_data != 0:
                    status["train_skipped"] = stage
                    break
            if status["train_skipped"] is None:
                status["train_exit"] = sh(TRAIN_CMD + " --steps %(train_steps)d --minutes %(train_minutes)s --json > " + OUT + "/train_a.json", "train")
                status["resume_exit"] = sh(TRAIN_CMD + " --steps %(train_steps)d --resume --anneal-steps %(train_decay)d --json > " + OUT + "/train_b.json", "resume")
                for name in ("train.tsv", "eval.tsv"):
                    sh("cp repo/run/" + name + " " + OUT + "/ 2>/dev/null || true", "copy " + name)
                train_ok = status["train_exit"] == 0 and status["resume_exit"] == 0
        status["ok"] = code == 0 and step_code == 0 and train_ok
    else:
        status["notes"].append("stopped at " + failed)
except Exception as e:
    status["notes"].append("exception: %%r" %% (e,))
status["stage"] = "done"
save()
print(json.dumps(status), flush=True)
'''


def kernel_script(repo, ref, args="", step_args=DEFAULT_STEP_ARGS, train_args=DEFAULT_TRAIN_ARGS):
    """The Python script that runs on Kaggle for this repository, commit, probe arguments,
    training-step arguments and training-run arguments (empty for no training run)."""
    return SCRIPT % {
        "repo": json.dumps(repo), "ref": json.dumps(ref), "args": json.dumps(args), "step_args": json.dumps(step_args),
        "train_args": json.dumps(train_args), "train_steps": TRAIN_STEPS, "train_minutes": TRAIN_MINUTES, "train_decay": TRAIN_DECAY,
    }


def parse_status(text):
    """The state in the output of `kaggle kernels status`, upper case, or None."""
    match = re.search(r'status\s+"?(?:KernelWorkerStatus\.)?([A-Za-z_]+)"?', text)
    return match.group(1).upper() if match else None


def prepare(args):
    os.makedirs(args.dir, exist_ok=True)
    with open(os.path.join(args.dir, "kernel-metadata.json"), "w") as f:
        json.dump(kernel_metadata(args.username, args.slug, args.title, args.accelerator), f, indent=1)
    with open(os.path.join(args.dir, "script.py"), "w") as f:
        f.write(kernel_script(args.repo, args.ref, args.args, args.step_args, args.train_args))
    print("prepared %s/%s in %s" % (args.username, args.slug, args.dir))
    return 0


def kaggle_status(kernel):
    run = subprocess.run(["kaggle", "kernels", "status", kernel], capture_output=True, text=True)
    return run.returncode, run.stdout + run.stderr


def wait(args, status=kaggle_status, sleep=time.sleep, clock=time.monotonic):
    deadline = clock() + args.timeout_minutes * 60
    shown = None
    while True:
        code, text = status(args.kernel)
        state = parse_status(text) if code == 0 else None
        what = state or "the status command failed: " + text.strip()[:200]
        if what != shown:
            print("kernel %s: %s" % (args.kernel, what), flush=True)
            shown = what
        if state in FINISHED:
            return 0 if state == "COMPLETE" else 1
        if clock() >= deadline:
            print("kernel %s: still %s after %d minutes" % (args.kernel, state, args.timeout_minutes))
            if state == "QUEUED":
                print("It never left the queue. It may still start after this job ends: open https://www.kaggle.com/code/%s to see why and to stop it." % args.kernel)
            return 2
        sleep(args.poll_seconds)


def summarize_step(out_dir, status):
    """The lines about the training step and whether it was right. A run that did not get as far
    as the step (a build that failed) has none, and is not blamed for it."""
    if status.get("step_exit") is None:
        return [], True
    lines = ["", "## Training step on the card", ""]
    try:
        with open(os.path.join(out_dir, "step.json")) as f:
            step = json.loads(f.read().strip().splitlines()[-1])
    except (OSError, ValueError, IndexError):
        lines.append("There is no step result (exit code `%s`; read the kernel log)." % status.get("step_exit"))
        return lines, False
    if "error" in step:
        lines.append("The step gave an error: `%s`." % step["error"].get("message"))
        return lines, False
    model, batch, check, timing = step.get("model", {}), step.get("batch", {}), step.get("check", {}), step.get("timing", {})
    lines.append("**%s**, %s parameters (vocabulary %s, %s layers, width %s, %s heads, %s key/value heads); batch %s x %s = %s tokens." % (
        model.get("preset"), model.get("parameters"), model.get("vocab"), model.get("layers"), model.get("d_model"),
        model.get("heads"), model.get("kv_heads"), batch.get("sequences"), batch.get("tokens_each"), batch.get("tokens")))
    lines += ["", "Against the CPU model, on the first batch:", "", "| what | CPU | card | difference | agrees |", "|---|---|---|---|---|"]
    lines.append("| loss before the step | %.5f | %.5f | %.1e | %s |" % (check.get("loss_cpu", 0), check.get("loss_gpu", 0), check.get("loss_difference", 0), "yes" if check.get("losses_agree") else "NO"))
    lines.append("| gradient norm | %.5f | %.5f | %.1e | %s |" % (check.get("norm_cpu", 0), check.get("norm_gpu", 0), check.get("norm_difference", 0), "yes" if check.get("norms_agree") else "NO"))
    lines.append("| worst gradient (%s) | | | %.1e | %s |" % (check.get("worst_gradient"), check.get("worst_gradient_difference", 0), "yes" if check.get("gradients_agree") else "NO"))
    lines += ["", "Timing: %s steps in %.3f s: **%.1f ms a step, %.0f tokens/s, about %.0f GFLOP/s** (an estimate: six times the parameters times the tokens; the attention's own products are not counted)." % (
        timing.get("steps"), timing.get("seconds", 0), timing.get("ms_per_step", 0), timing.get("tokens_per_second", 0), timing.get("gflops_estimate", 0))]
    lines.append("")
    lines.append("Loss on the same batch every step: %.4f -> %.4f%s." % (timing.get("first_loss", 0), timing.get("last_loss", 0), "" if check.get("trains") else " (DID NOT FALL)"))
    lines += profile_lines(step.get("profile") or {}, timing)
    lines.append("")
    lines.append("Result: **%s**." % ("right" if step.get("ok") else "WRONG"))
    return lines, bool(step.get("ok"))


def read_json_line(path):
    """The last line of a file as JSON, or None."""
    try:
        with open(path) as f:
            return json.loads(f.read().strip().splitlines()[-1])
    except (OSError, ValueError, IndexError):
        return None


def read_tsv(path):
    """The rows of a tab-separated log after its header, as lists of numbers (empty if there is none)."""
    try:
        with open(path) as f:
            rows = [line.split("\t") for line in f.read().splitlines()[1:] if line.strip()]
        return [[float(v) for v in row] for row in rows]
    except (OSError, ValueError):
        return []


def summarize_train(out_dir, status):
    """The lines about the short training run (`midman-gpu train`, two phases) and whether it was
    right: the first phase stopped on its time budget and saved; the second resumed it and finished
    it with a decay, to the step the first stopped at plus the decay; the loss fell. A run that did
    not ask for one has none."""
    if not status.get("train_enabled"):
        return [], True
    lines = ["", "## Training run on the card", ""]
    if status.get("train_skipped"):
        lines.append("The training run did not start: the stage `%s` failed (read the kernel log)." % status["train_skipped"])
        return lines, False
    first = read_json_line(os.path.join(out_dir, "train_a.json"))
    second = read_json_line(os.path.join(out_dir, "train_b.json"))
    if first is None or second is None or "error" in first or "error" in second:
        for name, phase, exit_code in (("first phase", first, status.get("train_exit")), ("second phase", second, status.get("resume_exit"))):
            if phase is None:
                lines.append("The %s gave no result (exit code `%s`; read the kernel log)." % (name, exit_code))
            elif "error" in phase:
                lines.append("The %s gave an error: `%s`." % (name, phase["error"].get("message")))
        return lines, False
    problems = []
    if status.get("train_exit") != 0 or status.get("resume_exit") != 0:
        problems.append("an exit code was not 0 (first %s, second %s)" % (status.get("train_exit"), status.get("resume_exit")))
    if first.get("finished"):
        problems.append("the first phase finished instead of stopping on its time budget, so no resume was tested")
    if first.get("steps", 0) < 20:
        problems.append("the first phase took only %s steps" % first.get("steps"))
    if not second.get("finished"):
        problems.append("the second phase did not finish")
    if second.get("steps") != first.get("steps", 0) + TRAIN_DECAY or second.get("total_steps") != second.get("steps"):
        problems.append("the second phase ended at step %s of %s, not at %s (the step the first stopped at plus the decay)" % (second.get("steps"), second.get("total_steps"), first.get("steps", 0) + TRAIN_DECAY))
    train_log = read_tsv(os.path.join(out_dir, "train.tsv"))
    eval_log = read_tsv(os.path.join(out_dir, "eval.tsv"))
    if len(train_log) < 2 or train_log[-1][1] >= train_log[0][1]:
        problems.append("the training loss did not fall (%s)" % ("no log" if len(train_log) < 2 else "%.3f -> %.3f" % (train_log[0][1], train_log[-1][1])))
    if len(eval_log) < 2 or eval_log[-1][1] >= eval_log[0][1]:
        problems.append("the held-out loss did not fall (%s)" % ("no log" if len(eval_log) < 2 else "%.3f -> %.3f" % (eval_log[0][1], eval_log[-1][1])))
    lines.append("Mini on the Rust sources of the repository (every tenth file held out), batch 8 x 256 tokens, written and read back in the CPU trainer's files.")
    lines += ["", "| phase | steps taken | steps in all | seconds | tokens/s | last training loss | held-out loss |", "|---|---|---|---|---|---|---|"]
    for name, phase in (("1: stopped on its budget", first), ("2: resumed, decay of %d steps" % TRAIN_DECAY, second)):
        held = ", ".join("%s %.3f" % (h.get("name"), h.get("loss", 0)) for h in phase.get("held_out", []))
        lines.append("| %s | %s | %s | %.1f | %.0f | %s | %s |" % (
            name, phase.get("steps_taken"), phase.get("steps"), phase.get("seconds", 0), phase.get("tokens_per_second", 0),
            "%.3f" % phase["last_loss"] if "last_loss" in phase else "-", held or "-"))
    if len(train_log) >= 2:
        lines += ["", "Training loss, first and last logged: %.3f at step %d -> %.3f at step %d." % (train_log[0][1], train_log[0][0], train_log[-1][1], train_log[-1][0])]
    if len(eval_log) >= 2:
        lines.append("Held-out loss, first and last: %.3f at step %d -> %.3f at step %d." % (eval_log[0][1], eval_log[0][0], eval_log[-1][1], eval_log[-1][0]))
    lines.append("")
    if problems:
        lines += ["Result: **WRONG**."] + ["- " + p for p in problems]
        return lines, False
    lines.append("Result: **right**.")
    return lines, True


def profile_lines(profile, timing):
    """The table of where a step's time goes, kernel by kernel (`midman-gpu step --profile-steps`).
    Each launch in the profiled steps is followed by a wait, so the steps are slower than the timed
    ones: the table is for the shares and the time a launch takes. Nothing if no profile was taken."""
    kernels = profile.get("kernels") or []
    if not profile.get("steps") or not kernels:
        return []
    step_ms = profile.get("ms_per_step", 0)
    other = profile.get("other_ms_per_step", 0)
    share = lambda ms: 100.0 * ms / step_ms if step_ms > 0 else 0.0
    lines = ["", "Where a step's time goes (%s steps, each launch followed by a wait: %.1f ms a step here, against %.1f ms without the waits):" % (
        profile.get("steps"), step_ms, timing.get("ms_per_step", 0)), "",
        "| kernel | launches a step | ms a step | share | us a launch |", "|---|---|---|---|---|"]
    for k in kernels:
        lines.append("| %s | %.1f | %.2f | %.1f%% | %.1f |" % (k.get("kernel"), k.get("launches_per_step", 0), k.get("ms_per_step", 0), k.get("share", 0), k.get("us_per_launch", 0)))
    lines.append("| (host and gaps) | | %.2f | %.1f%% | |" % (other, share(other)))
    if profile.get("matmul_gflops") is not None:
        lines += ["", "The matmul launches alone run at about %.0f GFLOP/s by the same estimate." % profile["matmul_gflops"]]
    return lines


def summarize(args):
    """A Markdown report of the downloaded output; the exit code says whether the probe is good."""
    lines = ["## midman-ai GPU probe", ""]
    try:
        with open(os.path.join(args.out, "status.json")) as f:
            status = json.load(f)
    except (OSError, ValueError):
        print("\n".join(lines + ["No status.json came back: the kernel did not run the script.", ""]))
        return 1
    if status.get("gpus") is not None:
        lines.append("GPUs on the machine: %d%s." % (len(status["gpus"]), " (" + ", ".join(g.split(": ", 1)[-1] for g in status["gpus"]) + ")" if status["gpus"] else " listed"))
    lines.append("Stage reached: `%s`; probe exit code: `%s`; training step exit code: `%s`; training run exit codes: `%s` and `%s`." % (status.get("stage"), status.get("probe_exit"), status.get("step_exit"), status.get("train_exit"), status.get("resume_exit")))
    for note in status.get("notes", []):
        lines.append("- " + str(note))
    lines.append("")
    try:
        with open(os.path.join(args.out, "probe.json")) as f:
            probe = json.loads(f.read().strip().splitlines()[-1])
    except (OSError, ValueError, IndexError):
        lines.append("There is no probe result (the build or the run failed; read the kernel log).")
        print("\n".join(lines))
        return 1
    if not probe.get("ok", False) and "error" in probe:
        lines.append("The probe gave an error: `%s`." % probe["error"].get("message"))
        print("\n".join(lines))
        return 1
    device = probe.get("device", {})
    lines.append("Device: **%s** (compute capability %s.%s)" % (device.get("name"), device.get("capability_major"), device.get("capability_minor")))
    lines += ["", "| shape | best kernel | GFLOP/s | CPU GFLOP/s | x CPU |", "|---|---|---|---|---|"]
    for best in probe.get("best", []):
        cpu = best.get("cpu_gflops")
        speed = best.get("speedup")
        lines.append("| %s | %s | %.0f | %s | %s |" % (
            best["shape"], best["kernel"], best["gflops"],
            "%.1f" % cpu if cpu is not None else "-",
            "%.0fx" % speed if speed is not None else "-"))
    lines += ["", "| shape | kernel | ms | GFLOP/s | error |", "|---|---|---|---|---|"]
    for row in probe.get("rows", []):
        lines.append("| %s | %s | %.3f | %.0f | %.1e%s |" % (
            row["shape"], row["kernel"], row["ms"], row["gflops"], row["error"],
            "" if row.get("correct", True) else " WRONG"))
    step_lines, step_ok = summarize_step(args.out, status)
    train_lines, train_ok = summarize_train(args.out, status)
    print("\n".join(lines + step_lines + train_lines))
    return 0 if probe.get("ok") and step_ok and train_ok and status.get("ok") else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--dir", required=True)
    p.add_argument("--username", required=True)
    p.add_argument("--slug", default="midman-gpu-probe")
    p.add_argument("--title", default="midman-gpu probe")
    p.add_argument("--repo", required=True)
    p.add_argument("--ref", required=True)
    p.add_argument("--args", default="")
    p.add_argument("--step-args", default=DEFAULT_STEP_ARGS)
    p.add_argument("--train-args", default=DEFAULT_TRAIN_ARGS)
    p.add_argument("--accelerator", default=DEFAULT_ACCELERATOR)
    p = sub.add_parser("wait")
    p.add_argument("--kernel", required=True)
    p.add_argument("--timeout-minutes", type=int, default=45)
    p.add_argument("--poll-seconds", type=int, default=20)
    p = sub.add_parser("summarize")
    p.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    if args.command == "prepare":
        for name, value in (("repo", args.repo), ("ref", args.ref)):
            if not re.fullmatch(r"[A-Za-z0-9_./:@-]+", value):
                parser.error("--%s has characters a shell command should not get: %r" % (name, value))
        if not re.fullmatch(r"[A-Za-z0-9_ ,.=-]*", args.args):
            parser.error("--args has characters a shell command should not get: %r" % args.args)
        if not re.fullmatch(r"[A-Za-z0-9_ ,.=-]*", args.step_args):
            parser.error("--step-args has characters a shell command should not get: %r" % args.step_args)
        if not re.fullmatch(r"[A-Za-z0-9_ ,.=-]*", args.train_args):
            parser.error("--train-args has characters a shell command should not get: %r" % args.train_args)
        if args.accelerator in UNUSABLE_ACCELERATORS:
            parser.error("--accelerator %s is the GPU Kaggle gives when none is named, and its documentation says it is not usable with the default image: use NvidiaTeslaT4" % args.accelerator)
        if not re.fullmatch(r"Nvidia[A-Za-z0-9]+", args.accelerator):
            parser.error("--accelerator %r is not a Kaggle GPU ID (NvidiaTeslaT4, NvidiaL4, ...)" % args.accelerator)
        return prepare(args)
    return {"wait": wait, "summarize": summarize}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
