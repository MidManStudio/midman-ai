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

and a real training run, which outlives a workflow job and so is started, asked about and
collected apart:

    kaggle_gpu.py prepare-train --dir DIR --username NAME --repo URL --ref SHA --preset NAME
                                --steps N --batch N --seq N [--minutes M] [--seed N] [--max-lr X]
                                [--data NAME=VALUE]... [--data-more TEXT] [--run-more FLAGS]
    kaggle_gpu.py push --dir DIR
    kaggle_gpu.py state --kernel NAME/SLUG
    kaggle_gpu.py train-summary --out DIR [--run-id ID]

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
environment).

`prepare-train` writes a kernel that builds the data with the Train workflow's own steps
(`workflow_steps.py` runs them), trains with `midman-gpu train` and leaves the result in
`train-run/`, laid out as the Train workflow's artifact. `push` starts a kernel and fails when
Kaggle refused it, `state` prints the state of the last run, and `train-summary` reports what
`kaggle kernels output` downloaded. Standard library only, but for `prepare-train`, which reads
the workflow and so needs PyYAML.
"""
import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import time

import workflow_steps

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

# The training run's kernel, and the Train workflow steps that make its data (in their order).
TRAIN_SLUG = "midman-gpu-train"
DATA_STEPS = ("policy", "fetch", "notices", "corpus", "filter", "synth", "tokenizer", "shards")
TRAIN_WORKFLOW = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".github", "workflows", "train.yml")
# A Kaggle GPU session ends at 12 hours and then saves nothing. The training gets what is left of
# that after the build and the data, less a margin for the last evaluation, the save and the copy.
SESSION_MINUTES = 720
MARGIN_MINUTES = 45
MAX_MINUTES = 660
# The data steps (fetching hundreds of repositories) are stopped after this long: a clone that hangs
# would otherwise use the whole session of the weekly quota.
DATA_MINUTES = 180
# How often the trainer logs, evaluates and saves, unless --run-more says otherwise.
RUN_DEFAULTS = "--log-every 100 --eval-every 500 --eval-batches 16 --save-every 500"
# The flags of `midman-gpu train` that --run-more may give: a whole number, or any number.
RUN_MORE_WHOLE = ("--warmup", "--save-every", "--eval-every", "--eval-batches", "--log-every", "--devices")
# The most cards a run is spread over (`MAX_DEVICES` of `parallel.rs`; a test keeps the two equal).
MAX_DEVICES = 8
RUN_MORE_NUMBER = ("--min-lr", "--weight-decay", "--clip")
PRESETS = ("smoke", "tiny", "mini", "small", "plus", "base", "medium", "large")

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


# The plain Python both kernels share: status.json, running a command, and finding the CUDA
# run-time compiler. It is joined into a template before the template is filled in.
KERNEL_HELPERS = r'''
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
'''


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
RUN = %(run)s
OUT = os.environ.get("MIDMAN_OUT", "/kaggle/working")
status = {"stage": "start", "ok": False, "run": RUN, "probe_exit": None, "step_exit": None, "train_enabled": bool(TRAIN_ARGS), "train_skipped": None, "train_exit": None, "resume_exit": None, "notes": []}


''' + KERNEL_HELPERS + r'''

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


def this_run():
    """The workflow run and attempt this is, or an empty text outside GitHub Actions."""
    run = os.environ.get("GITHUB_RUN_ID", "")
    return "%s.%s" % (run, os.environ.get("GITHUB_RUN_ATTEMPT", "1")) if run else ""


def kernel_script(repo, ref, args="", step_args=DEFAULT_STEP_ARGS, train_args=DEFAULT_TRAIN_ARGS, run=""):
    """The Python script that runs on Kaggle for this repository, commit, probe arguments,
    training-step arguments and training-run arguments (empty for no training run)."""
    return SCRIPT % {
        "repo": json.dumps(repo), "ref": json.dumps(ref), "args": json.dumps(args), "step_args": json.dumps(step_args),
        "train_args": json.dumps(train_args), "run": json.dumps(run), "train_steps": TRAIN_STEPS, "train_minutes": TRAIN_MINUTES, "train_decay": TRAIN_DECAY,
    }


# What runs on Kaggle for a training run. Everything is built under WORK, not under
# /kaggle/working: whatever is there is saved as the kernel's output, and the repository, its
# build and the fetched sources are far too much. Like the probe's script it never raises.
TRAIN_SCRIPT = r'''
import glob, json, os, re, shlex, shutil, subprocess, sys, time

REPO = %(repo)s
REF = %(ref)s
DATA_INPUTS = %(data_inputs)s
RUN_ARGS = %(run_args)s
MINUTES = %(minutes)d
OUT = os.environ.get("MIDMAN_OUT", "/kaggle/working")
WORK = os.environ.get("MIDMAN_WORK", "/tmp/midman")
STARTED = time.time()
status = {"stage": "start", "ok": False, "ref": REF, "gpus": None, "data_inputs": DATA_INPUTS, "run_args": RUN_ARGS, "minutes_asked": MINUTES, "minutes": None, "data_exit": None, "train_exit": None, "files": [], "notes": []}

''' + KERNEL_HELPERS + r'''

def eval_sets():
    """The --eval-set flags for the held-out sets the data steps listed."""
    try:
        with open(os.path.join(WORK, "repo", "held-sets.txt")) as f:
            names = f.read().split()
    except OSError:
        return []
    flags = []
    for name in names:
        if re.fullmatch("[a-z0-9-]+", name):
            flags += ["--eval-set", name + "=shards/held-" + name]
        else:
            status["notes"].append("held-out set left out, not a name: %%r" %% name)
    return flags


# What is kept, relative to the repository: the layout of the Train workflow's artifact, which the
# CLI and Quant eval workflows read, and its state, which a run can be continued from.
KEPT = (
    "run-out/state.safetensors", "run-out/weights.safetensors", "run-out/*.tsv", "run-out/summary.txt",
    "tokenizer.txt", "held-sets.txt", "shards/held-*/*.mmtokens", "ingest-raw.txt", "policy-report.tsv",
    "notices.tsv", "corpus-report.txt", "synth-report.txt", "filter-report.txt", "filter-rejects.tsv",
)


def keep():
    repo = os.path.join(WORK, "repo")
    wanted = [(path, os.path.join("train-run", os.path.relpath(path, repo))) for pattern in KEPT for path in sorted(glob.glob(os.path.join(repo, pattern)))]
    wanted.append((os.path.join(repo, "step-summary.md"), "step-summary.md"))
    for path, name in wanted:
        if not os.path.isfile(path):
            continue
        try:
            target = os.path.join(OUT, name)
            os.makedirs(os.path.dirname(target), exist_ok=True)
            shutil.copy(path, target)
            status["files"].append([name, os.path.getsize(target)])
        except OSError as e:
            status["notes"].append("could not keep %%s: %%s" %% (name, e))


try:
    sh("nvidia-smi", "nvidia-smi")
    listing = subprocess.run("nvidia-smi -L", shell=True, capture_output=True, text=True)
    status["gpus"] = [line.split(" (UUID")[0] for line in listing.stdout.splitlines() if line.startswith("GPU ")]
    find_nvrtc()
    os.environ["PATH"] = os.path.expanduser("~/.cargo/bin") + ":" + os.environ["PATH"]
    os.makedirs(WORK, exist_ok=True)
    in_repo = "cd " + shlex.quote(os.path.join(WORK, "repo")) + " && "
    steps = [
        ("rustup", "curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain stable"),
        ("clone", "cd " + shlex.quote(WORK) + " && git clone --depth 1 " + REPO + " repo && cd repo && git fetch --depth 1 origin " + REF + " && git checkout FETCH_HEAD"),
        ("build", in_repo + "cargo build --release --locked -p midman-gpu --features cuda"),
        ("yaml", "python3 -c 'import yaml' || python3 -m pip install --quiet pyyaml"),
    ]
    failed = None
    asked = [int(n) for n in re.findall(r"--devices ([0-9]+)", RUN_ARGS)]
    if asked and asked[-1] > len(status["gpus"]) and asked[-1] > 1:
        status["notes"].append("the run needs %%d cards and this machine has %%d" %% (asked[-1], len(status["gpus"])))
        failed = "gpus"
    for stage, cmd in steps:
        if failed is not None:
            break
        if sh(cmd, stage) != 0:
            failed = stage
    if failed is None:
        inputs = " ".join("--input " + shlex.quote(name + "=" + value) for name, value in DATA_INPUTS)
        status["data_exit"] = sh(in_repo + "timeout %(data_minutes)dm python3 scripts/workflow_steps.py --workflow .github/workflows/train.yml --steps %(data_steps)s " + inputs + ' --step-output "toolchain.version=$(rustc --version)" --run-id kaggle --run-number 1 --workdir .', "data")
        if status["data_exit"] == 124:
            status["notes"].append("the data steps were stopped after %(data_minutes)d minutes")
        if status["data_exit"] == 0:
            left = %(session)d - %(margin)d - int((time.time() - STARTED) / 60)
            minutes = min(MINUTES, left)
            if minutes < 1:
                status["notes"].append("no time left in the session to train")
            else:
                status["minutes"] = minutes
                if minutes < MINUTES:
                    status["notes"].append("training budget cut to %%d minutes: the session ends at %(session)d" %% minutes)
                words = " ".join(shlex.quote(w) for w in eval_sets() + RUN_ARGS.split())
                status["train_exit"] = sh(in_repo + "./target/release/midman-gpu train --shards shards/train --eval-shards shards/held --out run-out " + words + " --minutes %%d --json > " %% minutes + shlex.quote(os.path.join(OUT, "train.json")), "train")
                status["ok"] = status["train_exit"] == 0
    else:
        status["notes"].append("stopped at " + failed)
except Exception as e:
    status["notes"].append("exception: %%r" %% (e,))
try:
    keep()
except Exception as e:
    status["notes"].append("exception while keeping the results: %%r" %% (e,))
status["stage"] = "done"
save()
print(json.dumps(status), flush=True)
'''


def train_kernel_script(repo, ref, data_inputs, run_args, minutes):
    """The Python script that runs a training on Kaggle. `data_inputs` are (name, value) pairs
    for the Train workflow's data steps, `run_args` the flags of `midman-gpu train` without the
    ones the script gives itself."""
    return TRAIN_SCRIPT % {
        "repo": json.dumps(repo), "ref": json.dumps(ref), "data_inputs": json.dumps([list(p) for p in data_inputs]),
        "run_args": json.dumps(run_args), "minutes": minutes, "data_steps": ",".join(DATA_STEPS),
        "session": SESSION_MINUTES, "margin": MARGIN_MINUTES, "data_minutes": DATA_MINUTES,
    }


class Refused(Exception):
    """A setting a training run is refused for, before any GPU time is spent."""


def whole(name, text, at_least=1):
    if not re.fullmatch(r"[0-9]+", text) or int(text) < at_least:
        raise Refused("%s is `%s`, not a whole number of at least %d" % (name, text, at_least))
    return int(text)


def number(name, text):
    if not re.fullmatch(r"([0-9]+(\.[0-9]*)?|\.[0-9]+)([eE][+-]?[0-9]+)?", text):
        raise Refused("%s is `%s`, not a number" % (name, text))
    return float(text)


def train_run_args(preset, steps, batch, seq, seed, max_lr, more=""):
    """The checked flags of `midman-gpu train`: its own refusal would only come after the data
    had been built."""
    if preset not in PRESETS:
        raise Refused("--preset is `%s`, not one of %s" % (preset, ", ".join(PRESETS)))
    for name, text in (("--steps", steps), ("--batch", batch), ("--seq", seq)):
        whole(name, text)
    whole("--seed", seed, 0)
    if number("--max-lr", max_lr) <= 0:
        raise Refused("--max-lr must be above zero")
    words = more.split()
    if len(words) % 2:
        raise Refused("--run-more is pairs of a flag and a number, and `%s` has an odd word" % more)
    for flag, value in zip(words[::2], words[1::2]):
        if flag in RUN_MORE_WHOLE:
            whole(flag, value, 0 if flag == "--warmup" else 1)
        elif flag in RUN_MORE_NUMBER:
            number(flag, value)
        else:
            raise Refused("--run-more may not give `%s` (it may give %s)" % (flag, ", ".join(sorted(RUN_MORE_WHOLE + RUN_MORE_NUMBER))))
    devices = int(dict(zip(words[::2], words[1::2])).get("--devices", "1"))
    if devices > MAX_DEVICES:
        raise Refused("--devices is %d: at most %d" % (devices, MAX_DEVICES))
    if int(batch) % devices:
        raise Refused("--batch %s does not divide among --devices %d: each card takes a whole number of sequences" % (batch, devices))
    fixed = "--preset %s --steps %s --batch %s --seq %s --seed %s --max-lr %s" % (preset, steps, batch, seq, seed, max_lr)
    return " ".join([fixed, RUN_DEFAULTS] + words)


def train_data_inputs(workflow_path, pairs, more, seq, seed):
    """The checked (name, value) pairs for the data steps: `pairs` and the `NAME=VALUE;...` text
    `more` (which wins), with the run's sequence length and seed. The Train workflow is read and
    its data steps planned, so that an unknown input is refused here."""
    values = {}
    for text in list(pairs) + [p.strip() for p in more.split(";") if p.strip()]:
        if "=" not in text:
            raise Refused("the data setting `%s` is not NAME=VALUE" % text)
        name, value = text.split("=", 1)
        if name in ("seq", "seed"):
            raise Refused("give `%s` as --%s, so that the data and the training agree" % (name, name))
        if not re.fullmatch(r"[a-z_]+", name) or not re.fullmatch(r"[A-Za-z0-9_ ./:=,-]*", value):
            raise Refused("the data setting `%s` has characters it should not" % text)
        values[name] = value
    for name in ("code_mb", "docs_mb"):
        if name in values and number(name, values[name]) <= 0:
            raise Refused("%s must be above zero" % name)
    if "vocab" in values:
        whole("vocab", values["vocab"], 264)
    for word in values.get("reserve", "").split():
        match = re.fullmatch(r"(code|docs):([A-Za-z0-9_.-]+)=([0-9]+(\.[0-9]+)?)", word)
        if not match:
            raise Refused("the reserve word `%s` is not KIND:NAME=PERCENT" % word)
        if match.group(2) == "synth" and (match.group(1) != "code" or not re.fullmatch(r"[0-9]+", match.group(3)) or int(match.group(3)) > 90):
            raise Refused("the in-house corpus is asked for as code:synth=PERCENT, a whole number up to 90, not `%s`" % word)
    values["seq"] = seq
    values["seed"] = seed
    try:
        workflow = workflow_steps.load_workflow(workflow_path)
        workflow_steps.plan(workflow, "train", list(DATA_STEPS), values, {"toolchain.version": "rustc"})
    except ImportError:
        raise Refused("PyYAML is missing (pip install pyyaml)")
    except (OSError, ValueError, workflow_steps.WorkflowError) as e:
        raise Refused("the Train workflow's data steps cannot run: %s" % e)
    return sorted(values.items())


def prepare_train(args):
    run_args = train_run_args(args.preset, args.steps, args.batch, args.seq, args.seed, args.max_lr, args.run_more)
    data = train_data_inputs(args.workflow, args.data, args.data_more, args.seq, args.seed)
    minutes = whole("--minutes", args.minutes)
    if minutes > MAX_MINUTES:
        raise Refused("--minutes is %d: at most %d, because a session ends at %d and saves nothing then" % (minutes, MAX_MINUTES, SESSION_MINUTES))
    os.makedirs(args.dir, exist_ok=True)
    with open(os.path.join(args.dir, "kernel-metadata.json"), "w") as f:
        json.dump(kernel_metadata(args.username, args.slug, args.title, args.accelerator), f, indent=1)
    with open(os.path.join(args.dir, "script.py"), "w") as f:
        f.write(train_kernel_script(args.repo, args.ref, data, run_args, minutes))
    print("prepared %s/%s in %s" % (args.username, args.slug, args.dir))
    print("data: %s" % "; ".join("%s=%s" % pair for pair in data))
    print("training: %s --minutes %d" % (run_args, minutes))
    return 0


def kaggle_push(folder):
    run = subprocess.run(["kaggle", "kernels", "push", "-p", folder], capture_output=True, text=True)
    return run.returncode, run.stdout + run.stderr


def push(args, run=kaggle_push):
    """Starts a kernel. The command line exits 0 when Kaggle refuses one (no quota left, too many
    sessions), so its words are what is checked."""
    code, text = run(args.dir)
    print(text.strip())
    if code != 0 or "successfully pushed" not in text:
        print("kaggle_gpu: the kernel was not started (Kaggle's reason is above)", file=sys.stderr)
        return 1
    return 0


def state(args, status=None):
    """Prints the state of the kernel's last run in one word, `UNKNOWN` if Kaggle gives none."""
    code, text = (status or kaggle_status)(args.kernel)
    found = parse_status(text) if code == 0 else None
    if found is None:
        print("kaggle_gpu: no state: %s" % text.strip()[:300], file=sys.stderr)
    print(found or "UNKNOWN")
    return 0


def summarize_run(args):
    """The report of a training run from what `kaggle kernels output` downloaded; the exit code
    is 0 only if there is a model and nothing went wrong."""
    lines = ["## midman-ai GPU training", ""]
    try:
        with open(os.path.join(args.out, "status.json")) as f:
            status = json.load(f)
    except (OSError, ValueError):
        print("\n".join(lines + ["No status.json came back: the kernel did not run the script, or the session ran out of time (then nothing is saved). Read the kernel's log on Kaggle.", ""]))
        return 1
    problems = []
    gpus = status.get("gpus")
    if gpus is not None:
        lines.append("GPUs on the machine: %d%s." % (len(gpus), " (" + ", ".join(g.split(": ", 1)[-1] for g in gpus) + ")" if gpus else " listed"))
    lines.append("Commit `%s`. Stage reached: `%s`; data steps exit code: `%s`; training exit code: `%s`." % (str(status.get("ref"))[:12], status.get("stage"), status.get("data_exit"), status.get("train_exit")))
    lines.append("- data: %s" % "; ".join("%s=%s" % tuple(p) for p in status.get("data_inputs") or []))
    lines.append("- training: `%s`, budget %s of the %s minutes asked for" % (status.get("run_args"), status.get("minutes"), status.get("minutes_asked")))
    # The list of CUDA compiler libraries the kernel looked through is in status.json, and too long here.
    lines += ["- " + str(note) for note in status.get("notes", []) if not str(note).startswith("nvrtc candidates:")]
    if status.get("data_exit") != 0:
        problems.append("the data steps did not finish (the kernel's log says which)")
    elif status.get("train_exit") != 0:
        problems.append("the training did not end well (exit code %s)" % status.get("train_exit"))
    result = read_json_line(os.path.join(args.out, "train.json"))
    if result is None and status.get("train_exit") == 0:
        problems.append("the trainer wrote no result")
    elif result is not None and "error" in result:
        problems.append("the trainer gave an error: `%s`" % result["error"].get("message"))
    elif result is not None:
        lines += ["", "The run **%s** at step %s of %s on %s: %s parameters, %s tokens seen; %s steps in %.0f s (%.0f tokens/s)." % (
            "finished" if result.get("finished") else "stopped on its time budget", result.get("steps"), result.get("total_steps"), result.get("device"),
            result.get("parameters"), result.get("tokens"), result.get("steps_taken"), result.get("seconds", 0), result.get("tokens_per_second", 0))]
    run_out = os.path.join(args.out, "train-run", "run-out")
    train_log = read_tsv(os.path.join(run_out, "train.tsv"))
    if len(train_log) >= 2:
        lines += ["", "Training loss, first and last logged: %.3f at step %d -> %.3f at step %d." % (train_log[0][1], train_log[0][0], train_log[-1][1], train_log[-1][0])]
        if train_log[-1][1] >= train_log[0][1]:
            problems.append("the training loss did not fall")
    try:
        logs = sorted(n for n in os.listdir(run_out) if n.startswith("eval") and n.endswith(".tsv"))
    except OSError:
        logs = []
    rows = [(n[len("eval-"):-len(".tsv")] if n.startswith("eval-") else "all", read_tsv(os.path.join(run_out, n))) for n in logs]
    rows.sort(key=lambda row: (row[0] != "all", row[0]))
    if any(log for _, log in rows):
        lines += ["", "| held-out set | first | last | at step |", "|---|---|---|---|"]
        lines += ["| %s | %.3f | %.3f | %d |" % (name, log[0][1], log[-1][1], log[-1][0]) for name, log in rows if log]
    missing = [n for n in ("run-out/weights.safetensors", "tokenizer.txt") if not os.path.isfile(os.path.join(args.out, "train-run", n))]
    if missing:
        problems.append("there is no %s" % " and no ".join(missing))
    elif args.run_id:
        lines += ["", "To try the model, give the **midman-ai CLI** or **Quant eval** workflow the run id `%s` (not `latest`, which looks at Train runs only)." % args.run_id]
    if status.get("files"):
        lines += ["", "<details><summary>Files kept</summary>", ""] + ["- `%s` (%d bytes)" % tuple(f) for f in status["files"]] + ["", "</details>"]
    lines.append("")
    if problems:
        lines += ["Result: **WRONG**."] + ["- " + p for p in problems]
    else:
        lines.append("Result: **right**.")
    print("\n".join(lines))
    return 1 if problems else 0

def parse_status(text):
    """The state in the output of `kaggle kernels status`, upper case, or None."""
    match = re.search(r'status\s+"?(?:KernelWorkerStatus\.)?([A-Za-z_]+)"?', text)
    return match.group(1).upper() if match else None


def prepare(args):
    os.makedirs(args.dir, exist_ok=True)
    with open(os.path.join(args.dir, "kernel-metadata.json"), "w") as f:
        json.dump(kernel_metadata(args.username, args.slug, args.title, args.accelerator), f, indent=1)
    with open(os.path.join(args.dir, "script.py"), "w") as f:
        f.write(kernel_script(args.repo, args.ref, args.args, args.step_args, args.train_args, this_run()))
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


def step_mix_lines(step):
    """The table of what the matrix products of one training step take with each kernel, and how
    that compares with the training step's own (`train`)."""
    if not step:
        return []
    own = next((s["ms"] for s in step if s.get("kernel") == "train"), None)
    lines = ["", "The matrix products of one Mini training step on one card, by kernel (less is better):", "", "| kernel | ms | speed against `train` |", "|---|---|---|"]
    for s in step:
        times = "%.2fx" % (own / s["ms"]) if own and s["ms"] else "-"
        lines.append("| %s | %.1f | %s |" % (s["kernel"], s["ms"], times))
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
    if this_run() and status.get("run") and status["run"] != this_run():
        print("\n".join(lines + ["These files are from another run of the kernel (`%s`, not `%s`): Kaggle refused the new one, or had not started it. The step that started the kernel says why." % (status["run"], this_run()), ""]))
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
    lines += ["- " + str(note) for note in probe.get("notes", [])]
    lines += step_mix_lines(probe.get("step") or [])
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
    p = sub.add_parser("prepare-train")
    p.add_argument("--dir", required=True)
    p.add_argument("--username", required=True)
    p.add_argument("--slug", default=TRAIN_SLUG)
    p.add_argument("--title", default="midman-gpu train")
    p.add_argument("--repo", required=True)
    p.add_argument("--ref", required=True)
    p.add_argument("--accelerator", default=DEFAULT_ACCELERATOR)
    p.add_argument("--preset", required=True)
    p.add_argument("--steps", required=True)
    p.add_argument("--batch", required=True)
    p.add_argument("--seq", required=True)
    p.add_argument("--seed", default="1")
    p.add_argument("--max-lr", default="2e-3")
    p.add_argument("--minutes", default="600")
    p.add_argument("--data", action="append", default=[])
    p.add_argument("--data-more", default="")
    p.add_argument("--run-more", default="")
    p.add_argument("--workflow", default=TRAIN_WORKFLOW)
    p = sub.add_parser("push")
    p.add_argument("--dir", required=True)
    p = sub.add_parser("state")
    p.add_argument("--kernel", required=True)
    p = sub.add_parser("train-summary")
    p.add_argument("--out", required=True)
    p.add_argument("--run-id", default="")
    p = sub.add_parser("wait")
    p.add_argument("--kernel", required=True)
    p.add_argument("--timeout-minutes", type=int, default=45)
    p.add_argument("--poll-seconds", type=int, default=20)
    p = sub.add_parser("summarize")
    p.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    if args.command in ("prepare", "prepare-train"):
        for name, value in (("repo", args.repo), ("ref", args.ref)):
            if not re.fullmatch(r"[A-Za-z0-9_./:@-]+", value):
                parser.error("--%s has characters a shell command should not get: %r" % (name, value))
        if args.accelerator in UNUSABLE_ACCELERATORS:
            parser.error("--accelerator %s is the GPU Kaggle gives when none is named, and its documentation says it is not usable with the default image: use NvidiaTeslaT4" % args.accelerator)
        if not re.fullmatch(r"Nvidia[A-Za-z0-9]+", args.accelerator):
            parser.error("--accelerator %r is not a Kaggle GPU ID (NvidiaTeslaT4, NvidiaL4, ...)" % args.accelerator)
    if args.command == "prepare-train":
        try:
            return prepare_train(args)
        except Refused as e:
            parser.error(str(e))
    if args.command == "prepare":
        if not re.fullmatch(r"[A-Za-z0-9_ ,.=-]*", args.args):
            parser.error("--args has characters a shell command should not get: %r" % args.args)
        if not re.fullmatch(r"[A-Za-z0-9_ ,.=-]*", args.step_args):
            parser.error("--step-args has characters a shell command should not get: %r" % args.step_args)
        if not re.fullmatch(r"[A-Za-z0-9_ ,.=-]*", args.train_args):
            parser.error("--train-args has characters a shell command should not get: %r" % args.train_args)
        return prepare(args)
    return {"wait": wait, "summarize": summarize, "push": push, "state": state, "train-summary": summarize_run}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
