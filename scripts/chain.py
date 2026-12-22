#!/usr/bin/env python3
# ============================================================================
# NOTICE: Full documentation, design decisions, and fix history for this file
# live in docs/ci-and-workflows.md, section "chain.py"
# ============================================================================
"""Starts the next run of the training workflow when this one stopped on its time budget.

    chain.py --run-dir DIR --run-id ID [--workflow FILE] [--repo OWNER/NAME] [--ref BRANCH]
             [--markdown FILE] [--dry-run]

DIR is the run directory that the `train` example wrote (`summary.txt` says whether the run
finished). The settings of the run are read from the environment, under the names the
workflow's job gives them (the input names in capitals: `PRESET`, `MINUTES`, ...), and the
next run is started with the same ones, except `resume_run_id`, which becomes ID, and
`auto_continue`, which goes down by one. With `AUTO_CONTINUE` 0 or not set nothing is started.
`--repo` and `--ref` default to `GITHUB_REPOSITORY` and `GITHUB_REF_NAME`; the GitHub CLI
(`gh`) does the starting and reads its token from `GH_TOKEN`. Standard library only.
"""
import argparse
import os
import shlex
import subprocess
import sys
import time

import train_summary

# The inputs of `train.yml`, in its order. A test reads the workflow and fails if this list and
# the workflow's inputs differ, so a new input cannot be left out of the next run unnoticed.
INPUTS = (
    "request_percent", "manifest", "preset", "vocab", "minutes", "steps", "batch", "seq",
    "max_lr", "seed", "code_mb", "docs_mb", "max_source_share", "holdout_percent",
    "eval_batches", "threads", "fast_math", "fim_rate", "quality_filter", "near_dup",
    "min_code_kb", "reserve", "auto_continue", "resume_run_id", "anneal_steps",
)

# The most links a chain may have: a mistyped 500 would otherwise be 500 runs of six hours.
MAX_CHAIN = 20

# Tries of the `gh` call and the seconds between them (the API can answer with an error that
# goes away).
TRIES = 3
PAUSE = 10


class ChainError(Exception):
    """Something that stops the chain, with the reason."""


def links_left(env):
    """How many more runs may be started after this one (`AUTO_CONTINUE`, 0 when not set)."""
    text = env.get("AUTO_CONTINUE", "0").strip()
    if not text.isascii() or not text.isdigit():
        raise ChainError("AUTO_CONTINUE is `%s`, not a whole number from 0 to %d" % (text, MAX_CHAIN))
    count = int(text)
    if count > MAX_CHAIN:
        raise ChainError("AUTO_CONTINUE is %d, more than the %d runs a chain may have" % (count, MAX_CHAIN))
    return count


def plan(env, summary, run_id):
    """What to do: `("off", message)`, `("finished", message)` or `("start", message, argv_tail)`.

    `argv_tail` is the list of `-f name=value` options for `gh workflow run`, one for every
    input of the workflow.
    """
    left = links_left(env)
    if left == 0:
        return ("off", "auto-continue: off (no continuations left)")
    if summary["finished"]:
        return ("finished", "auto-continue: the run finished at step %d of %d, nothing to continue" % (
            summary["steps"], summary["total_steps"]))
    if summary["steps"] <= 0:
        raise ChainError(
            "the run stopped at step 0, so its time budget is too short for one step and a "
            "continuation would stop in the same place")
    options = []
    for name in INPUTS:
        if name == "resume_run_id":
            value = str(run_id)
        elif name == "auto_continue":
            value = str(left - 1)
        else:
            variable = name.upper()
            if variable not in env:
                raise ChainError("the setting %s is not in the environment, so it cannot be passed on" % variable)
            value = env[variable]
        options += ["-f", name + "=" + value]
    message = (
        "stopped on the time budget at step %d of %d: starting the next run, which resumes run %s "
        "and may start %d more after it" % (summary["steps"], summary["total_steps"], run_id, left - 1)
    )
    return ("start", message, options)


def command(workflow, repo, ref, options):
    """The `gh` command line that starts the workflow on a branch with the given inputs."""
    return ["gh", "workflow", "run", workflow, "--repo", repo, "--ref", ref] + options


def start(argv):
    """Runs the command, trying again a few times; raises ChainError with gh's message."""
    last = ""
    for attempt in range(TRIES):
        try:
            done = subprocess.run(argv, capture_output=True, text=True, check=False)
        except OSError as err:
            raise ChainError("cannot run the GitHub CLI (gh): %s" % err)
        if done.returncode == 0:
            return
        last = (done.stderr or done.stdout).strip() or ("gh exited with status %d" % done.returncode)
        if attempt + 1 < TRIES:
            time.sleep(PAUSE)
    raise ChainError("gh could not start the next run after %d tries: %s" % (TRIES, last))


def markdown(message):
    """The paragraph for the job summary."""
    return "### Auto-continue\n\nThis run " + message + ".\n"


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--workflow", default="train.yml")
    parser.add_argument("--repo", default="")
    parser.add_argument("--ref", default="")
    parser.add_argument("--markdown", help="append a note to this file (the job summary)")
    parser.add_argument("--dry-run", action="store_true", help="print the command, do not run it")
    return parser


def main(argv=None, env=None):
    args = build_parser().parse_args(argv)
    env = os.environ if env is None else env
    try:
        path = os.path.join(args.run_dir, "summary.txt")
        try:
            with open(path, encoding="utf-8") as handle:
                summary = train_summary.parse_summary(handle.read())
        except OSError as err:
            raise ChainError(str(err))
        except train_summary.SummaryError as err:
            raise ChainError(str(err))
        result = plan(env, summary, args.run_id)
        print(result[1])
        if result[0] != "start":
            return 0
        repo = args.repo or env.get("GITHUB_REPOSITORY", "")
        ref = args.ref or env.get("GITHUB_REF_NAME", "")
        if not repo or not ref:
            raise ChainError("the repository and the branch are needed (--repo and --ref, or GITHUB_REPOSITORY and GITHUB_REF_NAME)")
        argv_gh = command(args.workflow, repo, ref, result[2])
        if args.dry_run:
            print(shlex.join(argv_gh))
            return 0
        start(argv_gh)
    except ChainError as err:
        sys.stderr.write("chain: " + str(err) + "\n")
        return 1
    if args.markdown:
        with open(args.markdown, "a", encoding="utf-8", newline="\n") as handle:
            handle.write(markdown(result[1]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
