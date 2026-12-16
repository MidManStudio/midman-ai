#!/usr/bin/env python3
# ============================================================================
# NOTICE: Full documentation, design decisions, and fix history for this file
# live in docs/ci-and-workflows.md, section "workflow_steps.py"
# ============================================================================
"""Runs chosen steps of a workflow job outside GitHub Actions, as they are written.

    workflow_steps.py --workflow .github/workflows/train.yml --steps policy,fetch,corpus \\
        [--input name=value]... [--step-output id.key=value]... [--workdir DIR] [--list]

The Train workflow makes its corpus in shell steps (the licence policy, the fetch, the choice of
files, the filter, the in-house corpus, the tokenizer, the shards). A GPU run on a machine that
GitHub does not own needs the same corpus, and a copy of those steps would drift from the
original; this runs the original. It reads the workflow, takes the defaults of its dispatch
inputs (changed by `--input`), builds the job's environment from them, and runs each chosen step's
`run` script with bash as the runner does (`--noprofile --norc -eo pipefail`), giving it the
files a step writes to (`GITHUB_ENV`, `GITHUB_OUTPUT`, `GITHUB_STEP_SUMMARY`) and carrying what it
wrote to the steps after it. It stops at the first step that fails.

Only a few expressions can be filled in: `inputs.NAME`, `env.NAME`, `github.run_id`,
`github.run_number`, `github.sha`, `github.workspace` and `steps.ID.outputs.KEY` (of a step that
ran here or that `--step-output` names). Any other is refused before anything runs, so that a step
never runs with an empty value where the workflow had a real one. `if:` conditions, `uses:` steps
and `continue-on-error` are not supported: the steps chosen must be `run` steps and are run in the
order of the workflow.

Needs PyYAML (the GitHub runners and the Kaggle notebooks have it). Exit codes: 0 every step
passed, 1 a step failed (it is named, with its exit code), 2 a usage error or a workflow the
runner does not support, 3 PyYAML or bash is missing.
"""
import argparse
import os
import re
import subprocess
import sys
import tempfile

EXPRESSION = re.compile(r"\$\{\{\s*([^}]*?)\s*\}\}")
GITHUB_FILES = ("GITHUB_ENV", "GITHUB_OUTPUT", "GITHUB_STEP_SUMMARY")


class WorkflowError(Exception):
    """A problem with the request or the workflow, which is a usage error."""


def load_workflow(path):
    """The parsed workflow file (needs PyYAML)."""
    import yaml  # imported here so that a missing module is an exit code of its own

    with open(path) as f:
        return yaml.safe_load(f)


def dispatch_inputs(workflow):
    """`{name: {"default": text, "options": [..] or None}}` of the workflow_dispatch inputs."""
    on = workflow.get(True, workflow.get("on")) or {}
    inputs = (on.get("workflow_dispatch") or {}).get("inputs") or {}
    return {
        name: {"default": "" if spec.get("default") is None else str(spec.get("default")), "options": spec.get("options")}
        for name, spec in inputs.items()
    }


def resolve_inputs(workflow, overrides):
    """The inputs of a run: the defaults of the workflow, changed by `overrides` (a dict)."""
    inputs = dispatch_inputs(workflow)
    values = {name: spec["default"] for name, spec in inputs.items()}
    for name, value in overrides.items():
        if name not in inputs:
            raise WorkflowError("the workflow has no input `%s` (it has: %s)" % (name, ", ".join(sorted(inputs))))
        options = inputs[name]["options"]
        if options and value not in [str(o) for o in options]:
            raise WorkflowError("input `%s` is `%s`, not one of %s" % (name, value, ", ".join(str(o) for o in options)))
        values[name] = value
    return values


def expressions_of(text):
    """The expressions of a text, in order."""
    return [m.group(1) for m in EXPRESSION.finditer(text)]


def substitute(text, context):
    """The text with each `${{ ... }}` replaced from `context` (a dict of the supported names)."""

    def fill(match):
        key = match.group(1)
        if key not in context:
            raise WorkflowError("the expression `${{ %s }}` cannot be filled in here" % key)
        return str(context[key])

    return EXPRESSION.sub(fill, text)


def check_supported(expression):
    """Whether an expression is one the runner can fill in."""
    if re.fullmatch(r"inputs\.[A-Za-z_][A-Za-z0-9_-]*", expression):
        return True
    if re.fullmatch(r"env\.[A-Za-z_][A-Za-z0-9_]*", expression):
        return True
    if expression in ("github.run_id", "github.run_number", "github.sha", "github.workspace"):
        return True
    return bool(re.fullmatch(r"steps\.([A-Za-z_][A-Za-z0-9_-]*)\.outputs\.([A-Za-z_][A-Za-z0-9_-]*)", expression))


def parse_env_file(text):
    """The `NAME=value` lines of a GITHUB_ENV or GITHUB_OUTPUT file, with the `NAME<<DELIM` blocks."""
    values = {}
    lines = text.split("\n")
    i = 0
    while i < len(lines):
        line = lines[i]
        i += 1
        if not line.strip():
            continue
        heredoc = re.match(r"^([^=<]+)<<(.+)$", line)
        if heredoc:
            name, delimiter = heredoc.group(1), heredoc.group(2)
            block = []
            while i < len(lines) and lines[i] != delimiter:
                block.append(lines[i])
                i += 1
            i += 1
            values[name] = "\n".join(block)
        elif "=" in line:
            name, value = line.split("=", 1)
            values[name] = value
    return values


def select_steps(job, ids):
    """The chosen steps of a job, in the order of the job; each must be a `run` step."""
    steps = job.get("steps") or []
    positions = {s.get("id"): i for i, s in enumerate(steps) if s.get("id")}
    chosen = []
    last = -1
    for step_id in ids:
        if step_id not in positions:
            raise WorkflowError("the job has no step with the id `%s` (the ids: %s)" % (step_id, ", ".join(sorted(positions))))
        step = steps[positions[step_id]]
        if "run" not in step:
            raise WorkflowError("the step `%s` is not a `run` step (it uses `%s`)" % (step_id, step.get("uses")))
        if positions[step_id] <= last:
            raise WorkflowError("the step `%s` comes before an earlier one in the list: give the steps in the order of the workflow" % step_id)
        last = positions[step_id]
        chosen.append(step)
    return chosen


def plan(workflow, job_name, ids, input_overrides, step_outputs, run_id="local", run_number="0", sha="local", workspace="."):
    """Checks everything that can be checked before a step runs, and returns the plan:
    (steps, env, context) with every `${{ }}` of the environment filled in."""
    job = (workflow.get("jobs") or {}).get(job_name)
    if job is None:
        raise WorkflowError("the workflow has no job `%s` (it has: %s)" % (job_name, ", ".join(sorted(workflow.get("jobs") or {}))))
    steps = select_steps(job, ids)
    inputs = resolve_inputs(workflow, input_overrides)
    context = {"github.run_id": run_id, "github.run_number": run_number, "github.sha": sha, "github.workspace": workspace}
    context.update({"inputs." + k: v for k, v in inputs.items()})
    for key, value in step_outputs.items():
        context["steps.%s.outputs.%s" % tuple(key.split(".", 1))] = value
    env_defs = {}
    env_defs.update(workflow.get("env") or {})
    env_defs.update(job.get("env") or {})
    env = {}
    for name, value in env_defs.items():
        env[name] = substitute(str(value), context)
    context.update({"env." + k: v for k, v in env.items()})
    # Every expression of every chosen step has to be one the runner can fill in, and the outputs
    # of a step can only be used by the steps after it (or be given with --step-output).
    ran = set()
    for step in steps:
        found = expressions_of(step["run"]) + [e for v in (step.get("env") or {}).values() for e in expressions_of(str(v))]
        for expression in found:
            if not check_supported(expression):
                raise WorkflowError("the step `%s` uses `${{ %s }}`, which this runner does not fill in" % (step.get("id"), expression))
            output = re.fullmatch(r"steps\.([^.]+)\.outputs\.(.+)", expression)
            if output and expression not in context and output.group(1) not in ran:
                raise WorkflowError("the step `%s` uses `${{ %s }}`, which no step before it here gives and `--step-output` does not name" % (step.get("id"), expression))
        ran.add(step.get("id"))
    return steps, env, context


def run_steps(steps, env, context, workdir, summary_path, out, err):
    """Runs the steps; returns (exit code, the failed step's id or None, outputs)."""
    base = dict(os.environ)
    base.update(env)
    outputs = {}
    sha = context.get("github.sha", "local")
    with tempfile.TemporaryDirectory() as scratch:
        for step in steps:
            step_id = step.get("id") or step.get("name") or "step"
            step_context = dict(context)
            for key, value in outputs.items():
                step_context["steps.%s" % key] = value
            try:
                script = substitute(step["run"], step_context)
                step_env = dict(base)
                for name, value in (step.get("env") or {}).items():
                    step_env[name] = substitute(str(value), step_context)
            except WorkflowError as e:
                print("workflow_steps: the step `%s`: %s" % (step_id, e), file=err)
                return 1, step_id, outputs
            files = {}
            for name in GITHUB_FILES:
                path = os.path.join(scratch, "%s-%s" % (name, step_id))
                open(path, "w").close()
                files[name] = path
                step_env[name] = path
            step_env["GITHUB_SHA"] = sha
            step_env["GITHUB_WORKSPACE"] = os.path.abspath(workdir)
            step_env["GITHUB_RUN_ID"] = str(context.get("github.run_id", "local"))
            step_env["GITHUB_RUN_NUMBER"] = str(context.get("github.run_number", "0"))
            print("=== step %s: %s ===" % (step_id, step.get("name", "")), file=out, flush=True)
            process = subprocess.Popen(
                ["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", script],
                cwd=workdir, env=step_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
            )
            for line in process.stdout:
                out.write(line)
                out.flush()
            code = process.wait()
            with open(files["GITHUB_ENV"]) as f:
                base.update(parse_env_file(f.read()))
            with open(files["GITHUB_OUTPUT"]) as f:
                for key, value in parse_env_file(f.read()).items():
                    outputs["%s.outputs.%s" % (step_id, key)] = value
            with open(files["GITHUB_STEP_SUMMARY"]) as f:
                text = f.read()
            if text and summary_path:
                with open(summary_path, "a") as f:
                    f.write(text)
            print("=== step %s exit %d ===" % (step_id, code), file=out, flush=True)
            if code != 0:
                return code, step_id, outputs
    return 0, None, outputs


def split_pair(text, what):
    if "=" not in text:
        raise WorkflowError("%s `%s` is not NAME=VALUE" % (what, text))
    name, value = text.split("=", 1)
    return name, value


def main(argv, out=sys.stdout, err=sys.stderr):
    parser = argparse.ArgumentParser(description="Run chosen steps of a workflow job outside GitHub Actions.")
    parser.add_argument("--workflow", required=True)
    parser.add_argument("--job", default="train")
    parser.add_argument("--steps", default="", help="the ids of the steps to run, in the order of the workflow, separated by commas")
    parser.add_argument("--input", action="append", default=[], help="NAME=VALUE for a dispatch input")
    parser.add_argument("--step-output", action="append", default=[], help="ID.KEY=VALUE, for a step that does not run here")
    parser.add_argument("--workdir", default=".")
    parser.add_argument("--summary", default=None, help="the file the steps' summary goes to (default: step-summary.md in the workdir)")
    parser.add_argument("--run-id", default="local")
    parser.add_argument("--run-number", default="0")
    parser.add_argument("--list", action="store_true", help="list the inputs and the steps and stop")
    try:
        args = parser.parse_args(argv)
    except SystemExit as e:
        return 2 if e.code else 0
    try:
        workflow = load_workflow(args.workflow)
    except ImportError:
        print("workflow_steps: PyYAML is missing (pip install pyyaml)", file=err)
        return 3
    except (OSError, ValueError) as e:
        print("workflow_steps: cannot read the workflow: %s" % e, file=err)
        return 2
    try:
        if subprocess.run(["bash", "--version"], capture_output=True).returncode != 0:
            raise OSError("bash failed")
    except OSError:
        print("workflow_steps: bash is missing", file=err)
        return 3
    try:
        if args.list:
            job = (workflow.get("jobs") or {}).get(args.job) or {}
            for name, spec in dispatch_inputs(workflow).items():
                print("input %s = %r" % (name, spec["default"]), file=out)
            for step in job.get("steps") or []:
                print("step %s: %s%s" % (step.get("id", "-"), step.get("name", ""), "" if "run" in step else " (uses " + str(step.get("uses")) + ")"), file=out)
            return 0
        ids = [s for s in args.steps.split(",") if s]
        if not ids:
            raise WorkflowError("--steps is required (the ids of the steps to run)")
        overrides = dict(split_pair(p, "--input") for p in args.input)
        step_outputs = dict(split_pair(p, "--step-output") for p in args.step_output)
        for key in step_outputs:
            if "." not in key:
                raise WorkflowError("--step-output `%s` is not ID.KEY=VALUE" % key)
        sha = "local"
        try:
            sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=args.workdir).stdout.strip() or "local"
        except OSError:
            pass
        steps, env, context = plan(workflow, args.job, ids, overrides, step_outputs, args.run_id, args.run_number, sha, os.path.abspath(args.workdir))
    except WorkflowError as e:
        print("workflow_steps: %s" % e, file=err)
        return 2
    if not os.path.isdir(args.workdir):
        print("workflow_steps: the working directory `%s` is not a directory" % args.workdir, file=err)
        return 2
    summary = args.summary or os.path.join(args.workdir, "step-summary.md")
    code, failed, _ = run_steps(steps, env, context, args.workdir, summary, out, err)
    if code != 0:
        print("workflow_steps: the step `%s` failed with exit code %d" % (failed, code), file=err)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
