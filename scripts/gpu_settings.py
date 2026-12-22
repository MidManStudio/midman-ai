#!/usr/bin/env python3
# ============================================================================
# NOTICE: Full documentation, design decisions, and fix history for this file
# live in docs/ci-and-workflows.md, section "gpu_settings.py"
# ============================================================================
"""Reads a settings file for training on the Kaggle GPU, checks it, and starts gpu-train.yml.

    gpu_settings.py --file FILE [--dispatch] [--repo OWNER/NAME] [--ref BRANCH]
                    [--markdown FILE] [--root DIR]

FILE has one `name = value` per line; blank lines and lines starting with `#` are ignored.
A name is an input of `gpu-train.yml` (not `mode`), `devices`, or a data input of `train.yml`
(`request_percent`, `manifest` and the others in DATA_EXTRAS). `devices` becomes `--devices N`
in `run_more`, and the data inputs become `data_more`. Everything is checked here: the data
inputs with the rules of `train_settings.py`, and the whole run by `kaggle_gpu.py`'s own
`prepare-train`, into a temporary directory, so what passes here is what `start` accepts.
Without `--dispatch` nothing is started.
"""
import argparse
import contextlib
import difflib
import io
import os
import shlex
import sys
import tempfile

import chain
import kaggle_gpu
import train_settings

GPU_WORKFLOW = os.path.join(".github", "workflows", "gpu-train.yml")
TRAIN_WORKFLOW = os.path.join(".github", "workflows", "train.yml")

# Inputs of train.yml that its data steps read and that gpu-train.yml has no box for.
DATA_EXTRAS = (
    "manifest", "request_percent", "max_source_share", "holdout_percent",
    "quality_filter", "near_dup", "min_code_kb", "fim_rate",
)


def read_inputs(text):
    """`{name: default}` of a workflow's manual-run inputs, in the workflow's order."""
    import yaml

    document = yaml.safe_load(text)
    trigger = document.get("on", document.get(True))
    return {name: str(spec.get("default", "")) for name, spec in trigger["workflow_dispatch"]["inputs"].items()}


def names_of(gpu_defaults):
    """Every name a settings file may use."""
    return [name for name in gpu_defaults if name != "mode"] + ["devices"] + list(DATA_EXTRAS)


def compose(file_values, gpu_defaults):
    """The inputs of gpu-train.yml for a start as `[(name, value, source)]`, and the problems."""
    problems = []
    names = [name for name in gpu_defaults if name != "mode"]
    values = {name: file_values.get(name, gpu_defaults[name]) for name in names}
    from_file = {name for name in names if name in file_values}
    if "devices" in file_values:
        words = values["run_more"].split()
        if "--devices" in words:
            problems.append("devices is set twice: as `devices` and as --devices in run_more")
        values["run_more"] = " ".join(words + ["--devices", file_values["devices"]])
        from_file.add("run_more")
    pairs = [pair.strip() for pair in values["data_more"].split(";") if pair.strip()]
    given = [pair.split("=", 1)[0] for pair in pairs]
    for name in DATA_EXTRAS:
        if name in file_values:
            if name in given:
                problems.append("%s is set twice: on its own line and in data_more" % name)
            pairs.append("%s=%s" % (name, file_values[name]))
            from_file.add("data_more")
    values["data_more"] = ";".join(pairs)
    rows = [("mode", "start", "launcher")]
    rows += [(name, values[name], "file" if name in from_file else "default") for name in names]
    return rows, problems


def check_data(file_values, train_text, root):
    """The mistakes in the data inputs, by the rules of the Train settings."""
    defaults = train_settings.read_defaults(train_text)
    values = {name: pair[0] for name, pair in defaults.items()}
    values.update({name: value for name, value in file_values.items() if name in DATA_EXTRAS})
    problems, _ = train_settings.check(values, defaults, root)
    return problems


def check_run(rows, train_workflow):
    """Prepares the training kernel into a temporary directory, as `start` does; the plan's text."""
    values = {name: value for name, value, _ in rows}
    out = io.StringIO()
    with tempfile.TemporaryDirectory() as folder:
        args = argparse.Namespace(
            dir=folder, username="settings", slug=kaggle_gpu.TRAIN_SLUG, title="check",
            repo="https://github.com/OWNER/NAME.git", ref="0" * 40, accelerator=kaggle_gpu.DEFAULT_ACCELERATOR,
            preset=values["preset"], steps=values["steps"], batch=values["batch"], seq=values["seq"],
            seed=values["seed"], max_lr=values["max_lr"], minutes=values["minutes"],
            data=["%s=%s" % (name, values[name]) for name in ("code_mb", "docs_mb", "vocab", "reserve")],
            data_more=values["data_more"], run_more=values["run_more"], workflow=train_workflow,
        )
        with contextlib.redirect_stdout(out):
            kaggle_gpu.prepare_train(args)
    return "\n".join(line for line in out.getvalue().splitlines() if line.startswith(("data:", "training:")))


def options(rows):
    """The `-f name=value` options for `gh workflow run`."""
    out = []
    for name, value, _ in rows:
        out += ["-f", name + "=" + value]
    return out


def markdown(path, rows, problems, plan, outcome):
    """The job summary."""
    out = ["### GPU train settings", "", "Settings file: `%s`." % path.replace("`", "'"), ""]
    if problems:
        out += ["**Nothing was started:**", ""] + ["- " + p.replace("\n", " ") for p in problems] + [""]
    if rows:
        out += ["| Setting | Value | From |", "| --- | --- | --- |"]
        out += ["| %s | %s | %s |" % (name, train_settings._cell(value), source) for name, value, source in rows]
        out += [""]
    if plan:
        out += ["```", plan, "```", ""]
    return "\n".join(out + [outcome, ""])


def read(path, what):
    try:
        with open(path, encoding="utf-8") as handle:
            return handle.read()
    except (OSError, UnicodeDecodeError) as err:
        raise train_settings.SettingsError("cannot read %s `%s`: %s" % (what, path, err))


def main(argv=None, env=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--file", required=True, help="the settings file")
    parser.add_argument("--dispatch", action="store_true", help="start the run (without it, only check)")
    parser.add_argument("--repo", default="")
    parser.add_argument("--ref", default="")
    parser.add_argument("--markdown", help="append the settings and the outcome to this file")
    parser.add_argument("--root", default=".")
    args = parser.parse_args(argv)
    env = os.environ if env is None else env
    rows, problems, plan, status = [], [], "", 0
    try:
        root = os.path.realpath(args.root)
        target = os.path.realpath(os.path.join(root, args.file))
        if os.path.commonpath([root, target]) != root:
            raise train_settings.SettingsError("the settings file `%s` is outside the repository" % args.file)
        text = read(target, "the settings file")
        gpu_defaults = read_inputs(read(os.path.join(root, GPU_WORKFLOW), "the workflow"))
        train_path = os.path.join(root, TRAIN_WORKFLOW)
        file_values = train_settings.parse_file(text, names_of(gpu_defaults))
        rows, problems = compose(file_values, gpu_defaults)
        problems += check_data(file_values, read(train_path, "the workflow"), root)
        if not problems:
            try:
                plan = check_run(rows, train_path)
            except kaggle_gpu.Refused as err:
                problems.append(str(err))
        if problems:
            raise train_settings.SettingsError("; ".join(problems), problems)
        print("\n".join(train_settings.table(rows)))
        print(plan)
        repo = args.repo or env.get("GITHUB_REPOSITORY", "")
        ref = args.ref or env.get("GITHUB_REF_NAME", "")
        command = chain.command("gpu-train.yml", repo or "OWNER/NAME", ref or "BRANCH", options(rows))
        if not args.dispatch:
            print("checked, nothing started. The command would be:")
            print(shlex.join(command))
            outcome = "Checked only: nothing was started."
        else:
            if not repo or not ref:
                raise train_settings.SettingsError("the repository and the branch are needed (--repo and --ref)")
            try:
                chain.start(command)
            except chain.ChainError as err:
                raise train_settings.SettingsError(str(err))
            outcome = ("Started GPU train on `%s`. Watch it with midman-ai GPU train, mode status, "
                       "and fetch the model with mode collect." % ref)
            print(outcome)
    except train_settings.SettingsError as err:
        sys.stderr.write("gpu_settings: %s\n" % err)
        problems, outcome, status = err.problems, "Nothing was started.", 1
    if args.markdown:
        with open(args.markdown, "a", encoding="utf-8", newline="\n") as handle:
            handle.write(markdown(args.file, rows, problems, plan, outcome))
    return status


if __name__ == "__main__":
    sys.exit(main())
