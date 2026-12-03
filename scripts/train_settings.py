#!/usr/bin/env python3
# ============================================================================
# NOTICE: Full documentation, design decisions, and fix history for this file
# live in docs/ci-and-workflows.md, section "train_settings.py"
# ============================================================================
"""Reads a settings file for the Train workflow, checks it, and starts Train with it.

    train_settings.py --file FILE [--workflow FILE] [--resume-run-id ID] [--dispatch]
                      [--repo OWNER/NAME] [--ref BRANCH] [--markdown FILE] [--root DIR]

FILE has one `name = value` per line, where `name` is an input of `train.yml`; blank lines and
lines starting with `#` are ignored. Every setting is checked here (the same rules the workflow
and `ingest.py` apply, so a mistake is found in seconds and not after the corpus has been
built), and all the mistakes are reported together. The run that is started gets every input of
the workflow: the value from FILE, or the workflow's own default (read from `--workflow`).
`--resume-run-id` replaces `resume_run_id`. Without `--dispatch` nothing is started: the
settings are shown, and the command that would start the run. With it the GitHub CLI (`gh`,
token in `GH_TOKEN`) starts the run, as `chain.py` does. Standard library only.
"""
import argparse
import os
import re
import shlex
import sys
import difflib

import chain
import ingest

# The inputs of `train.yml` in its order (the list `chain.py` keeps and tests against the workflow).
INPUTS = chain.INPUTS

# The presets of `midman-model-config`; a test compares this with `configs/models/`.
PRESETS = ("smoke", "tiny", "mini", "small", "base", "medium", "large")

# Inputs that are whole numbers, with the lowest and the highest value allowed (None: no limit).
WHOLE = {
    "vocab": (1, None), "minutes": (1, None), "steps": (1, None), "batch": (1, None),
    "seq": (1, None), "seed": (0, None), "code_mb": (0, None), "docs_mb": (0, None),
    "holdout_percent": (1, 50), "eval_batches": (1, None), "threads": (0, None),
    "min_code_kb": (0, None), "auto_continue": (0, chain.MAX_CHAIN), "anneal_steps": (0, None),
}

# The longest note the summary shows without turning into a paragraph.
MAX_SYNTH_PERCENT = 90
NOTE_LIMIT = 200

# The training step stops itself at this many minutes; the workflow warns above it.
MINUTES_WARN = 300

DEFAULT_WORKFLOW = os.path.join(".github", "workflows", "train.yml")


class SettingsError(Exception):
    """The file or the workflow cannot be used, with the reason (and the list of mistakes, if several)."""

    def __init__(self, message, problems=None):
        super().__init__(message)
        self.problems = list(problems) if problems else [message]


def parse_file(text):
    """The settings of a file as `{name: value}` in file order; raises SettingsError.

    A value is the rest of the line after the first `=`, without the spaces around it; one pair
    of matching quotes around it is taken off. There are no comments after a value, because
    `#` can be part of a note.
    """
    found = {}
    where = {}
    problems = []
    for number, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            problems.append("line %d: `%s` has no `=` (write `name = value`)" % (number, line))
            continue
        name, value = (part.strip() for part in line.split("=", 1))
        if name not in INPUTS:
            close = difflib.get_close_matches(name.lower(), INPUTS, n=1)
            hint = " (did you mean `%s`?)" % close[0] if close else ""
            problems.append("line %d: `%s` is not an input of train.yml%s" % (number, name, hint))
            continue
        if name in found:
            problems.append("line %d: `%s` is set twice (first on line %d)" % (number, name, where[name]))
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        found[name] = value
        where[name] = number
    if problems:
        raise SettingsError("; ".join(problems), problems)
    if not found:
        raise SettingsError("the file sets nothing (a line is `name = value`), so it would start a run of the defaults")
    return found


def read_defaults(workflow_text):
    """`{name: (default, options)}` for every input of the workflow; raises SettingsError.

    Reads the `inputs:` block of the dispatch trigger: a name at six spaces, then `default:`
    and, for a choice, the `- 'value'` lines of `options:` at eight and ten spaces.
    """
    lines = workflow_text.splitlines()
    if "    inputs:" not in lines:
        raise SettingsError("the workflow has no `inputs:` block")
    out = {}
    name = None
    in_options = False
    for line in lines[lines.index("    inputs:") + 1:]:
        if line and not line.startswith("      "):
            break
        found = re.match(r"^      ([a-z_]+):$", line)
        if found:
            name = found.group(1)
            out[name] = ["", []]
            in_options = False
            continue
        if name is None:
            continue
        found = re.match(r"^        default: (.*)$", line)
        if found:
            out[name][0] = _unquote(found.group(1))
            in_options = False
            continue
        if re.match(r"^        options:$", line):
            in_options = True
            continue
        found = re.match(r"^          - (.*)$", line)
        if found and in_options:
            out[name][1].append(_unquote(found.group(1)))
    missing = [n for n in INPUTS if n not in out]
    extra = [n for n in out if n not in INPUTS]
    if missing or extra:
        raise SettingsError(
            "the inputs of the workflow and the list of chain.py differ (missing: %s; extra: %s)"
            % (", ".join(missing) or "none", ", ".join(extra) or "none"))
    return {n: (out[n][0], tuple(out[n][1])) for n in out}


def _unquote(text):
    text = text.strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'":
        return text[1:-1]
    return text


def _whole(text):
    """The value of a whole number made of ASCII digits, or None."""
    if text.isascii() and text.isdigit():
        return int(text)
    return None


def _real(text):
    """The value of a plain decimal or exponent number, or None (no inf, nan or underscores)."""
    if not re.match(r"^[0-9]+(\.[0-9]+)?([eE][-+]?[0-9]+)?$|^\.[0-9]+([eE][-+]?[0-9]+)?$", text):
        return None
    try:
        return float(text)
    except ValueError:
        return None


def check(values, defaults, root=None):
    """`(problems, warnings)` for the settings of a run, `values` being every input resolved.

    Every problem is listed, not only the first, so a file can be put right in one go. `root` is
    the repository, to see that the manifest is there; None skips that.
    """
    problems = []
    warnings = []
    for name, (low, high) in WHOLE.items():
        number = _whole(values[name])
        if number is None:
            problems.append("%s is `%s`, not a whole number" % (name, values[name]))
        elif number < low or (high is not None and number > high):
            limits = "at least %d" % low if high is None else "from %d to %d" % (low, high)
            problems.append("%s is %d, it must be %s" % (name, number, limits))
    rate = _real(values["max_lr"])
    if rate is None or rate <= 0:
        problems.append("max_lr is `%s`, not a number above 0 (like 2e-3)" % values["max_lr"])
    share = _real(values["max_source_share"])
    if share is None or not 0 < share <= 1:
        problems.append("max_source_share is `%s`, not a number above 0 and at most 1" % values["max_source_share"])
    fim = _real(values["fim_rate"])
    if fim is None or not 0 <= fim <= 1:
        problems.append("fim_rate is `%s`, not a number from 0 to 1" % values["fim_rate"])
    elif fim == 0 and values["fim_rate"] != "0":
        problems.append("fim_rate is `%s`: write 0 exactly, because the workflow tests the text and any other spelling turns fill-in-the-middle on" % values["fim_rate"])
    for name in ("fast_math", "quality_filter", "near_dup"):
        options = defaults[name][1] or ("false", "true")
        if values[name] not in options:
            problems.append("%s is `%s`, it must be %s" % (name, values[name], " or ".join(options)))
    if values["preset"] not in PRESETS:
        problems.append("preset is `%s`, it must be one of %s" % (values["preset"], ", ".join(PRESETS)))
    manifest = values["manifest"]
    if (not manifest or os.path.isabs(manifest) or ".." in manifest.replace("\\", "/").split("/")
            or not re.match(r"^[A-Za-z0-9_./-]+$", manifest)):
        problems.append("manifest is `%s`, it must be a path inside the repository" % manifest)
    elif root is not None and not os.path.isfile(os.path.join(root, manifest)):
        problems.append("manifest `%s` is not a file of the repository" % manifest)
    words = values["reserve"].split()
    # code:synth=PERCENT is the in-house corpus, not a source group (train.yml splits it off).
    synth = [word for word in words if word.partition(":")[2].startswith("synth=")]
    for word in synth:
        percent = word.partition("=")[2]
        if not word.startswith("code:"):
            problems.append("reserve word `%s`: the in-house corpus is code, so the word is code:synth=PERCENT" % word)
        elif not (percent.isascii() and percent.isdigit()):
            problems.append("reserve word `%s`: the percent is not a whole number" % word)
        elif int(percent) > MAX_SYNTH_PERCENT:
            problems.append("reserve word `%s`: the in-house corpus may be at most %d percent of the code" % (word, MAX_SYNTH_PERCENT))
    if len(synth) > 1:
        problems.append("reserve names the in-house corpus (synth) %d times" % len(synth))
    try:
        ingest.parse_reserve([word for word in words if word not in synth], groups=("own",))
    except ingest.IngestError as err:
        problems.append("reserve: " + str(err))
    if len(values["baseline_note"]) > NOTE_LIMIT:
        problems.append("baseline_note is %d characters long, at most %d" % (len(values["baseline_note"]), NOTE_LIMIT))
    resume = values["resume_run_id"]
    if resume and (not (resume.isascii() and resume.isdigit()) or len(resume) < 9):
        problems.append("resume_run_id is `%s`, it must be a run id (9 digits or more, the number at the end of the run's address), not a run number" % resume)
    anneal = _whole(values["anneal_steps"])
    if anneal and not resume:
        problems.append("anneal_steps is %d but resume_run_id is empty: a decay finishes a run that has been started, so give the id of the run to finish (the resume_run_id box of the launcher)" % anneal)
    minutes = _whole(values["minutes"])
    if minutes is not None and minutes > MINUTES_WARN:
        warnings.append("minutes is %d: the rest of the job takes a quarter of an hour or more and a job may run 360, so the last state may be lost" % minutes)
    return problems, warnings


def resolve(file_values, defaults, resume_run_id=""):
    """Every input of the workflow as `[(name, value, source)]`, source being `file`, `default` or `launcher`."""
    rows = []
    for name in INPUTS:
        if name == "resume_run_id" and resume_run_id:
            rows.append((name, resume_run_id, "launcher"))
        elif name in file_values:
            rows.append((name, file_values[name], "file"))
        else:
            rows.append((name, defaults[name][0], "default"))
    return rows


def planned_tokens(values):
    """Steps times batch times sequence, or None when one of them is not a number."""
    numbers = [_whole(values[name]) for name in ("steps", "batch", "seq")]
    if None in numbers:
        return None
    return numbers[0] * numbers[1] * numbers[2]


def options(rows):
    """The `-f name=value` options for `gh workflow run`, one for every input, in the workflow's order."""
    out = []
    for name, value, _ in rows:
        out += ["-f", name + "=" + value]
    return out


def table(rows):
    """The settings as lines of text for the log."""
    width = max(len(name) for name, _, _ in rows)
    return ["%-*s = %s  (%s)" % (width, name, value, source) for name, value, source in rows]


def _cell(value):
    return "`" + value.replace("|", "\\|") + "`" if value else "(empty)"


def markdown(path, rows, problems, warnings, outcome):
    """The job summary: the settings (when there are any), the warnings and what happened."""
    out = ["### Train settings", "", "Settings file: `%s`." % path.replace("`", "'"), ""]
    if problems:
        out += ["**Nothing was started:**", ""] + ["- " + p.replace("\n", " ") for p in problems] + [""]
    if rows:
        out += ["| Setting | Value | From |", "| --- | --- | --- |"]
        out += ["| %s | %s | %s |" % (name, _cell(value), source) for name, value, source in rows]
        out += [""]
        tokens = planned_tokens({name: value for name, value, _ in rows})
        if tokens is not None:
            out += ["The schedule is made for %s tokens (steps x batch x sequence)." % format(tokens, ","), ""]
    for warning in warnings:
        out += ["Warning: " + warning, ""]
    out += [outcome, ""]
    return "\n".join(out)


def main(argv=None, env=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--file", required=True, help="the settings file")
    parser.add_argument("--workflow", default=DEFAULT_WORKFLOW, help="the workflow file whose inputs and defaults are read")
    parser.add_argument("--resume-run-id", default="", help="replaces resume_run_id")
    parser.add_argument("--dispatch", action="store_true", help="start the run (without it, only show)")
    parser.add_argument("--repo", default="")
    parser.add_argument("--ref", default="")
    parser.add_argument("--markdown", help="append the settings and the outcome to this file (the job summary)")
    parser.add_argument("--root", default=".", help="the repository, to see that the manifest is there")
    args = parser.parse_args(argv)
    env = os.environ if env is None else env
    rows, problems, warnings = [], [], []
    outcome = ""
    status = 0
    try:
        root = os.path.realpath(args.root)
        target = os.path.realpath(os.path.join(root, args.file))
        if os.path.commonpath([root, target]) != root:
            raise SettingsError("the settings file `%s` is outside the repository" % args.file)
        try:
            with open(target, encoding="utf-8") as handle:
                text = handle.read()
        except (OSError, UnicodeDecodeError) as err:
            raise SettingsError("cannot read the settings file `%s`: %s" % (args.file, err))
        try:
            with open(args.workflow, encoding="utf-8") as handle:
                defaults = read_defaults(handle.read())
        except OSError as err:
            raise SettingsError("cannot read the workflow `%s`: %s" % (args.workflow, err))
        file_values = parse_file(text)
        rows = resolve(file_values, defaults, args.resume_run_id)
        problems, warnings = check({name: value for name, value, _ in rows}, defaults, root)
        if problems:
            raise SettingsError("; ".join(problems), problems)
        print("\n".join(table(rows)))
        for warning in warnings:
            print("warning: " + warning)
        repo = args.repo or env.get("GITHUB_REPOSITORY", "")
        ref = args.ref or env.get("GITHUB_REF_NAME", "")
        argv_gh = chain.command("train.yml", repo or "OWNER/NAME", ref or "BRANCH", options(rows))
        if not args.dispatch:
            print("checked, nothing started. The command would be:")
            print(shlex.join(argv_gh))
            outcome = "Checked only: nothing was started."
        else:
            if not repo or not ref:
                raise SettingsError("the repository and the branch are needed (--repo and --ref, or GITHUB_REPOSITORY and GITHUB_REF_NAME)")
            try:
                chain.start(argv_gh)
            except chain.ChainError as err:
                raise SettingsError(str(err))
            server = env.get("GITHUB_SERVER_URL", "https://github.com")
            where = "%s/%s/actions/workflows/train.yml" % (server, repo)
            print("started Train; its runs are at " + where)
            outcome = "Started Train on `%s`. Its runs: %s" % (ref, where)
    except SettingsError as err:
        sys.stderr.write("train_settings: " + str(err) + "\n")
        problems = err.problems
        outcome = "Nothing was started."
        status = 1
    if args.markdown:
        try:
            with open(args.markdown, "a", encoding="utf-8", newline="\n") as handle:
                handle.write(markdown(args.file, rows, problems, warnings, outcome))
        except OSError as err:
            sys.stderr.write("train_settings: cannot write the summary: %s\n" % err)
            status = status or 1
    return status


if __name__ == "__main__":
    sys.exit(main())
