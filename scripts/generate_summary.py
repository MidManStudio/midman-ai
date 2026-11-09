#!/usr/bin/env python3
# ============================================================================
# NOTICE: Full documentation, design decisions, and fix history for this file
# live in docs/ci-and-workflows.md, section "generate_summary.py"
# ============================================================================
"""Writes the job summary of the Generate workflow: the text a model wrote and the numbers.

    generate_summary.py --text FILE --log FILE --run-id ID --settings TEXT --out FILE

TEXT is what the `generate` example printed to standard output, LOG what it printed to
standard error, ID the Train run the model came from and TEXT the settings of this run, in
one line. The summary is appended to OUT (the file of `GITHUB_STEP_SUMMARY`). The generated
text goes in a code block whose fence is longer than any run of backticks in it, so the text
cannot end the block early. Standard library only.
"""
import argparse
import re
import sys

# The most characters of generated text put in the summary. A job summary may hold 1 MiB.
MAX_TEXT_CHARS = 200_000


def fence_for(text):
    """A code fence of backticks that no run of backticks in `text` can close."""
    longest = max((len(run) for run in re.findall(r"`+", text)), default=0)
    return "`" * max(3, longest + 1)


def block(text):
    """`text` in a code block with a safe fence, ending with a newline."""
    fence = fence_for(text)
    body = text if text.endswith("\n") else text + "\n"
    return f"{fence}text\n{body}{fence}\n"


def model_line(log):
    """The line of the log that describes the model, or None."""
    for line in log.splitlines():
        if line.startswith("generate: preset "):
            return line[len("generate: ") :]
    return None


def render(text, log, run_id, settings):
    """The summary, as Markdown."""
    lines = ["## midman-ai Generate", ""]
    described = model_line(log)
    model = f" ({described})" if described else ""
    lines.append(f"A model from Train run {run_id}{model}. Settings: {settings}.")
    lines.append("")
    lines.append("### Text")
    lines.append("")
    if not text.strip():
        lines.append("The model wrote nothing.")
        lines.append("")
    else:
        shown = text
        if len(shown) > MAX_TEXT_CHARS:
            shown = shown[:MAX_TEXT_CHARS]
            lines.append(f"Only the first {MAX_TEXT_CHARS:,} characters are shown; the artifact has all of it.")
            lines.append("")
        lines.append(block(shown).rstrip("\n"))
        lines.append("")
    lines.append("### Numbers")
    lines.append("")
    lines.append(block(log if log.strip() else "(the example printed nothing)").rstrip("\n"))
    lines.append("")
    return "\n".join(lines)


def read(path):
    """The text of a file, undecodable bytes replaced."""
    with open(path, encoding="utf-8", errors="replace") as handle:
        return handle.read()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--text", required=True)
    parser.add_argument("--log", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--settings", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    try:
        text = read(args.text)
        log = read(args.log)
    except OSError as err:
        print(f"generate_summary: {err}", file=sys.stderr)
        return 1
    with open(args.out, "a", encoding="utf-8") as out:
        out.write(render(text, log, args.run_id, args.settings))
    return 0


if __name__ == "__main__":
    sys.exit(main())
