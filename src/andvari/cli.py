"""The `andvari` command.

    andvari diff <old.json> <new.json>
    andvari models <schema.json> <out.py> [--class-name NAME]
    andvari migration <old.json> <new.json> <out.py>

Exit codes: 0 for no difference (or a file written), 1 when the two schemas
differ, 2 when something went wrong. A CI job only needs the exit code.
"""

import json
import sys
from pathlib import Path

from andvari.diff import Change, SchemaError, describe, diff, fingerprint, one_line
from andvari.migrate import plan, render
from andvari.models import generate

# The order in which changes are printed and counted: most serious first.
SEVERITIES = ("breaking", "warning", "compatible", "annotation")

USAGE = (
    "usage: andvari diff <old> <new> | andvari models <schema> <out.py> [--class-name NAME]"
    " | andvari migration <old> <new> <out.py>"
)

# The helpers a migration step can start out as, in the order they are counted.
# Steps inside a `recursive` one are not counted on their own.
HELPERS = ("drop", "fill", "recursive", "todo")

# Printed when the fingerprints differ but the comparison found nothing. That
# happens when the only difference is in a definition that nothing refers to.
UNLISTED = "no change listed: the difference is in a definition nothing references"


def run_models(args: list[str]) -> int:
    """Handle `andvari models <schema> <out.py> [--class-name NAME]`."""
    if len(args) == 2:
        class_name = None
    elif len(args) == 4 and args[2] == "--class-name":
        class_name = args[3]
    else:
        raise SchemaError(USAGE)
    generate(Path(args[0]), Path(args[1]), class_name)
    return 0


def load(path: str) -> dict:
    """Read one schema file. A schema has to be a JSON object to be compared."""
    schema = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(schema, dict):
        raise SchemaError("a schema is not a JSON object")
    return schema


def report(old: dict, new: dict, changes: list[Change]) -> int:
    """Print the result of a comparison and return the exit code."""
    print(f"old  {fingerprint(old)}")
    print(f"new  {fingerprint(new)}")

    # The fingerprint decides whether anything changed. The list of changes
    # only explains what.
    if fingerprint(old) == fingerprint(new):
        print("unchanged")
        return 0

    for change in changes:
        print(describe(change))

    if not changes:
        print(UNLISTED)
        return 1

    counts = ", ".join(
        f"{sum(change.severity == severity for change in changes)} {severity}"
        for severity in SEVERITIES
    )
    print(f"{len(changes)} changes: {counts}")
    return 1


def run_diff(args: list[str]) -> int:
    """Handle `andvari diff <old> <new>`."""
    if len(args) != 2:
        raise SchemaError(USAGE)
    old, new = load(args[0]), load(args[1])
    # `diff` returns changes sorted by path. Python's sort keeps that order
    # within each severity, so this only groups them by severity.
    changes = sorted(diff(old, new), key=lambda change: SEVERITIES.index(change.severity))
    return report(old, new, changes)


def run_migration(args: list[str]) -> int:
    """Handle `andvari migration <old> <new> <out.py>`."""
    if len(args) != 3:
        raise SchemaError(USAGE)
    old, new = load(args[0]), load(args[1])
    steps = plan(old, new)
    text = render(old, new, steps)

    # People edit this file by hand, so writing over it would destroy their
    # work. Mode "x" refuses an existing file in the same call that creates
    # it, leaving no moment between a check and the write. A fixed newline
    # keeps the file the same byte for byte on every platform.
    try:
        with Path(args[2]).open("x", encoding="utf-8", newline="\n") as file:
            file.write(text)
    except FileExistsError:
        raise SchemaError(f"{args[2]} exists; remove it first to write a new one") from None

    counts = ", ".join(
        f"{sum(helper == name for helper, _, _ in steps)} {name}" for name in HELPERS
    )
    print(f"{len(steps)} steps: {counts}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run the command line and return the exit code."""
    args = sys.argv[1:] if argv is None else argv
    try:
        if args[:1] == ["models"]:
            return run_models(args[1:])
        if args[:1] == ["diff"]:
            return run_diff(args[1:])
        if args[:1] == ["migration"]:
            return run_migration(args[1:])
        raise SchemaError(USAGE)
    except (OSError, ValueError, SchemaError) as error:
        # Every failure is reported the same way: one line on stderr, exit 2,
        # and nothing on stdout that a script could mistake for a result.
        print(one_line(f"error: {error}"), file=sys.stderr)
        return 2
