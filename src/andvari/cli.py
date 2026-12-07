"""The `andvari` command.

    andvari diff <old.json> <new.json> [--discriminator NAME]
    andvari migration <old.json> <new.json> <out.py> [--validate] [--discriminator NAME]

With `--validate`, the migration checks each migrated document against the
new schema, which needs the `validate` extra where the migration runs.
`--discriminator NAME` tells `oneOf` and `anyOf` branches apart by the
property NAME wherever every branch requires it and fixes it to a value of
its own. Options may come before, between or after the paths.

Exit codes: 0 for no difference (or a file written), 1 when the two schemas
differ, 2 when something went wrong. A CI job only needs the exit code.
"""

import json
import sys
from pathlib import Path

from andvari.diff import SEVERITIES, Change, SchemaError, describe, diff, fingerprint, one_line
from andvari.migrate import plan, render

USAGE = (
    "usage: andvari diff <old> <new> [--discriminator NAME]"
    " | andvari migration <old> <new> <out.py>"
    " [--validate] [--discriminator NAME]"
)

# The helpers a migration step can start out as, in the order they are counted.
# Steps inside a `recursive` or dispatch step are not counted on their own.
HELPERS = (
    "drop",
    "fill",
    "move",
    "wrap",
    "unwrap",
    "recursive",
    "when",
    "when_type",
    "todo",
)

# Printed when the fingerprints differ but the comparison found nothing. That
# happens when the only difference is in a definition that nothing refers to.
UNLISTED = "no change listed: the difference is in a definition nothing references"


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


def parse(args: list[str], flags: tuple[str, ...], count: int) -> tuple[list[str], dict]:
    """Split arguments into `count` paths and options, wherever the options are.

    `flags` are the options without a value. `--discriminator` takes the
    next argument as its value. Any other argument starting with `--` is
    refused, as is a wrong number of paths.
    """
    paths: list[str] = []
    options: dict = {}
    rest = iter(args)
    for arg in rest:
        if arg in flags:
            options[arg] = True
        elif arg == "--discriminator":
            options[arg] = next(rest, None)
            if options[arg] is None:
                raise SchemaError(USAGE)
        elif arg.startswith("--"):
            raise SchemaError(USAGE)
        else:
            paths.append(arg)
    if len(paths) != count:
        raise SchemaError(USAGE)
    return paths, options


def run_diff(args: list[str]) -> int:
    """Handle `andvari diff <old> <new> [--discriminator NAME]`."""
    paths, options = parse(args, (), 2)
    old, new = load(paths[0]), load(paths[1])
    found = diff(old, new, options.get("--discriminator"))
    # `diff` returns changes sorted by path. Python's sort keeps that order
    # within each severity, so this only groups them by severity.
    changes = sorted(found, key=lambda change: SEVERITIES.index(change.severity))
    return report(old, new, changes)


def run_migration(args: list[str]) -> int:
    """Handle `andvari migration <old> <new> <out.py>` and its options."""
    paths, options = parse(args, ("--validate",), 3)
    old, new = load(paths[0]), load(paths[1])
    steps = plan(old, new, options.get("--discriminator"))
    text = render(old, new, steps, "--validate" in options)

    # People edit this file by hand, so writing over it would destroy their
    # work. Mode "x" refuses an existing file in the same call that creates
    # it, leaving no moment between a check and the write. A fixed newline
    # keeps the file the same byte for byte on every platform.
    try:
        with Path(paths[2]).open("x", encoding="utf-8", newline="\n") as file:
            file.write(text)
    except FileExistsError:
        raise SchemaError(f"{paths[2]} exists; remove it first to write a new one") from None

    counts = ", ".join(
        f"{sum(helper == name for helper, _, _ in steps)} {name}" for name in HELPERS
    )
    print(f"{len(steps)} steps: {counts}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run the command line and return the exit code."""
    args = sys.argv[1:] if argv is None else argv
    try:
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
