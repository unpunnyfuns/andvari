"""Tests for the command line.

The comparison itself is tested in test_diff.py. These cover what the command
adds on top: the exit codes a CI job branches on, the printed format, and the
promise that a failure never leaves something on stdout that looks like a
result.
"""

import json
from pathlib import Path

import pytest

from andvari.cli import main


def run(tmp_path: Path, capsys: pytest.CaptureFixture, old: object, new: object) -> tuple:
    """Write two files, run `andvari diff` on them, return (exit code, stdout, stderr).

    A string is written as given, so a test can supply invalid JSON or an
    unusual layout. Anything else is serialised as JSON.
    """
    files = [tmp_path / "old.json", tmp_path / "new.json"]
    for file, content in zip(files, (old, new), strict=True):
        file.write_text(content if isinstance(content, str) else json.dumps(content))
    code = main(["diff", *map(str, files)])
    out, err = capsys.readouterr()
    return code, out, err


def test_same_schema_exits_0(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """Exit 0 is the build staying green.

    The second file has its keys reordered and a line break in it, because a
    reformatted but identical schema is the false alarm worth ruling out.
    """
    code, out, _ = run(tmp_path, capsys, {"a": 1, "b": 2}, '{"b": 2,\n "a": 1}')
    assert code == 0
    assert out.splitlines()[-1] == "unchanged"


def test_change_exits_1(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """Exit 1 is the build failing, with the changes printed most serious first.

    The exact lines are compared because people will read this output in a CI
    log, and scripts may parse it. The first two lines are the fingerprints.
    """
    code, out, _ = run(tmp_path, capsys, {"type": "string"}, {"type": "integer", "title": "T"})
    assert code == 1
    assert out.splitlines()[2:] == [
        "breaking  /  type  type changed",
        "annotation  /  title  title added",
        "2 changes: 1 breaking, 0 warning, 0 compatible, 1 annotation",
    ]


def test_unreferenced_definition_exits_1(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """A difference the diff cannot list still fails the build.

    The exit code follows the fingerprint, not the list of changes. If it
    followed the list, an edit to an unused definition would pass silently.
    """
    code, out, _ = run(tmp_path, capsys, {"$defs": {"x": {}}}, {"$defs": {"x": {"type": "null"}}})
    assert code == 1
    assert out.splitlines()[-1].startswith("no change listed")


@pytest.mark.parametrize("bad", ["{not json", "[]", '{"$ref": "remote.json"}'])
def test_error_exits_2_with_empty_stdout(
    tmp_path: Path, capsys: pytest.CaptureFixture, bad: str
) -> None:
    """Bad input is exit 2, which must stay distinct from exit 1.

    "The schema changed" and "the check could not run" need different
    responses. A failed download that arrives as an error page should not be
    read as a schema change. The three inputs are: not JSON, JSON that is not
    an object, and a reference outside the file.
    """
    code, out, err = run(tmp_path, capsys, {}, bad)
    assert (code, out) == (2, "")
    assert err.startswith("error: ")


def test_missing_file_exits_2(capsys: pytest.CaptureFixture) -> None:
    """A missing file is an error like any other, not a crash with a traceback."""
    assert main(["diff", "/nonexistent/a.json", "/nonexistent/b.json"]) == 2
    assert capsys.readouterr().out == ""


def test_migration_writes_file(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """`andvari migration` writes the scaffold and prints one line of counts.

    The count line tells a person at a glance how much is left to decide.
    """
    old, new, out = tmp_path / "old.json", tmp_path / "new.json", tmp_path / "m.py"
    old.write_text('{"properties": {"a": {}, "b": {"maxLength": 2}}}')
    new.write_text('{"properties": {"b": {"maxLength": 1}}}')
    assert main(["migration", str(old), str(new), str(out)]) == 0
    assert (
        capsys.readouterr().out
        == "2 steps: 1 drop, 0 fill, 0 move, 0 wrap, 0 unwrap, 0 recursive, 0 when,"
        " 0 when_type, 1 todo\n"
    )
    assert "drop('/a')" in out.read_text(encoding="utf-8")


def test_migration_refuses_to_overwrite(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """An existing output file is an error and is left exactly as it was.

    The file is edited by hand after it is generated. Writing over it would
    throw away every decision made in it.
    """
    schema, out = tmp_path / "s.json", tmp_path / "m.py"
    schema.write_text("{}")
    out.write_text("edited by hand")
    assert main(["migration", str(schema), str(schema), str(out)]) == 2
    out_text, err = capsys.readouterr()
    assert (out_text, out.read_text()) == ("", "edited by hand")
    assert err.startswith("error: ")


def test_migration_bad_input_exits_2(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """Bad input is reported like every other failure, and no file is written."""
    schema, out = tmp_path / "s.json", tmp_path / "m.py"
    schema.write_text("{not json")
    assert main(["migration", str(schema), str(schema), str(out)]) == 2
    assert capsys.readouterr().out == ""
    assert not out.exists()


def test_a_line_break_in_a_property_name_stays_on_one_line(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    """One change is one line of output, whatever the schema calls its properties.

    A name containing a line break could otherwise print a line of its own
    choosing into a CI log, such as a second, reassuring result.
    """
    new = {"properties": {"x\nunchanged": {"type": "string"}}}
    code, out, _ = run(tmp_path, capsys, {"properties": {}}, new)
    assert code == 1
    assert out.splitlines()[2:] == [
        "warning  /x\\nunchanged  -  optional property added",
        "1 changes: 0 breaking, 1 warning, 0 compatible, 0 annotation",
    ]


@pytest.mark.parametrize("flag_first", [False, True])
def test_migration_validate_flag(
    tmp_path: Path, capsys: pytest.CaptureFixture, flag_first: bool
) -> None:
    """`--validate` writes a file that checks its output, after or before the paths."""
    schema, out = tmp_path / "s.json", tmp_path / "m.py"
    schema.write_text('{"type": "object"}')
    paths = [str(schema), str(schema), str(out)]
    args = ["--validate", *paths] if flag_first else [*paths, "--validate"]
    assert main(["migration", *args]) == 0
    assert "CHECK(migrated)" in out.read_text(encoding="utf-8")


def test_migration_unknown_argument_exits_2(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """An argument the command doesn't know is refused, and no file is written."""
    schema, out = tmp_path / "s.json", tmp_path / "m.py"
    schema.write_text("{}")
    assert main(["migration", str(schema), str(schema), str(out), "--check"]) == 2
    assert capsys.readouterr().out == ""
    assert not out.exists()


def branched(extra: dict) -> dict:
    """Build a schema whose `oneOf` branches fix both `a` and `b`, the first with `extra`."""
    both = ["a", "b"]
    first = {"required": both, "properties": {"a": {"const": "x"}, "b": {"const": "cat"}, **extra}}
    second = {"required": both, "properties": {"a": {"const": "y"}, "b": {"const": "dog"}}}
    return {"oneOf": [first, second]}


def test_diff_discriminator_option(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """`--discriminator` names the property branches are labelled by, before or after the paths."""
    old, new = tmp_path / "old.json", tmp_path / "new.json"
    old.write_text(json.dumps(branched({})))
    new.write_text(json.dumps(branched({"c": {}})))
    assert main(["diff", str(old), str(new)]) == 1
    assert "warning  /oneOf:x/c" in capsys.readouterr().out
    assert main(["diff", "--discriminator", "b", str(old), str(new)]) == 1
    assert "warning  /oneOf:cat/c" in capsys.readouterr().out


def test_migration_dispatch_options(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """`--discriminator` reaches the file, and the counts show dispatch steps."""
    old, new, out = tmp_path / "old.json", tmp_path / "new.json", tmp_path / "m.py"
    old.write_text(json.dumps(branched({"c": {}})))
    new.write_text(json.dumps(branched({})))
    assert main(["migration", str(old), str(new), str(out), "--discriminator", "b"]) == 0
    assert "1 when, 0 when_type, 0 todo" in capsys.readouterr().out
    assert "'cat'," in out.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "args",
    [
        ["diff", "a.json", "b.json", "--validate"],
        ["diff", "a.json", "b.json", "--discriminator"],
        ["diff", "a.json", "b.json", "--match-branches"],
        ["migration", "a.json", "b.json", "m.py", "--match-branches"],
        ["migration", "a.json", "b.json", "m.py", "--discriminator"],
    ],
)
def test_bad_options_exit_2(capsys: pytest.CaptureFixture, args: list) -> None:
    """An option the command doesn't take, or one without its value, is refused."""
    assert main(args) == 2
    assert capsys.readouterr().out == ""
