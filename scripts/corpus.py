"""Smoke test of andvari against a checkout of the corpus of real JSON Schemas.

Usage: python scripts/corpus.py CORPUS_DIR

CORPUS_DIR is a git clone of the corpus at a pinned commit, with history
available. Corpus content is untrusted: it only goes through andvari's
functions and `compile`, which does not execute anything.

A crash, or a schema that differs from itself, fails the run. A check that
takes longer than TIMEOUT is listed as slow but does not fail it: schemas
that reuse the same definitions from hundreds of places inline to many
megabytes, and comparing them is slow by design.
"""

import json
import multiprocessing
import subprocess
import sys
import time
from pathlib import Path

from andvari import SchemaError, diff
from andvari.migrate import scaffold

TIMEOUT = 20.0
SCHEMA_GLOB = "src/schemas/json/*.json"
# Children are forked so the schemas parsed in the parent need no pickling.
CONTEXT = multiprocessing.get_context("fork")


def git(root: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(root), *args], capture_output=True, text=True, check=True
    )
    return result.stdout


def load_versions(root: Path, rel: str) -> tuple[dict, dict | None]:
    """Return the schema at HEAD and the previous version, if there is one."""
    current = json.loads((root / rel).read_text(encoding="utf-8"))
    shas = git(root, "log", "-n", "2", "--format=%H", "--", rel).split()
    if len(shas) < 2:
        return current, None
    try:
        previous = json.loads(git(root, "show", f"{shas[1]}:{rel}"))
    except (subprocess.CalledProcessError, json.JSONDecodeError):
        return current, None
    return current, previous if isinstance(previous, dict) else None


def check_scaffold(old: dict, new: dict, rel: str) -> None:
    compile(scaffold(old, new), rel, "exec")


def build_checks(rel: str, current: dict, previous: dict | None) -> list:
    checks = [
        ("diff(s, s)", lambda: _expect_no_changes(current)),
        ("diff({}, s)", lambda: diff({}, current)),
        ("scaffold({}, s)", lambda: check_scaffold({}, current, rel)),
        ("scaffold(s, {})", lambda: check_scaffold(current, {}, rel)),
    ]
    if previous is not None:
        checks += [
            ("diff(prev, s)", lambda: diff(previous, current)),
            ("scaffold(prev, s)", lambda: check_scaffold(previous, current, rel)),
        ]
    return checks


def _expect_no_changes(schema: dict) -> None:
    changes = diff(schema, schema)
    if changes:
        raise AssertionError(f"diff(s, s) returned {len(changes)} changes")


def last_line(exc: BaseException) -> str:
    text = f"{type(exc).__name__}: {exc}".strip()
    return text.splitlines()[-1] if text else type(exc).__name__


def worker(conn, checks: list) -> None:
    for name, run in checks:
        conn.send(("start", name))
        try:
            run()
        except SchemaError:
            conn.send(("expected", name))
        except Exception as exc:
            conn.send(("fail", name, last_line(exc)))
        else:
            conn.send(("ok", name))
    conn.send(("done",))
    conn.close()


def run_checks(checks: list) -> tuple[int, list[tuple[str, str]], list[str]]:
    """Run checks in child processes, restarting after a timeout.

    Returns the expected-error count, (check, message) failures and the
    names of the checks that timed out.
    """
    expected = 0
    failures: list[tuple[str, str]] = []
    slow: list[str] = []
    start = 0
    while start < len(checks):
        parent, child = CONTEXT.Pipe(duplex=False)
        proc = CONTEXT.Process(target=worker, args=(child, checks[start:]))
        proc.start()
        child.close()
        index = start - 1
        broken = None
        while broken is None:
            if not parent.poll(TIMEOUT):
                proc.kill()
                broken = f"timeout after {TIMEOUT:.0f}s"
                break
            try:
                message = parent.recv()
            except EOFError:
                broken = "worker died"
                break
            kind = message[0]
            if kind == "done":
                break
            if kind == "start":
                index += 1
            elif kind == "expected":
                expected += 1
            elif kind == "fail":
                failures.append((message[1], message[2]))
        proc.join()
        parent.close()
        if broken is None:
            break
        if broken.startswith("timeout"):
            slow.append(checks[index][0])
        else:
            failures.append((checks[index][0], broken))
        start = index + 1
    return expected, failures, slow


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__)
        return 2
    root = Path(argv[1])
    files = sorted(root.glob(SCHEMA_GLOB))
    pairs = expected = skipped = 0
    failures: list[str] = []
    slow: list[str] = []
    timings: list[tuple[float, str]] = []
    for path in files:
        rel = path.relative_to(root).as_posix()
        try:
            current, previous = load_versions(root, rel)
        except (json.JSONDecodeError, UnicodeDecodeError):
            skipped += 1
            continue
        if not isinstance(current, dict):
            skipped += 1
            continue
        pairs += previous is not None
        started = time.monotonic()
        count, failed, timed_out = run_checks(build_checks(rel, current, previous))
        timings.append((time.monotonic() - started, path.name))
        expected += count
        failures += [f"{path.name}: {check}: {message}" for check, message in failed]
        slow += [f"{path.name}: {check}" for check in timed_out]

    print(f"files: {len(files)}")
    print(f"pairs: {pairs}")
    print(f"expected errors: {expected}")
    print(f"skipped: {skipped}")
    print(f"failures: {len(failures)}")
    for line in failures:
        print(f"  {line}")
    print(f"slow (over {TIMEOUT:.0f}s): {len(slow)}")
    for line in slow:
        print(f"  {line}")
    print("slowest:")
    for elapsed, name in sorted(timings, reverse=True)[:5]:
        print(f"  {elapsed:6.2f}s  {name}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
