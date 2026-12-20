#!/usr/bin/env python3
"""List the tests and readers outside the paths a proposed kanban card will own.

Run it before the card is created, so the proposer can own those files from the start.
It only reads files inside the repository; see ``hermes_cli/kanban_scope_hints.py``.

Prints one line per file (``path``, a tab, every rule that matched; files containing a
--key value first), then one ``# rule N (...): count`` line per rule, rules 1 to 10. Rule 7 lists each call of a
function named by ``--symbol NAME`` (repeatable): the plain name ``NAME(...)`` or an attribute that
ends in NAME (``x.NAME(...)``), one row per call with the file, the symbol and the line; no name is
resolved. With no symbol its count is 0. Rule 8 (dormant list) lists each owned file named by PATH or
``--owned`` that is on ``tests/fork_dormant_skips.txt`` (a ``test_*.py`` file under ``tests/``), is a key of
``tests/fork_freeze/dormant_modules.json`` or is a key of a ``.json`` file in the folder
``tests/fork_freeze/dormant_modules.d`` (each read as one JSON object; other names, such as README.md, are
ignored), one row naming each list that matched; a folder, and ``.``, gives no row, and the file need not exist.
A list or folder that is missing has no entries; a list, or a file of the folder, that cannot be read or parsed
(or is a link) is named in an ``unreadable`` line, the folder as ``tests/fork_freeze/dormant_modules.d``. Rule 9 (line ceiling) gives, for each owned file named by PATH or
``--owned`` that is a key of ``tests/fork_freeze/line_ratchet.json``, one row with its ceiling, its lines and the
headroom (ceiling minus lines); a folder, and ``.``, gives no row, and a ratchet or key file that cannot be read is named in an ``unreadable`` line.
Rule 10 (check lanes) gives, for each existing regular ``test_*.py`` file below ``tests/`` that is owned (a file in an owned folder
included) or listed by another rule, one row of its own after the file's other rows, naming the lanes that select the file, in this order:
``Linux test slices`` (default slice discovery: not on ``tests/fork_dormant_skips.txt``, no ``integration``, ``e2e`` or ``docker`` folder on
its path), ``macOS-only lane`` and ``Windows-only lane`` (the files ``scripts/ci/list_os_marked_tests.py`` selects for the two OS
markers). A file with no lane has no row. The labels describe file selection, not the tests that run. A skip list that cannot be read
gives no rule 10 rows and is named in an ``unreadable`` line; a tree with a link or special file named ``test_*.py``, or a missing
helper, leaves out the two OS labels.

An owned folder owns every file in it, for every rule; ``--owned .`` owns the whole
repository (no hints, all counts zero). There is no file size limit. A file with a NUL byte
in its first 8 KiB is binary and is not searched. A text file that cannot be read whole (an
OS error, or bytes that are not UTF-8) is named in one ``unreadable<TAB>path`` line, after
the hints, and counted in a final ``# unreadable: N`` line. So is a folder that cannot be
listed, named with a trailing ``/`` (``unreadable<TAB>path/``); its files are not searched,
and an owned one adds no files to the owned inventory, so the counts of that part are
incomplete. Both lines appear only when there is such a path.

Exit 0 on success, 2 when an owned path or the root is refused (outside the repository,
or the root is not a folder), a symbol is not a plain Python name in NFKC form, or no owned path
is given.

Usage:
    python scripts/kanban_scope_hints.py [--root REPO] [--key KEY ...] PATH [PATH ...]
    python scripts/kanban_scope_hints.py [--root REPO] [--key KEY ...] [--symbol NAME ...] --owned PATH [--owned PATH ...]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.dont_write_bytecode = True  # the search writes nothing, not even interpreter cache files
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from hermes_cli.kanban_scope_hints import default_root, find_hints, format_report  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("paths", nargs="*", metavar="PATH", help="a path the card will own; a file named here is also checked against the dormant lists (rule 8) and the line ceilings (rule 9), and a test file named here or in a folder named here is checked for its check lanes (rule 10)")
    ap.add_argument("--owned", action="append", default=[], metavar="PATH", help="a path the card will own (repeatable); a file named here is also checked against the dormant lists (rule 8) and the line ceilings (rule 9), and a test file named here or in a folder named here is checked for its check lanes (rule 10)")
    ap.add_argument("--key", action="append", default=[], metavar="VALUE", help="a key the card will change (repeatable)")
    ap.add_argument("--symbol", action="append", default=[], metavar="NAME", help="a function whose callers to list (repeatable)")
    ap.add_argument("--root", default=None, help="repository root (default: the repository root of the current directory)")
    args = ap.parse_args(argv)
    owned = [*args.paths, *args.owned]
    if not owned:
        ap.error("give at least one owned path")
    try:
        report = find_hints(args.root or default_root(), owned, args.key, args.symbol)
    except ValueError as exc:
        print(f"kanban-scope-hints: {exc}", file=sys.stderr)
        return 2
    for line in format_report(report):
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
