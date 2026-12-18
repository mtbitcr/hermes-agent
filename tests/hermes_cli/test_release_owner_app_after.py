"""Card 12: the hourly page check once after a released owner app part, and its one owner line.

``release_owner_app_after.check_pages`` runs the hourly page check script of the root home once,
through the hourly watch's runner and line filter (``owner_write_watch._run_page_check``), under
one absolute deadline of 600 seconds, and returns the owner's one line. ``hermes release run``
sends that line with ``_tell_owner`` (``release_cmd._check_pages``) once its own pause is lifted
and the outcome printed, and before the journeys start. The real page check never runs here: each
script is a small shell file in a temporary root home, or the launch is a fake. F1 to F8 are the
closed failure list of the card's facts.
"""

from __future__ import annotations

import contextlib
import fcntl
import inspect
import os
import signal
import sqlite3
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import psutil
import pytest

from agent import estop
from hermes_cli import owner_write_watch, release_cmd, release_owner_app_after, release_owner_app_page_check
from hermes_cli import release_ledger as ledger
from tests.hermes_cli.test_release_owner_app_run import (  # noqa: F401  (fixtures of the run)
    APP_MOVES, APP_STEPS, EXIT, OWNER_LINES, PLATFORM_STEPS, RELEASED, STAYS_PAUSED, App, PlatformHost,
    _accepted_parts, _app_run, _batch, _default_sigint, _result, delivered, journeys, root, sent, waits,
)
from tests.hermes_cli.test_release_run import BEFORE_PAUSE, NEW, OWNER, PREV, _run, _sentinel

_REPO = Path(__file__).resolve().parents[2]
REAL_CHECK_PAGES = release_cmd._check_pages  # taken at import, before any test stands in for it
REAL_TELL_OWNER = release_cmd._tell_owner

PASSED = "Page check after release {}: every owner page passed at 1280 and 375 pixels."
NOT_PASSED = "Page check after release {} did not pass: {}"
NO_PAGE = "Page check after release {} did not pass, and it named no page."
NOT_FINISHED = "Page check after release {} could not finish: {}."
MISSING = "the hourly page check script is missing"
NOT_STARTED = "the script could not start"
TOO_LONG = "it did not finish in 10 minutes"
ERROR = "an error of type {}"
LINE = "The page check of release {} gave this line."  # the line of a stand-in check

SECRET = "/root/.hermes/secrets/page-check/owner-token"
FAILS = [f"FAIL page {number} at 375: overflow" for number in range(1, 26)]
SUMMARY = "page check failed: 25 failure(s)"
LONGEST = "FAIL " + "x" * 195  # 200 characters: the longest line the filter keeps
OTHER = [  # lines the filter never keeps
    "Checking 12 owner pages at 1280 and 375 pixels",
    "Error: page.goto: net::ERR_CONNECTION_REFUSED at https://owner:hunter2@app.example/login",
    f"    at {SECRET}:1:1",
    "token=ghp_0123456789abcdefghijklmnopqrstuvwx",
    "Traceback (most recent call last):",
    "FAIL Startseite bei 375: Überlauf ✓",
    "FAIL page 2 at 375: a NUL \x00 inside",
    b"FAIL page 3 at 375: not UTF-8 \xff\xfe",
    "FAIL /login at 375: a path",
    "FAIL " + "x" * 196,
    "FAIL page 4 at 375: a carriage return\r",
    " FAIL page 5 at 375: an indented line",
]
NEVER_SHOWN = [
    "Checking 12", "hunter2", "owner-token", "ghp_0123456789", "Traceback", "Startseite", "a NUL", "not UTF-8",
    "FAIL /login", "x" * 196, "carriage return", "indented line", "after the cut",
]
KINDS = pytest.mark.parametrize("kinds", [("app",), ("platform", "app")], ids=["app-only", "mixed"])
ENV_NAMES = ("PATH", "HOME", "LANG", "LC_ALL", "TMPDIR", "XDG_CACHE_HOME", "PLAYWRIGHT_BROWSERS_PATH")
CREDENTIALS = {
    "TELEGRAM_BOT_TOKEN": "123:telegram-secret", "ANTHROPIC_API_KEY": "sk-ant-secret", "GITHUB_TOKEN": "ghp_secret",
    "API_SERVER_KEY": "api-secret", "HERMES_RELEASE_TOKEN": "hermes-secret", "AWS_SECRET_ACCESS_KEY": "aws-secret",
}


def _allowed() -> dict[str, str]:
    """The child environment of the check: the allowlisted names that are set, values unchanged."""
    return {name: os.environ[name] for name in ENV_NAMES if name in os.environ}


def _output(*lines: str | bytes) -> bytes:
    """The lines as the script writes them, each ended by a newline."""
    return b"".join((line.encode() if isinstance(line, str) else line) + b"\n" for line in lines)


BIG = _output(*FAILS[:3], *OTHER, "y" * 20000, "FAIL page 99 at 1280: after the cut")


def _hourly(root: Path) -> Path:
    """The hourly page check script of the root home, where card 7 moves it."""
    return root / "scripts" / release_owner_app_page_check.HOURLY


def _script(root: Path, output: bytes = b"", status: int = 0, *, text: str | None = None, mode: int = 0o755) -> Path:
    """A stand-in for the hourly script, never the real page check: it writes ``output`` to its
    standard output and exits ``status``, or it is ``text``."""
    data = root / "page-check-output"
    data.write_bytes(output)
    script = _hourly(root)
    script.parent.mkdir(exist_ok=True)
    script.write_text(f"#!/bin/sh\ncat '{data}'\nexit {status}\n" if text is None else text)
    script.chmod(mode)
    return script


class Clock:
    """time.monotonic of the check and of its runner: 1000.0 for the first ``still`` reads, then
    ``step`` seconds on at each read; and time.sleep, which never waits and moves the time by what
    was slept (the lock's retries, the whole-tree runner's polls)."""

    def __init__(self, still: int, step: float = 0.0) -> None:
        self.reads, self.still, self.step, self.slept, self.sleeps = 0, still, step, 0.0, []

    def now(self) -> float:
        return 1000.0 + self.step * max(0, self.reads - self.still) + self.slept

    def monotonic(self) -> float:
        self.reads += 1
        return self.now()

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.slept = round(self.slept + seconds, 9)

    def install(self, monkeypatch: pytest.MonkeyPatch) -> Clock:
        for module in (release_owner_app_after, owner_write_watch):
            monkeypatch.setattr(module, "time", SimpleNamespace(monotonic=self.monotonic, sleep=self.sleep))
        return self


class Process:
    """A launched script with no pipe that runs ``runs_for`` seconds of ``clock``, then exits
    ``status``. Its pid is the one of ``owned``, a process the test started and owns, since the
    whole-tree stop kills by pid; the stop kills ``owned`` when the script was not reaped."""

    stdout = None
    returncode = None

    def __init__(self, runs_for: float, status: int, clock: Clock, owned: subprocess.Popen) -> None:
        self.runs_for, self.status, self.clock, self.owned = runs_for, status, clock, owned
        self.pid, self.start, self.polls, self.waits = owned.pid, clock.now(), [], []

    def poll(self):
        now = self.clock.now()
        self.polls.append(now)
        if self.returncode is None and now - self.start >= self.runs_for:
            self.returncode = self.status
        return self.returncode

    def wait(self, timeout=None):
        self.waits.append(timeout)
        if self.returncode is None:  # the stop ended the owned process: its status is the script's
            self.returncode = self.owned.wait(timeout)
        return self.returncode

    @property
    def killed(self) -> bool:
        return self.owned.poll() == -signal.SIGKILL


@contextlib.contextmanager
def _owned_process():
    """A real process the test owns, in its own session, for a fake Process's pid; killed at the end."""
    owned = subprocess.Popen(["sleep", "1000"], start_new_session=True)
    try:
        yield owned
    finally:
        if owned.poll() is None:
            owned.kill()
        owned.wait()


def _launches(monkeypatch: pytest.MonkeyPatch, launch) -> list[dict]:
    """Each launch of the runner, made by ``launch(argv, **options)``: its argv, options and process."""
    made: list[dict] = []

    def popen(argv, **options):
        made.append({"argv": argv, "options": options})
        made[-1]["process"] = launch(argv, **options)
        return made[-1]["process"]

    monkeypatch.setattr(owner_write_watch, "subprocess", SimpleNamespace(
        Popen=popen, PIPE=subprocess.PIPE, DEVNULL=subprocess.DEVNULL, TimeoutExpired=subprocess.TimeoutExpired,
    ))
    return made


def _raising(error: BaseException):
    def run(*args, **kwargs):
        raise error

    return run


def _record() -> list[str]:
    """Every row of the release record, as SQL text."""
    with contextlib.closing(sqlite3.connect(ledger.ledger_path())) as conn:
        return list(conn.iterdump())


def _released(monkeypatch, root, *kinds, host=None, **app) -> tuple[int, int, PlatformHost, App]:
    """test_release_owner_app_run's _app_run, with release_cmd's own _check_pages in place of App's
    fake: the check of this card runs in the release. Unless the test set a clock of its own, the
    check runs on the real clock: the supervisor holds the check's absolute deadline against the
    system's clock, which _run's test clock is not."""
    batch_id = _accepted_parts(*kinds)
    host = host or PlatformHost()
    stub = App(root.parent, host.note, **app).install(monkeypatch)
    monkeypatch.setattr(release_cmd, "_check_pages", REAL_CHECK_PAGES)
    real = SimpleNamespace(monotonic=time.monotonic, sleep=time.sleep)  # taken before _run's clock
    for module in (release_owner_app_after, owner_write_watch):
        if module.time is time:
            monkeypatch.setattr(module, "time", real)
    return batch_id, _run(monkeypatch, host), host, stub


def _journal(batch_id: int, kinds: tuple[str, ...], root: Path) -> list[str]:
    """The journal of a released batch whose owner app part the merged runner drove, as
    test_release_owner_app_run has it (52 a): the check adds nothing to it."""
    part = [*APP_STEPS[:4], *APP_MOVES, "app cleanup", "outcome released"]
    if "platform" not in kinds:
        return ["app label", "begin", *part]
    paused = f"pause 'release {batch_id}' at {root / 'ESTOP'}"
    return ["app label", *BEFORE_PAUSE, paused, *PLATFORM_STEPS, *part, "resume"]


def _stand_in(monkeypatch, calls: list) -> None:
    """The check of this card stood in for: each call is noted, and it gives LINE."""
    monkeypatch.setattr(
        release_owner_app_after, "check_pages", lambda batch_id: calls.append(batch_id) or LINE.format(batch_id)
    )


# --- point 12: each owner line, word for word, after one run ----------------------------------


@pytest.mark.parametrize(
    ("answer", "line"),
    [
        ((owner_write_watch.PASS, None), PASSED.format(7)),
        ((owner_write_watch.PASS, {"lines": [FAILS[0]], "not_kept": 4}), PASSED.format(7)),
        ((owner_write_watch.FAIL, {"lines": [FAILS[0], SUMMARY], "not_kept": 9}),
         NOT_PASSED.format(7, f"{FAILS[0]}; {SUMMARY}")),
        ((owner_write_watch.FAIL, {"lines": [LONGEST], "not_kept": 0}), NOT_PASSED.format(7, LONGEST)),
        ((owner_write_watch.FAIL, {"lines": [], "not_kept": 9}), NO_PAGE.format(7)),
        ((owner_write_watch.FAIL, {"lines": [], "not_kept": 0}), NO_PAGE.format(7)),
        ((owner_write_watch.FAIL, None), NOT_FINISHED.format(7, NOT_STARTED)),
        ((owner_write_watch.UNKNOWN, None), NOT_FINISHED.format(7, TOO_LONG)),
        ((owner_write_watch.UNKNOWN, {"lines": [FAILS[0]], "not_kept": 1}), NOT_FINISHED.format(7, TOO_LONG)),
    ],
    ids=[
        "a-pass", "a-pass-with-lines", "b-kept-lines", "b-longest-kept-line", "c-other-lines-only", "c-empty",
        "d-no-start", "d-past-the-deadline", "d-past-the-deadline-with-lines",
    ],
)
def test_each_answer_of_the_one_run_gives_its_one_owner_line(root, monkeypatch, capsys, answer, line):
    """Point 12 a to d: the runner's answer gives the line; the count of the other lines never shows."""
    _script(root)
    runs = []
    monkeypatch.setattr(
        owner_write_watch, "_run_page_check", lambda path, deadline, **keywords: runs.append(path) or answer
    )

    assert release_owner_app_after.check_pages(7) == line
    assert runs == [str(_hourly(root))]
    assert capsys.readouterr() == ("", "")


def test_the_one_run_has_one_absolute_deadline_600_seconds_after_the_check_began(root, monkeypatch):
    """Points 7 and 10: one run, its deadline taken once before the launch, a plain number, so the
    hourly watch's retry floor never applies (one try only)."""
    _script(root)
    Clock(still=10**6).install(monkeypatch)
    runs = []

    def run(path, deadline, **keywords):
        runs.append((path, deadline, keywords))
        return owner_write_watch.FAIL, {"lines": [], "not_kept": 0}

    monkeypatch.setattr(owner_write_watch, "_run_page_check", run)

    assert release_owner_app_after.check_pages(7) == NO_PAGE.format(7)
    assert [(path, deadline, {k: v for k, v in keywords.items() if k != "hold_fd"}) for path, deadline, keywords in runs] == [
        (str(_hourly(root)), 1600.0, {"env": _allowed(), "whole_tree": True})]
    assert type(runs[0][1]) is float and type(runs[0][2]["hold_fd"]) is int  # the journeys run lock, for the supervisor


@pytest.mark.parametrize("home", ["root", "profile", "profile-elsewhere"])
def test_the_check_runs_the_hourly_script_of_the_root_home_where_card_7_moves_it(root, tmp_path, monkeypatch, home):
    """Point 5: the script of the root home, the one release_owner_app_page_check.move puts in
    place, also when the release runs with a profile's home; never a profile's own scripts."""
    top = tmp_path / "elsewhere" if home == "profile-elsewhere" else root
    if home != "root":
        profile = top / "profiles" / "coder"
        (profile / "scripts").mkdir(parents=True)
        (profile / "scripts" / release_owner_app_page_check.HOURLY).write_text("#!/bin/sh\nexit 1\n")
        monkeypatch.setenv("HERMES_HOME", str(profile))
    script = _script(top)
    runs = []
    monkeypatch.setattr(
        owner_write_watch, "_run_page_check",
        lambda path, deadline, **keywords: runs.append(path) or (owner_write_watch.PASS, None),
    )

    assert release_owner_app_after.check_pages(7) == PASSED.format(7)
    moved = release_owner_app_page_check._scripts(None) / release_owner_app_page_check.HOURLY
    assert runs == [str(script)] == [str(moved)]


@pytest.mark.linux_only
@pytest.mark.parametrize(
    "output", [b"", _output("Checked 12 pages"), _output(*FAILS[:2])], ids=["no-output", "other-lines", "fail-lines"]
)
def test_a_script_that_exits_0_gives_the_pass_line(root, capfd, output):
    """Point 12 a: exit 0 is a pass, whatever the script wrote, as in the hourly watch."""
    _script(root, output, 0)

    assert release_owner_app_after.check_pages(7) == PASSED.format(7)
    assert capfd.readouterr() == ("", "")


def test_the_module_has_one_public_function_and_loads_with_the_release_command():
    """Point 10: one public function; release_cmd imports the module, so it is never dormant."""
    module = release_owner_app_after
    public = [
        name for name, value in vars(module).items()
        if inspect.isfunction(value) and value.__module__ == module.__name__ and not name.startswith("_")
    ]
    assert public == ["check_pages"] and module.__all__ == ("check_pages",)
    assert release_cmd.release_owner_app_after is module


# --- the closed failure list, F1 to F8 (F7 is the send, below) -----------------------------------


@pytest.mark.parametrize("place", ["no-scripts-folder", "no-script", "a-folder", "a-broken-link", "a-nul-in-the-root"])
def test_f1_a_missing_script_gives_its_line_and_launches_nothing(root, monkeypatch, capsys, place):
    """F1: point 12 (d) with the missing reason; a folder or a broken link in its place is missing too."""
    script = _hourly(root)
    if place != "no-scripts-folder":
        script.parent.mkdir()
    if place == "a-folder":
        script.mkdir()
    elif place == "a-broken-link":
        script.symlink_to(root / "nothing-here")
    elif place == "a-nul-in-the-root":
        _script(root)
        monkeypatch.setattr(release_owner_app_after, "get_default_hermes_root", lambda: Path(f"{root}\0"))
    made = _launches(monkeypatch, subprocess.Popen)

    assert release_owner_app_after.check_pages(7) == NOT_FINISHED.format(7, MISSING)
    assert made == [] and capsys.readouterr() == ("", "")


@pytest.mark.linux_only
@pytest.mark.parametrize(
    ("text", "mode"),
    [
        (None, 0o644),  # no execute bit: refused to root too
        ("cat /dev/null\nexit 0\n", 0o755),  # no interpreter line
        ("", 0o755),
        ("#!/nonexistent/interpreter\nexit 0\n", 0o755),
    ],
    ids=["no-execute-bit", "no-interpreter-line", "empty-file", "missing-interpreter"],
)
def test_f2_a_script_that_cannot_start_gives_its_line(root, capfd, text, mode):
    """F2: the launch raises OSError; point 12 (d) with the reason that it could not start."""
    _script(root, _output(FAILS[0]), 1, text=text, mode=mode)

    assert release_owner_app_after.check_pages(7) == NOT_FINISHED.format(7, NOT_STARTED)
    assert capfd.readouterr() == ("", "")


def test_f2_a_launch_error_never_shows_its_text(root, monkeypatch, capsys):
    _script(root)
    made = _launches(monkeypatch, _raising(PermissionError(13, "Permission denied", SECRET)))

    line = release_owner_app_after.check_pages(7)

    assert line == NOT_FINISHED.format(7, NOT_STARTED)
    # One run: the runner's own launch with a pipe, then without one, as in the hourly watch.
    assert [launch["options"]["stdout"] for launch in made] == [subprocess.PIPE, subprocess.DEVNULL]
    assert {(*launch["argv"][:5], *launch["argv"][7:]) for launch in made} == {
        (sys.executable, "-I", "-S", "-c", owner_write_watch._PAGE_CHECK_SUPERVISOR, str(_hourly(root)), *_allowed())}
    assert SECRET not in line and capsys.readouterr() == ("", "")


def _clock_moves_when_read(monkeypatch, start: float, moves: dict) -> list:
    """time.monotonic of the check and of its runner: ``start``, then the value of ``moves`` (the runner's read size:
    64 for the supervisor's status pipe, 65536 for the script's output) as soon as the runner has read a chunk of that
    size whose start is the key's text. The reads themselves are real. The check and its runner see these values moved
    by a whole number of seconds onto the system's clock, so that ``start`` is about now there: the supervisor holds
    the check's absolute deadline against that clock."""
    now = [start]
    shift = round(time.monotonic() - start)  # whole seconds: the sums stay exact (1600.0 is still the deadline)

    def read(fd, size):
        chunk = os.read(fd, size)
        for (moved_by, text), to in moves.items():
            if size == moved_by and chunk.startswith(text):
                now[0] = to
        return chunk

    monkeypatch.setattr(owner_write_watch, "os", SimpleNamespace(**{**vars(os), "read": read}))
    for module in (release_owner_app_after, owner_write_watch):
        monkeypatch.setattr(module, "time", SimpleNamespace(monotonic=lambda: now[0] + shift, sleep=time.sleep))
    return now


@pytest.mark.linux_only
@pytest.mark.parametrize(
    ("read_at", "line"),
    [(1601.0, NOT_FINISHED.format(7, TOO_LONG)), (1600.0, NOT_FINISHED.format(7, TOO_LONG)), (1599.5, PASSED.format(7))],
    ids=["past-600-seconds", "at-600-seconds", "before-600-seconds"],
)
def test_f3_the_one_run_is_stopped_at_its_600_second_deadline(root, monkeypatch, capsys, read_at, line):
    """F3 and finding C: the script's exit 0 counts only when the clock is still before the deadline right after its
    status was read; read at or past 600 seconds, it is the ten-minute line. One launch, no retry, and the end of the
    tree is confirmed either way (the supervisor exited 0)."""
    _script(root)
    _clock_moves_when_read(monkeypatch, 1000.0, {(64, b"S "): read_at})
    made = _launches(monkeypatch, subprocess.Popen)

    assert release_owner_app_after.check_pages(7) == line
    [launch] = made
    assert launch["argv"][7:] == [str(_hourly(root)), *_allowed()] and launch["options"]["stdin"] == subprocess.PIPE
    assert (launch["options"]["env"], launch["options"]["start_new_session"]) == (_allowed(), True)
    assert launch["process"].returncode == 0 and _free(root)
    assert capsys.readouterr() == ("", "")


@pytest.mark.linux_only
@pytest.mark.parametrize("launch", ["early-end-of-output", "no-pipe-fallback"])
def test_finding_c_a_status_first_read_after_the_cutoff_is_unknown_and_the_end_is_still_confirmed(
    root, tmp_path, monkeypatch, capsys, launch
):
    """Finding C: after an early end of the script's standard output, and on the no-pipe fallback, an exit 0 whose
    status is first read past the deadline gives the ten-minute line; the supervisor still confirms the tree's end."""
    _script(root, text="#!/bin/sh\necho 'FAIL home 390 no_overflow'\nexec >&-\nsleep 0.3\nexit 0\n")
    _clock_moves_when_read(monkeypatch, 1000.0, {(64, b"S "): 1600.5})
    real = subprocess.Popen

    def popen(argv, **options):
        if launch == "no-pipe-fallback" and options["stdout"] == subprocess.PIPE:
            raise OSError(24, "Too many open files")
        return real(argv, **options)

    made = _launches(monkeypatch, popen)

    assert release_owner_app_after.check_pages(7) == NOT_FINISHED.format(7, TOO_LONG)
    assert made[-1]["options"]["stdout"] == (subprocess.PIPE if launch == "early-end-of-output" else subprocess.DEVNULL)
    assert made[-1]["process"].returncode == 0 and _free(root)
    assert release_owner_app_after._LOCKS_KEPT_TO_THE_END == [] and capsys.readouterr() == ("", "")


@pytest.mark.linux_only
def test_f3_a_real_script_still_running_at_the_deadline_is_killed(root, tmp_path, monkeypatch, capfd):
    """F3 with a real script: the clock passes the deadline while it runs (once its FAIL line was read), so the
    supervisor kills it and confirms the end; the FAIL line it wrote first is not shown."""
    pid_file = tmp_path / "pid"
    _script(root, text=f"#!/bin/sh\necho $$ > '{pid_file}'\necho '{FAILS[0]}'\nexec sleep 1000\n")
    _clock_moves_when_read(monkeypatch, 1000.0, {(65536, b"FAIL"): 1700.0})
    made = _launches(monkeypatch, subprocess.Popen)

    assert release_owner_app_after.check_pages(7) == NOT_FINISHED.format(7, TOO_LONG)
    [launch] = made
    assert launch["process"].returncode == 0 and not _running_pid(int(pid_file.read_text()))
    assert capfd.readouterr() == ("", "")


@pytest.mark.parametrize("late", [600.0, 601.0], ids=["zero-seconds-left", "past-the-deadline"])
def test_f3_no_time_left_before_the_launch_launches_nothing(root, monkeypatch, late):
    _script(root)
    Clock(still=1, step=late).install(monkeypatch)
    made = _launches(monkeypatch, subprocess.Popen)

    assert release_owner_app_after.check_pages(7) == NOT_FINISHED.format(7, TOO_LONG)
    assert made == []


@pytest.mark.linux_only
@pytest.mark.parametrize(
    ("lines", "kept"),
    [
        ([*FAILS, SUMMARY], FAILS[:20]),
        (FAILS[:20], FAILS[:20]),
        ([FAILS[0]], [FAILS[0]]),
        ([*FAILS[:3], "page check failed: 3 failure(s)"], [*FAILS[:3], "page check failed: 3 failure(s)"]),
        ([OTHER[0], FAILS[0], *OTHER[1:], FAILS[1]], FAILS[:2]),
        ([LONGEST], [LONGEST]),
    ],
    ids=["25-lines", "20-lines", "one-line", "with-the-summary", "among-other-lines", "200-characters"],
)
def test_f4_a_failed_run_names_its_kept_lines_only_at_most_20(root, capfd, lines, kept):
    """F4: exit not 0 with FAIL lines; point 12 (b) with the kept lines joined by '; '."""
    _script(root, _output(*lines), 1)

    assert release_owner_app_after.check_pages(7) == NOT_PASSED.format(7, "; ".join(kept))
    assert capfd.readouterr() == ("", "")


@pytest.mark.linux_only
def test_the_longest_line_fits_one_telegram_message(root, capfd):
    """Point 6: one message. Twenty kept lines of 200 characters, the most the filter keeps, give a
    line within Telegram's 4096 characters."""
    longest = [f"FAIL {number:03d} " + "x" * 191 for number in range(25)]
    assert {len(text) for text in longest} == {200}
    _script(root, _output(*longest), 1)

    line = release_owner_app_after.check_pages(999_999_999)

    assert line == NOT_PASSED.format(999_999_999, "; ".join(longest[:20])) and len(line) <= 4096
    assert capfd.readouterr() == ("", "")


@pytest.mark.linux_only
@pytest.mark.parametrize(
    ("output", "status", "text"),
    [
        (b"", 1, None),
        (_output(*OTHER), 1, None),
        (_output(*OTHER), 255, None),
        (b"", 1, f"#!/bin/sh\necho '{FAILS[0]}' >&2\nexit 1\n"),
        (b"", 1, "#!/bin/sh\nkill -9 $$\n"),
    ],
    ids=["empty-output", "other-lines-only", "status-255", "stderr-only", "killed-by-a-signal"],
)
def test_f5_a_failed_run_with_no_kept_line_names_no_page(root, capfd, output, status, text):
    """F5: exit not 0 (a negative status too, from a signal) with no kept line; point 12 (c)."""
    _script(root, output, status, text=text)

    assert release_owner_app_after.check_pages(7) == NO_PAGE.format(7)
    assert capfd.readouterr() == ("", "")


@pytest.mark.linux_only
def test_f6_only_kept_lines_reach_the_owner_and_no_text_of_the_script_reaches_the_log(root, capfd):
    """F6: output past 16000 bytes and other lines, on both streams; the line shows the kept lines only."""
    assert len(BIG) > owner_write_watch.PAGE_CHECK_OUTPUT_BYTES
    data = root / "page-check-output"
    _script(root, BIG, text=f"#!/bin/sh\ncat '{data}'\ncat '{data}' >&2\nexit 1\n")

    line = release_owner_app_after.check_pages(7)

    assert line == NOT_PASSED.format(7, "; ".join(FAILS[:3]))
    assert not [text for text in NEVER_SHOWN if text in line]
    assert capfd.readouterr() == ("", "")


@pytest.mark.linux_only
def test_f6_kept_lines_past_16000_bytes_are_never_read(root, capfd):
    _script(root, _output("y" * 16000, *FAILS[:2]), 1)

    assert release_owner_app_after.check_pages(7) == NO_PAGE.format(7)
    assert capfd.readouterr() == ("", "")


class Überlauf(Exception):
    pass


@pytest.mark.parametrize(
    ("where", "error"),
    [
        ("run", RuntimeError(SECRET)),
        ("run", OSError(5, SECRET)),
        ("run", ValueError(f"\x00{SECRET}")),
        ("run", Überlauf(SECRET)),
        ("root", KeyError(SECRET)),
        ("is_file", PermissionError(13, "Permission denied", SECRET)),
    ],
    ids=["runtime-error", "os-error", "nul-in-the-text", "multibyte-type", "root-unknown", "script-unreadable"],
)
def test_f8_an_exception_inside_the_check_gives_its_type_only(root, monkeypatch, capsys, where, error):
    """F8 and point 11: point 12 (d) with the exception's type, never its text."""
    _script(root)
    if where == "run":
        monkeypatch.setattr(owner_write_watch, "_run_page_check", _raising(error))
    elif where == "root":
        monkeypatch.setattr(release_owner_app_after, "get_default_hermes_root", _raising(error))
    else:
        monkeypatch.setattr(Path, "is_file", _raising(error))

    line = release_owner_app_after.check_pages(7)

    assert line == NOT_FINISHED.format(7, ERROR.format(type(error).__name__))
    assert SECRET not in line and capsys.readouterr() == ("", "")


@pytest.mark.linux_only
def test_a_read_of_the_output_that_raises_leaves_the_exit_status_to_decide(root, monkeypatch, capfd):
    """A read that raises: the runner keeps no line, and exit 0 is still a pass."""
    _script(root, _output(*OTHER), 0)

    def read(fd, size):  # the script's output only (65536 at a time); the supervisor's status pipe is read as ever
        if size == 65536:
            raise OSError(5, SECRET)
        return os.read(fd, size)

    monkeypatch.setattr(owner_write_watch, "os", SimpleNamespace(**{**vars(os), "read": read}))

    assert release_owner_app_after.check_pages(7) == PASSED.format(7)
    assert capfd.readouterr() == ("", "")


_AUDIT: dict = {"hooked": False, "on": False, "events": []}


def _audit(event: str, args: tuple) -> None:
    if _AUDIT["on"]:
        _AUDIT["events"].append((event, args))


@pytest.mark.linux_only
def test_the_check_never_opens_the_scripts_access_files_and_loads_no_module(root, capfd):
    """Point 8: the script reads its own access files; the check opens, lists and names none of
    them, gives the script nothing but its own path, and loads no module (Python's audit events of
    this process during the check)."""
    access = root / "secrets" / "page-check"
    access.mkdir(parents=True)
    (access / "owner-login").write_text("not a real secret\n")
    script = _script(root, _output(*FAILS[:2]), 1)
    if not _AUDIT["hooked"]:
        sys.addaudithook(_audit)  # a hook stays for the process: it notes only while on
        _AUDIT["hooked"] = True
    _AUDIT["events"].clear()
    _AUDIT["on"] = True
    try:
        line = release_owner_app_after.check_pages(7)
    finally:
        _AUDIT["on"] = False
    events = list(_AUDIT["events"])

    assert line == NOT_PASSED.format(7, "; ".join(FAILS[:2]))
    env = _allowed()
    [(executable, argv, cwd, popen_env)] = [args for event, args in events if event == "subprocess.Popen"]
    supervisor = [sys.executable, "-I", "-S", "-c", owner_write_watch._PAGE_CHECK_SUPERVISOR]
    assert (executable, argv[:5], argv[7:], cwd, popen_env) == (sys.executable, supervisor, [str(script), *env], None, env)
    assert set(env) <= set(release_owner_app_after._ENV_NAMES)
    opened = [args[0] for event, args in events if event == "open"]
    # Paths: the journeys run lock and the supervisor's no standard error; numbers: the pipes. The process table is
    # the supervisor's to read, never this process's.
    paths = [os.fsdecode(path) for path in opened if not isinstance(path, int)]
    assert paths == [str(root / "journeys" / "run.lock"), os.devnull]
    listed = [os.fsdecode(args[0]) for event, args in events if event in ("os.listdir", "os.scandir")]
    assert listed == []
    assert not [event for event, args in events if "secrets" in repr(args) or "page-check/" in repr(args)]
    assert not [args[0] for event, args in events if event == "import"]
    assert capfd.readouterr() == ("", "")


@pytest.mark.linux_only
def test_a_root_home_with_multibyte_characters_runs_its_script(root, tmp_path, monkeypatch, capfd):
    home = tmp_path / "hérmès ✓"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    _script(home, _output(*FAILS[:2]), 1)

    assert release_owner_app_after.check_pages(7) == NOT_PASSED.format(7, "; ".join(FAILS[:2]))
    assert capfd.readouterr() == ("", "")


# --- the check in hermes release run (points 11, 13 and 15) --------------------------------------


@pytest.mark.parametrize(
    "kinds",
    [("app",), ("app", "app"), ("platform", "app"), ("app", "platform", "app")],
    ids=["app-only", "two-app-changes", "mixed", "app-around-platform"],
)
def test_a_released_owner_app_part_runs_the_check_once_after_the_lifted_pause_and_before_the_journeys(
    root, monkeypatch, capsys, sent, journeys, kinds
):
    """Points 11 and 15: once, after the outcome is recorded, told, journaled and printed and the
    release's own pause lifted; its line goes to the owner; then the journeys start."""
    host, calls = PlatformHost(), []

    def check_pages(batch_id):
        calls.append({
            "batch": batch_id, "pause": _sentinel(), "state": _batch(batch_id)["state"], "sent": list(sent),
            "journeys": list(journeys), "journal": list(host.journal),
            "printed": capsys.readouterr().out.splitlines()[-1],
        })
        return LINE.format(batch_id)

    monkeypatch.setattr(release_owner_app_after, "check_pages", check_pages)
    batch_id, code, host, app = _released(monkeypatch, root, *kinds, host=host, result=None)

    assert code == 0
    assert calls == [{
        "batch": batch_id, "pause": None, "state": "released", "sent": [RELEASED.format(batch_id)],
        "journeys": [], "journal": host.journal, "printed": f"Batch {batch_id} was released.",
    }]
    assert ("resume" in host.journal) is ("platform" in kinds)
    assert sent == [RELEASED.format(batch_id), LINE.format(batch_id)]
    assert journeys == [1]
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize(
    ("kinds", "app", "unhealthy", "owner_pause", "outcome"),
    [
        pytest.param(("platform",), {}, set(), False, "released", id="platform-only"),
        pytest.param(("app",), {"result": _result("refused")}, set(), False, "refused", id="app-refused"),
        pytest.param(("app",), {"result": _result("released")}, set(), True, "refused", id="app-under-a-pause"),
        pytest.param(("app",), {"result": _result("restored")}, set(), False, "restored", id="app-restored"),
        pytest.param(("app",), {"result": _result("failed")}, set(), False, "failed", id="app-failed"),
        pytest.param(("app",), {"result": RuntimeError("lost")}, set(), False, "failed", id="app-runner-raises"),
        pytest.param(("platform", "app"), {"result": _result("refused")}, set(), False, "restored",
                     id="mixed-app-refused"),
        pytest.param(("platform", "app"), {"result": _result("restored")}, set(), False, "restored",
                     id="mixed-app-restored"),
        pytest.param(("platform", "app"), {"result": _result("failed")}, set(), False, "failed", id="mixed-app-failed"),
        pytest.param(("platform", "app"), {"result": _result("released")}, {NEW}, False, "restored",
                     id="mixed-platform-restored"),
        pytest.param(("platform", "app"), {"result": _result("released")}, {NEW, PREV}, False, "failed",
                     id="mixed-platform-failed"),
        pytest.param(("platform", "app"), {"result": _result("released")}, set(), True, "refused",
                     id="mixed-under-a-pause"),
    ],
)
def test_no_check_and_no_line_without_a_released_owner_app_part(
    root, monkeypatch, sent, journeys, kinds, app, unhealthy, owner_pause, outcome
):
    """Point 13: a platform-only batch, and an owner app part refused, restored or failed, run no
    check and send no line; the outcome and the exit status are those of today."""
    calls = []
    _stand_in(monkeypatch, calls)
    if owner_pause:
        estop.engage(OWNER)
    batch_id, code, host, stub = _released(monkeypatch, root, *kinds, host=PlatformHost(unhealthy=unhealthy), **app)

    assert (code, _batch(batch_id)["outcome"]) == (EXIT[outcome], outcome)
    assert calls == [] and stub.page_checks == []
    paused = STAYS_PAUSED if outcome == "failed" and "platform" in kinds else ""
    assert sent == [OWNER_LINES[outcome].format(batch_id) + paused]
    assert journeys == ([1] if outcome == "released" else [])


def test_a_release_that_could_not_lift_its_own_pause_runs_no_check(root, monkeypatch, sent, journeys):
    """Point 11: the check comes only after the release lifted its own pause; a removal that fails
    returns 1 before it, as before."""
    calls = []
    _stand_in(monkeypatch, calls)
    monkeypatch.setattr(estop, "disengage", lambda: None)  # the release's own pause stays in place
    batch_id, code, host, app = _released(monkeypatch, root, "platform", "app", result=None)

    assert (code, _batch(batch_id)["outcome"], calls, journeys) == (1, "released", [], [])
    assert sent == [RELEASED.format(batch_id)]


@KINDS
@pytest.mark.parametrize(
    "check",
    [
        "without",
        pytest.param("passes", marks=pytest.mark.linux_only),
        pytest.param("fails", marks=pytest.mark.linux_only),
        "missing",
        "raises",
    ],
)
def test_the_outcome_the_exit_the_record_and_the_pause_are_the_same_with_and_without_the_check(
    root, monkeypatch, sent, journeys, kinds, check
):
    """Points 11 and 15: whatever the check gives, the release ends as it does without it, and the
    check changes neither the record nor the pause."""
    seen = []
    if check == "without":
        batch_id, code, host, app = _app_run(monkeypatch, root, *kinds, result=None)
    else:
        if check == "passes":
            _script(root, _output(*OTHER), 0)
        elif check == "fails":
            _script(root, _output(*FAILS[:2], *OTHER), 1)
        elif check == "raises":
            _script(root)
            monkeypatch.setattr(owner_write_watch, "_run_page_check", _raising(RuntimeError(SECRET)))
        real = release_owner_app_after.check_pages

        def check_pages(batch_id):
            before = (_record(), _sentinel(), estop.get_state())
            line = real(batch_id)
            seen.append((before, (_record(), _sentinel(), estop.get_state())))
            return line

        monkeypatch.setattr(release_owner_app_after, "check_pages", check_pages)
        batch_id, code, host, app = _released(monkeypatch, root, *kinds, result=None)

    assert code == 0
    batch = _batch(batch_id)
    assert (batch["state"], batch["outcome"], _sentinel()) == ("released", "released", None)
    assert host.journal == _journal(batch_id, kinds, root)
    assert journeys == [1]
    if check == "without":
        assert sent == [RELEASED.format(batch_id)] and app.page_checks == [batch_id]
    else:
        line = {
            "passes": PASSED.format(batch_id), "fails": NOT_PASSED.format(batch_id, "; ".join(FAILS[:2])),
            "missing": NOT_FINISHED.format(batch_id, MISSING),
            "raises": NOT_FINISHED.format(batch_id, ERROR.format("RuntimeError")),
        }[check]
        [(before, after)] = seen
        assert before == after and before[1:] == (None, None)
        assert sent == [RELEASED.format(batch_id), line] and app.page_checks == []


def _no_start(root, monkeypatch):
    _script(root, _output(FAILS[0]), 1, mode=0o644)


def _past_the_deadline(root, monkeypatch):
    _script(root, text=f"#!/bin/sh\necho '{FAILS[0]}'\nexec sleep 1000\n")
    _clock_moves_when_read(monkeypatch, 1000.0, {(65536, b"FAIL"): 1700.0})


def _raises_inside(root, monkeypatch):
    _script(root)
    monkeypatch.setattr(owner_write_watch, "_run_page_check", _raising(RuntimeError(SECRET)))


ROWS = {
    "F1": (lambda root, monkeypatch: None, lambda batch_id: NOT_FINISHED.format(batch_id, MISSING)),
    "F2": (_no_start, lambda batch_id: NOT_FINISHED.format(batch_id, NOT_STARTED)),
    "F3": (_past_the_deadline, lambda batch_id: NOT_FINISHED.format(batch_id, TOO_LONG)),
    "F4": (lambda root, monkeypatch: _script(root, _output(*FAILS, SUMMARY, *OTHER), 1),
           lambda batch_id: NOT_PASSED.format(batch_id, "; ".join(FAILS[:20]))),
    "F5": (lambda root, monkeypatch: _script(root, _output(*OTHER), 1), lambda batch_id: NO_PAGE.format(batch_id)),
    "F6": (lambda root, monkeypatch: _script(root, BIG, 1),
           lambda batch_id: NOT_PASSED.format(batch_id, "; ".join(FAILS[:3]))),
    "F8": (_raises_inside, lambda batch_id: NOT_FINISHED.format(batch_id, ERROR.format("RuntimeError"))),
}


@pytest.mark.live_system_guard_bypass  # the whole-tree stop signals the script's own new group
@pytest.mark.linux_only
@KINDS
@pytest.mark.parametrize("row", list(ROWS))
def test_each_failure_of_the_check_leaves_the_release_released_with_its_one_line(
    root, monkeypatch, capfd, sent, journeys, kinds, row
):
    """F1 to F6 and F8 in the release: the outcome stays released with exit 0, the pause stays
    lifted, the journeys still start, and only the check's line goes out; nothing of the script
    reaches the log."""
    setup, line = ROWS[row]
    setup(root, monkeypatch)
    batch_id, code, host, app = _released(monkeypatch, root, *kinds, result=None)

    assert (code, _batch(batch_id)["outcome"], _sentinel(), journeys) == (0, "released", None, [1])
    assert host.journal == _journal(batch_id, kinds, root)
    assert sent == [RELEASED.format(batch_id), line(batch_id)]
    out, err = capfd.readouterr()
    assert out.endswith(f"Batch {batch_id} was released.\n")
    assert not [text for text in NEVER_SHOWN if text in out + err + "\n".join(sent)]


@pytest.mark.linux_only
@pytest.mark.parametrize(
    ("failure", "cause"),
    [
        (SimpleNamespace(returncode=1), "The owner was not told: the send exited with status 1."),
        (subprocess.TimeoutExpired(["hermes", "send"], 60), "The owner was not told: the send timed out after 60 seconds."),
        (OSError(5, SECRET), "The owner was not told: the send could not start (OSError)."),
        (KeyboardInterrupt(), "The owner was not told: the send was interrupted."),
    ],
    ids=["exit-status", "timeout", "no-start", "interrupted"],
)
def test_f7_a_failed_send_of_the_line_prints_its_existing_cause_only(
    root, monkeypatch, capfd, journeys, failure, cause
):
    """F7: the real _tell_owner, its send stood in for: the release's own line goes out, the check's
    line fails; only the existing cause is printed, and the outcome and the exit stay."""
    _script(root, _output(*FAILS[:2], *OTHER), 1)
    monkeypatch.setattr(release_cmd, "_tell_owner", REAL_TELL_OWNER)
    sends, real_run = [], subprocess.run

    def run(argv, *args, **options):
        if argv[1:4] != ["-m", "hermes_cli.main", "send"]:
            return real_run(argv, *args, **options)
        sends.append(options["input"])
        if not options["input"].startswith("Page check after release"):
            return SimpleNamespace(returncode=0)
        if isinstance(failure, BaseException):
            raise failure
        return failure

    monkeypatch.setattr(subprocess, "run", run)
    batch_id, code, host, app = _released(monkeypatch, root, "app", result=None)

    assert (code, _batch(batch_id)["outcome"], _sentinel(), journeys) == (0, "released", None, [1])
    assert sends == [RELEASED.format(batch_id), NOT_PASSED.format(batch_id, "; ".join(FAILS[:2]))]
    out, err = capfd.readouterr()
    printed = out.splitlines()
    released = f"Batch {batch_id} was released."
    assert printed[printed.index(released):] == [released, cause]
    assert "Page check" not in out + err and SECRET not in out + err


# --- K6 (card 9, point 43): no import after the first unit stop or container move --------------


@pytest.mark.linux_only
@KINDS
def test_the_real_check_imports_nothing_after_the_first_container_move(root, monkeypatch, sent, kinds):
    _script(root, _output(*FAILS[:2]), 1)
    batch_id, code, host, app = _released(monkeypatch, root, *kinds, result=None)

    assert (code, sent) == (0, [RELEASED.format(batch_id), NOT_PASSED.format(batch_id, "; ".join(FAILS[:2]))])
    assert app.modules_at_move is not None and set(sys.modules) - app.modules_at_move == set()
    if "platform" in kinds:
        assert host.modules_at_stop is not None and set(sys.modules) - host.modules_at_stop == set()


_FRESH = r"""
import sys
import hermes_cli.release_cmd as release_cmd
loaded = set(sys.modules)
print(sorted(name for name in ("hermes_cli.release_owner_app_after", "hermes_cli.owner_write_watch")
             if name not in loaded))
print(release_cmd.release_owner_app_after.check_pages(7))
print(sorted(set(sys.modules) - loaded))
"""


@pytest.mark.linux_only
def test_a_fresh_release_process_loads_the_check_with_the_release_command_and_nothing_when_it_runs(tmp_path):
    """K6 in a fresh interpreter: loading release_cmd loads the check and its runner; running the
    check (a stand-in script that fails) loads no module."""
    home = tmp_path / ".hermes"
    home.mkdir()
    _script(home, _output(*FAILS[:2]), 1)
    env = {
        **os.environ, "HERMES_HOME": str(home), "HOME": str(tmp_path), "PYTHONPATH": str(_REPO),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    done = subprocess.run(
        [sys.executable, "-c", _FRESH], cwd=_REPO, env=env, capture_output=True, text=True, timeout=120
    )

    expected = ["[]", NOT_PASSED.format(7, "; ".join(FAILS[:2])), "[]"]
    assert (done.returncode, done.stdout.splitlines()) == (0, expected), done.stderr[-2000:]


# --- finding 1: the script gets a minimal allowlisted environment, through both launches ---------


def _environment_script(root: Path, out: Path) -> Path:
    """A stand-in that writes the environment it was started with (its /proc environ) to ``out``,
    a file outside the access folder, then passes."""
    return _script(root, text=f"#!/bin/sh\ncat /proc/$$/environ > '{out}'\nexit 0\n")


def _environment(out: Path) -> dict[str, str]:
    entries = [entry for entry in out.read_bytes().split(b"\0") if entry]
    return dict(os.fsdecode(entry).split("=", 1) for entry in entries)


@pytest.mark.linux_only
@pytest.mark.parametrize("values", [
    {"LANG": "C.UTF-8", "LC_ALL": "C.UTF-8", "TMPDIR": "/tmp", "XDG_CACHE_HOME": "/var/cache/hermes-ö",
     "PLAYWRIGHT_BROWSERS_PATH": "/opt/ms playwright"},
    {"LANG": "", "LC_ALL": "de_DE.UTF-8", "TMPDIR": "/tmp/ünïcödé ✓", "XDG_CACHE_HOME": "/cache/\udcff-not-utf-8"},
    {},
], ids=["every-name", "empty-and-multibyte-values", "only-path-and-home"])
def test_finding_1_the_script_gets_only_the_allowlisted_names_unchanged(root, tmp_path, monkeypatch, capfd, values):
    out = tmp_path / "environment-of-the-script"
    _environment_script(root, out)
    for name in ENV_NAMES[2:]:
        monkeypatch.delenv(name, raising=False)
    for name, value in {**CREDENTIALS, **values}.items():
        monkeypatch.setenv(name, value)
    before = dict(os.environ)

    assert release_owner_app_after.check_pages(7) == PASSED.format(7)
    seen = _environment(out)
    assert seen == {name: os.environ[name] for name in ENV_NAMES if name in os.environ}
    assert seen == {"PATH": os.environ["PATH"], "HOME": os.environ["HOME"], **values}
    assert not set(seen) & {*CREDENTIALS, "HERMES_HOME"} and not [name for name in seen if name.startswith("HERMES")]
    assert dict(os.environ) == before
    assert capfd.readouterr() == ("", "")


@pytest.mark.linux_only
def test_finding_1_with_no_allowlisted_name_set_the_script_gets_an_empty_environment(root, tmp_path, monkeypatch):
    out = tmp_path / "environment-of-the-script"
    _environment_script(root, out)
    for name in ENV_NAMES:
        monkeypatch.delenv(name, raising=False)
    for name, value in CREDENTIALS.items():
        monkeypatch.setenv(name, value)

    assert release_owner_app_after.check_pages(7) == PASSED.format(7)
    assert _environment(out) == {}


@pytest.mark.linux_only
def test_finding_1_both_launch_paths_get_the_same_environment(root, tmp_path, monkeypatch):
    """The pipe launch raises OSError; the no-pipe launch gets the same allowlisted environment."""
    out = tmp_path / "environment-of-the-script"
    _environment_script(root, out)
    for name, value in CREDENTIALS.items():
        monkeypatch.setenv(name, value)
    tries = []

    def launch(argv, **options):
        tries.append(argv)
        if len(tries) == 1:
            raise OSError(24, "Too many open files")
        return subprocess.Popen(argv, **options)

    made = _launches(monkeypatch, launch)

    assert release_owner_app_after.check_pages(7) == PASSED.format(7)
    assert [launch["options"]["stdout"] for launch in made] == [subprocess.PIPE, subprocess.DEVNULL]
    assert made[0]["options"]["env"] == made[1]["options"]["env"] == _allowed() == _environment(out)
    assert [launch["options"]["start_new_session"] for launch in made] == [True, True]


def test_finding_1_the_environment_is_built_at_each_call(root, monkeypatch):
    _script(root)
    envs = []
    monkeypatch.setattr(owner_write_watch, "_run_page_check",
                        lambda path, deadline, **keywords: envs.append(keywords["env"]) or (owner_write_watch.PASS, None))
    monkeypatch.setenv("LANG", "C.UTF-8")
    release_owner_app_after.check_pages(7)
    monkeypatch.setenv("LANG", "de_DE.UTF-8")
    monkeypatch.delenv("TMPDIR", raising=False)
    release_owner_app_after.check_pages(8)

    assert [env["LANG"] for env in envs] == ["C.UTF-8", "de_DE.UTF-8"] and "TMPDIR" not in envs[1]
    assert envs[0] is not envs[1] and envs[1] is not os.environ


# --- finding 2: the journeys run lock, held while the check's whole tree runs ------------------------


def _lock_path(root: Path) -> Path:
    return root / "journeys" / "run.lock"


def _held_elsewhere(root: Path) -> int:
    """The journeys run lock, held by another holder (as start.sh and run_once.sh hold it)."""
    _lock_path(root).parent.mkdir(exist_ok=True)
    fd = os.open(_lock_path(root), os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o600)
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return fd


def _free(root: Path) -> bool:
    """The lock can be taken now (and is let go at once)."""
    fd = os.open(_lock_path(root), os.O_RDWR | os.O_CLOEXEC)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except BlockingIOError:
        return False
    finally:
        os.close(fd)


@pytest.fixture(autouse=True)
def kept_locks():
    """The descriptors the check keeps to the end of the process; each test closes them at its end."""
    yield release_owner_app_after._LOCKS_KEPT_TO_THE_END
    while release_owner_app_after._LOCKS_KEPT_TO_THE_END:
        os.close(release_owner_app_after._LOCKS_KEPT_TO_THE_END.pop())


@pytest.mark.linux_only
@pytest.mark.parametrize("before", ["no-journeys-folder", "an-empty-lock-file", "a-lock-file-of-start-sh"])
def test_finding_2_the_script_runs_while_the_journeys_run_lock_is_held(root, tmp_path, capfd, before):
    """The script tries the lock itself (flock -n) and writes what it found; after the check the lock
    is free. A lock file left by start.sh (mode 0644, with content: here multibyte text, a NUL and a
    byte that is not UTF-8) is taken as it is and never read."""
    found = tmp_path / "found"
    if before != "no-journeys-folder":
        _lock_path(root).parent.mkdir()
        _lock_path(root).write_bytes(b"" if before == "an-empty-lock-file" else "left by an earlier run: ünïcödé ✓".encode() + b"\0\xff\n")
        _lock_path(root).chmod(0o600 if before == "an-empty-lock-file" else 0o644)
    content = _lock_path(root).read_bytes() if before != "no-journeys-folder" else b""
    lock = _lock_path(root)
    _script(root, text=f"#!/bin/sh\nflock -n '{lock}' true && echo free > '{found}' || echo held > '{found}'\nexit 0\n")

    assert release_owner_app_after.check_pages(7) == PASSED.format(7)
    assert found.read_text() == "held\n" and _free(root)
    assert lock.read_bytes() == content and lock.stat().st_mode & 0o777 == (0o644 if "start-sh" in before else 0o600)
    if before == "no-journeys-folder":
        assert lock.parent.stat().st_mode & 0o777 == 0o700
    assert capfd.readouterr() == ("", "")


@pytest.mark.linux_only
def test_finding_2_the_lock_descriptor_stays_out_of_the_script(root, tmp_path):
    """O_CLOEXEC: the script holds no descriptor of the journeys run lock (its listing shows its pipe)."""
    out = tmp_path / "descriptors-of-the-script"
    _script(root, text=f"#!/bin/sh\nls -l /proc/$$/fd > '{out}'\nexit 0\n")

    assert release_owner_app_after.check_pages(7) == PASSED.format(7)
    assert "run.lock" not in out.read_text() and "pipe:" in out.read_text()


@pytest.mark.linux_only
def test_finding_2_a_lock_held_by_another_holder_delays_the_launch_until_it_is_free(root, monkeypatch, capfd):
    _script(root)
    holder = _held_elsewhere(root)
    sleeps = []

    def sleep(seconds):
        sleeps.append(seconds)
        if len(sleeps) == 3:  # the journeys run ends after the third try
            os.close(holder)

    monkeypatch.setattr(release_owner_app_after, "time", SimpleNamespace(monotonic=time.monotonic, sleep=sleep))
    made = _launches(monkeypatch, lambda argv, **options: sleeps.append("launch") or subprocess.Popen(argv, **options))

    assert release_owner_app_after.check_pages(7) == PASSED.format(7)
    assert sleeps == [1, 1, 1, "launch"] and len(made) == 1 and _free(root)
    assert capfd.readouterr() == ("", "")


@pytest.mark.parametrize("still", [10**6, 1], ids=["held-for-600-seconds", "no-time-left"])
def test_finding_2_a_lock_held_to_the_deadline_gives_the_ten_minute_line_and_no_launch(root, monkeypatch, still):
    _script(root)
    holder = _held_elsewhere(root)
    clock = Clock(still=still, step=600.0).install(monkeypatch)
    made = _launches(monkeypatch, subprocess.Popen)
    try:
        assert release_owner_app_after.check_pages(7) == NOT_FINISHED.format(7, TOO_LONG)
        assert made == [] and not _free(root)
        if still == 1:  # the deadline had passed at the first look after the first try
            assert clock.sleeps == []
        else:
            assert clock.sleeps == [1] * 600 and clock.now() == 1600.0
    finally:
        os.close(holder)
    assert _free(root) and release_owner_app_after._LOCKS_KEPT_TO_THE_END == []


@pytest.mark.linux_only
@pytest.mark.parametrize(("place", "error"), [
    ("a-folder", "IsADirectoryError"), ("a-link", "OSError"), ("a-fifo", "OSError"), ("journeys-is-a-file", "FileExistsError"),
])
def test_finding_2_an_unusable_lock_gives_an_error_line_and_no_launch(root, tmp_path, monkeypatch, capfd, place, error):
    _script(root)
    lock = _lock_path(root)
    if place == "journeys-is-a-file":
        lock.parent.write_text("")
    else:
        lock.parent.mkdir()
        if place == "a-folder":
            lock.mkdir()
        elif place == "a-link":
            (tmp_path / "elsewhere").write_text("")
            lock.symlink_to(tmp_path / "elsewhere")
        else:
            os.mkfifo(lock)
    made = _launches(monkeypatch, subprocess.Popen)

    assert release_owner_app_after.check_pages(7) == NOT_FINISHED.format(7, ERROR.format(error))
    assert made == [] and release_owner_app_after._LOCKS_KEPT_TO_THE_END == []
    assert capfd.readouterr() == ("", "")


@pytest.mark.parametrize("where", ["fstat", "flock"])
def test_finding_2_a_lock_that_fails_after_its_open_gives_an_error_line_closes_it_and_launches_nothing(
    root, monkeypatch, where
):
    _script(root)
    opened, closed = [], []
    real_open, real_close = os.open, os.close
    monkeypatch.setattr(release_owner_app_after.os, "open", lambda *args: opened.append(real_open(*args)) or opened[-1])
    monkeypatch.setattr(release_owner_app_after.os, "close", lambda fd: closed.append(fd) or real_close(fd))
    module = release_owner_app_after.os if where == "fstat" else release_owner_app_after.fcntl
    monkeypatch.setattr(module, where, _raising(OSError(37, "No locks available")))
    made = _launches(monkeypatch, subprocess.Popen)

    assert release_owner_app_after.check_pages(7) == NOT_FINISHED.format(7, ERROR.format("OSError"))
    assert made == [] and opened == closed and len(opened) == 1


@pytest.mark.parametrize(("error", "reason"), [
    (owner_write_watch.PageCheckTreeRunning(SECRET, deadline_passed=True), TOO_LONG),
    (owner_write_watch.PageCheckTreeRunning(SECRET), ERROR.format("PageCheckTreeRunning")),
    (RuntimeError(SECRET), ERROR.format("RuntimeError")),
], ids=["tree-running-past-the-deadline", "tree-running-before-the-deadline", "another-error"])
def test_finding_2_a_runner_that_raises_keeps_the_lock_to_the_end_of_the_process(
    root, monkeypatch, kept_locks, error, reason
):
    """The tree may still run: the lock stays held (start.sh then refuses the journeys) and the descriptor is kept.
    Finding D: PageCheckTreeRunning gives the ten-minute line only when the deadline had passed, else its type."""
    _script(root)
    monkeypatch.setattr(owner_write_watch, "_run_page_check", _raising(error))

    assert release_owner_app_after.check_pages(7) == NOT_FINISHED.format(7, reason)
    assert len(kept_locks) == 1 and not _free(root)
    assert fcntl.fcntl(kept_locks[0], fcntl.F_GETFD) & fcntl.FD_CLOEXEC  # out of _tell_owner's send and start.sh


# A stand-in supervisor whose stop is never confirmed: it reports exit 0 (or nothing) and stays; it holds what it got.
_STAYS = "import os, sys, time\nos.write(int(sys.argv[2]), b'S 0\\n')\ntime.sleep(30)\n"
_SILENT = "import os, sys, time\nos.close(0)\ntime.sleep(30)\n"


@pytest.mark.linux_only
@pytest.mark.parametrize(("supervisor", "seconds", "reason"), [
    (_STAYS, 600, ERROR.format("PageCheckTreeRunning")),
    (_SILENT, 0.5, TOO_LONG),
], ids=["unconfirmed-before-the-deadline", "unconfirmed-after-the-deadline"])
def test_finding_b_d_an_unconfirmed_stop_keeps_the_lock_while_the_supervisor_lives(
    root, monkeypatch, kept_locks, supervisor, seconds, reason
):
    """Findings B and D with the real runner: the supervisor never confirms the end. One line: its type when the
    deadline had not passed, the ten-minute line when it had. The lock stays held, by the supervisor too, so it is
    still held once this process let its copy go, and free only once the supervisor has ended."""
    _script(root)
    monkeypatch.setattr(owner_write_watch, "_PAGE_CHECK_SUPERVISOR", supervisor)
    monkeypatch.setattr(owner_write_watch, "PAGE_CHECK_STOP_SECONDS", 0.3)
    monkeypatch.setattr(release_owner_app_after, "_DEADLINE_SECONDS", seconds)
    made = _launches(monkeypatch, subprocess.Popen)
    try:
        assert release_owner_app_after.check_pages(7) == NOT_FINISHED.format(7, reason)
        [launch] = made
        assert len(kept_locks) == 1 and not _free(root) and launch["process"].poll() is None
        os.close(kept_locks.pop())  # as at the end of the release process
        assert not _free(root)  # the supervisor's copy
    finally:
        made[0]["process"].kill()
        made[0]["process"].wait()
    assert _free(root)


_RELEASE_SIDE = """
import fcntl, os, sys, threading, time
from hermes_cli import owner_write_watch
lock = os.open(sys.argv[1], os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o600)
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
if sys.argv[3] == "exits":
    threading.Timer(1.0, os._exit, (0,)).start()
owner_write_watch._run_page_check(sys.argv[2], time.monotonic() + 600, env={"PATH": os.environ["PATH"]},
                                  whole_tree=True, hold_fd=lock)
"""


@pytest.mark.linux_only
@pytest.mark.parametrize("end", ["killed", "exits"])
def test_finding_b_the_lock_outlives_the_release_process_until_the_tree_has_ended(tmp_path, end):
    """Finding B: the release-side process (a child Python process) is killed, or exits, while the check's detached
    browser stand-in still runs: the lock is never free while that process lives, and it is free once it has ended."""
    lock_path, pid_file = tmp_path / "run.lock", tmp_path / "pids"
    helper = tmp_path / "detach.py"
    helper.write_text("import os, sys, time\nif os.fork() == 0:\n    os.setsid()\n    if os.fork() == 0:\n"
                      "        open(sys.argv[1], 'w').write(str(os.getpid()))\n        time.sleep(1000)\n"
                      "    os._exit(0)\nos._exit(0)\n")
    script = tmp_path / "page-check-hourly.sh"
    script.write_text(f"#!/bin/sh\n'{sys.executable}' '{helper}' '{pid_file}'\nexec sleep 1000\n")
    script.chmod(0o755)
    release = subprocess.Popen([sys.executable, "-c", _RELEASE_SIDE, str(lock_path), str(script), end],
                               cwd=Path(__file__).resolve().parents[2])
    try:
        give_up = time.monotonic() + 10
        while not (pid_file.exists() and pid_file.read_text()) and time.monotonic() < give_up:
            time.sleep(0.02)
        browser = int(pid_file.read_text())
        if end == "killed":
            release.kill()
        release.wait(timeout=10)
        free_while_it_lived = []
        while time.monotonic() < give_up:
            fd = os.open(lock_path, os.O_RDWR | os.O_CLOEXEC)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                free_while_it_lived.append(_running_pid(browser))
                break
            except BlockingIOError:
                time.sleep(0.01)
            finally:
                os.close(fd)
        assert free_while_it_lived == [False]
    finally:
        if release.poll() is None:
            release.kill()
            release.wait()
        if pid_file.exists() and pid_file.read_text():
            with contextlib.suppress(OSError):
                os.kill(int(pid_file.read_text()), signal.SIGKILL)


@pytest.mark.live_system_guard_bypass  # the whole-tree stop signals the script's own new group
@pytest.mark.linux_only
@KINDS
def test_finding_2_in_a_release_the_journeys_start_with_the_lock_free_and_the_check_tree_ended(
    root, tmp_path, monkeypatch, sent, journeys, kinds
):
    """hermes release run: when the journeys start, the lock can be taken and every process the
    check script started (one detached into its own session, as Playwright's browser) has ended.
    The check runs on the real clock, as in production: the release's test clock stands still
    between its waits."""
    real = SimpleNamespace(monotonic=time.monotonic, sleep=time.sleep)  # taken before _run's clock
    monkeypatch.setattr(owner_write_watch, "time", real)
    monkeypatch.setattr(release_owner_app_after, "time", real)
    pids = tmp_path / "pids"
    helper = tmp_path / "detach.py"
    helper.write_text(
        "import subprocess, sys, time\n"
        "browser = subprocess.Popen(['sleep', '1000'], start_new_session=True)\n"
        "open(sys.argv[1], 'w').write(f'{browser.pid}\\n')\n"
        "time.sleep(1.2)\n"
    )
    _script(root, text=f"#!/bin/sh\n'{sys.executable}' '{helper}' '{pids}' &\nsleep 1\nwait\nexit 0\n")
    at_start = []

    def start():
        listed = [int(word) for word in pids.read_text().split()]
        at_start.append((_free(root), [pid for pid in listed if _running_pid(pid)]))
        journeys.append(len(journeys) + 1)

    monkeypatch.setattr(release_cmd, "_start_journeys", start)
    try:
        batch_id, code, host, app = _released(monkeypatch, root, *kinds)
        assert (code, sent) == (0, [RELEASED.format(batch_id), PASSED.format(batch_id)])
        assert at_start == [(True, [])] and journeys == [1]
    finally:  # the test's own cleanup, by identity: only a listed sleep that still runs
        for pid in [int(word) for word in pids.read_text().split()] if pids.exists() else []:
            with contextlib.suppress(psutil.Error):
                if (process := psutil.Process(pid)).cmdline() == ["sleep", "1000"]:
                    process.kill()


def _running_pid(pid: int) -> bool:
    """A process of this pid runs (a zombie has ended)."""
    try:
        return psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False


# --- round 4: a supervisor started late, and a supervisor killed -------------------------------------------------


@pytest.mark.linux_only
@pytest.mark.parametrize("launch", ["output-pipe", "no-pipe-fallback"])
def test_fix_1_a_supervisor_started_past_the_deadline_gives_the_ten_minute_line_and_starts_no_script(
    root, monkeypatch, capsys, launch
):
    """Fix 1 (finding 2): the supervisor's startup is delayed past the check's absolute deadline (made short here).
    It holds that same deadline and the stop request right before its one launch: the script never starts (no
    marker), no status is reported, the end is still confirmed, and the line is the ten-minute line, on both launch
    paths."""
    marker = root / "started"
    _script(root, text=f"#!/bin/sh\n: > '{marker}'\nexit 0\n")
    monkeypatch.setattr(owner_write_watch, "_PAGE_CHECK_SUPERVISOR",
                        "import time\ntime.sleep(1.5)\n" + owner_write_watch._PAGE_CHECK_SUPERVISOR)
    monkeypatch.setattr(release_owner_app_after, "_DEADLINE_SECONDS", 0.5)
    statuses = []

    def read(fd, size):  # the runner's reads of the status pipe (64 bytes at a time) are noted; the reads are real
        chunk = os.read(fd, size)
        if size == 64:
            statuses.append(chunk)
        return chunk

    monkeypatch.setattr(owner_write_watch, "os", SimpleNamespace(**{**vars(os), "read": read}))
    real = subprocess.Popen

    def popen(argv, **options):
        if launch == "no-pipe-fallback" and options["stdout"] == subprocess.PIPE:
            raise OSError(24, "Too many open files")
        return real(argv, **options)

    made = _launches(monkeypatch, popen)

    assert release_owner_app_after.check_pages(7) == NOT_FINISHED.format(7, TOO_LONG)
    assert made[-1]["options"]["stdout"] == (subprocess.PIPE if launch == "output-pipe" else subprocess.DEVNULL)
    assert made[-1]["process"].returncode == 0 and b"".join(statuses) == b"" and not marker.exists()
    assert _free(root) and capsys.readouterr() == ("", "")


@pytest.mark.live_system_guard_bypass  # the test's own cleanup signals the detached descendant
@pytest.mark.linux_only
def test_fix_2_c_a_killed_supervisor_raises_and_the_release_process_keeps_the_lock(root, tmp_path, monkeypatch, capsys):
    """Fix 2 (finding 1) (c): the supervisor is killed (SIGKILL: no cleanup of its own can run) while a detached
    descendant of the script (double fork, own session) and the release process live. The runner raises
    PageCheckTreeRunning, check_pages gives its line for that case (the type: the deadline had not passed), and the
    journeys run lock stays held by the release process: a non-blocking flock on a fresh open of run.lock fails.
    Not held here: that the tree is empty once both have exited (the owner's accepted known limit)."""
    pids = tmp_path / "pids"
    helper = tmp_path / "launcher.py"
    helper.write_text(
        "import os, sys, time\n"
        "if os.fork() == 0:\n"
        "    os.setsid()\n"
        "    if os.fork() == 0:\n"
        "        open(sys.argv[1], 'w').write(str(os.getpid()))\n"
        "        time.sleep(1000)\n"
        "    os._exit(0)\n"
        "os._exit(0)\n"
    )
    _script(root, text=f"#!/bin/sh\n'{sys.executable}' '{helper}' '{pids}'\n"
                       f"while [ ! -s '{pids}' ]; do sleep 0.01; done\nkill -KILL $PPID\nexit 0\n")
    raised = []
    run = owner_write_watch._run_page_check

    def runner(*args, **kwargs):
        try:
            return run(*args, **kwargs)
        except BaseException as error:
            raised.append(error)
            raise

    monkeypatch.setattr(owner_write_watch, "_run_page_check", runner)
    made = _launches(monkeypatch, subprocess.Popen)
    try:
        assert release_owner_app_after.check_pages(7) == NOT_FINISHED.format(7, ERROR.format("PageCheckTreeRunning"))
        [error] = raised
        assert type(error) is owner_write_watch.PageCheckTreeRunning and not error.deadline_passed
        [launch] = made
        assert launch["process"].returncode == -signal.SIGKILL and _running_pid(int(pids.read_text()))
        assert len(release_owner_app_after._LOCKS_KEPT_TO_THE_END) == 1 and not _free(root)
        assert capsys.readouterr() == ("", "")
    finally:  # the test's own cleanup, by identity: the listed descendant, while it still runs
        with contextlib.suppress(psutil.Error, OSError, ValueError):
            if "launcher.py" in " ".join((process := psutil.Process(int(pids.read_text()))).cmdline()):
                process.kill()
