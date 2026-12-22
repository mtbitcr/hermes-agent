"""``resolve_journal_mode`` must never wait without a limit for the configuration lock.

``save_config`` holds ``hermes_cli.config._CONFIG_LOCK`` while it waits for a store's ``_INIT_LOCK``. A thread that
already holds that ``_INIT_LOCK`` and is opening the store asks ``resolve_journal_mode`` for the journal mode, and the
read of the setting needs ``_CONFIG_LOCK``: the two threads then wait for each other for good.

These tests reproduce that with two real threads (projects store and board store) and pin the three answers of
``resolve_journal_mode``: lock free or held by the calling thread (read the setting and remember it for the active home),
held by another thread with a remembered answer (that answer at once), held by another thread without one (wait at most
the limit, then ``wal``).

Every wait of the tests themselves is bounded. A frozen scenario is unwound at its limit and fails with the stacks of
both threads, and no helper thread outlives a test, so a regression fails the test instead of hanging the run.
"""

from __future__ import annotations

import itertools
import logging
import sys
import threading
import time
import traceback
import types
from pathlib import Path

import pytest
import yaml

import hermes_state
import hermes_state_wal
from hermes_cli import config as hermes_config
from hermes_cli import kanban_db as kb
from hermes_cli import projects_db as pdb

# Limits of the tests themselves, in seconds.
_SCENARIO_LIMIT = 10.0  # a lock-order scenario that takes longer counts as frozen
_UNWIND_LIMIT = 5.0  # time the threads of an aborted scenario get to finish
_CALL_LIMIT = 3.0  # time one call on a helper thread may take
_HOLD_LIMIT = 30.0  # longest a helper thread waits for a signal that its owner always sends in a ``finally``

# Wait limits handed to resolve_journal_mode. With _LONG_LIMIT an answer that arrives within _CALL_LIMIT cannot have
# been waited for; with _SHORT_LIMIT a wait that runs to its end is quick.
_SHORT_LIMIT = 0.3
_LONG_LIMIT = 30.0

_OPENER = "store-open"  # opens the store and is held inside its open, so it holds the store's _INIT_LOCK
_SAVER = "config-save"  # holds the configuration lock and opens the same store
_HELPER_THREADS = {_OPENER, _SAVER, "config-lock-holder", "journal-mode-call", "lock-probe"}

_config_revisions = itertools.count(1)


@pytest.fixture(autouse=True)
def _fresh_journal_mode_state(monkeypatch):
    """Each test starts with nothing remembered, the production wait limit and its own configuration lock, so a lock
    that a faulty implementation takes and never gives back fails the test that caused it and cannot freeze the next."""
    monkeypatch.setattr(hermes_state_wal, "_journal_mode_by_home", {}, raising=False)
    monkeypatch.setattr(hermes_state_wal, "_CONFIG_LOCK_WAIT_SECONDS", 5.0, raising=False)
    monkeypatch.setattr(hermes_config, "_CONFIG_LOCK", threading.RLock())


@pytest.fixture(autouse=True)
def _no_helper_thread_outlives_a_test():
    already_running = set(threading.enumerate())
    yield
    stuck = []
    for thread in threading.enumerate():
        if thread.name in _HELPER_THREADS and thread not in already_running:
            thread.join(_UNWIND_LIMIT)
            if thread.is_alive():
                stuck.append(thread.name)
    assert not stuck, f"helper threads still running after the test: {stuck}"


@pytest.fixture
def config_home(tmp_path, monkeypatch):
    path = tmp_path / "hermes-home"
    path.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(path))
    return path


@pytest.fixture
def board_home(tmp_path, monkeypatch):
    """A home with an initialized ``default`` board that this process has already opened once."""
    path = tmp_path / ".hermes"
    path.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(path))
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(path))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db(board="default")
    kb.connect(board="default").close()
    resolved = str(kb.kanban_db_path(board="default").resolve())
    assert resolved in kb._INITIALIZED_PATHS, "connect() must find the board initialized, so it takes its first call site"
    yield path
    kb._INITIALIZED_PATHS.discard(resolved)


def _write_config(home: Path, mode: object) -> None:
    """Write ``database.journal_mode``. Every write has its own size, because the config cache keys on (mtime_ns, size)."""
    text = yaml.safe_dump({"database": {"journal_mode": mode}}) + "#" * next(_config_revisions) + "\n"
    (home / "config.yaml").write_text(text, encoding="utf-8")


def _stacks_of(*threads: threading.Thread) -> str:
    frames = sys._current_frames()
    parts = []
    for thread in threads:
        frame = frames.get(thread.ident)
        stack = "".join(traceback.format_stack(frame)) if frame is not None else "  (finished)\n"
        parts.append(f"thread {thread.name}:\n{stack}")
    return "\n".join(parts)


def _resolve() -> str:
    return hermes_state_wal.resolve_journal_mode()


def _timeout_warnings(caplog) -> list[logging.LogRecord]:
    return [r for r in caplog.records if r.name == "hermes_state" and r.levelno == logging.WARNING]


def _another_thread_can_take_the_config_lock() -> bool:
    """True when no acquisition of the configuration lock is left over (a leaked one would block this probe)."""
    took: list[bool] = []

    def probe() -> None:
        if hermes_config._CONFIG_LOCK.acquire(timeout=_CALL_LIMIT):
            took.append(True)
            hermes_config._CONFIG_LOCK.release()

    thread = threading.Thread(target=probe, name="lock-probe", daemon=True)
    thread.start()
    thread.join(_CALL_LIMIT + 1)
    return bool(took)


class _Call:
    """One call on its own short-lived daemon thread, so a call that never returns fails at a limit instead of hanging."""

    def __init__(self, target=_resolve, name: str = "journal-mode-call") -> None:
        self.answer = None
        self.error: BaseException | None = None
        self.seconds = 0.0
        self.finished_at = 0.0
        self._target = target
        self.thread = threading.Thread(target=self._run, name=name, daemon=True)
        self.thread.start()

    def _run(self) -> None:
        started = time.monotonic()
        try:
            self.answer = self._target()
        except BaseException as exc:
            self.error = exc
        self.finished_at = time.monotonic()
        self.seconds = self.finished_at - started

    def result(self, limit: float = _CALL_LIMIT) -> tuple[str, float]:
        self.thread.join(limit)
        if self.thread.is_alive():
            pytest.fail(
                f"the call did not return within {limit}s while another thread holds the configuration lock; "
                f"stack of the waiting thread:\n{_stacks_of(self.thread)}"
            )
        if self.error is not None:
            raise self.error
        return self.answer, self.seconds


class _ConfigLockHolder:
    """Another thread that takes the real ``_CONFIG_LOCK`` and keeps it until released (or until the block ends)."""

    def __init__(self) -> None:
        self._taken = threading.Event()
        self._release = threading.Event()
        self._calls: list[_Call] = []
        self._thread = threading.Thread(target=self._hold, name="config-lock-holder", daemon=True)

    def _hold(self) -> None:
        with hermes_config._CONFIG_LOCK:
            self._taken.set()
            self._release.wait(_HOLD_LIMIT)

    def __enter__(self) -> _ConfigLockHolder:
        self._thread.start()
        if not self._taken.wait(_CALL_LIMIT):
            self.release()
            pytest.fail("a helper thread could not take the configuration lock")
        return self

    def __exit__(self, *exc_info) -> None:
        self.release()
        for call in self._calls:
            call.thread.join(_CALL_LIMIT)

    def ask(self) -> _Call:
        """``resolve_journal_mode()`` on a new thread, while this holder keeps the lock."""
        call = _Call()
        self._calls.append(call)
        return call

    def release(self) -> None:
        self._release.set()
        self._thread.join(_CALL_LIMIT)


class _Aborted(Exception):
    """Raised in a thread that waits for a store lock once its scenario hit the limit and unwinds."""


class _AbortableLock:
    """Stands in for a store's ``_INIT_LOCK``. A blocked ``acquire`` polls, so a frozen scenario can be unwound."""

    def __init__(self, inner, aborted: threading.Event) -> None:
        self._inner = inner
        self._aborted = aborted

    def acquire(self, blocking: bool = True, timeout: float = -1) -> bool:
        if not blocking:
            return self._inner.acquire(False)
        deadline = None if timeout < 0 else time.monotonic() + timeout
        while not self._inner.acquire(timeout=0.05):
            if self._aborted.is_set():
                raise _Aborted("the scenario was aborted while this thread waited for the store lock")
            if deadline is not None and time.monotonic() >= deadline:
                return False
        return True

    def release(self) -> None:
        self._inner.release()

    def __enter__(self) -> bool:
        return self.acquire()

    def __exit__(self, *exc_info) -> None:
        self.release()


def _run_open_scenario(monkeypatch, store_module, open_store, home: Path, *, remembered: bool) -> tuple[str, float]:
    """Two real threads, as in the freeze: the saver holds the config lock while the opener holds the store's lock.

    The opener opens the store and is held inside its open (it then holds the store's ``_INIT_LOCK``). The saver takes
    the real configuration lock, lets the opener go on, and opens the same store (it blocks on ``_INIT_LOCK``). The
    opener then asks for the journal mode while the saver holds the configuration lock. Returns the answer the opener
    got and how long it took. A scenario that does not finish within its limit is unwound and fails with both stacks.
    """
    aborted = threading.Event()
    monkeypatch.setattr(store_module, "_INIT_LOCK", _AbortableLock(store_module._INIT_LOCK, aborted))
    # What the fixtures' own opens remembered is not part of the scenario.
    monkeypatch.setattr(hermes_state_wal, "_journal_mode_by_home", {}, raising=False)
    _write_config(home, "delete")
    if remembered:
        assert hermes_state_wal.resolve_journal_mode() == "delete"
    else:
        monkeypatch.setattr(hermes_state_wal, "_CONFIG_LOCK_WAIT_SECONDS", _SHORT_LIMIT, raising=False)

    in_open = threading.Event()
    config_locked = threading.Event()
    answers: list[tuple[str, str, float]] = []
    outcomes: dict[str, BaseException | None] = {}

    real_apply = hermes_state_wal.apply_wal_with_fallback
    real_resolve = hermes_state_wal.resolve_journal_mode

    def held_apply(*args, **kwargs):
        if threading.current_thread().name == _OPENER and not in_open.is_set():
            in_open.set()
            config_locked.wait(_HOLD_LIMIT)
        return real_apply(*args, **kwargs)

    def spying_resolve():
        started = time.monotonic()
        answer = real_resolve()
        answers.append((threading.current_thread().name, answer, time.monotonic() - started))
        return answer

    # The projects store reads the WAL step from hermes_state_wal, the board store from hermes_state.
    monkeypatch.setattr(hermes_state_wal, "apply_wal_with_fallback", held_apply)
    monkeypatch.setattr(hermes_state, "apply_wal_with_fallback", held_apply)
    monkeypatch.setattr(hermes_state_wal, "resolve_journal_mode", spying_resolve)

    def open_and_close() -> None:
        open_store().close()

    def save() -> None:
        try:
            if not in_open.wait(_SCENARIO_LIMIT):
                raise AssertionError("the opening thread never got inside its open")
            with hermes_config._CONFIG_LOCK:
                config_locked.set()
                open_and_close()
        finally:
            config_locked.set()

    def run(name: str, body) -> None:
        try:
            body()
            outcomes[name] = None
        except BaseException as exc:
            outcomes[name] = exc

    opener = threading.Thread(target=run, args=(_OPENER, open_and_close), name=_OPENER, daemon=True)
    saver = threading.Thread(target=run, args=(_SAVER, save), name=_SAVER, daemon=True)
    opener.start()
    saver.start()
    deadline = time.monotonic() + _SCENARIO_LIMIT
    for thread in (opener, saver):
        thread.join(max(0.0, deadline - time.monotonic()))
    if opener.is_alive() or saver.is_alive():
        stacks = _stacks_of(saver, opener)
        aborted.set()
        config_locked.set()
        for thread in (opener, saver):
            thread.join(_UNWIND_LIMIT)
        left = [t.name for t in (opener, saver) if t.is_alive()]
        pytest.fail(
            f"the two threads did not finish within {_SCENARIO_LIMIT}s: they wait for each other (frozen)."
            + (f" Still stuck after the abort: {left}." if left else "")
            + f"\nStacks at the limit:\n{stacks}"
        )

    failed = {name: exc for name, exc in outcomes.items() if exc is not None}
    assert not failed, f"a thread ended with an error: {failed!r}"
    opener_answers = [(answer, seconds) for name, answer, seconds in answers if name == _OPENER]
    assert len(opener_answers) == 1, f"the opening thread asked for the journal mode {len(opener_answers)} times"
    return opener_answers[0]


def test_projects_store_open_and_config_save_finish_together(config_home, monkeypatch):
    """The projects store is opened while another thread holds the configuration lock: both threads finish, and the
    opener is answered from what was remembered for its home."""
    db_path = config_home / "projects.db"
    answer, seconds = _run_open_scenario(
        monkeypatch, pdb, lambda: pdb.connect(db_path=db_path), config_home, remembered=True
    )
    assert answer == "delete"
    assert seconds < 1.0


def test_projects_store_open_and_config_save_finish_together_without_a_remembered_answer(config_home, monkeypatch):
    """Same, with nothing remembered: the opener waits the shortened limit, is answered ``wal``, and both finish."""
    db_path = config_home / "projects.db"
    answer, seconds = _run_open_scenario(
        monkeypatch, pdb, lambda: pdb.connect(db_path=db_path), config_home, remembered=False
    )
    assert answer == "wal"
    assert seconds >= _SHORT_LIMIT - 0.05


def test_board_store_open_and_config_save_finish_together(board_home, monkeypatch):
    """The board store is opened while another thread holds the configuration lock: both threads finish, and the
    opener is answered from what was remembered for its home."""
    answer, seconds = _run_open_scenario(
        monkeypatch, kb, lambda: kb.connect(board="default"), board_home, remembered=True
    )
    assert answer == "delete"
    assert seconds < 1.0


def test_board_store_open_and_config_save_finish_together_without_a_remembered_answer(board_home, monkeypatch):
    """Same, with nothing remembered: the opener waits the shortened limit, is answered ``wal``, and both finish."""
    answer, seconds = _run_open_scenario(
        monkeypatch, kb, lambda: kb.connect(board="default"), board_home, remembered=False
    )
    assert answer == "wal"
    assert seconds >= _SHORT_LIMIT - 0.05


def test_a_changed_setting_is_read_when_the_lock_is_free(config_home):
    """A remembered answer never stands in for a read while the lock is free."""
    for mode in ("wal", "delete", "wal", "delete"):
        _write_config(config_home, mode)
        assert hermes_state_wal.resolve_journal_mode() == mode
    assert _another_thread_can_take_the_config_lock()


def test_the_remembered_answer_is_the_latest_one_read(config_home, monkeypatch):
    """What a thread is answered while another holds the lock is the setting as last read with the lock free."""
    monkeypatch.setattr(hermes_state_wal, "_CONFIG_LOCK_WAIT_SECONDS", _LONG_LIMIT, raising=False)
    _write_config(config_home, "wal")
    assert hermes_state_wal.resolve_journal_mode() == "wal"
    _write_config(config_home, "delete")
    assert hermes_state_wal.resolve_journal_mode() == "delete"
    with _ConfigLockHolder() as holder:
        answer, _ = holder.ask().result()
    assert answer == "delete"


def test_two_homes_keep_their_own_answers(tmp_path, monkeypatch, caplog):
    wal_home = tmp_path / "hérmès-家"
    delete_home = tmp_path / "delete-home"
    unread_home = tmp_path / "never-read-home"
    for path, mode in ((wal_home, "wal"), (delete_home, "delete"), (unread_home, "delete")):
        path.mkdir()
        _write_config(path, mode)

    # The home that answers wal is read first and the one that answers delete last, so a single shared answer would
    # now say delete for both.
    monkeypatch.setenv("HERMES_HOME", str(wal_home))
    assert hermes_state_wal.resolve_journal_mode() == "wal"
    monkeypatch.setenv("HERMES_HOME", str(delete_home))
    assert hermes_state_wal.resolve_journal_mode() == "delete"

    monkeypatch.setattr(hermes_state_wal, "_CONFIG_LOCK_WAIT_SECONDS", _LONG_LIMIT, raising=False)
    with caplog.at_level(logging.WARNING, logger="hermes_state"), _ConfigLockHolder() as holder:
        monkeypatch.setenv("HERMES_HOME", str(wal_home))
        assert holder.ask().result()[0] == "wal"
        monkeypatch.setenv("HERMES_HOME", str(delete_home))
        assert holder.ask().result()[0] == "delete"
        assert not _timeout_warnings(caplog)

        # A home that was never read has no answer of its own: it waits out the limit and answers wal, although the
        # home read last says delete.
        monkeypatch.setattr(hermes_state_wal, "_CONFIG_LOCK_WAIT_SECONDS", _SHORT_LIMIT, raising=False)
        monkeypatch.setenv("HERMES_HOME", str(unread_home))
        answer, seconds = holder.ask().result()
    assert answer == "wal"
    assert seconds >= _SHORT_LIMIT - 0.05
    assert len(_timeout_warnings(caplog)) == 1


def test_the_thread_holding_the_lock_reads_the_setting_itself(config_home):
    """A thread that holds the lock itself is not "another thread": it reads, whatever was remembered."""
    _write_config(config_home, "wal")
    assert hermes_state_wal.resolve_journal_mode() == "wal"
    _write_config(config_home, "delete")

    def read_while_holding_the_lock() -> str:
        with hermes_config._CONFIG_LOCK:
            return hermes_state_wal.resolve_journal_mode()

    answer, _ = _Call(read_while_holding_the_lock, name=_SAVER).result()
    assert answer == "delete"
    assert _another_thread_can_take_the_config_lock()


def test_without_a_remembered_answer_a_lock_that_stays_taken_answers_wal_after_the_limit(
    config_home, monkeypatch, caplog
):
    # The setting says delete, so wal can only be the answer for a lock that could not be had.
    _write_config(config_home, "delete")
    monkeypatch.setattr(hermes_state_wal, "_CONFIG_LOCK_WAIT_SECONDS", _SHORT_LIMIT, raising=False)
    with caplog.at_level(logging.WARNING, logger="hermes_state"), _ConfigLockHolder() as holder:
        first = holder.ask().result()
        second = holder.ask().result()
        # The answer given after the limit is not remembered: a call that would be answered from memory at once
        # (here under a limit it could not outlast) still has to wait.
        monkeypatch.setattr(hermes_state_wal, "_CONFIG_LOCK_WAIT_SECONDS", _LONG_LIMIT, raising=False)
        third = holder.ask()
        third.thread.join(2 * _SHORT_LIMIT)
        assert third.thread.is_alive(), "the answer given after the limit was remembered"
    for answer, seconds in (first, second):
        assert answer == "wal"
        assert seconds >= _SHORT_LIMIT - 0.05
    # The stall is visible in the log, once per answer given after the limit.
    assert len(_timeout_warnings(caplog)) == 2
    # The lock came free: the third call read the setting.
    assert third.answer == "delete"


def test_a_lock_freed_within_the_limit_gives_the_configured_answer(config_home, monkeypatch):
    _write_config(config_home, "delete")
    monkeypatch.setattr(hermes_state_wal, "_CONFIG_LOCK_WAIT_SECONDS", _LONG_LIMIT, raising=False)
    with _ConfigLockHolder() as holder:
        call = holder.ask()
        call.thread.join(_SHORT_LIMIT)
        assert call.thread.is_alive(), "with nothing remembered the call must wait for the lock"
        released_at = time.monotonic()
        holder.release()
        answer, _ = call.result()
    assert answer == "delete"
    assert call.finished_at >= released_at
    assert _another_thread_can_take_the_config_lock()
    # The answer read after the wait is remembered like any other read.
    with _ConfigLockHolder() as holder:
        assert holder.ask().result()[0] == "delete"


@pytest.mark.parametrize("limit", [0, -1, None], ids=["zero", "negative", "missing"])
def test_a_limit_of_zero_or_less_answers_wal_at_once(config_home, monkeypatch, limit):
    _write_config(config_home, "delete")
    monkeypatch.setattr(hermes_state_wal, "_CONFIG_LOCK_WAIT_SECONDS", limit, raising=False)
    with _ConfigLockHolder() as holder:
        answer, seconds = holder.ask().result()
    assert answer == "wal"
    assert seconds < 1.0


def _assert_wal_was_read_and_remembered(monkeypatch) -> None:
    monkeypatch.setattr(hermes_state_wal, "_CONFIG_LOCK_WAIT_SECONDS", _LONG_LIMIT, raising=False)
    assert hermes_state_wal.resolve_journal_mode() == "wal"
    with _ConfigLockHolder() as holder:
        # wal is also the answer after the limit; only a remembered one arrives well before it.
        assert holder.ask().result()[0] == "wal"


def test_a_missing_config_file_reads_as_wal_and_the_answer_is_remembered(config_home, monkeypatch):
    assert not (config_home / "config.yaml").exists()
    _assert_wal_was_read_and_remembered(monkeypatch)


def test_an_empty_config_file_reads_as_wal_and_the_answer_is_remembered(config_home, monkeypatch):
    (config_home / "config.yaml").write_text("", encoding="utf-8")
    _assert_wal_was_read_and_remembered(monkeypatch)


@pytest.mark.parametrize("value", ["bogus", 7], ids=["unknown-mode", "not-a-string"])
def test_an_invalid_setting_reads_as_wal_and_the_answer_is_remembered(config_home, monkeypatch, value):
    _write_config(config_home, value)
    _assert_wal_was_read_and_remembered(monkeypatch)


def test_a_read_that_raises_answers_wal_and_keeps_the_older_answer(config_home, monkeypatch):
    _write_config(config_home, "delete")
    monkeypatch.setattr(hermes_state_wal, "_CONFIG_LOCK_WAIT_SECONDS", _LONG_LIMIT, raising=False)
    assert hermes_state_wal.resolve_journal_mode() == "delete"

    def broken_reader():
        raise RuntimeError("the configuration cannot be read")

    with monkeypatch.context() as patch:
        patch.setattr(hermes_config, "load_config_readonly", broken_reader)
        assert hermes_state_wal.resolve_journal_mode() == "wal"
    assert _another_thread_can_take_the_config_lock()

    with _ConfigLockHolder() as holder:
        assert holder.ask().result()[0] == "delete"


def test_a_stand_in_config_module_without_a_lock_is_read_as_before(monkeypatch):
    stand_in = types.SimpleNamespace(load_config_readonly=lambda: {"database": {"journal_mode": "delete"}})
    monkeypatch.setitem(sys.modules, "hermes_cli.config", stand_in)
    assert hermes_state_wal.resolve_journal_mode() == "delete"


def test_a_stand_in_config_module_without_a_reader_answers_wal(monkeypatch, tmp_path):
    stand_in = types.SimpleNamespace(get_hermes_home=lambda: tmp_path)
    monkeypatch.setitem(sys.modules, "hermes_cli.config", stand_in)
    assert hermes_state_wal.resolve_journal_mode() == "wal"
