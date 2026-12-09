"""The skill delivery at the end of each release: the full sync result, its record and the owner line.

The keyword test runs the real sync in a child process against a temporary role home and
built-in tree, set through ``HERMES_HOME`` and ``HERMES_BUNDLED_SKILLS``. The record tests
reach the module as ``ledger.<name>``, so a missing name fails that test on its own.
"""

import argparse
import asyncio
import contextlib
import errno
import hashlib
import io
import json
import os
import shutil
import signal
import sqlite3
import subprocess
import sys
import time
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from agent.skill_utils import ESSENTIAL_SKILLS
from gateway.platforms.base import BasePlatformAdapter, utf16_len
from hermes_cli import (
    build_info, kanban_db, profiles, release_cmd, release_host_actions, release_runner, release_unit, send_cmd,
)
from hermes_cli import owner_project_summary_events as summary_events
from hermes_cli import release_ledger as ledger
from hermes_cli.profiles import seed_profile_skills
from hermes_cli.subcommands.release import build_release_parser
from hermes_constants import mark_named_profile_deleted
from tools import send_message_senders as senders
# The run's and the recovery's own test hosts and helpers, as those files build them.
from tests.hermes_cli import test_release_recover as recover_tests
from tests.hermes_cli import test_release_run as run_tests

ESSENTIAL = sorted(ESSENTIAL_SKILLS)[0]
LEGACY_KEYS = ("copied", "updated", "skipped", "user_modified", "cleaned", "suppressed", "relocated",
               "total_bundled", "optional_provenance_backfilled", "shadowed_by_external", "skipped_opt_out")
# The child's code string of the call without the keyword, byte for byte as before the keyword.
BASE_CODE = ("import json; from tools.skills_sync import sync_skills; r = sync_skills(quiet=True); "
             "r = {k: r[k] for k in ('copied', 'updated', 'skipped', 'user_modified', 'cleaned', "
             "'suppressed', 'relocated', 'total_bundled', 'optional_provenance_backfilled', "
             "'shadowed_by_external', 'skipped_opt_out') if k in r}; print(json.dumps(r))")


@pytest.fixture
def role(tmp_path, monkeypatch):
    """One role's temporary home plus the release's built-in and optional trees."""
    home, bundled, optional = tmp_path / "home", tmp_path / "bundled", tmp_path / "optional"
    for path in (home / "skills", bundled, optional):
        path.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_BUNDLED_SKILLS", str(bundled))
    monkeypatch.setenv("HERMES_OPTIONAL_SKILLS", str(optional))
    return SimpleNamespace(home=home, skills=home / "skills", bundled=bundled, optional=optional)


def _write_skill(root: Path, rel: str, body: str) -> Path:
    folder = root / rel
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "SKILL.md").write_text(
        f"---\nname: {folder.name}\ndescription: test skill\n---\n{body}\n", encoding="utf-8")
    return folder


# ── The keyword: full_result ────────────────────────────────────────────────────────────

def test_full_result_returns_the_whole_sync_result_and_the_call_without_it_is_unchanged(
        role, monkeypatch, capsys):
    _write_skill(role.bundled, "tools/alpha", "v1")
    _write_skill(role.bundled, "tools/beta", "v1")

    plain = seed_profile_skills(role.home, quiet=True)
    assert isinstance(plain, dict) and plain
    assert list(plain) == [key for key in LEGACY_KEYS if key in plain]
    assert not {"kept", "refused", "not_seeded_by_marker"} & set(plain)

    full = seed_profile_skills(role.home, quiet=True, full_result=True)
    assert isinstance(full, dict)
    assert isinstance(full["kept"], list) and isinstance(full["refused"], list)
    assert isinstance(full["not_seeded_by_marker"], int)
    assert set(plain) <= set(full)
    assert capsys.readouterr().out == ""

    # Without the keyword the child process, the return value and every message stay as before.
    calls = []

    def exits_non_zero(*args, **kwargs):
        calls.append((args, kwargs))
        return subprocess.CompletedProcess(args[0], 3, stdout="", stderr="boom\n")

    monkeypatch.setattr(profiles.subprocess, "run", exits_non_zero)
    assert seed_profile_skills(role.home) is None
    assert capsys.readouterr().out == "⚠ Skill seeding returned exit code 3\n  boom\n"
    (args, kwargs), = calls
    assert args == ([sys.executable, "-c", BASE_CODE],)
    assert kwargs == {"env": {**os.environ, "HERMES_HOME": str(role.home)},
                      "cwd": str(Path(profiles.__file__).parent.parent.resolve()),
                      "capture_output": True, "text": True, "encoding": "utf-8", "errors": "replace",
                      "timeout": 60}
    assert seed_profile_skills(role.home, quiet=True, full_result=True) is None
    assert capsys.readouterr().out == ""

    def times_out(*args, **kwargs):
        raise subprocess.TimeoutExpired(args[0], kwargs["timeout"])

    monkeypatch.setattr(profiles.subprocess, "run", times_out)
    assert seed_profile_skills(role.home) is None
    assert capsys.readouterr().out == "⚠ Skill seeding timed out (60s)\n"
    assert seed_profile_skills(role.home, quiet=True, full_result=True) is None
    assert capsys.readouterr().out == ""


def test_full_result_refuses_a_deleted_role_home_in_the_child(served):
    """The child refuses a tombstoned role home before the sync can create anything in it, its
    tree gone or still there, so a stale role list cannot bring a deleted role back. A live
    role home still gets its result."""
    _write_skill(served.bundled, "tools/alpha", "v1")
    live, gone, left = served.home("live"), served.home("gone"), served.home("left")
    assert isinstance(seed_profile_skills(live, quiet=True, full_result=True), dict)
    assert (live / "skills" / "tools" / "alpha" / "SKILL.md").is_file()
    for home in (gone, left):
        mark_named_profile_deleted(home)
    shutil.rmtree(gone)
    before = sorted(left.rglob("*"))

    assert seed_profile_skills(gone, quiet=True, full_result=True) is None
    assert not gone.exists()
    assert seed_profile_skills(left, quiet=True, full_result=True) is None
    assert sorted(left.rglob("*")) == before


# ── The record: record_skill_delivery and last_skill_delivery ───────────────────────────

PAYLOAD = {
    "roles": [{"role": "default", "status": "refreshed", "updated": 1,
               "kept": [{"name": "alpha", "reason": "changed"}], "refused": [], "not_seeded_by_marker": 0}],
    "refreshed": 1, "failed": 0,
}
FAILED_PAYLOAD = {
    "roles": [{"role": "default", "status": "failed", "updated": 0, "kept": [], "refused": [],
               "not_seeded_by_marker": 0, "reason": "no result"}],
    "refreshed": 0, "failed": 1,
}


@pytest.fixture
def root(tmp_path, monkeypatch):
    """A Hermes root at ``<tmp>/.hermes``; nothing can resolve to the real home."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(home))
    return home


@pytest.fixture
def conn(root):
    connection = ledger.connect()
    yield connection
    connection.close()


def _commit(label: str) -> str:
    """A 40-hex id shaped like a git commit."""
    return hashlib.sha1(label.encode()).hexdigest()


def _accepted(conn, label: str, board: str = "") -> int:
    """Merge one change, a card of ``board`` when one is named, and accept the batch it joined;
    returns the batch id."""
    batch = ledger.record_merge(
        conn, merge_commit=_commit(label), pr_url="https://github.com/mtbitcr/hermes-agent/pull/1",
        reviewed_base=_commit(f"{label}-base"), reviewed_head=_commit(f"{label}-head"),
        reviewed_tree=_commit(f"{label}-tree"), tier=1, card_id=f"t_{_commit(label)[:8]}", board=board,
        on_main=True,
    )["batch"]
    return ledger.decide_release(
        conn, batch["batch_id"], decision="accepted", shown_digest=batch["digest"],
        expected_version=batch["version"], decision_ref="decisions-page:release",
    )["batch_id"]


def _begin(conn, batch_id: int, label: str) -> None:
    ledger.begin_release(conn, batch_id, prev=ledger.last_released(conn) or _commit("live"), new=_commit(label))


def _released(conn, label: str) -> int:
    batch_id = _accepted(conn, label)
    _begin(conn, batch_id, label)
    ledger.finish_release(conn, batch_id, outcome="released")
    return batch_id


def _counted(store: Path) -> tuple[int, int]:
    """(all events, skills_delivered events), read straight from the store file."""
    independent = sqlite3.connect(store.as_uri() + "?mode=ro", uri=True)
    try:
        return independent.execute(
            "SELECT COUNT(*), COALESCE(SUM(kind = 'skills_delivered'), 0) FROM release_events").fetchone()
    finally:
        independent.close()


def _sized(size: int) -> dict:
    """A payload whose compact JSON is exactly ``size`` bytes."""
    payload = {"roles": [{"role": ""}], "refreshed": 0, "failed": 0}
    payload["roles"][0]["role"] = "r" * (size - len(json.dumps(payload, separators=(",", ":"))))
    return payload


def test_record_skill_delivery_writes_one_row_and_last_skill_delivery_reads_the_newest(conn):
    assert ledger.last_skill_delivery(conn) is None
    first = _released(conn, "first")

    assert ledger.record_skill_delivery(conn, first, PAYLOAD) is None
    rows = conn.execute(
        "SELECT batch_id, payload FROM release_events WHERE kind = 'skills_delivered'").fetchall()
    assert [(row["batch_id"], json.loads(row["payload"])) for row in rows] == [(first, PAYLOAD)]
    assert ledger.last_skill_delivery(conn) == PAYLOAD

    second = _released(conn, "second")
    ledger.record_skill_delivery(conn, second, FAILED_PAYLOAD)
    assert _counted(ledger.ledger_path())[1] == 2
    assert ledger.last_skill_delivery(conn) == FAILED_PAYLOAD


def test_record_skill_delivery_refuses_an_unreleased_batch_an_oversized_payload_and_a_worker(
        conn, monkeypatch):
    store = ledger.ledger_path()
    batch_id = _accepted(conn, "accepted")
    with pytest.raises(ValueError):
        ledger.record_skill_delivery(conn, batch_id, PAYLOAD)
    _begin(conn, batch_id, "accepted")
    with pytest.raises(ValueError):
        ledger.record_skill_delivery(conn, batch_id, PAYLOAD)
    ledger.finish_release(conn, batch_id, outcome="failed")
    with pytest.raises(ValueError):
        ledger.record_skill_delivery(conn, batch_id, PAYLOAD)
    ledger.finish_release(conn, batch_id, outcome="restored")
    with pytest.raises(ValueError):
        ledger.record_skill_delivery(conn, batch_id, PAYLOAD)
    with pytest.raises(ValueError):
        ledger.record_skill_delivery(conn, 999, PAYLOAD)
    assert _counted(store)[1] == 0

    released = _released(conn, "released")
    before = _counted(store)
    with pytest.raises(ValueError):
        ledger.record_skill_delivery(conn, released, _sized(65537))
    assert _counted(store) == before
    ledger.record_skill_delivery(conn, released, _sized(65536))
    assert ledger.last_skill_delivery(conn) == _sized(65536)

    before = _counted(store)
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_0badc0de")
    with pytest.raises(PermissionError):
        ledger.record_skill_delivery(conn, released, PAYLOAD)
    assert _counted(store) == before


def test_under_the_worker_environment_the_record_is_the_roots_and_the_write_is_refused(root, monkeypatch):
    operator = ledger.connect()
    try:
        released = _released(operator, "released")
        ledger.record_skill_delivery(operator, released, PAYLOAD)
    finally:
        operator.close()
    store = root / "kanban" / "release_ledger.db"
    before = _counted(store)
    assert before[1] == 1

    # Exactly what the dispatcher injects into a worker it spawns.
    profile_home = root / "profiles" / "worker"
    board_dir = root / "kanban" / "boards" / "worker-board"
    profile_home.mkdir(parents=True)
    board_dir.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(profile_home))
    monkeypatch.setenv("HERMES_PROFILE", "worker")
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_0badc0de")
    monkeypatch.setenv("HERMES_KANBAN_DB", str(board_dir / "kanban.db"))
    monkeypatch.setenv("HERMES_KANBAN_BOARD", "worker-board")
    monkeypatch.setenv("HERMES_KANBAN_WORKSPACES_ROOT", str(board_dir / "workspaces"))

    assert ledger.ledger_path() == store
    worker = ledger.connect()
    try:
        with pytest.raises(PermissionError):
            ledger.record_skill_delivery(worker, released, FAILED_PAYLOAD)
        assert ledger.last_skill_delivery(worker) == PAYLOAD
    finally:
        worker.close()

    # Independent count, read straight from the one root store.
    assert _counted(store) == before
    assert not [path for path in profile_home.rglob("*") if "release" in path.name]
    assert not [path for path in board_dir.rglob("*") if "release" in path.name]


# ── The step: _deliver_skills ───────────────────────────────────────────────────────────

class _Actions:
    """The one part of the host actions the step uses: the served homes, the root first."""

    def __init__(self, homes=(), error=None):
        self.homes, self.error = list(homes), error

    def _served_homes(self):
        if self.error is not None:
            raise self.error
        return list(self.homes)


@pytest.fixture
def told(monkeypatch):
    """Every text the step sends the owner, in order."""
    sent = []
    monkeypatch.setattr(release_cmd, "_tell_owner", lambda text: sent.append(text))
    return sent


@pytest.fixture
def served(root, tmp_path, monkeypatch):
    """The release's built-in trees, and the root's role homes: ``home(name)`` makes one."""
    bundled, optional = tmp_path / "bundled", tmp_path / "optional"
    for path in (bundled, optional, root / "skills"):
        path.mkdir(parents=True)
    monkeypatch.setenv("HERMES_BUNDLED_SKILLS", str(bundled))
    monkeypatch.setenv("HERMES_OPTIONAL_SKILLS", str(optional))

    def home(name: str) -> Path:
        path = root / "profiles" / name
        (path / "skills").mkdir(parents=True)
        return path

    return SimpleNamespace(root=root, bundled=bundled, optional=optional, home=home)


DONE = "The release itself is done."
UNSAVED = "The skill record of this release could not be saved."


def _message(batch_id: int, *lines: str) -> str:
    """The owner's one message: its first line, then one line per thing to say."""
    return "\n".join([f"Team skills after release {batch_id}:", *lines])


def _unfinished(name: str) -> str:
    return f"{name}: the refresh did not finish, so this role keeps its earlier skills until the next release."


def _gone(name: str) -> str:
    return f"{name}: this role no longer exists, so it was not refreshed."


def _four(name: str) -> list[str]:
    """The three lines of a role whose result is FOUR_ITEMS: updated, kept and refused."""
    return [f"{name}: 1 skill updated.",
            f"{name}: kept as it is: beta (changed), gamma (backup present).",
            f"{name}: not updated: {ESSENTIAL} (link)."]


def _only_the_error_type(out: str, name: str, *hidden: str) -> None:
    """The journal holds one line, naming the error type and nothing of its message or path."""
    assert len(out.splitlines()) == 1 and name in out
    assert "/" not in out and "\\" not in out
    for text in hidden:
        assert text not in out


def test_the_role_list_that_cannot_be_read_records_nothing_and_tells_the_owner_one_line(
        conn, told, capsys):
    released = _released(conn, "released")
    store = ledger.ledger_path()
    before = _counted(store)

    error = OSError("cannot list /srv/secret/profiles")
    assert release_cmd._deliver_skills(released, _Actions(error=error)) is None

    _only_the_error_type(capsys.readouterr().out, "OSError", "cannot list", "secret")
    assert _counted(store) == before
    assert ledger.last_skill_delivery(conn) is None
    assert told == [f"Team skills after release {released}: the list of roles could not be read, "
                    "so no role was refreshed. The release itself is done."]


def test_each_role_gets_one_entry_and_one_line_and_a_role_without_a_result_is_failed(
        conn, served, told, capsys, monkeypatch, tmp_path):
    """The root role holds the marker and gets all four items from the real sync; the sync of
    ``broken`` exits non-zero and the one of ``slow`` passes its time limit."""
    released = _released(conn, "released")
    broken, slow = served.home("raphael-builder"), served.home("raphael-planner")
    for rel in ("tools/alpha", "tools/beta", "tools/gamma"):
        _write_skill(served.bundled, rel, "v1")
    assert sorted(seed_profile_skills(served.root, quiet=True)["copied"]) == ["alpha", "beta", "gamma"]
    (served.root / profiles.NO_BUNDLED_SKILLS_MARKER).write_text("opted out\n", encoding="utf-8")
    copies = served.root / "skills" / "tools"
    (copies / "beta" / "SKILL.md").write_text("the owner's own words\n", encoding="utf-8")
    shutil.copytree(copies / "gamma", copies / "gamma.bak")
    (tmp_path / "owner-category").mkdir()
    (served.root / "skills" / "core").symlink_to(tmp_path / "owner-category", target_is_directory=True)
    # The release: three changed built-ins, two new ones the marker holds back, and the essential.
    for rel in ("tools/alpha", "tools/beta", "tools/gamma"):
        _write_skill(served.bundled, rel, "v2")
    for rel in ("research/arxiv", "media/gif-search", f"core/{ESSENTIAL}"):
        _write_skill(served.bundled, rel, "new in this release")

    real_run = subprocess.run

    def child(*args, **kwargs):
        if kwargs["env"]["HERMES_HOME"] == str(broken):
            return subprocess.CompletedProcess(args[0], 1, stdout="", stderr=f"Traceback: {broken}\n")
        if kwargs["env"]["HERMES_HOME"] == str(slow):
            raise subprocess.TimeoutExpired(args[0], kwargs["timeout"])
        return real_run(*args, **kwargs)

    monkeypatch.setattr(profiles.subprocess, "run", child)
    assert release_cmd._deliver_skills(released, _Actions([served.root, broken, slow])) is None

    assert capsys.readouterr().out == ""
    row = ledger.last_skill_delivery(conn)
    kept = row["roles"][0]["kept"]
    assert sorted(kept, key=lambda item: item["name"]) == [
        {"name": "beta", "reason": "changed"}, {"name": "gamma", "reason": "backup present"}]
    no_result = {"status": "failed", "updated": 0, "kept": [], "refused": [], "not_seeded_by_marker": 0,
                 "reason": "no result"}
    assert row == {
        "roles": [{"role": "default", "status": "refreshed", "updated": 1, "kept": kept,
                   "refused": [{"name": ESSENTIAL, "reason": "link"}], "not_seeded_by_marker": 2},
                  {"role": "raphael-builder", **no_result}, {"role": "raphael-planner", **no_result}],
        "refreshed": 1, "failed": 2,
    }
    assert row["roles"][0]["not_seeded_by_marker"] == 2
    # The sync lists the kept skills in the order the file system lists the built-in folders, so the
    # message must follow the recorded order, whatever it is on this machine.
    kept_line = _kept_line("Raphael CEO", [(item["name"], item["reason"]) for item in kept])
    assert told == [_message(released, "Raphael CEO: 1 skill updated.", kept_line,
                             f"Raphael CEO: not updated: {ESSENTIAL} (link).",
                             _unfinished("Delivery and infrastructure"),
                             _unfinished("Planning and architecture"), DONE)]
    assert "official" not in json.dumps(row) and "/" not in json.dumps(row)
    assert "official" not in told[0] and "/" not in told[0] and str(tmp_path) not in told[0]
    assert "raphael-" not in told[0] and "marker" not in told[0] and "default" not in told[0]


def test_a_failed_role_gets_the_fixed_line_and_its_entry_keeps_its_reason(conn, served, told, capsys, monkeypatch):
    """Facts 4 and 5 for failed roles: the sync of the verifier exits non-zero, the one of the
    business role passes its time limit and the call for the designer raises. Each failed role gets
    its plain name and the one fixed line, with no cause, no path and no internal name."""
    released = _released(conn, "released")
    broken, slow, raising = (served.home("raphael-verifier"), served.home("raphael-business"),
                             served.home("raphael-designer"))
    started = _children(monkeypatch, {str(served.root): FOUR_ITEMS, str(broken): 1,
                                      str(slow): subprocess.TimeoutExpired(["python"], 60)})
    seeded = release_cmd.seed_profile_skills

    def seed(home, **options):
        if home == raising:
            raise RuntimeError(f"the sync broke in {home}")
        return seeded(home, **options)

    monkeypatch.setattr(release_cmd, "seed_profile_skills", seed)
    assert release_cmd._deliver_skills(released, _Actions([served.root, broken, slow, raising])) is None

    _only_the_error_type(capsys.readouterr().out, "RuntimeError", "the sync broke")
    assert started == [str(served.root), str(broken), str(slow)]
    row = ledger.last_skill_delivery(conn)
    assert row == {
        "roles": [_four_items_entry("default"), {"role": "raphael-verifier", **FAILED, "reason": "no result"},
                  {"role": "raphael-business", **FAILED, "reason": "no result"},
                  {"role": "raphael-designer", **FAILED, "reason": "RuntimeError"}],
        "refreshed": 1, "failed": 3,
    }
    assert told == [_message(released, *_four("Raphael CEO"), _unfinished("Independent verification"),
                             _unfinished("Business operations"), _unfinished("Product design"), DONE)]
    assert "/" not in told[0] and "official" not in told[0] and "RuntimeError" not in told[0]
    assert "Traceback" not in told[0] and "the sync broke" not in told[0]


def test_a_role_deleted_while_an_earlier_role_syncs_is_not_brought_back(conn, served, told, capsys, monkeypatch):
    """The role list is read once, and ``victim`` is deleted as ``hermes profile delete`` does it,
    its tombstone and then its tree, while the root's real sync runs. No sync starts in its home,
    the home stays gone, and its entry and its line say that the role no longer exists, by its
    plain name."""
    released = _released(conn, "released")
    victim = served.home("raphael-claude-worker")
    _write_skill(served.bundled, "tools/alpha", "v1")
    real_run, started = subprocess.run, []

    def child(*args, **kwargs):
        started.append(kwargs["env"]["HERMES_HOME"])
        if kwargs["env"]["HERMES_HOME"] == str(served.root):
            mark_named_profile_deleted(victim)
            shutil.rmtree(victim)
        return real_run(*args, **kwargs)

    monkeypatch.setattr(profiles.subprocess, "run", child)
    assert release_cmd._deliver_skills(released, _Actions([served.root, victim])) is None

    assert capsys.readouterr().out == ""
    assert not victim.exists()
    assert started == [str(served.root)]
    assert ledger.last_skill_delivery(conn) == {
        "roles": [{"role": "default", "status": "refreshed", "updated": 0, "kept": [], "refused": [],
                   "not_seeded_by_marker": 0},
                  {"role": "raphael-claude-worker", "status": "failed", "updated": 0, "kept": [], "refused": [],
                   "not_seeded_by_marker": 0, "reason": "unavailable"}],
        "refreshed": 1, "failed": 1,
    }
    assert told == [_message(released, _gone("Software engineering"), DONE)]


def test_a_record_that_cannot_be_written_prints_only_the_error_type_and_still_tells_the_owner(
        conn, served, told, capsys, monkeypatch):
    _write_skill(served.bundled, "tools/alpha", "v1")
    actions = _Actions([served.root])
    store = ledger.ledger_path()
    batch_id = _accepted(conn, "accepted")

    def delivered(error_type: str, *hidden: str) -> None:
        before = _counted(store)
        assert release_cmd._deliver_skills(batch_id, actions) is None
        _only_the_error_type(capsys.readouterr().out, error_type, *hidden)
        assert _counted(store) == before
        assert told == [f"Team skills after release {batch_id}: {UNSAVED}"]
        told.clear()

    delivered("ValueError", "not released")  # the batch is not released
    _begin(conn, batch_id, "accepted")
    ledger.finish_release(conn, batch_id, outcome="released")
    with monkeypatch.context() as worker:
        worker.setenv("HERMES_KANBAN_TASK", "t_0badc0de")
        delivered("PermissionError", "owner-only")  # a board worker's environment

    def unopened():
        raise sqlite3.OperationalError(f"unable to open database file {store}")

    monkeypatch.setattr(ledger, "connect", unopened)
    delivered("OperationalError", "unable to open")
    assert ledger.last_skill_delivery(conn) is None


def _result(updated=(), kept=(), refused=(), unseeded=0) -> dict:
    """A role's whole sync result as its child prints it with full_result."""
    return {"copied": [], "updated": list(updated), "total_bundled": 6, "not_seeded_by_marker": unseeded,
            "kept": [{"name": name, "reason": reason} for name, reason in kept],
            "refused": [{"name": name, "reason": reason} for name, reason in refused]}


def test_a_release_where_nothing_changed_tells_the_owner_nothing_and_saves_the_full_row(
        conn, served, told, capsys, monkeypatch):
    """Fact 3: every role refreshed with 0 updated, no kept and no refused skill. The count the
    marker holds back is never a reason to speak, so no message is sent, and the row holds every
    role with that count, as before."""
    released = _released(conn, "released")
    builder, planner = served.home("raphael-builder"), served.home("raphael-planner")
    started = _children(monkeypatch, {str(served.root): _result(unseeded=10), str(builder): _result(),
                                      str(planner): _result(unseeded=3)})

    assert release_cmd._deliver_skills(released, _Actions([served.root, builder, planner])) is None

    assert capsys.readouterr().out == ""
    assert started == [str(served.root), str(builder), str(planner)]
    assert told == []
    quiet = {"status": "refreshed", "updated": 0, "kept": [], "refused": []}
    assert ledger.last_skill_delivery(conn) == {
        "roles": [{"role": "default", **quiet, "not_seeded_by_marker": 10},
                  {"role": "raphael-builder", **quiet, "not_seeded_by_marker": 0},
                  {"role": "raphael-planner", **quiet, "not_seeded_by_marker": 3}],
        "refreshed": 3, "failed": 0,
    }


def test_an_empty_list_of_homes_sends_nothing_and_saves_an_empty_row(
        conn, told, capsys):
    released = _released(conn, "released")

    assert release_cmd._deliver_skills(released, _Actions([])) is None

    assert (capsys.readouterr().out, told) == ("", [])
    assert ledger.last_skill_delivery(conn) == {"roles": [], "refreshed": 0, "failed": 0}


def test_singular_and_plural_forms_and_the_order_of_a_roles_lines(conn, served, told, monkeypatch):
    """Facts 4 and 5: ``1 skill`` and ``k skills`` (never ``0``), kept and refused skills joined by
    a comma and a space, one line for each kind in the order updated, kept, refused, a role with
    nothing to say left out, and the order of the refresh."""
    released = _released(conn, "released")
    quiet, builder, planner = served.home("raphael-planner"), served.home("raphael-builder"), served.home("raphael-business")
    _children(monkeypatch, {
        str(served.root): _result(updated=["a"], kept=[("beta", "changed")]),
        str(quiet): _result(unseeded=5),
        str(builder): _result(updated=["a", "b", "c"], kept=[("x", "changed"), ("y", "backup present")],
                              refused=[("p", "link"), ("q", "link"), ("r", "link")]),
        str(planner): _result(refused=[("z", "link")]),
    })

    release_cmd._deliver_skills(released, _Actions([served.root, quiet, builder, planner]))

    assert told == [_message(
        released,
        "Raphael CEO: 1 skill updated.",
        "Raphael CEO: kept as it is: beta (changed).",
        "Delivery and infrastructure: 3 skills updated.",
        "Delivery and infrastructure: kept as it is: x (changed), y (backup present).",
        "Delivery and infrastructure: not updated: p (link), q (link), r (link).",
        "Business operations: not updated: z (link).",
    )]
    assert "0 skill" not in told[0] and "Planning" not in told[0]


def test_two_updated_skills_are_plural_and_a_kept_skill_alone_still_gets_its_message(
        conn, served, told, monkeypatch):
    released = _released(conn, "released")
    _children(monkeypatch, {str(served.root): _result(updated=["a", "b"])})
    release_cmd._deliver_skills(released, _Actions([served.root]))
    _children(monkeypatch, {str(served.root): _result(kept=[("beta", "changed")], unseeded=4)})
    release_cmd._deliver_skills(released, _Actions([served.root]))

    assert told == [_message(released, "Raphael CEO: 2 skills updated."),
                    _message(released, "Raphael CEO: kept as it is: beta (changed).")]


@pytest.mark.parametrize("name, plain", [
    ("raphael-planner", "Planning and architecture"),
    ("raphael-business", "Business operations"),
    ("raphael-designer", "Product design"),
    ("raphael-claude-worker", "Software engineering"),
    ("raphael-builder", "Delivery and infrastructure"),
    ("raphael-verifier", "Independent verification"),
    ("coder", "Another team role"),
    ("raphael-builder-2", "Another team role"),
    ("Raphael-Builder", "Another team role"),
    ("équipe-日本語", "Another team role"),
    ("raphael-ünï", "Another team role"),
])
def test_the_owner_sees_the_plain_name_of_a_role_and_never_its_internal_name(
        conn, served, told, monkeypatch, name, plain):
    released = _released(conn, "released")
    home = served.home(name)
    _children(monkeypatch, {str(served.root): _result(updated=["a"]), str(home): 1})

    release_cmd._deliver_skills(released, _Actions([served.root, home]))

    assert told == [_message(released, "Raphael CEO: 1 skill updated.", _unfinished(plain), DONE)]
    text = told[0]
    assert "raphael-" not in text and "Raphael-" not in text and "default" not in text
    assert "marker" not in text.lower() and "/" not in text and name not in text.replace(plain, "")
    assert ledger.last_skill_delivery(conn)["roles"][1]["role"] == name


def test_a_role_name_with_a_nul_is_one_more_team_role_and_never_reaches_the_owner(
        conn, served, told, monkeypatch):
    released = _released(conn, "released")
    odd = served.root / "profiles" / "raphael-\0builder"
    _children(monkeypatch, {str(served.root): _result()})

    release_cmd._deliver_skills(released, _Actions([served.root, odd]))

    assert len(told) == 1 and "\0" not in told[0] and "raphael-" not in told[0]
    first, second, last = told[0].splitlines()
    assert second.startswith("Another team role: ") and last == DONE
    assert ledger.last_skill_delivery(conn)["roles"][1]["role"] == "raphael-\0builder"


def test_multibyte_skill_names_and_reasons_reach_the_owner_unchanged(conn, served, told, monkeypatch):
    released = _released(conn, "released")
    _children(monkeypatch, {str(served.root): _result(
        kept=[("café-日本語", "changed"), ("naïve", "backup present")], refused=[("🙂-skill", "link")])})

    release_cmd._deliver_skills(released, _Actions([served.root]))

    assert told == [_message(
        released,
        "Raphael CEO: kept as it is: café-日本語 (changed), naïve (backup present).",
        "Raphael CEO: not updated: 🙂-skill (link).")]
    assert ledger.last_skill_delivery(conn)["roles"][0]["kept"][0] == {"name": "café-日本語", "reason": "changed"}


def test_a_result_without_its_kept_list_fails_only_that_role(conn, served, told, capsys, monkeypatch):
    """A result the step cannot read is a failed role with the one fixed line: nothing of the
    result, no key name, no path."""
    released = _released(conn, "released")
    broken = served.home("raphael-verifier")
    incomplete = _result(updated=["a"])
    del incomplete["kept"]
    _children(monkeypatch, {str(served.root): _result(updated=["a"]), str(broken): incomplete})

    release_cmd._deliver_skills(released, _Actions([served.root, broken]))

    _only_the_error_type(capsys.readouterr().out, "KeyError", "kept")
    assert told == [_message(released, "Raphael CEO: 1 skill updated.", _unfinished("Independent verification"),
                             DONE)]
    assert "KeyError" not in told[0] and "kept'" not in told[0]
    assert ledger.last_skill_delivery(conn)["roles"][1]["reason"] == "KeyError"


def test_an_unsaved_record_ends_the_message_and_a_failed_role_comes_before_it(
        conn, served, told, capsys, monkeypatch):
    """Fact 7 under a message: the store opens and the write fails. The last line is the record's,
    after ``The release itself is done.``; the ledger holds no row."""
    released = _released(conn, "released")
    broken = served.home("raphael-designer")
    _children(monkeypatch, {str(served.root): _result(updated=["a", "b"]), str(broken): 1})
    opened = []
    real_connect = ledger.connect

    def connect():
        opened.append(real_connect())
        return opened[-1]

    def refused(conn, batch_id, payload):
        raise sqlite3.OperationalError("disk I/O error on /srv/secret/release_ledger.db")

    monkeypatch.setattr(ledger, "connect", connect)
    monkeypatch.setattr(ledger, "record_skill_delivery", refused)

    release_cmd._deliver_skills(released, _Actions([served.root, broken]))

    assert len(opened) == 1
    _only_the_error_type(capsys.readouterr().out, "OperationalError", "disk I/O", "secret")
    assert told == [_message(released, "Raphael CEO: 2 skills updated.", _unfinished("Product design"), DONE,
                             UNSAVED)]
    assert "secret" not in told[0] and "OperationalError" not in told[0]
    assert ledger.last_skill_delivery(conn) is None


def test_an_unsaved_record_alone_is_one_line_and_an_interrupted_write_is_the_same_line(
        conn, served, told, capsys, monkeypatch):
    """Fact 7 under fact 3: nothing changed, the record is not saved, so the owner gets the one
    line that says so, and nothing about the skills."""
    released = _released(conn, "released")
    _children(monkeypatch, {str(served.root): _result(unseeded=10)})

    def interrupted(conn, batch_id, payload):
        raise KeyboardInterrupt

    monkeypatch.setattr(ledger, "record_skill_delivery", interrupted)
    release_cmd._deliver_skills(released, _Actions([served.root]))

    _only_the_error_type(capsys.readouterr().out, "KeyboardInterrupt")
    assert told == [f"Team skills after release {released}: {UNSAVED}"]
    assert len(told[0].splitlines()) == 1 and "marker" not in told[0]


def test_an_unreadable_role_list_never_adds_the_record_line_or_a_second_message(conn, told, capsys):
    released = _released(conn, "released")

    release_cmd._deliver_skills(released, _Actions(error=PermissionError("/srv/secret")))

    capsys.readouterr()
    assert told == [f"Team skills after release {released}: the list of roles could not be read, so no role "
                    "was refreshed. The release itself is done."]
    assert UNSAVED not in told[0]


# ── Owner decision 225 (i), point 2: a skill name with a technical text ─────────────────

TECHNICAL = "a skill with a technical name"
WORKER, WORKER_PLAIN = "raphael-claude-worker", "Software engineering"
UNSAFE_NAMES = [
    "raphael-builder", "RAPHAEL-PLANNER", "my-raphael-verifier-copy", "raphael-claude-worker", "default",
    "Default", "task-for-default", "default-theme", "/srv/secret/skills/x", "tools/alpha", "..\\x", "C:\\Users\\owner\\x", "../x", "~/skills", "~",
    "~/notes", "~\\x", "~user", "~user/x", "~root", "~日本", "~user_name", "~\0x",
    "..", "marker", "MARKER", "Marker-skill", "no-bundled-marker", "markers",
]


@pytest.mark.parametrize("raw", UNSAFE_NAMES)
def test_a_kept_skill_name_with_a_role_name_a_path_or_the_marker_word_is_a_skill_with_a_technical_name(
        conn, served, told, monkeypatch, raw):
    released = _released(conn, "released")
    home = served.home(WORKER)
    _children(monkeypatch, {str(served.root): _result(), str(home): _result(kept=[(raw, "changed"), ("beta", "backup present")])})

    release_cmd._deliver_skills(released, _Actions([served.root, home]))

    assert told == [_message(
        released, f"{WORKER_PLAIN}: kept as it is: {TECHNICAL} (changed), beta (backup present).")]
    assert raw.lower() not in told[0].lower()
    assert ledger.last_skill_delivery(conn)["roles"][1]["kept"][0] == {"name": raw, "reason": "changed"}


@pytest.mark.parametrize("raw, role_name, plain", [
    ("raphael-claude-worker", WORKER, WORKER_PLAIN),
    ("raphael-planner", WORKER, WORKER_PLAIN),
    ("coder", "coder", "Another team role"),
    ("Coder", "coder", "Another team role"),
    ("tools/x", WORKER, WORKER_PLAIN),
    ("marker", "coder", "Another team role"),
])
def test_a_refused_item_named_for_its_role_or_with_a_technical_text_is_a_skill_with_a_technical_name(
        conn, served, told, monkeypatch, raw, role_name, plain):
    """The refresh names the role as the refused item when a role's skill record cannot be read."""
    released = _released(conn, "released")
    home = served.home(role_name)
    _children(monkeypatch, {str(served.root): _result(), str(home): _result(refused=[(raw, "link"), ("beta", "nested")])})

    release_cmd._deliver_skills(released, _Actions([served.root, home]))

    assert told == [_message(released, f"{plain}: not updated: {TECHNICAL} (link), beta (nested).")]
    assert raw.lower() not in told[0].lower().replace(plain.lower(), "")
    assert ledger.last_skill_delivery(conn)["roles"][1]["refused"][0] == {"name": raw, "reason": "link"}


@pytest.mark.parametrize("name", [
    "alpha", "my_skill-2", "café-日本語", "🙂-skill", "hermes-agent", "market-research",
    "raphael", "a.b", "naïve", "x" * 200,
])
def test_an_ordinary_skill_name_is_shown_unchanged_in_both_kinds_of_line(conn, served, told, monkeypatch, name):
    released = _released(conn, "released")
    home = served.home("coder")
    _children(monkeypatch, {str(served.root): _result(),
                            str(home): _result(kept=[(name, "changed")], refused=[(name, "link")])})

    release_cmd._deliver_skills(released, _Actions([served.root, home]))

    assert told == [_message(released, f"Another team role: kept as it is: {name} (changed).",
                             f"Another team role: not updated: {name} (link).")]


# ── Review round 2, finding 2: every served role's identifier, root and unmapped roles included ──

ANOTHER = "Another team role"


@pytest.mark.parametrize("raw", ["task-for-default", "TASK-FOR-Default", "default-theme", "x-DEFAULT-y"])
def test_a_skill_name_holding_the_root_identifier_is_a_skill_with_a_technical_name_in_every_role(
        conn, served, told, monkeypatch, raw):
    released = _released(conn, "released")
    coder = served.home("coder")
    _children(monkeypatch, {
        str(served.root): _result(kept=[(raw, "changed")], refused=[(raw, "link")]),
        str(coder): _result(kept=[(raw, "changed")]),
    })

    release_cmd._deliver_skills(released, _Actions([served.root, coder]))

    assert told == [_message(released,
                             f"Raphael CEO: kept as it is: {TECHNICAL} (changed).",
                             f"Raphael CEO: not updated: {TECHNICAL} (link).",
                             f"{ANOTHER}: kept as it is: {TECHNICAL} (changed).")]
    assert raw.lower() not in told[0].lower()
    roles = ledger.last_skill_delivery(conn)["roles"]
    assert roles[0]["kept"] == [{"name": raw, "reason": "changed"}]
    assert roles[0]["refused"] == [{"name": raw, "reason": "link"}]
    assert roles[1]["kept"] == [{"name": raw, "reason": "changed"}]


@pytest.mark.parametrize("raw", ["task-for-test-checker", "TASK-FOR-Test-Checker", "test-checker", "x-test-checker-y"])
def test_a_skill_name_holding_the_identifier_of_another_served_unmapped_role_is_a_skill_with_a_technical_name(
        conn, served, told, monkeypatch, raw):
    released = _released(conn, "released")
    checker, coder = served.home("test-checker"), served.home("coder")
    _children(monkeypatch, {
        str(served.root): _result(kept=[(raw, "changed"), ("beta", "backup present")], refused=[(raw, "link")]),
        str(checker): _result(), str(coder): _result(kept=[(raw, "changed")]),
    })

    release_cmd._deliver_skills(released, _Actions([served.root, checker, coder]))

    assert told == [_message(released,
                             f"Raphael CEO: kept as it is: {TECHNICAL} (changed), beta (backup present).",
                             f"Raphael CEO: not updated: {TECHNICAL} (link).",
                             f"{ANOTHER}: kept as it is: {TECHNICAL} (changed).")]
    assert "test-checker" not in told[0].lower()
    roles = ledger.last_skill_delivery(conn)["roles"]
    assert roles[0]["kept"][0] == {"name": raw, "reason": "changed"}
    assert roles[0]["refused"] == [{"name": raw, "reason": "link"}]


def test_a_skill_name_with_the_identifier_of_a_role_that_is_not_served_is_an_ordinary_name(
        conn, served, told, monkeypatch):
    """Only the roles served in this release (and the seven named ones) are identifiers."""
    released = _released(conn, "released")
    _children(monkeypatch, {str(served.root): _result(kept=[("task-for-test-checker", "changed")])})

    release_cmd._deliver_skills(released, _Actions([served.root]))

    assert told == [_message(released, "Raphael CEO: kept as it is: task-for-test-checker (changed).")]


def test_an_empty_and_a_nul_skill_name_are_shown_as_they_are_when_no_identifier_is_in_them(
        conn, served, told, monkeypatch):
    released = _released(conn, "released")
    coder = served.home("coder")
    _children(monkeypatch, {str(served.root): _result(), str(coder): _result(kept=[("", "changed"), ("x\0y", "link")])})

    release_cmd._deliver_skills(released, _Actions([served.root, coder]))

    assert told == [_message(released, f"{ANOTHER}: kept as it is:  (changed), x\0y (link).")]


@pytest.mark.parametrize("raw, served_name", [("task-for-default", None), ("task-for-test-checker", "test-checker")])
def test_a_released_run_hides_an_identifier_inside_a_skill_name_of_the_real_refresh_results(
        run_root, served, steps, told, monkeypatch, raw, served_name):
    """The real refresh, in its own child: the root keeps a changed copy of a built-in skill whose
    name holds the root's identifier, or another served role's (a role with no plain name)."""
    batch_id = run_tests._accepted(1)["batch_id"]
    _bundled_alpha(served, "v1", name=raw)
    assert seed_profile_skills(run_root, quiet=True)["copied"]
    copy = run_root / "skills" / "tools" / "alpha" / "SKILL.md"
    copy.write_text(copy.read_text(encoding="utf-8") + "the owner's own words\n", encoding="utf-8")
    _bundled_alpha(served, "v2", name=raw)
    homes = [run_root, *([served.home(served_name)] if served_name else [])]
    host = run_tests.FakeHost()
    host._served_homes = lambda: homes

    _children_wait_on_the_real_clock(monkeypatch)
    code = run_tests._run(monkeypatch, host)

    _still_released(code, host, batch_id)
    assert told == [f"Release {batch_id} was released.",
                    _message(batch_id, f"Raphael CEO: kept as it is: {TECHNICAL} (changed).")]
    with contextlib.closing(ledger.connect()) as conn:
        assert ledger.last_skill_delivery(conn)["roles"][0]["kept"] == [{"name": raw, "reason": "changed"}]


# ── Review finding on 233 (a) point 3 (c): a card id in a skill name never reaches the owner ──

CARD_NAME = "Checklist t_0123abcd"
CARD_NAMES = [
    CARD_NAME, "Checklist T_0123ABCD", "Checklist t_0123AbCd", "t_0123abcd", "x-t_0123abcd-y", "t_0123abcd.",
    "Checklist\0t_0123abcd", "日本語 t_0123abcd café", "(t_0123abcd)",
]
NOT_CARD_NAMES = [
    "Checklist review", "t_0123abc", "t_0123abcde", "at_0123abcd", "t_0123abcg", "t_0123abcd1",
    "post_0123abcd", "set_up_tool", "git_0123abcd", "t0123abcd", "t-0123abcd", "tt_0123abcdé0",
]


@pytest.mark.parametrize("raw", CARD_NAMES)
def test_a_kept_or_refused_skill_name_with_a_card_id_is_a_skill_with_a_technical_name_and_the_ledger_keeps_it(
        conn, served, told, monkeypatch, raw):
    released = _released(conn, "released")
    coder = served.home("coder")
    _children(monkeypatch, {
        str(served.root): _result(kept=[(raw, "changed")], refused=[(raw, "link")]),
        str(coder): _result(kept=[(raw, "changed"), ("beta", "backup present")], refused=[("beta", "nested"), (raw, "link")]),
    })

    release_cmd._deliver_skills(released, _Actions([served.root, coder]))

    assert told == [_message(released,
                             f"Raphael CEO: kept as it is: {TECHNICAL} (changed).",
                             f"Raphael CEO: not updated: {TECHNICAL} (link).",
                             f"{ANOTHER}: kept as it is: {TECHNICAL} (changed), beta (backup present).",
                             f"{ANOTHER}: not updated: beta (nested), {TECHNICAL} (link).")]
    assert "t_0123abcd" not in told[0].lower()
    roles = ledger.last_skill_delivery(conn)["roles"]
    assert roles[0]["kept"] == [{"name": raw, "reason": "changed"}]
    assert roles[0]["refused"] == [{"name": raw, "reason": "link"}]
    assert roles[1]["kept"] == [{"name": raw, "reason": "changed"}, {"name": "beta", "reason": "backup present"}]
    assert roles[1]["refused"] == [{"name": "beta", "reason": "nested"}, {"name": raw, "reason": "link"}]


@pytest.mark.parametrize("name", NOT_CARD_NAMES)
def test_a_skill_name_that_only_looks_like_a_card_id_is_shown_unchanged_in_both_kinds_of_line(
        conn, served, told, monkeypatch, name):
    released = _released(conn, "released")
    coder = served.home("coder")
    _children(monkeypatch, {str(served.root): _result(),
                            str(coder): _result(kept=[(name, "changed")], refused=[(name, "link")])})

    release_cmd._deliver_skills(released, _Actions([served.root, coder]))

    assert told == [_message(released, f"{ANOTHER}: kept as it is: {name} (changed).",
                             f"{ANOTHER}: not updated: {name} (link).")]


def test_a_card_id_in_a_reason_is_a_technical_reason_and_is_never_shown(conn, served, told, monkeypatch):
    """Only the skill name is checked for a card id; a reason is already one of the fixed words."""
    released = _released(conn, "released")
    coder = served.home("coder")
    _children(monkeypatch, {str(served.root): _result(),
                            str(coder): _result(kept=[("alpha", "t_0123abcd")])})

    release_cmd._deliver_skills(released, _Actions([served.root, coder]))

    assert told == [_message(released, f"{ANOTHER}: kept as it is: alpha (a technical reason).")]
    assert "t_0123abcd" not in told[0]


@pytest.mark.parametrize("raw, shown", [(CARD_NAME, TECHNICAL), ("Checklist review", "Checklist review")])
def test_a_released_run_with_a_card_id_in_a_skill_name_tells_the_owner_one_skills_message_on_the_real_sender(
        run_root, served, telegram, wire, monkeypatch, raw, shown):
    """The real refresh in its own child, the real Telegram sender and its formatter, a fake bot: the
    root keeps a changed copy of a built-in skill whose display name holds a card id. The owner gets
    the release line and one skills message; the outcome stays released; the ledger keeps the name."""
    batch_id = run_tests._accepted(1)["batch_id"]
    monkeypatch.setattr(release_cmd, "_start_journeys", lambda: None)
    _bundled_alpha(served, "v1", name=raw)
    assert seed_profile_skills(run_root, quiet=True)["copied"]
    copy = run_root / "skills" / "tools" / "alpha" / "SKILL.md"
    copy.write_text(copy.read_text(encoding="utf-8") + "the owner's own words\n", encoding="utf-8")
    _bundled_alpha(served, "v2", name=raw)
    host = run_tests.FakeHost()
    host._served_homes = lambda: [run_root]

    _children_wait_on_the_real_clock(monkeypatch)
    code = run_tests._run(monkeypatch, host)

    _still_released(code, host, batch_id)
    skills = _message(batch_id, f"Raphael CEO: kept as it is: {shown} (changed).")
    assert wire.texts() == [telegram.formatted(f"Release {batch_id} was released."), telegram.formatted(skills)]
    assert [result.get("error") for result in wire.sent] == [None, None]
    assert "t_0123abcd" not in wire.texts()[1].lower()
    with contextlib.closing(ledger.connect()) as conn:
        assert ledger.last_skill_delivery(conn)["roles"][0]["kept"] == [{"name": raw, "reason": "changed"}]


# ── Review round 2, finding 3: a raw reason code never reaches the owner ────────────────

TECHNICAL_REASON = "a technical reason"
PLAIN_REASONS = ["changed", "unreadable", "link", "nested", "name", "overlap", "copy write failed",
                 "record write failed", "backup present"]


@pytest.mark.parametrize("reason", PLAIN_REASONS)
def test_a_reason_the_owner_already_reads_in_plain_words_is_shown_as_it_is(conn, served, told, monkeypatch, reason):
    released = _released(conn, "released")
    coder = served.home("coder")
    _children(monkeypatch, {str(served.root): _result(),
                            str(coder): _result(kept=[("a", reason)], refused=[("b", reason)])})

    release_cmd._deliver_skills(released, _Actions([served.root, coder]))

    assert told == [_message(released, f"{ANOTHER}: kept as it is: a ({reason}).",
                             f"{ANOTHER}: not updated: b ({reason}).")]


@pytest.mark.parametrize("reason", ["hub_lock", "disk_full", "", "x/y", "Changed", "réason-日本語", "a\0b", "changed "])
def test_any_other_reason_is_a_technical_reason_for_the_owner_and_the_ledger_keeps_the_raw_one(
        conn, served, told, monkeypatch, reason):
    released = _released(conn, "released")
    coder = served.home("coder")
    _children(monkeypatch, {str(served.root): _result(),
                            str(coder): _result(kept=[("a", reason)], refused=[("b", reason)])})

    release_cmd._deliver_skills(released, _Actions([served.root, coder]))

    assert told == [_message(released, f"{ANOTHER}: kept as it is: a ({TECHNICAL_REASON}).",
                             f"{ANOTHER}: not updated: b ({TECHNICAL_REASON}).")]
    role = ledger.last_skill_delivery(conn)["roles"][1]
    assert role["kept"] == [{"name": "a", "reason": reason}] and role["refused"] == [{"name": "b", "reason": reason}]


def test_the_real_refresh_that_gives_hub_lock_shows_a_technical_reason_and_the_ledger_keeps_hub_lock(
        conn, served, told, monkeypatch):
    """An exact copy of the planner's role skill is already in place and the hub lock cannot be
    read: the real refresh, in its own child, keeps it with the reason ``hub_lock``."""
    released = _released(conn, "released")
    planner = served.home("raphael-planner")
    shutil.copytree(Path(release_cmd.__file__).parent.parent / "role-skills" / "raphael-planner" / "team-operations"
                    / "handing-build-work", planner / "skills" / "team-operations" / "handing-build-work")
    hub = planner / "skills" / ".hub"
    hub.mkdir()
    (hub / "lock.json").write_bytes(b'{"version": 1, "inst')

    release_cmd._deliver_skills(released, _Actions([served.root, planner]))

    assert told == [_message(
        released, f"Planning and architecture: kept as it is: handing-build-work ({TECHNICAL_REASON}).")]
    assert "hub_lock" not in told[0]
    assert ledger.last_skill_delivery(conn)["roles"][1]["kept"] == [
        {"name": "handing-build-work", "reason": "hub_lock"}]


# ── Owner decision 225 (i), point 1: one message only ───────────────────────────────────

ROLES = [("raphael-planner", "Planning and architecture"), ("raphael-business", "Business operations"),
         ("raphael-designer", "Product design"), (WORKER, WORKER_PLAIN),
         ("raphael-builder", "Delivery and infrastructure"), ("raphael-verifier", "Independent verification")]


@pytest.fixture
def telegram(monkeypatch):
    """The sender's own Telegram formatter and splitter, run offline (the bot library is not needed
    for them: only its ``ParseMode`` names are, and the tests that send replace them as well)."""
    constants = types.ModuleType("telegram.constants")
    constants.ParseMode = SimpleNamespace(HTML="HTML", MARKDOWN_V2="MarkdownV2")
    package = types.ModuleType("telegram")
    package.constants = constants
    monkeypatch.setitem(sys.modules, "telegram", package)
    monkeypatch.setitem(sys.modules, "telegram.constants", constants)

    def formatted(text: str) -> str:
        return senders._telegram_format(text)[0]

    def chunks(text: str) -> list[str]:
        return BasePlatformAdapter.truncate_message(formatted(text), 4096, len_fn=utf16_len)

    return SimpleNamespace(formatted=formatted, chunks=chunks, size=lambda text: utf16_len(formatted(text)))


def _bulk(count: int, prefix: str = "skill") -> list[tuple[str, str]]:
    return [(f"{prefix}-{index:02d}", "changed") for index in range(count)]


def _kept_line(plain: str, items) -> str:
    return f"{plain}: kept as it is: " + ", ".join(f"{name} ({reason})" for name, reason in items) + "."


def _plain(name: str) -> str:
    """A skill name without its formatting marks, by the rule of the owner facts, point 3: each of
    ``* ~ ` | [ ]`` and each ``_`` that does not stand between two ASCII letters or digits."""
    def word(char: str) -> bool:
        return char in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"

    return "".join(
        char for index, char in enumerate(name)
        if char not in "*~`|[]" and not (char == "_" and not (
            0 < index < len(name) - 1 and word(name[index - 1]) and word(name[index + 1]))))


def _counts(plain: str, updated: int, kept: int, refused: int) -> str:
    return f"{plain}: {updated} skills updated, {kept} kept, {refused} not updated."


def _seven(served, answer) -> tuple[list[Path], dict]:
    """The root and the six named roles, each answered with ``answer(role)``."""
    homes = [served.root, *[served.home(name) for name, _ in ROLES]]
    names = ["default", *[name for name, _ in ROLES]]
    return homes, {str(home): answer(name) for home, name in zip(homes, names)}


def test_a_short_full_message_is_sent_whole_with_the_exact_text_of_fact_4(conn, served, told, monkeypatch, telegram):
    released = _released(conn, "released")
    _children(monkeypatch, {str(served.root): _result(updated=["a"], kept=[("beta", "changed")],
                                                      refused=[("gamma", "link")])})

    release_cmd._deliver_skills(released, _Actions([served.root]))

    assert told == [_message(released, "Raphael CEO: 1 skill updated.", "Raphael CEO: kept as it is: beta (changed).",
                             "Raphael CEO: not updated: gamma (link).")]
    assert len(telegram.chunks(told[0])) == 1


def test_a_message_too_long_for_one_telegram_message_is_one_short_message_and_the_ledger_keeps_all(
        conn, served, told, monkeypatch, telegram):
    """32 kept skills for each of 7 roles: the full text is more than one Telegram message through the
    real formatter and splitter; the owner gets one, with the counts and no skill name."""
    released = _released(conn, "released")
    homes, answers = _seven(served, lambda role: _result(kept=_bulk(32)))
    _children(monkeypatch, answers)
    full = _message(released, _kept_line("Raphael CEO", _bulk(32)),
                    *[_kept_line(plain, _bulk(32)) for _, plain in ROLES])
    assert len(telegram.chunks(full)) > 1

    release_cmd._deliver_skills(released, _Actions(homes))

    assert told == [_message(released, *[_counts(plain, 0, 32, 0) for plain in ["Raphael CEO", *[p for _, p in ROLES]]])]
    assert len(telegram.chunks(told[0])) == 1 and "skill-" not in told[0]
    assert DONE not in told[0] and UNSAVED not in told[0]
    row = ledger.last_skill_delivery(conn)
    assert [len(entry["kept"]) for entry in row["roles"]] == [32] * 7
    assert row["roles"][3]["kept"] == [{"name": name, "reason": reason} for name, reason in _bulk(32)]


def test_an_overflow_keeps_the_lines_of_a_failed_and_a_deleted_role_and_the_last_line(
        conn, served, told, monkeypatch, telegram):
    released = _released(conn, "released")
    names = ["raphael-planner", "raphael-business", "raphael-designer", WORKER, "raphael-builder"]
    homes = [served.root, *[served.home(name) for name in names if name != "raphael-designer"]]
    gone = served.root / "profiles" / "raphael-designer"  # no home: deleted since the list was read
    homes.insert(3, gone)
    answers = {str(home): _result(kept=_bulk(60)) for home in homes}
    answers[str(homes[2])] = 1  # the refresh of "raphael-business" gives no result
    _children(monkeypatch, answers)
    full = _message(released, _kept_line("Raphael CEO", _bulk(60)), _kept_line("Planning and architecture", _bulk(60)),
                    _unfinished("Business operations"), _gone("Product design"),
                    _kept_line(WORKER_PLAIN, _bulk(60)), _kept_line("Delivery and infrastructure", _bulk(60)), DONE)
    assert len(telegram.chunks(full)) > 1

    release_cmd._deliver_skills(released, _Actions(homes))

    assert told == [_message(
        released, _counts("Raphael CEO", 0, 60, 0), _counts("Planning and architecture", 0, 60, 0),
        _unfinished("Business operations"), _gone("Product design"), _counts(WORKER_PLAIN, 0, 60, 0),
        _counts("Delivery and infrastructure", 0, 60, 0), DONE)]
    assert len(telegram.chunks(told[0])) == 1


def test_an_overflow_of_changes_only_has_no_last_line(conn, served, told, monkeypatch, telegram):
    released = _released(conn, "released")
    homes, answers = _seven(served, lambda role: _result(updated=["a"], kept=_bulk(32)))
    _children(monkeypatch, answers)

    release_cmd._deliver_skills(released, _Actions(homes))

    assert len(told) == 1 and told[0].splitlines()[0] == f"Team skills after release {released}:"
    assert told[0].splitlines()[1:] == [_counts(plain, 1, 32, 0) for plain in ["Raphael CEO", *[p for _, p in ROLES]]]
    assert DONE not in told[0] and "release itself" not in told[0]


def test_an_overflow_gives_each_role_one_count_line_by_what_it_holds_and_none_to_a_role_with_nothing(
        conn, served, told, monkeypatch, telegram):
    """Only kept, only refused, only updated, all three, and nothing (no line); ``1 skills`` stays
    plural as written."""
    released = _released(conn, "released")
    names = ["raphael-planner", "raphael-business", "raphael-designer", WORKER]
    homes = [served.root, *[served.home(name) for name in names]]
    _children(monkeypatch, {
        str(homes[0]): _result(kept=_bulk(200)),
        str(homes[1]): _result(refused=[("a", "link"), ("b", "link"), ("c", "nested")]),
        str(homes[2]): _result(updated=["a", "b", "c"], unseeded=7),
        str(homes[3]): _result(unseeded=4),
        str(homes[4]): _result(updated=["a"], kept=[("x", "changed"), ("y", "changed")], refused=[("z", "link")]),
    })
    full = _message(released, _kept_line("Raphael CEO", _bulk(200)))
    assert len(telegram.chunks(full)) > 1

    release_cmd._deliver_skills(released, _Actions(homes))

    assert told == [_message(released, _counts("Raphael CEO", 0, 200, 0), _counts("Planning and architecture", 0, 0, 3),
                             _counts("Business operations", 3, 0, 0), _counts(WORKER_PLAIN, 1, 2, 1))]
    assert "Product design" not in told[0]


def _one_kept_text_of_size(telegram, batch_id: int, size: int, first: str | None = None) -> tuple[list[tuple[str, str]], str]:
    """The kept skills of one role whose full text is ``size`` UTF-16 units after the real formatter
    (the last name is padded with letters, which no formatter touches); ``first`` is one more name,
    which the owner reads in its plain form (the text holds it so)."""
    base = [*([(first, "changed")] if first else []), *[(f"s{index:03d}", "changed") for index in range(120)]]

    def text(pad: int) -> tuple[list[tuple[str, str]], str]:
        items = [*base, ("z" * pad, "changed")]
        return items, _message(batch_id, _kept_line("Raphael CEO", [(_plain(name), why) for name, why in items]))

    pad = 1 + size - telegram.size(text(1)[1])
    items, full = text(pad)
    assert telegram.size(full) == size
    return items, full


def test_a_message_just_at_the_limit_stays_whole_and_one_character_over_becomes_the_short_form(
        conn, served, told, monkeypatch, telegram):
    released = _released(conn, "released")
    items, full = _one_kept_text_of_size(telegram, released, 4096)
    over_items, over = _one_kept_text_of_size(telegram, released, 4097)
    assert len(telegram.chunks(full)) == 1 and len(telegram.chunks(over)) > 1

    _children(monkeypatch, {str(served.root): _result(kept=items)})
    release_cmd._deliver_skills(released, _Actions([served.root]))
    _children(monkeypatch, {str(served.root): _result(kept=over_items)})
    release_cmd._deliver_skills(released, _Actions([served.root]))

    assert told == [full, _message(released, _counts("Raphael CEO", 0, 121, 0))]


def test_the_limit_counts_utf16_units_so_a_text_of_astral_characters_overflows_at_half_the_length(
        conn, served, told, monkeypatch, telegram):
    released = _released(conn, "released")
    name = "🙂" * 2100
    full = _message(released, _kept_line("Raphael CEO", [(name, "changed")]))
    assert len(telegram.formatted(full)) < 4096 < telegram.size(full) and len(telegram.chunks(full)) > 1
    _children(monkeypatch, {str(served.root): _result(kept=[(name, "changed")])})

    release_cmd._deliver_skills(released, _Actions([served.root]))

    assert told == [_message(released, _counts("Raphael CEO", 0, 1, 0))]


def test_an_overflow_with_a_record_that_cannot_be_saved_ends_in_the_record_line(
        conn, served, told, capsys, monkeypatch, telegram):
    """The store opens and the write fails; a failed role's lines and the last line come before it."""
    released = _released(conn, "released")
    homes, answers = _seven(served, lambda role: 1 if role == "raphael-business" else _result(kept=_bulk(32)))
    _children(monkeypatch, answers)

    def refused(conn, batch_id, payload):
        raise sqlite3.OperationalError("disk I/O error on /srv/secret/release_ledger.db")

    monkeypatch.setattr(ledger, "record_skill_delivery", refused)
    release_cmd._deliver_skills(released, _Actions(homes))

    plains = ["Raphael CEO", *[plain for _, plain in ROLES]]
    assert told == [_message(released, *[_unfinished(p) if p == "Business operations" else _counts(p, 0, 32, 0)
                                         for p in plains], DONE, UNSAVED)]
    assert len(telegram.chunks(told[0])) == 1 and "secret" not in told[0]
    assert ledger.last_skill_delivery(conn) is None
    _only_the_error_type(capsys.readouterr().out, "OperationalError", "disk I/O", "secret")


def test_an_overflow_with_only_the_record_unsaved_is_the_short_form_of_fact_7(
        conn, served, told, monkeypatch, telegram):
    released = _released(conn, "released")
    homes, answers = _seven(served, lambda role: _result(kept=_bulk(32)))
    _children(monkeypatch, answers)
    monkeypatch.setattr(ledger, "record_skill_delivery", lambda *args: (_ for _ in ()).throw(OSError("full")))

    release_cmd._deliver_skills(released, _Actions(homes))

    assert told[0].splitlines()[-1] == UNSAVED and len(told) == 1 and DONE not in told[0]
    assert told[0].splitlines()[1] == _counts("Raphael CEO", 0, 32, 0)


@pytest.mark.parametrize("text", [
    "", "plain", "Team skills after release 3:\nRaphael CEO: kept as it is: x (changed).", "a" * 4095, "a" * 4096,
    "a" * 4097, "." * 2047, "." * 2048, "." * 2049, "(" * 2048, "(" * 2049, "🙂" * 2047, "🙂" * 2048, "🙂" * 2049,
    "é日本語" * 1000, "a" * 4095 + "🙂", "a_b-c.d (e)\n" * 300,
    "<b>" + "a" * 4000 + "</b>", "<b>" + "." * 4000 + "</b>", "*bold* _it_ `code` [link](http://x.y/z) " * 100,
    "# Title\n> quote\n||spoiler||\n~~gone~~\n" * 150, "```\n" + "a.b\\\n" * 600 + "```",
    "| a | b |\n|---|---|\n| 1 | 2 |\n" * 200, "x" * 4096 + "|", "Read | write", "|" * 2048, "|" * 2049, "a|" * 2048,
    "**b** " * 700, "a\0b" * 1000,
], ids=lambda text: f"{len(text)}-{text[:10]!r}")
def test_the_fit_measure_gives_the_exact_answer_of_the_real_formatter_and_splitter(telegram, text):
    assert release_cmd._fits_one_telegram_message(text) == (len(telegram.chunks(text)) == 1)


def test_a_text_the_real_formatter_cannot_count_does_not_fit_and_the_short_form_has_no_skill_name(
        conn, served, told, monkeypatch, telegram):
    with pytest.raises(UnicodeEncodeError):
        telegram.size("\ud800")
    released = _released(conn, "released")
    _children(monkeypatch, {str(served.root): _result(kept=[("a\ud800", "changed")])})

    release_cmd._deliver_skills(released, _Actions([served.root]))

    assert told == [_message(released, _counts("Raphael CEO", 0, 1, 0))]


def test_a_formatter_that_fails_gives_the_one_line_and_a_missing_telegram_library_the_full_text(
        conn, served, told, monkeypatch, telegram):
    """With the library missing the real sender sends nothing, so nothing is split: the full text
    stands. Any other failure of the formatter means no size is known, for any form: the one line."""
    released = _released(conn, "released")
    _children(monkeypatch, {str(served.root): _result(kept=[("beta", "changed")])})
    for error, expected in ((ImportError("telegram"), _message(released, "Raphael CEO: kept as it is: beta (changed).")),
                            (RuntimeError("boom"), ONE_LINE.format(released))):
        def broken(text, error=error):
            raise error
        monkeypatch.setattr(senders, "_telegram_format", broken)
        told.clear()

        release_cmd._deliver_skills(released, _Actions([served.root]))

        assert told == [expected]


# ── Review round 2, finding 1: the real sender, offline, with a fake bot that records its calls ──

ONE_LINE = "Team skills after release {}: many roles changed, see the release record. " + DONE
LONG = "k" * 100


class _Bot:
    """The sender's bot, replaced: every message the real ``_send_telegram`` hands it is recorded."""

    def __init__(self):
        self.calls = []

    async def send_message(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(message_id=len(self.calls))


@pytest.fixture
def wire(telegram, monkeypatch):
    """The owner message goes to the real ``_send_telegram`` (real formatter and splitter) and on
    to a fake bot; ``wire.texts`` are the texts of its calls, ``wire.sent`` the sender's results."""
    bot, sent = _Bot(), []
    monkeypatch.setattr(senders, "_telegram_bot", lambda token: bot)
    monkeypatch.setattr(release_cmd, "_tell_owner",
                        lambda text: sent.append(asyncio.run(senders._send_telegram("token", "123", text))))
    return SimpleNamespace(calls=bot.calls, sent=sent, texts=lambda: [call["text"] for call in bot.calls])


def _short_text(batch_id: int, parts) -> str:
    """The short per-role form of a scene (see ``_scene``)."""
    lines = [_unfinished(ANOTHER) if part == "failed" else _gone(ANOTHER) if part == "gone"
             else _counts(ANOTHER, part, 1, 0) for part in parts]
    return _message(batch_id, *lines, *([DONE] if any(isinstance(part, str) for part in parts) else []))


def _full_text(batch_id: int, parts) -> str:
    lines = []
    for index, part in enumerate(parts):
        if part == "failed":
            lines.append(_unfinished(ANOTHER))
        elif part == "gone":
            lines.append(_gone(ANOTHER))
        else:
            lines += ([f"{ANOTHER}: {part} skills updated."] if part else [])
            lines.append(_kept_line(ANOTHER, [(f"{LONG}{index:03d}", "changed")]))
    return _message(batch_id, *lines, *([DONE] if any(isinstance(part, str) for part in parts) else []))


def _scene(served, monkeypatch, parts) -> list[Path]:
    """The root (nothing to say) and one unmapped role for each part: ``"failed"`` (its refresh gives
    no result), ``"gone"`` (its home is deleted since the list was read), or a number ``u``: it
    updated ``u`` skills and keeps one skill with a long name."""
    homes, answers = [served.root], {str(served.root): _result()}
    for index, part in enumerate(parts):
        home = served.root / "profiles" / f"role-{index:03d}"
        homes.append(home)
        if part != "gone":
            (home / "skills").mkdir(parents=True)
        if part == "failed":
            answers[str(home)] = 1
        elif part != "gone":
            answers[str(home)] = _result(updated=["u"] * part, kept=[(f"{LONG}{index:03d}", "changed")])
    _children(monkeypatch, answers)
    return homes


def _parts_of_size(telegram, batch_id: int, size: int, fixed) -> list:
    """``fixed`` and then roles that keep one skill, so that the short form is exactly ``size``
    UTF-16 units after the real formatter: roles are added while they fit and the rest is made up
    by the digits of the updated counts."""
    parts = list(fixed)
    while telegram.size(_short_text(batch_id, [*parts, 0])) <= size:
        parts.append(0)
    for width in (10, 100):
        for index, part in enumerate(parts):
            if telegram.size(_short_text(batch_id, parts)) == size:
                return parts
            if isinstance(part, int) and part < width:
                parts[index] = width
    assert telegram.size(_short_text(batch_id, parts)) == size
    return parts


def _ledger_kept_all(conn, parts) -> None:
    roles = ledger.last_skill_delivery(conn)["roles"]
    assert [entry["status"] for entry in roles[1:]] == ["failed" if part in ("failed", "gone") else "refreshed"
                                                        for part in parts]
    assert [entry["reason"] for entry in roles[1:] if entry["status"] == "failed"] == [
        "no result" if part == "failed" else "unavailable" for part in parts if isinstance(part, str)]
    for index, (entry, part) in enumerate(zip(roles[1:], parts)):
        if isinstance(part, int):
            assert entry["updated"] == part and entry["kept"] == [{"name": f"{LONG}{index:03d}", "reason": "changed"}]


SHAPES = {"many roles each keeping a skill": [], "many failed and deleted roles": ["failed"] * 12 + ["gone"] * 12}


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("delta", [-1, 0, 1])
def test_the_short_form_is_sent_up_to_the_real_limit_and_one_line_above_it(
        conn, served, wire, telegram, monkeypatch, shape, delta):
    """At the real boundary: the short form of ``4096 - 1``, ``4096`` units is one call with that
    text; of ``4097`` units it is one call with the one line. The ledger row keeps every role."""
    released = _released(conn, "released")
    parts = _parts_of_size(telegram, released, 4096 + delta, SHAPES[shape])
    assert len(telegram.chunks(_full_text(released, parts))) > 1
    homes = _scene(served, monkeypatch, parts)

    release_cmd._deliver_skills(released, _Actions(homes))

    expected = _short_text(released, parts) if delta <= 0 else ONE_LINE.format(released)
    assert wire.texts() == [telegram.formatted(expected)] and len(wire.calls) == 1
    assert [result.get("error") for result in wire.sent] == [None]
    assert (len(telegram.chunks(_short_text(released, parts))) == 1) == (delta <= 0)
    assert wire.calls[0]["parse_mode"] == "MarkdownV2"
    _ledger_kept_all(conn, parts)


@pytest.mark.parametrize("failed, gone, whole", [
    (10, 10, True), (0, 0, True), (40, 0, False), (0, 40, True), (25, 25, False), (60, 60, False)])
def test_many_failed_or_deleted_roles_are_one_call_whole_or_one_line(
        conn, served, wire, telegram, monkeypatch, failed, gone, whole):
    released = _released(conn, "released")
    parts = ["failed"] * failed + ["gone"] * gone
    homes = _scene(served, monkeypatch, parts)
    assert (len(telegram.chunks(_full_text(released, parts))) == 1) == whole

    release_cmd._deliver_skills(released, _Actions(homes))

    expected = _full_text(released, parts) if whole else ONE_LINE.format(released)
    assert wire.texts() == ([telegram.formatted(expected)] if parts else [])
    assert len(wire.calls) == (1 if parts else 0)
    _ledger_kept_all(conn, parts)


def test_the_one_line_is_the_only_line_even_with_a_failed_role_and_has_no_name_or_count(
        conn, served, wire, telegram, monkeypatch):
    released = _released(conn, "released")
    parts = ["failed", *[1] * 70]
    homes = _scene(served, monkeypatch, parts)
    assert len(telegram.chunks(_short_text(released, parts))) > 1

    release_cmd._deliver_skills(released, _Actions(homes))

    assert wire.texts() == [telegram.formatted(ONE_LINE.format(released))] and len(wire.calls) == 1
    assert len(ONE_LINE.format(released).splitlines()) == 1 and LONG not in wire.texts()[0]
    _ledger_kept_all(conn, parts)


def test_the_one_line_ends_in_the_record_sentence_when_the_record_cannot_be_saved(
        conn, served, wire, telegram, monkeypatch):
    released = _released(conn, "released")
    parts = [1] * 70
    homes = _scene(served, monkeypatch, parts)
    assert len(telegram.chunks(_short_text(released, parts))) > 1
    monkeypatch.setattr(ledger, "record_skill_delivery", lambda *args: (_ for _ in ()).throw(OSError("full")))

    release_cmd._deliver_skills(released, _Actions(homes))

    assert wire.texts() == [telegram.formatted(f"{ONE_LINE.format(released)} {UNSAVED}")] and len(wire.calls) == 1
    assert "\n" not in wire.texts()[0]


@pytest.mark.parametrize("size, whole", [(4095, True), (4096, True), (4097, False)])
@pytest.mark.parametrize("first", [
    None, "Read | write", "a|b|c", "||spoiler||", "*bold* _it_ `code", "x ~~gone~~ [l](x.y)",
    "<b>x<b>", "naïve 日本語 🙂", "# Title > quote",
])
def test_a_name_with_markdown_is_measured_in_its_plain_form_by_the_real_size_at_the_limit(
        conn, served, wire, telegram, monkeypatch, size, whole, first):
    """The choice is made by the real formatter and splitter alone, on the text the owner gets (the
    names in their plain form): the full text whose formatted form is 4095 or 4096 units is sent
    whole (one call, the real formatted text, the name in it); at 4097 the short form is."""
    released = _released(conn, "released")
    items, full = _one_kept_text_of_size(telegram, released, size, first)
    _children(monkeypatch, {str(served.root): _result(kept=items)})

    release_cmd._deliver_skills(released, _Actions([served.root]))

    expected = full if whole else _message(released, _counts("Raphael CEO", 0, len(items), 0))
    assert wire.texts() == [telegram.formatted(expected)] and len(wire.calls) == 1
    assert ("s000" in wire.texts()[0]) == whole
    assert [result.get("error") for result in wire.sent] == [None]
    assert [len(entry["kept"]) for entry in ledger.last_skill_delivery(conn)["roles"]] == [len(items)]


# ── The step in a release run and in a recovery ─────────────────────────────────────────

# A marked role's whole sync result as its child prints it with full_result: the four items.
FOUR_ITEMS = {
    "copied": [], "updated": ["alpha"], "user_modified": ["beta"], "total_bundled": 6,
    "kept": [{"name": "beta", "reason": "changed"}, {"name": "gamma", "reason": "backup present"}],
    "refused": [{"name": ESSENTIAL, "reason": "link"}], "not_seeded_by_marker": 2,
}
# A role whose sync gave no result, before its reason.
FAILED = {"status": "failed", "updated": 0, "kept": [], "refused": [], "not_seeded_by_marker": 0}
# How a run ends without releasing: its host, the batch's outcome and the run's exit status.
NOT_RELEASED = {
    "refused": (lambda: run_tests.FakeHost(origin=run_tests.PREV), "refused", 1),
    "restored": (lambda: run_tests.FakeHost(unhealthy={run_tests.NEW}), "restored",
                 release_unit.RESTORED_EXIT_STATUS),
    "failed": (lambda: run_tests.FakeHost(unhealthy={run_tests.NEW, run_tests.PREV}), "failed", 1),
    "stopped before the cutover": (  # SIGINT while the run waits for the drain
        lambda: run_tests.FakeHost(open_reads=3, at={("G10", 2): lambda: run_tests._stop_signal(signal.SIGINT)}),
        "refused", 1),
}


def _four_items_entry(role: str) -> dict:
    return {"role": role, "status": "refreshed", "updated": 1, "kept": FOUR_ITEMS["kept"],
            "refused": FOUR_ITEMS["refused"], "not_seeded_by_marker": 2}


@pytest.fixture
def run_root(root, tmp_path):
    """The root home with a run's release settings, as tests/hermes_cli/test_release_run.py
    writes them for its FakeHost and its Boundary."""
    settings = {**run_tests.SETTINGS, "venv_dir": str(run_tests._platform_environment(tmp_path, root))}
    (root / "config.yaml").write_text(yaml.safe_dump({"release": settings}))
    return root


@pytest.fixture
def recover_root(root, monkeypatch):
    """The root home with a recovery's release settings, as tests/hermes_cli/test_release_recover.py
    writes them; no wait between two reads of a readback sleeps."""
    (root / "config.yaml").write_text(yaml.safe_dump({"release": recover_tests.SETTINGS}))
    monkeypatch.setattr(release_runner, "_wait", lambda seconds: None)
    return root


@pytest.fixture
def steps(monkeypatch, told):
    """The step's calls, each noted as it starts with the record's outcomes, the pause and the
    owner's lines at that moment, then made; the start of the journeys is noted as "journeys"."""
    noted, real = [], release_cmd._deliver_skills

    def step(batch_id, actions):
        noted.append({"batch_id": batch_id, "actions": actions, "told": list(told),
                      "outcomes": [batch["outcome"] for batch in run_tests._batches()],
                      "pause": run_tests._sentinel()})
        real(batch_id, actions)

    monkeypatch.setattr(release_cmd, "_deliver_skills", step)
    monkeypatch.setattr(release_cmd, "_start_journeys", lambda: noted.append("journeys"))
    return noted


def _children(monkeypatch, answers: dict) -> list[str]:
    """Each role's sync child, answered at the process boundary by its home: a dict is printed by
    a child that exits 0, a number is a child's non-zero exit, an exception is raised by the call
    (a TimeoutExpired is the time limit). Any other process goes to the ``subprocess.run`` in place
    before. Returns the homes whose child started, in order."""
    started, before = [], subprocess.run

    def run(argv, **options):
        if argv[1:2] != ["-c"] or "from tools.skills_sync import sync_skills" not in argv[2]:
            return before(argv, **options)
        home = options["env"]["HERMES_HOME"]
        started.append(home)
        answer = answers[home]
        if isinstance(answer, BaseException):
            raise answer
        if isinstance(answer, int):
            return subprocess.CompletedProcess(argv, answer, "", f"Traceback: {home}\n")
        return subprocess.CompletedProcess(argv, 0, json.dumps(answer) + "\n", "")

    monkeypatch.setattr(subprocess, "run", run)
    return started


def _still_released(code: int, host, batch_id: int) -> None:
    """The run as it is without the step: exit 0, the batch released, its pause lifted, the
    checkout left at NEW, and no outcome or resume after them."""
    assert code == 0
    assert [(batch["batch_id"], batch["outcome"]) for batch in run_tests._batches()] == [(batch_id, "released")]
    assert run_tests._sentinel() is None
    assert (host.head, [result.outcome for result in host.results]) == (run_tests.NEW, ["released"])
    assert host.journal[-2:] == ["outcome released", "resume"]
    assert (host.journal.count("outcome released"), host.journal.count("resume")) == (1, 1)


def test_a_released_run_delivers_once_after_its_outcome_and_resume_and_before_the_journeys(
        run_root, steps, told, monkeypatch, capsys):
    """Each served home gets one entry: the root's sync brings the four items, the one of
    ``coder`` exits non-zero and the one of ``writer`` passes its time limit. The release stays as
    it was: released, exit 0, its pause lifted, nothing rolled back."""
    batch_id = run_tests._accepted(1)["batch_id"]
    broken, slow = run_root / "profiles" / "coder", run_root / "profiles" / "writer"
    for home in (broken, slow):
        home.mkdir(parents=True)
    host = run_tests.FakeHost()
    host._served_homes = lambda: [run_root, broken, slow]
    started = _children(monkeypatch, {str(run_root): FOUR_ITEMS, str(broken): 1,
                                      str(slow): subprocess.TimeoutExpired(["python"], 60)})

    code = run_tests._run(monkeypatch, host)

    released = f"Release {batch_id} was released."
    assert [note if note == "journeys" else "step" for note in steps] == ["step", "journeys"]
    call = steps[0]
    assert call.pop("actions") is host
    assert call == {"batch_id": batch_id, "told": [released], "outcomes": ["released"], "pause": None}
    _still_released(code, host, batch_id)
    assert started == [str(run_root), str(broken), str(slow)]
    with contextlib.closing(ledger.connect()) as conn:
        assert ledger.last_skill_delivery(conn) == {
            "roles": [_four_items_entry("default"), {"role": "coder", **FAILED, "reason": "no result"},
                      {"role": "writer", **FAILED, "reason": "no result"}],
            "refreshed": 1, "failed": 2,
        }
    assert told == [released, _message(batch_id, *_four("Raphael CEO"), _unfinished("Another team role"),
                                       _unfinished("Another team role"), DONE)]
    assert capsys.readouterr().out.endswith(f"Batch {batch_id} was released.\n")


def test_a_released_run_where_nothing_changed_tells_the_owner_only_that_it_was_released(
        run_root, steps, told, monkeypatch):
    batch_id = run_tests._accepted(1)["batch_id"]
    coder = run_root / "profiles" / "coder"
    coder.mkdir(parents=True)
    host = run_tests.FakeHost()
    host._served_homes = lambda: [run_root, coder]
    _children(monkeypatch, {str(run_root): _result(unseeded=10), str(coder): _result(unseeded=10)})

    code = run_tests._run(monkeypatch, host)

    _still_released(code, host, batch_id)
    assert told == [f"Release {batch_id} was released."]
    quiet = {"status": "refreshed", "updated": 0, "kept": [], "refused": [], "not_seeded_by_marker": 10}
    with contextlib.closing(ledger.connect()) as conn:
        assert ledger.last_skill_delivery(conn) == {
            "roles": [{"role": "default", **quiet}, {"role": "coder", **quiet}], "refreshed": 2, "failed": 0}


@pytest.mark.parametrize("case", list(NOT_RELEASED))
def test_a_run_that_does_not_release_never_delivers(run_root, steps, monkeypatch, case):
    host, outcome, code = NOT_RELEASED[case]
    batch_id = run_tests._accepted(1)["batch_id"]
    monkeypatch.setattr(release_runner, "_wait", lambda seconds: None)  # no readback wait sleeps

    assert run_tests._run(monkeypatch, host()) == code

    assert [(batch["batch_id"], batch["outcome"]) for batch in run_tests._batches()][0] == (batch_id, outcome)
    assert steps == []
    with contextlib.closing(ledger.connect()) as conn:
        assert ledger.last_skill_delivery(conn) is None


def test_a_recovery_that_ends_released_delivers_once_after_its_outcome_and_resume(
        recover_root, steps, told, monkeypatch):
    batch_id = recover_tests._stopped_midway()
    recover_tests._snapshots(recover_root, f"config/{recover_tests.NEW}")  # published before the cutover
    host = recover_tests.FakeHost()  # at NEW, which reads back
    host._served_homes = lambda: [recover_root]
    started = _children(monkeypatch, {str(recover_root): FOUR_ITEMS})

    assert recover_tests._command(monkeypatch, host, "recover", str(batch_id)) == 0

    released = f"Release {batch_id} was released."
    assert [note if note == "journeys" else "step" for note in steps] == ["step"]
    call = steps[0]
    assert call.pop("actions") is host
    assert call == {"batch_id": batch_id, "told": [released], "outcomes": ["released"], "pause": None}
    assert (recover_tests._batch(batch_id)["outcome"], recover_tests._sentinel(), host.calls) == (
        "released", None, [])
    assert started == [str(recover_root)]
    with contextlib.closing(ledger.connect()) as conn:
        assert ledger.last_skill_delivery(conn) == {
            "roles": [_four_items_entry("default")], "refreshed": 1, "failed": 0}
    assert told == [released, _message(batch_id, *_four("Raphael CEO"))]


def test_a_recovery_that_ends_released_tells_a_failed_role_its_four_items(recover_root, told, monkeypatch):
    """The sync of ``coder`` exits non-zero: the owner gets the root's three lines and the fixed
    line for the role, under the plain name of a role that is not on the Settings page."""
    batch_id = recover_tests._stopped_midway()
    recover_tests._snapshots(recover_root, f"config/{recover_tests.NEW}")  # published before the cutover
    coder = recover_root / "profiles" / "coder"
    coder.mkdir(parents=True)
    host = recover_tests.FakeHost()  # at NEW, which reads back
    host._served_homes = lambda: [recover_root, coder]
    started = _children(monkeypatch, {str(recover_root): FOUR_ITEMS, str(coder): 1})

    assert recover_tests._command(monkeypatch, host, "recover", str(batch_id)) == 0

    assert started == [str(recover_root), str(coder)]
    with contextlib.closing(ledger.connect()) as conn:
        row = ledger.last_skill_delivery(conn)
    assert row == {"roles": [_four_items_entry("default"), {"role": "coder", **FAILED, "reason": "no result"}],
                   "refreshed": 1, "failed": 1}
    assert told == [f"Release {batch_id} was released.",
                    _message(batch_id, *_four("Raphael CEO"), _unfinished("Another team role"), DONE)]


def test_a_recovery_that_ends_restored_never_delivers(recover_root, steps, monkeypatch):
    batch_id = recover_tests._stopped_midway()
    recover_tests._snapshots(recover_root, f"config/{recover_tests.NEW}")  # published before the cutover
    host = recover_tests._midway(recover_tests.NEW)  # NEW never reads back; PREV does after the restore

    code = recover_tests._command(monkeypatch, host, "recover", str(batch_id))

    assert (code, recover_tests._batch(batch_id)["outcome"]) == (release_unit.RESTORED_EXIT_STATUS, "restored")
    assert steps == []
    with contextlib.closing(ledger.connect()) as conn:
        assert ledger.last_skill_delivery(conn) is None


def test_a_run_whose_every_role_fails_still_ends_released(run_root, told, monkeypatch, capsys):
    """The root's sync exits non-zero, the one of ``coder`` passes its time limit and the one of
    ``writer`` is interrupted: every role is failed, and the run ends as it does without the step.
    Only the interrupt, an error inside the step, reaches the journal, by its type alone."""
    batch_id = run_tests._accepted(1)["batch_id"]
    coder, writer = run_root / "profiles" / "coder", run_root / "profiles" / "writer"
    for home in (coder, writer):
        home.mkdir(parents=True)
    host = run_tests.FakeHost()
    host._served_homes = lambda: [run_root, coder, writer]
    _children(monkeypatch, {str(run_root): 1, str(coder): subprocess.TimeoutExpired(["python"], 60),
                            str(writer): KeyboardInterrupt()})

    code = run_tests._run(monkeypatch, host)

    _still_released(code, host, batch_id)
    with contextlib.closing(ledger.connect()) as conn:
        assert ledger.last_skill_delivery(conn) == {
            "roles": [{"role": "default", **FAILED, "reason": "no result"},
                      {"role": "coder", **FAILED, "reason": "no result"},
                      {"role": "writer", **FAILED, "reason": "KeyboardInterrupt"}],
            "refreshed": 0, "failed": 3,
        }
    assert told == [f"Release {batch_id} was released.",
                    _message(batch_id, _unfinished("Raphael CEO"), _unfinished("Another team role"),
                             _unfinished("Another team role"), DONE)]
    assert capsys.readouterr().out.endswith(
        f"Batch {batch_id} was released.\nThe skills of role writer were not refreshed (KeyboardInterrupt).\n")


def test_a_run_whose_role_list_cannot_be_read_still_ends_released(run_root, told, monkeypatch, capsys):
    batch_id = run_tests._accepted(1)["batch_id"]
    host = run_tests.FakeHost()

    def unreadable():
        raise PermissionError(errno.EACCES, "Permission denied", "/srv/secret/.hermes/profiles")

    host._served_homes = unreadable
    started = _children(monkeypatch, {})

    code = run_tests._run(monkeypatch, host)

    _still_released(code, host, batch_id)
    out = capsys.readouterr().out
    assert out.endswith(f"Batch {batch_id} was released.\n"
                        "The skills were not delivered: the role list could not be read (PermissionError).\n")
    assert "secret" not in out and "Permission denied" not in out
    assert started == []
    with contextlib.closing(ledger.connect()) as conn:
        assert ledger.last_skill_delivery(conn) is None
    assert told == [f"Release {batch_id} was released.",
                    f"Team skills after release {batch_id}: the list of roles could not be read, so no"
                    " role was refreshed. The release itself is done."]


def test_a_run_whose_skill_record_cannot_be_saved_still_ends_released(run_root, told, monkeypatch, capsys):
    batch_id = run_tests._accepted(1)["batch_id"]
    host = run_tests.FakeHost()
    host._served_homes = lambda: [run_root]
    _children(monkeypatch, {str(run_root): FOUR_ITEMS})

    def unsaved(conn, batch_id, payload):
        raise sqlite3.OperationalError("disk I/O error on /srv/secret/.hermes/release_ledger.db")

    monkeypatch.setattr(ledger, "record_skill_delivery", unsaved)

    code = run_tests._run(monkeypatch, host)

    _still_released(code, host, batch_id)
    out = capsys.readouterr().out
    assert out.endswith(f"Batch {batch_id} was released.\nThe skill record could not be saved (OperationalError).\n")
    assert "secret" not in out and "disk I/O" not in out
    with contextlib.closing(ledger.connect()) as conn:
        assert ledger.last_skill_delivery(conn) is None
    assert told == [f"Release {batch_id} was released.",
                    _message(batch_id, *_four("Raphael CEO"), UNSAVED)]


def test_the_step_imports_nothing_after_the_units_stop(run_root, told, monkeypatch, telegram):
    """K6 for the step, as tests/hermes_cli/test_release_run.py checks it for the journeys start:
    it runs after the cutover, with the checkout moved to NEW, and it lists the roles, reads each
    role's result, writes its row and tells the owner with the modules loaded before. Each role's
    sync is its own process, answered here at that boundary. The size check runs the sender's own
    formatter (the ``telegram`` fixture lets it run), which loads the Telegram adapter when called."""
    batch_id = run_tests._accepted(1)["batch_id"]
    coder = run_root / "profiles" / "coder"
    coder.mkdir(parents=True)
    args = run_tests._parsed_run()
    boundary = run_tests.Boundary(run_root)
    boundary.stamp()  # the live gateway runs PREV
    answer = SimpleNamespace(status=200)  # the health address answers
    direct = SimpleNamespace(open=lambda url, timeout: contextlib.nullcontext(answer))
    monkeypatch.setattr(subprocess, "run", boundary.run)
    started = _children(monkeypatch, {str(run_root): FOUR_ITEMS, str(coder): FOUR_ITEMS})
    monkeypatch.setattr(build_info, "get_code_identity", lambda **_: {"sha": boundary.head})
    monkeypatch.setattr(release_host_actions, "_DIRECT", direct)
    monkeypatch.setattr(shutil, "disk_usage", lambda path: SimpleNamespace(free=8 * 1024**3))
    run_tests.Clock().install(monkeypatch)

    assert args.func(args) == 0
    assert started == [str(run_root), str(coder)]
    assert boundary.head == run_tests.NEW and boundary.modules_at_stop is not None
    assert set(sys.modules) - boundary.modules_at_stop == set()
    with contextlib.closing(ledger.connect()) as conn:
        assert ledger.last_skill_delivery(conn) == {
            "roles": [_four_items_entry("default"), _four_items_entry("coder")], "refreshed": 2, "failed": 0}
    assert told == [f"Release {batch_id} was released.",
                    _message(batch_id, *_four("Raphael CEO"), *_four("Another team role"))]


def _bundled_alpha(served, body: str, name: str = "../marker-alpha") -> None:
    folder = served.bundled / "tools" / "alpha"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: test skill\n---\n{body}\n", encoding="utf-8")


def _children_wait_on_the_real_clock(monkeypatch) -> None:
    """``run_tests._run`` puts a fake clock in the time module, and a real child's wait polls with
    ``time.sleep`` once its pipes close: a slow exit would spend the clock's call limit at once.
    Each process started here waits on the real functions, and the fake ones return after it."""
    real = {name: getattr(time, name) for name in ("sleep", "monotonic", "time")}
    before = subprocess.run

    def run(*args, **kwargs):
        fake = {name: getattr(time, name) for name in real}
        for name, value in real.items():
            setattr(time, name, value)
        try:
            return before(*args, **kwargs)
        finally:
            for name, value in fake.items():
                setattr(time, name, value)

    monkeypatch.setattr(subprocess, "run", run)


def test_a_released_run_hides_the_technical_names_of_the_real_refresh_results(
        run_root, served, steps, told, monkeypatch, tmp_path):
    """The real refresh, in its own child for each role, with no answer replaced: the root keeps a
    changed copy of a built-in skill whose own name holds a path and the word marker; the planner's
    skill record is a link, so the refresh names the role itself as the refused item. The owner reads
    neither; the ledger row holds both as the refresh gave them."""
    batch_id = run_tests._accepted(1)["batch_id"]
    _bundled_alpha(served, "v1")
    assert seed_profile_skills(run_root, quiet=True)["copied"]
    copy = run_root / "skills" / "tools" / "alpha" / "SKILL.md"
    copy.write_text(copy.read_text(encoding="utf-8") + "the owner's own words\n", encoding="utf-8")
    _bundled_alpha(served, "v2")
    planner = served.home("raphael-planner")
    (planner / profiles.NO_BUNDLED_SKILLS_MARKER).write_text("opted out\n", encoding="utf-8")
    shutil.rmtree(planner / "skills")
    (tmp_path / "elsewhere").mkdir()
    (planner / "skills").symlink_to(tmp_path / "elsewhere", target_is_directory=True)
    host = run_tests.FakeHost()
    host._served_homes = lambda: [run_root, planner]
    _children_wait_on_the_real_clock(monkeypatch)

    code = run_tests._run(monkeypatch, host)

    _still_released(code, host, batch_id)
    assert told == [f"Release {batch_id} was released.",
                    _message(batch_id, f"Raphael CEO: kept as it is: {TECHNICAL} (changed).",
                             f"Planning and architecture: not updated: {TECHNICAL} (link).")]
    assert "marker" not in told[1].lower() and "raphael-planner" not in told[1] and "/" not in told[1]
    with contextlib.closing(ledger.connect()) as conn:
        roles = ledger.last_skill_delivery(conn)["roles"]
    assert roles[0]["kept"] == [{"name": "../marker-alpha", "reason": "changed"}]
    assert roles[1]["refused"] == [{"name": "raphael-planner", "reason": "link"}]


def test_a_released_run_with_too_many_kept_skills_tells_the_owner_one_short_message(
        run_root, steps, told, monkeypatch, telegram):
    batch_id = run_tests._accepted(1)["batch_id"]
    homes = [run_root]
    for name, _ in ROLES:
        homes.append(run_root / "profiles" / name)
        homes[-1].mkdir(parents=True)
    host = run_tests.FakeHost()
    host._served_homes = lambda: homes
    _children(monkeypatch, {str(home): _result(kept=_bulk(32)) for home in homes})

    code = run_tests._run(monkeypatch, host)

    _still_released(code, host, batch_id)
    plains = ["Raphael CEO", *[plain for _, plain in ROLES]]
    assert told == [f"Release {batch_id} was released.",
                    _message(batch_id, *[_counts(plain, 0, 32, 0) for plain in plains])]
    assert len(telegram.chunks(told[1])) == 1
    with contextlib.closing(ledger.connect()) as conn:
        assert [len(entry["kept"]) for entry in ledger.last_skill_delivery(conn)["roles"]] == [32] * 7


# ── Existing readers ────────────────────────────────────────────────────────────────────

def test_existing_readers_ignore_a_skills_delivered_row(conn, capsys):
    """``hermes release status`` and the owner summary's release events read as before. The row
    is the newest event and belongs to the older batch, the one holding a card of the board: the
    last outcome stays the newer batch's, nothing more is counted, and the row only moves the
    summary's release cursor past it."""
    slug = "website"
    with kanban_db.connect_closing(summary_events._board_path(slug), board=slug, create=True):
        pass
    older = _accepted(conn, "older", board=slug)
    _begin(conn, older, "older")
    ledger.finish_release(conn, older, outcome="released")
    newer = _released(conn, "newer")
    project = SimpleNamespace(board_slug=slug)
    parser = argparse.ArgumentParser()
    build_release_parser(parser.add_subparsers())
    args = parser.parse_args(["release", "status"])

    assert args.func(args) == 0
    status = capsys.readouterr().out
    events = summary_events.read_events(project, summary_events.Cursors())
    assert status.splitlines()[-1] == f"Last outcome: batch {newer} was released."
    assert (events.material, events.urgent) == (0, 1)

    ledger.record_skill_delivery(conn, older, PAYLOAD)

    assert args.func(args) == 0
    assert capsys.readouterr().out == status
    after = summary_events.read_events(project, summary_events.Cursors())
    assert (after.material, after.urgent) == (0, 1)
    assert after.cursors.release > events.cursors.release
    assert summary_events.read_events(project, events.cursors) == summary_events.Batch(
        events.cursors._replace(release=after.cursors.release))


# ── Last repair (item 233 (a)), case A: the message never changes the reported outcome ───────

class _Stop(BaseException):
    """An interruption that is neither an Exception nor a KeyboardInterrupt."""


INTERRUPTIONS = [KeyboardInterrupt, SystemExit, _Stop, RuntimeError, OSError]
PREPARE_STEPS = ["build", "fit", "send"]


def _break_the_message(monkeypatch, step: str, error: BaseException) -> None:
    """Make one step of the skills message raise ``error``: the build of the text, the fit check right
    before the send, or the send itself (only of the skills text: the release's own line is sent)."""
    def raising(*args, **kwargs):
        raise error

    if step == "send":
        sent = release_cmd._tell_owner  # the recording one of the ``told`` fixture

        def send(text):
            if text.startswith("Team skills after release"):
                raise error
            sent(text)

        monkeypatch.setattr(release_cmd, "_tell_owner", send)
    else:
        monkeypatch.setattr(release_cmd, {"build": "_skills_message", "fit": "_fits_one_telegram_message"}[step],
                            raising)


@pytest.mark.parametrize("step", PREPARE_STEPS)
@pytest.mark.parametrize("interruption", INTERRUPTIONS)
def test_an_interruption_or_error_while_the_skills_message_is_prepared_leaves_a_release_as_it_was(
        run_root, steps, told, monkeypatch, capsys, step, interruption):
    batch_id = run_tests._accepted(1)["batch_id"]
    host = run_tests.FakeHost()
    host._served_homes = lambda: [run_root]
    _children(monkeypatch, {str(run_root): FOUR_ITEMS})
    _break_the_message(monkeypatch, step, interruption())

    code = run_tests._run(monkeypatch, host)

    _still_released(code, host, batch_id)
    assert steps[-1] == "journeys"  # the step after the skills message still runs
    assert told == [f"Release {batch_id} was released."]  # no skills message was sent
    with contextlib.closing(ledger.connect()) as conn:
        assert ledger.last_skill_delivery(conn) == {
            "roles": [_four_items_entry("default")], "refreshed": 1, "failed": 0}
    out = capsys.readouterr().out
    assert out.endswith(f"Batch {batch_id} was released.\n"
                        f"The owner was not told about the skills ({interruption.__name__}).\n")


@pytest.mark.parametrize("step", PREPARE_STEPS)
@pytest.mark.parametrize("interruption", INTERRUPTIONS)
def test_an_interruption_or_error_while_the_skills_message_is_prepared_leaves_a_recovery_that_succeeded_as_it_was(
        recover_root, told, monkeypatch, capsys, step, interruption):
    batch_id = recover_tests._stopped_midway()
    recover_tests._snapshots(recover_root, f"config/{recover_tests.NEW}")  # published before the cutover
    host = recover_tests.FakeHost()  # at NEW, which reads back
    host._served_homes = lambda: [recover_root]
    _children(monkeypatch, {str(recover_root): FOUR_ITEMS})
    _break_the_message(monkeypatch, step, interruption())

    code = recover_tests._command(monkeypatch, host, "recover", str(batch_id))

    assert code == 0
    assert (recover_tests._batch(batch_id)["outcome"], recover_tests._sentinel(), host.calls) == (
        "released", None, [])
    assert told == [f"Release {batch_id} was released."]
    with contextlib.closing(ledger.connect()) as conn:
        assert ledger.last_skill_delivery(conn) == {
            "roles": [_four_items_entry("default")], "refreshed": 1, "failed": 0}
    assert f"The owner was not told about the skills ({interruption.__name__})." in capsys.readouterr().out


@pytest.mark.parametrize("interruption", INTERRUPTIONS)
def test_an_interruption_while_the_unreadable_role_list_is_told_changes_nothing(
        conn, monkeypatch, capsys, interruption):
    released = _released(conn, "released")

    def raising(text):
        raise interruption()

    monkeypatch.setattr(release_cmd, "_tell_owner", raising)

    release_cmd._deliver_skills(released, _Actions(error=PermissionError(errno.EACCES, "denied")))

    out = capsys.readouterr().out
    assert out.endswith(f"The owner was not told about the skills ({interruption.__name__}).\n")
    assert ledger.last_skill_delivery(conn) is None


# ── Last repair (item 233 (a)), case B: the tier is chosen after the full text, right before the send ──

@pytest.fixture
def order(conn, served, monkeypatch, telegram):
    """Every step of the message in the order it happens: the record, the build of the full text and
    of the short form, each measure with the real formatter and splitter, and the send."""
    events = []
    real = {name: getattr(release_cmd, name) for name in
            ("_skills_message", "_short_skills_message", "_fits_one_telegram_message")}
    record = ledger.record_skill_delivery

    def saved(*args, **kwargs):
        events.append(("record",))
        return record(*args, **kwargs)

    def built(kind):
        def build(*args, **kwargs):
            text = real[kind](*args, **kwargs)
            events.append(("full" if kind == "_skills_message" else "short", text))
            return text
        return build

    def measured(text):
        events.append(("measure", text))
        return real["_fits_one_telegram_message"](text)

    monkeypatch.setattr(ledger, "record_skill_delivery", saved)
    monkeypatch.setattr(release_cmd, "_skills_message", built("_skills_message"))
    monkeypatch.setattr(release_cmd, "_short_skills_message", built("_short_skills_message"))
    monkeypatch.setattr(release_cmd, "_fits_one_telegram_message", measured)
    monkeypatch.setattr(release_cmd, "_tell_owner", lambda text: events.append(("send", text)))
    return events


def test_a_full_text_that_fits_is_built_then_measured_then_sent_verbatim_and_no_short_form_is_built(
        conn, served, order, monkeypatch):
    released = _released(conn, "released")
    _children(monkeypatch, {str(served.root): _result(updated=["a"], kept=[("beta", "changed")])})
    full = _message(released, "Raphael CEO: 1 skill updated.", "Raphael CEO: kept as it is: beta (changed).")

    release_cmd._deliver_skills(released, _Actions([served.root]))

    assert order == [("record",), ("full", full), ("measure", full), ("send", full)]


def test_a_full_text_that_does_not_fit_gives_the_short_form_built_and_measured_after_it(
        conn, served, order, monkeypatch, telegram):
    released = _released(conn, "released")
    homes, answers = _seven(served, lambda role: _result(kept=_bulk(32)))
    _children(monkeypatch, answers)
    full = _message(released, _kept_line("Raphael CEO", _bulk(32)), *[_kept_line(plain, _bulk(32)) for _, plain in ROLES])
    short = _message(released, *[_counts(plain, 0, 32, 0) for plain in ["Raphael CEO", *[p for _, p in ROLES]]])
    assert len(telegram.chunks(full)) > 1 and len(telegram.chunks(short)) == 1

    release_cmd._deliver_skills(released, _Actions(homes))

    assert order == [("record",), ("full", full), ("measure", full), ("short", short), ("measure", short),
                     ("send", short)]
    row = ledger.last_skill_delivery(conn)
    assert [len(entry["kept"]) for entry in row["roles"]] == [32] * 7  # the choice never changes the row


def test_a_short_form_that_does_not_fit_either_gives_the_one_line_and_the_row_stays_whole(
        conn, served, order, monkeypatch):
    released = _released(conn, "released")
    _children(monkeypatch, {str(served.root): _result(kept=[("beta", "changed")])})
    monkeypatch.setattr(release_cmd, "_fits_one_telegram_message", lambda text: order.append(("measure", text)) and False)

    release_cmd._deliver_skills(released, _Actions([served.root]))

    full = _message(released, "Raphael CEO: kept as it is: beta (changed).")
    short = _message(released, _counts("Raphael CEO", 0, 1, 0))
    assert order == [("record",), ("full", full), ("measure", full), ("short", short), ("measure", short),
                     ("send", ONE_LINE.format(released))]
    assert ledger.last_skill_delivery(conn)["roles"][0]["kept"] == [{"name": "beta", "reason": "changed"}]


def test_nothing_to_say_builds_no_short_form_measures_nothing_and_sends_nothing(
        conn, served, order, monkeypatch):
    released = _released(conn, "released")
    _children(monkeypatch, {str(served.root): _result(unseeded=3)})

    release_cmd._deliver_skills(released, _Actions([served.root]))

    assert order == [("record",), ("full", "")]


# ── Formatting marks in a skill name: the owner reads the plain form that the check read ────────

BOLD_CARD, BOLD_ROLE, BOLD_MARKER = "Checklist t_0123**abcd**", "Checklist raphael-**builder**", "Checklist **mark**er"
UNDERSCORE_CARD = "Checklist t_0123__abcd__"
# Each of these is clean as written; with its marks removed it holds a card id, an internal role name,
# a path or the word marker (the served roles of the scenes below are "coder" and "test-checker").
HIDDEN_NAMES = [
    BOLD_CARD, BOLD_ROLE, BOLD_MARKER, UNDERSCORE_CARD, "Checklist t_0123*abcd*", "Checklist t_0123~~abcd~~",
    "Checklist t_0123`abcd", "Checklist t_0123|abcd|", "Checklist t_0123[abcd]",
    "Checklist _t_0123abcd_", "t_0123**abcd**", "**t_0123abcd**", "T_0123**ABCD**",
    "raphael-**planner**", "raphael-b|uilder", "raphael-[verifier]", "de**fault**", "default_", "__default__",
    "mar*ker", "mar~ker", "mar`ker", "mar|ker", "mar[k]er", "MAR**KER**", "**marker**",
    ".*.", "*..*", "a*/*b", "a*\\*b", "test-**checker**", "Checklist\0t_0123**abcd**",
    "日本語 t_0123**abcd** café",
]
# A name with a mark and nothing technical, and the plain form the owner reads.
PLAIN_NAMES = [
    ("Notes **daily**", "Notes daily"), ("old ~~notes~~", "old notes"), ("co`de review", "code review"),
    ("a|b", "ab"), ("[link]", "link"), ("_it_", "it"), ("*bold*", "bold"), ("__init__", "init"),
    ("a__b", "ab"), ("_a", "a"), ("a_", "a"), ("t_", "t"), ("x_ y", "x y"), ("a-_b", "a-b"),
    ("é_è", "éè"), ("a_é", "aé"), ("日本_語", "日本語"), ("🙂_🙂", "🙂🙂"), ("a_*_b", "ab"),
    ("Notes\0**daily**", "Notes\0daily"), ("a_\0b", "a\0b"), ("x" * 200 + "**y**", "x" * 200 + "y"),
    ("***", ""), ("*", ""), ("[]", ""), ("naïve **café**", "naïve café"),
    # a leading "~" that is a mark, not a home path: a "~" or "~~" followed by a space or another mark, or a "~x~" pair
    ("~~old~~ notes", "old notes"), ("~ Old guide", " Old guide"), ("~~", ""), ("~old~ notes", "old notes"),
    ("~~日本~~ 語", "日本 語"), ("~ 🙂", " 🙂"), ("~\u00a0x", "\u00a0x"), ("~*bold*", "bold"), ("~_it_", "it"),
    # a mark inside the first token: not a home reference, so the plain form is shown
    ("~root*x", "rootx"), ("~root*x guide", "rootx guide"), ("~~root backup", "root backup"), ("~ root backup", " root backup"),
]
# A name that holds no mark: shown as it is (a single "_" between ASCII letters or digits stays).
UNMARKED_NAMES = ["code_review", "a_b_c", "snake_case_2", "1_2", "my_skill-2", "Notes daily", "alpha", "x_" + "y" * 100]


class _RefusingBot(_Bot):
    """A bot that refuses a message sent with a parse mode, as Telegram does for a text it cannot parse,
    and takes the plain-text fallback of the real sender."""

    async def send_message(self, **kwargs):
        self.calls.append(kwargs)
        if kwargs.get("parse_mode"):
            raise RuntimeError("Bad Request: can't parse entities in message text")
        return SimpleNamespace(message_id=len(self.calls))


@pytest.fixture
def refusing_wire(telegram, monkeypatch):
    """Like ``wire`` but the fake bot refuses every parsed message: ``texts`` are the texts of its
    calls, the formatted one first, then the plain-text fallback of the real sender."""
    bot, sent = _RefusingBot(), []
    monkeypatch.setattr(senders, "_telegram_bot", lambda token: bot)
    monkeypatch.setattr(release_cmd, "_tell_owner",
                        lambda text: sent.append(asyncio.run(senders._send_telegram("token", "123", text))))
    return SimpleNamespace(calls=bot.calls, sent=sent, texts=lambda: [call["text"] for call in bot.calls],
                           modes=lambda: [call.get("parse_mode") for call in bot.calls])


def _owner_must_not_read(*texts: str) -> None:
    for text in texts:
        folded = text.replace("\\", "").casefold()  # the formatted text escapes some characters
        assert "t_0123abcd" not in folded and "0123" not in folded and "abcd" not in folded
        assert "raphael-" not in folded and "marker" not in folded and "/" not in text


def test_the_owner_facts_rule_of_a_plain_form_holds_for_the_test_helper():
    assert _plain(BOLD_CARD) == "Checklist t_0123abcd" and _plain(UNDERSCORE_CARD) == "Checklist t_0123abcd"
    assert _plain("code_review") == "code_review" and _plain("a__b") == "ab" and _plain("_a_") == "a"
    assert _plain("é_è") == "éè" and _plain("1_2") == "1_2" and _plain("") == ""
    assert [_plain(raw) for raw, _ in PLAIN_NAMES] == [plain for _, plain in PLAIN_NAMES]
    assert [_plain(raw) for raw in UNMARKED_NAMES] == UNMARKED_NAMES


@pytest.mark.parametrize("raw", HIDDEN_NAMES)
def test_a_kept_or_refused_skill_whose_plain_form_is_technical_is_a_skill_with_a_technical_name_and_the_ledger_keeps_it(
        conn, served, told, monkeypatch, raw):
    released = _released(conn, "released")
    coder, checker = served.home("coder"), served.home("test-checker")
    _children(monkeypatch, {
        str(served.root): _result(kept=[(raw, "changed")], refused=[(raw, "link")]),
        str(coder): _result(kept=[(raw, "changed"), ("beta", "backup present")], refused=[("beta", "nested"), (raw, "link")]),
        str(checker): _result(),
    })

    release_cmd._deliver_skills(released, _Actions([served.root, coder, checker]))

    assert told == [_message(released,
                             f"Raphael CEO: kept as it is: {TECHNICAL} (changed).",
                             f"Raphael CEO: not updated: {TECHNICAL} (link).",
                             f"{ANOTHER}: kept as it is: {TECHNICAL} (changed), beta (backup present).",
                             f"{ANOTHER}: not updated: beta (nested), {TECHNICAL} (link).")]
    _owner_must_not_read(told[0])
    roles = ledger.last_skill_delivery(conn)["roles"]
    assert roles[0]["kept"] == [{"name": raw, "reason": "changed"}]
    assert roles[0]["refused"] == [{"name": raw, "reason": "link"}]
    assert roles[1]["kept"] == [{"name": raw, "reason": "changed"}, {"name": "beta", "reason": "backup present"}]
    assert roles[1]["refused"] == [{"name": "beta", "reason": "nested"}, {"name": raw, "reason": "link"}]


@pytest.mark.parametrize("raw", [BOLD_CARD, BOLD_ROLE, BOLD_MARKER, UNDERSCORE_CARD, "Checklist _t_0123abcd_",
                                 "~/notes", "~user", "~", "~root backup guide", "~alice notes", "~名前 notes",
                                 "~root\tbackup *guide*", "~root\0x guide"])
def test_the_real_sender_shows_a_skill_with_a_technical_name_in_the_formatted_text_and_in_the_plain_text_fallback(
        conn, served, refusing_wire, telegram, monkeypatch, raw):
    """The real ``_send_telegram`` with its formatter, a fake bot that refuses the parse, and so the real
    plain-text fallback (``_strip_mdv2``) that joins the pieces: neither text holds the card id, the role
    name or the word marker, and one message reaches the bot twice at most (parsed, then plain)."""
    released = _released(conn, "released")
    _children(monkeypatch, {str(served.root): _result(kept=[(raw, "changed")], refused=[("Checklist", "link")])})

    release_cmd._deliver_skills(released, _Actions([served.root]))

    text = _message(released, f"Raphael CEO: kept as it is: {TECHNICAL} (changed).",
                    "Raphael CEO: not updated: Checklist (link).")
    assert refusing_wire.texts() == [telegram.formatted(text), refusing_wire.texts()[1]]
    assert refusing_wire.modes()[0] is not None and refusing_wire.modes()[1] is None
    assert refusing_wire.texts()[1] == text  # the fallback strips the escapes and keeps the plain words
    assert [result.get("error") for result in refusing_wire.sent] == [None]
    _owner_must_not_read(*refusing_wire.texts())
    assert ledger.last_skill_delivery(conn)["roles"][0]["kept"] == [{"name": raw, "reason": "changed"}]


@pytest.mark.parametrize("raw, plain", PLAIN_NAMES)
def test_a_name_with_a_mark_and_nothing_technical_is_shown_by_its_plain_form_and_the_ledger_keeps_the_raw_name(
        conn, served, told, monkeypatch, raw, plain):
    released = _released(conn, "released")
    coder = served.home("coder")
    _children(monkeypatch, {str(served.root): _result(),
                            str(coder): _result(kept=[(raw, "changed"), ("beta", "backup present")],
                                                refused=[("beta", "nested"), (raw, "link")])})

    release_cmd._deliver_skills(released, _Actions([served.root, coder]))

    assert told == [_message(released, f"{ANOTHER}: kept as it is: {plain} (changed), beta (backup present).",
                             f"{ANOTHER}: not updated: beta (nested), {plain} (link).")]
    roles = ledger.last_skill_delivery(conn)["roles"]
    assert roles[1]["kept"] == [{"name": raw, "reason": "changed"}, {"name": "beta", "reason": "backup present"}]
    assert roles[1]["refused"] == [{"name": "beta", "reason": "nested"}, {"name": raw, "reason": "link"}]


@pytest.mark.parametrize("raw, plain", [("Notes **daily**", "Notes daily"), ("code_review", "code_review"),
                                        ("*a_b*", "a_b"), ("Notes\0**daily**", "Notes\0daily"),
                                        ("~~old~~ notes", "old notes"), ("~ Old guide", " Old guide")])
def test_the_real_sender_shows_the_plain_form_in_the_formatted_text_and_in_the_plain_text_fallback(
        conn, served, refusing_wire, telegram, monkeypatch, raw, plain):
    released = _released(conn, "released")
    _children(monkeypatch, {str(served.root): _result(kept=[(raw, "changed")])})

    release_cmd._deliver_skills(released, _Actions([served.root]))

    text = _message(released, f"Raphael CEO: kept as it is: {plain} (changed).")
    assert refusing_wire.texts() == [telegram.formatted(text), text]
    assert ledger.last_skill_delivery(conn)["roles"][0]["kept"] == [{"name": raw, "reason": "changed"}]


@pytest.mark.parametrize("name", UNMARKED_NAMES)
def test_an_ordinary_name_without_a_mark_stays_as_it_is_in_both_kinds_of_line_and_on_the_real_sender(
        conn, served, refusing_wire, telegram, monkeypatch, name):
    released = _released(conn, "released")
    _children(monkeypatch, {str(served.root): _result(kept=[(name, "changed")], refused=[(name, "link")])})

    release_cmd._deliver_skills(released, _Actions([served.root]))

    text = _message(released, f"Raphael CEO: kept as it is: {name} (changed).",
                    f"Raphael CEO: not updated: {name} (link).")
    assert refusing_wire.texts() == [telegram.formatted(text), text]


def test_the_plain_form_is_found_on_the_name_as_it_is_so_a_mark_in_one_name_never_changes_another(
        conn, served, told, monkeypatch):
    released = _released(conn, "released")
    names = [("a_b", "changed"), ("a__b", "changed"), ("_a_", "changed"), ("a_b_", "changed"), ("a_*b", "changed")]
    _children(monkeypatch, {str(served.root): _result(kept=names)})

    release_cmd._deliver_skills(released, _Actions([served.root]))

    assert told == [_message(released, "Raphael CEO: kept as it is: a_b (changed), ab (changed), a (changed),"
                                       " a_b (changed), ab (changed).")]
    assert [item["name"] for item in ledger.last_skill_delivery(conn)["roles"][0]["kept"]] == [n for n, _ in names]


def test_a_reason_with_a_mark_is_still_a_technical_reason_and_a_marked_name_is_still_plain(conn, served, told, monkeypatch):
    released = _released(conn, "released")
    _children(monkeypatch, {str(served.root): _result(kept=[("Notes **daily**", "*changed*")])})

    release_cmd._deliver_skills(released, _Actions([served.root]))

    assert told == [_message(released, "Raphael CEO: kept as it is: Notes daily (a technical reason).")]
    assert ledger.last_skill_delivery(conn)["roles"][0]["kept"] == [{"name": "Notes **daily**", "reason": "*changed*"}]


def test_a_name_of_marks_alone_is_shown_by_its_empty_plain_form_and_the_ledger_keeps_it(
        conn, served, told, monkeypatch):
    released = _released(conn, "released")
    _children(monkeypatch, {str(served.root): _result(refused=[("**", "link")])})

    release_cmd._deliver_skills(released, _Actions([served.root]))

    assert told == [_message(released, "Raphael CEO: not updated:  (link).")]
    assert ledger.last_skill_delivery(conn)["roles"][0]["refused"] == [{"name": "**", "reason": "link"}]


def test_a_marked_name_with_a_record_that_cannot_be_saved_is_still_plain_and_the_message_ends_in_the_record_line(
        conn, served, told, capsys, monkeypatch):
    released = _released(conn, "released")
    _children(monkeypatch, {str(served.root): _result(kept=[("Notes **daily**", "changed"), (BOLD_CARD, "changed")])})

    def refused(conn, batch_id, payload):
        raise sqlite3.OperationalError("disk I/O error on /srv/secret/release_ledger.db")

    monkeypatch.setattr(ledger, "record_skill_delivery", refused)
    release_cmd._deliver_skills(released, _Actions([served.root]))

    assert told == [_message(released, f"Raphael CEO: kept as it is: Notes daily (changed), {TECHNICAL} (changed).",
                             UNSAVED)]
    assert ledger.last_skill_delivery(conn) is None
    _only_the_error_type(capsys.readouterr().out, "OperationalError", "disk I/O", "secret")


def test_a_marked_name_in_a_message_too_long_for_one_telegram_message_gives_the_short_form_without_any_name(
        conn, served, told, monkeypatch, telegram):
    released = _released(conn, "released")
    kept = [(BOLD_CARD, "changed"), ("Notes **daily**", "changed"), *_bulk(400)]
    _children(monkeypatch, {str(served.root): _result(kept=kept)})

    release_cmd._deliver_skills(released, _Actions([served.root]))

    assert told == [_message(released, _counts("Raphael CEO", 0, 402, 0))]
    assert [item["name"] for item in ledger.last_skill_delivery(conn)["roles"][0]["kept"]][:2] == [
        BOLD_CARD, "Notes **daily**"]


def test_a_name_stored_by_the_previous_version_stays_as_it_was_and_a_new_delivery_adds_one_more_row(
        conn, served, told, monkeypatch):
    """The previous version stored every name as it was; the new one stores the same, and never
    reads or rewrites a row that is already in the record."""
    released = _released(conn, "released")
    old = {"roles": [{"role": "default", "status": "refreshed", "updated": 0,
                      "kept": [{"name": BOLD_CARD, "reason": "changed"}], "refused": [], "not_seeded_by_marker": 0,
                      "reason": "no result"}], "refreshed": 1, "failed": 0}
    ledger.record_skill_delivery(conn, released, old)
    before = conn.execute("SELECT id, payload FROM release_events WHERE kind = 'skills_delivered'").fetchall()
    _children(monkeypatch, {str(served.root): _result(kept=[("Notes **daily**", "changed")])})

    release_cmd._deliver_skills(released, _Actions([served.root]))

    rows = conn.execute("SELECT id, payload FROM release_events WHERE kind = 'skills_delivered' ORDER BY id").fetchall()
    assert [tuple(row) for row in rows[:1]] == [tuple(row) for row in before]
    assert json.loads(rows[0][1])["roles"][0]["kept"] == [{"name": BOLD_CARD, "reason": "changed"}]
    assert json.loads(rows[1][1])["roles"][0]["kept"] == [{"name": "Notes **daily**", "reason": "changed"}]
    assert told == [_message(released, "Raphael CEO: kept as it is: Notes daily (changed).")]


@pytest.mark.parametrize("interruption", INTERRUPTIONS)
def test_an_error_or_interruption_while_a_name_is_made_plain_sends_nothing_and_the_row_stays_whole(
        conn, served, told, capsys, monkeypatch, interruption):
    released = _released(conn, "released")
    _children(monkeypatch, {str(served.root): _result(kept=[("Notes **daily**", "changed")])})

    def raising(name):
        raise interruption()

    monkeypatch.setattr(release_cmd, "_plain_skill_name", raising)
    release_cmd._deliver_skills(released, _Actions([served.root]))

    assert told == []
    assert ledger.last_skill_delivery(conn)["roles"][0]["kept"] == [{"name": "Notes **daily**", "reason": "changed"}]
    assert capsys.readouterr().out == f"The owner was not told about the skills ({interruption.__name__}).\n"


@pytest.mark.parametrize("raw, shown", [(BOLD_CARD, TECHNICAL), ("Notes **daily**", "Notes daily")])
def test_a_released_run_with_a_mark_in_a_skill_name_tells_the_owner_one_skills_message_on_the_real_sender(
        run_root, served, telegram, refusing_wire, monkeypatch, raw, shown):
    """The real refresh in its own child, the real sender and its plain-text fallback, a fake bot that
    refuses the parse: the root keeps a changed copy of a built-in skill whose display name holds
    marks. The owner gets the release line and one skills message, each in its plain-text fallback;
    the outcome stays released; the ledger keeps the name as it is."""
    batch_id = run_tests._accepted(1)["batch_id"]
    monkeypatch.setattr(release_cmd, "_start_journeys", lambda: None)
    _bundled_alpha(served, "v1", name=raw)
    assert seed_profile_skills(run_root, quiet=True)["copied"]
    copy = run_root / "skills" / "tools" / "alpha" / "SKILL.md"
    copy.write_text(copy.read_text(encoding="utf-8") + "the owner's own words\n", encoding="utf-8")
    _bundled_alpha(served, "v2", name=raw)
    host = run_tests.FakeHost()
    host._served_homes = lambda: [run_root]

    _children_wait_on_the_real_clock(monkeypatch)
    code = run_tests._run(monkeypatch, host)

    _still_released(code, host, batch_id)
    skills = _message(batch_id, f"Raphael CEO: kept as it is: {shown} (changed).")
    release_line = f"Release {batch_id} was released."
    assert refusing_wire.texts() == [telegram.formatted(release_line), release_line,
                                     telegram.formatted(skills), skills]
    assert [result.get("error") for result in refusing_wire.sent] == [None, None]
    _owner_must_not_read(refusing_wire.texts()[2], refusing_wire.texts()[3])
    with contextlib.closing(ledger.connect()) as conn:
        assert ledger.last_skill_delivery(conn)["roles"][0]["kept"] == [{"name": raw, "reason": "changed"}]


# ── Review finding: a file directive that a mark removal builds inside a name, through the real `hermes send` ──

# Each of these is a skill name that holds, as written or with its marks removed, a `MEDIA:` file directive
# that the real send command takes out of the text before it formats it (the sender reads the word in any case).
DIRECTIVE_NAMES = [
    'Notes ME*DIA:"review-example.pdf" guide',       # the finding: a mark inside the word
    'Notes MEDIA:"review-example.pdf" guide',        # the directive as it is written, no mark at all
    'Notes me*dia:"review-example.pdf" guide', 'Notes media:"review-example.pdf" guide',
    "Notes MEDIA:'review-example.pdf' guide", "Notes ME*DIA:'review-example.pdf' guide",
    'Notes M|EDIA:"review-example.pdf" guide', 'Notes ME~DIA:"review-example.pdf" guide',
    'Notes MEDIA*:"review-example.pdf" guide', 'Notes MEDIA:*"review-example.pdf" guide',
    'Notes MEDIA:["review-example.pdf"] guide', 'Notes MEDIA: "review-example.pdf" guide',
    'Notes MEDIA:\n"review-example.pdf" guide',
    'Notes MEDIA:"rev*iew-exam|ple.pdf" guide',      # a mark inside the path
    'Notes MEDIA:"review-example*" guide', 'Notes MEDIA:"x" guide',
    'Notes ME*DIA:"日本語-ファイル.pdf" guide', 'Notes ME*DIA:"a\0b.pdf" guide', 'ME*DIA:"x.pdf"',
    'Notes ME*DIA:"review-example.pdf"', 'Notes ME*DIA:"a.pdf" and MEDIA:"b.pdf"',
    "Notes ME*DIA:/tmp/review-example.pdf guide", "Notes MEDIA:/tmp/review-example.pdf guide",   # a path: already technical
    "Notes me*dia:/tmp/review-example.pdf guide", "Notes MEDIA:~/review-example.pdf guide",
    "Notes MEDIA:C:*/review-example.pdf guide", "Notes MEDIA:/tm*p/review-example.pdf guide",
    "Notes MEDIA:C:\\review-example.pdf guide",
    # Review finding: the closing quote is followed by a delimiter of the sender, or ends the name; the path is normalized, not empty
    'Notes MEDIA:"review-example",guide', 'Notes MEDIA:"review-example";guide', 'Notes MEDIA:"review-example":guide',
    'Notes MEDIA:"review-example")guide', 'Notes MEDIA:"review-example"}guide', "Notes MEDIA:\"review-example\"'guide",
    'Notes MEDIA:"review-example""guide', 'Notes MEDIA:"review-example"\tguide', 'Notes MEDIA:"review-example"\nguide',
    'Notes MEDIA:"review-example"。guide', 'Notes MEDIA:"review-example"（guide）', 'Notes MEDIA:"review-example"MEDIA:guide',
    'Notes MEDIA:"review-example". guide', 'Notes MEDIA:"review-example".', 'Notes MEDIA:"review-example"',
    'Notes MEDIA:"review-example"*guide', 'Notes MEDIA:"review-example"_guide', 'Notes MEDIA:"review-example"[guide',
    'Notes MEDIA:" review-example " guide', 'Notes MEDIA:"..review-example.." guide', 'Notes MEDIA:"\'review-example\'" guide',
    'Notes MEDIA:". a" guide', 'Notes MEDIA:"日本" guide', 'Notes MEDIA:"日本"。 guide', 'Notes MEDIA:"~review-example" guide',
    "Notes MEDIA:'review-example'. guide", "Notes MEDIA:'review-example'",
    'Notes MEDIA:"~\0" guide',   # the `~` is a mark: the plain form holds the file "\0", which the sender takes
]
# These hold the word media, or `MEDIA:` with no quoted file, and no directive: they show as they are (plain form).
MEDIA_WORD_NAMES = [
    ("Social media kit", "Social media kit"), ("Media: guide", "Media: guide"), ("Notes MEDIA: guide", "Notes MEDIA: guide"),
    ("media-tools", "media-tools"), ("Notes **MEDIA** guide", "Notes MEDIA guide"), ("Notes ME*DIA: guide", "Notes MEDIA: guide"),
    ("Notes MEDIA:review-example.pdf guide", "Notes MEDIA:review-example.pdf guide"),
    ("Notes ME*DIA:review-example guide", "Notes MEDIA:review-example guide"),
    ("Notes ME*DIA", "Notes MEDIA"), ("Notes MEDIA:", "Notes MEDIA:"), ("Notes MEDIA:*", "Notes MEDIA:"),
    ('Notes "MEDIA" guide', 'Notes "MEDIA" guide'), ('Notes MEDIA "a.pdf" guide', 'Notes MEDIA "a.pdf" guide'),
    ('Notes MEDIA:"unclosed guide', 'Notes MEDIA:"unclosed guide'), ('Notes MEDIA:"" guide', 'Notes MEDIA:"" guide'),
    ("Notes MEDIA:'' guide", "Notes MEDIA:'' guide"),
    ("Notes multimedia:guide", "Notes multimedia:guide"), ("日本 media 語", "日本 media 語"), ("Notes MEDIA\0guide", "Notes MEDIA\0guide"),
    # Review finding: a quoted span the real sender does not take as a file stays as it is. The three names of the finding:
    ('Notes Media: " " guide', 'Notes Media: " " guide'), ('Notes Media: "..." guide', 'Notes Media: "..." guide'),
    ('Notes Media:"Daily"guide', 'Notes Media:"Daily"guide'),
    # an empty normalized path: nothing, whitespace, only dots, only quotes or only the trailing punctuation the sender strips
    ('Notes MEDIA:"\t" guide', 'Notes MEDIA:"\t" guide'), ('Notes MEDIA:"." guide', 'Notes MEDIA:"." guide'),
    ('Notes MEDIA:" . " guide', 'Notes MEDIA:" . " guide'), ('Notes MEDIA:",.;:)}]" guide', 'Notes MEDIA:",.;:)}" guide'),
    ("Notes MEDIA:\"'\" guide", "Notes MEDIA:\"'\" guide"), ("Notes MEDIA:'\"' guide", "Notes MEDIA:'\"' guide"),
    ("Notes MEDIA:'...' guide", "Notes MEDIA:'...' guide"), ("Notes MEDIA:' ' guide", "Notes MEDIA:' ' guide"),
    ('Notes MEDIA:" " ', 'Notes MEDIA:" " '), ('Notes MEDIA:"..."', 'Notes MEDIA:"..."'),
    # the closing quote is followed by a letter, a digit, a dot and a letter, a multibyte letter or a plain mark: no boundary
    ('Notes MEDIA:"review-example"guide', 'Notes MEDIA:"review-example"guide'),
    ("Notes MEDIA:'review-example'guide", "Notes MEDIA:'review-example'guide"),
    ('Notes MEDIA:"review-example"7', 'Notes MEDIA:"review-example"7'),
    ('Notes MEDIA:"review-example".guide', 'Notes MEDIA:"review-example".guide'),
    ('Notes MEDIA:"review-example"-guide', 'Notes MEDIA:"review-example"-guide'),
    ('Notes MEDIA:"日本"語 guide', 'Notes MEDIA:"日本"語 guide'), ('Notes MEDIA:"日本"é', 'Notes MEDIA:"日本"é'),
]


@pytest.fixture
def real_send(telegram, root, monkeypatch):
    """The owner message goes through the real ``hermes send --to telegram --file -`` (its argument parser,
    ``send_cmd.cmd_send``, ``send_message_tool`` with its file-directive step, the real ``_send_telegram``
    and its plain-text fallback) to a fake bot that refuses the parse. No file by any name exists; a bot
    call other than ``send_message`` (a file upload) fails the test. ``texts`` are the texts of its calls."""
    from gateway.config import GatewayConfig, HomeChannel, Platform, PlatformConfig
    config = GatewayConfig(platforms={Platform.TELEGRAM: PlatformConfig(
        enabled=True, token="token", home_channel=HomeChannel(platform=Platform.TELEGRAM, chat_id="123", name="home"))})
    monkeypatch.setattr("gateway.config.load_gateway_config", lambda *args, **kwargs: config)
    monkeypatch.chdir(root.parent)
    bot, codes = _RefusingBot(), []
    monkeypatch.setattr(senders, "_telegram_bot", lambda token: bot)
    parser = argparse.ArgumentParser(prog="hermes")
    send_cmd.register_send_subparser(parser.add_subparsers(dest="command"))

    def tell(text):
        monkeypatch.setattr(sys, "stdin", io.StringIO(text))
        with pytest.raises(SystemExit) as exit_:
            send_cmd.cmd_send(parser.parse_args(["send", "--to", "telegram", "--file", "-"]))
        codes.append(exit_.value.code)

    monkeypatch.setattr(release_cmd, "_tell_owner", tell)
    return SimpleNamespace(calls=bot.calls, codes=codes, texts=lambda: [call["text"] for call in bot.calls],
                           modes=lambda: [call.get("parse_mode") for call in bot.calls])


def _the_owner_read_one_message(real_send, telegram, text: str) -> None:
    """One exit 0 of the real command, and the bot got the formatted text, then its plain fallback, whole."""
    assert real_send.codes == [0]
    assert real_send.texts() == [telegram.formatted(text), text]
    assert real_send.modes()[0] is not None and real_send.modes()[1] is None


@pytest.mark.parametrize("raw", DIRECTIVE_NAMES)
def test_a_kept_or_refused_skill_name_with_a_file_directive_is_a_skill_with_a_technical_name_on_the_real_send_command(
        conn, served, real_send, telegram, monkeypatch, raw):
    """The directive is found in the name as written and in its plain form; the owner reads the replacement
    phrase, not the name with the span the real command takes out; the ledger keeps the raw name."""
    released = _released(conn, "released")
    coder = served.home("coder")
    _children(monkeypatch, {str(served.root): _result(kept=[(raw, "changed")], refused=[(raw, "link")]),
                            str(coder): _result(kept=[(raw, "changed"), ("beta", "backup present")],
                                                refused=[("beta", "nested"), (raw, "link")])})

    release_cmd._deliver_skills(released, _Actions([served.root, coder]))

    text = _message(released,
                    f"Raphael CEO: kept as it is: {TECHNICAL} (changed).",
                    f"Raphael CEO: not updated: {TECHNICAL} (link).",
                    f"{ANOTHER}: kept as it is: {TECHNICAL} (changed), beta (backup present).",
                    f"{ANOTHER}: not updated: beta (nested), {TECHNICAL} (link).")
    _the_owner_read_one_message(real_send, telegram, text)
    assert "guide" not in text and "review" not in text and "pdf" not in text.casefold()
    roles = ledger.last_skill_delivery(conn)["roles"]
    assert roles[0]["kept"] == [{"name": raw, "reason": "changed"}]
    assert roles[0]["refused"] == [{"name": raw, "reason": "link"}]
    assert roles[1]["kept"] == [{"name": raw, "reason": "changed"}, {"name": "beta", "reason": "backup present"}]
    assert roles[1]["refused"] == [{"name": "beta", "reason": "nested"}, {"name": raw, "reason": "link"}]


@pytest.mark.parametrize("raw", DIRECTIVE_NAMES)
def test_a_file_directive_in_a_skill_name_is_a_skill_with_a_technical_name_in_the_formatted_text(
        conn, served, told, monkeypatch, raw):
    released = _released(conn, "released")
    _children(monkeypatch, {str(served.root): _result(kept=[(raw, "changed")], refused=[(raw, "link")])})

    release_cmd._deliver_skills(released, _Actions([served.root]))

    assert told == [_message(released, f"Raphael CEO: kept as it is: {TECHNICAL} (changed).",
                             f"Raphael CEO: not updated: {TECHNICAL} (link).")]
    assert ledger.last_skill_delivery(conn)["roles"][0]["kept"] == [{"name": raw, "reason": "changed"}]


@pytest.mark.parametrize("raw, plain", MEDIA_WORD_NAMES)
def test_a_name_with_the_word_media_and_no_file_directive_is_shown_by_its_plain_form_on_the_real_send_command(
        conn, served, real_send, telegram, monkeypatch, raw, plain):
    released = _released(conn, "released")
    _children(monkeypatch, {str(served.root): _result(kept=[(raw, "changed")], refused=[(raw, "link")])})

    release_cmd._deliver_skills(released, _Actions([served.root]))

    text = _message(released, f"Raphael CEO: kept as it is: {plain} (changed).",
                    f"Raphael CEO: not updated: {plain} (link).")
    _the_owner_read_one_message(real_send, telegram, text)
    assert ledger.last_skill_delivery(conn)["roles"][0]["kept"] == [{"name": raw, "reason": "changed"}]


def test_an_ordinary_name_and_a_directive_name_together_give_one_message_on_the_real_send_command(
        conn, served, real_send, telegram, monkeypatch):
    released = _released(conn, "released")
    raw = 'Notes ME*DIA:"review-example.pdf" guide'
    _children(monkeypatch, {str(served.root): _result(updated=["u"], kept=[("alpha", "changed"), (raw, "changed"),
                                                                           ("Notes **daily**", "changed")])})

    release_cmd._deliver_skills(released, _Actions([served.root]))

    text = _message(released, "Raphael CEO: 1 skill updated.",
                    f"Raphael CEO: kept as it is: alpha (changed), {TECHNICAL} (changed), Notes daily (changed).")
    _the_owner_read_one_message(real_send, telegram, text)


# Names in which the real sender takes a file out of the text (or not): the check of the release command must agree with it.
# Only names whose directive is quoted and needs no mark removal: a bare path is the path check's, a mark the plain form's.
SENDER_AGREEMENT_NAMES = [name for name in [*DIRECTIVE_NAMES, *(raw for raw, _ in MEDIA_WORD_NAMES)]
                          if not any(mark in name for mark in "*|~[]/\\")] + ['Notes MEDIA:"~\0" guide', 'MEDIA:"\0"']


@pytest.mark.parametrize("name", SENDER_AGREEMENT_NAMES)
def test_the_file_directive_check_agrees_with_the_media_extraction_of_the_real_sender(name):
    from gateway.platforms.base import BasePlatformAdapter
    taken, _ = BasePlatformAdapter.extract_media(name)
    assert release_cmd._names_a_file(name) is bool(taken)


@pytest.mark.parametrize("name", ["", " ", "\0", "Media", "Media:", 'MEDIA:"', 'MEDIA:""', 'MEDIA:"\0', "日本語", "\n",
                                  'Notes MEDIA:"~\0" guide'])    # a NUL after a home mark: the sender cannot expand it, so it skips it
def test_the_file_directive_check_finds_nothing_in_an_empty_missing_or_unquoted_name(name):
    assert release_cmd._names_a_file(name) is False


# ── Review finding: the composed notice is checked at the extraction boundary, through the real `hermes send` ──

# Two names that are harmless alone: only the notice that joins them, "a (changed), b", holds a file directive.
COMPOSED_PAIRS = [
    ('Notes MEDIA:"a', 'b" guide'), ("Notes MEDIA:'a", "b' guide"), ('Notes MEDIA:"日本', '語" guide'),
    ('Notes MEDIA:"a\0', 'b" guide'), ('Notes ME*DIA:"a', 'b" guide'),
]


def _extraction_leaves(text: str) -> bool:
    media, cleaned = BasePlatformAdapter.extract_media(text)
    return not media and cleaned == text


def _one_line(batch_id: int, saved: bool = True) -> str:
    return " ".join([f"Team skills after release {batch_id}: many roles changed, see the release record.", DONE,
                     *([] if saved else [UNSAVED])])


@pytest.mark.parametrize("first, second", COMPOSED_PAIRS)
def test_a_directive_made_by_the_composition_is_sent_as_the_text_only_form_on_the_real_send_command(
        conn, served, real_send, telegram, monkeypatch, first, second):
    released = _released(conn, "released")
    answers = {str(served.root): _result(kept=[(first, "changed"), (second, "changed")],
                                         refused=[(first, "link"), (second, "link")])}
    _children(monkeypatch, answers)
    composed = release_cmd._skills_message(released, [
        {"role": "default", "status": "refreshed", "updated": 0, "not_seeded_by_marker": 0, "reason": "",
         "kept": [{"name": first, "reason": "changed"}, {"name": second, "reason": "changed"}], "refused": []}], True)
    assert not _extraction_leaves(composed)  # the finding: each name is clean, the notice is not

    release_cmd._deliver_skills(released, _Actions([served.root]))

    text = _message(released,
                    f"Raphael CEO: kept as it is: {TECHNICAL} (changed), {TECHNICAL} (changed).",
                    f"Raphael CEO: not updated: {TECHNICAL} (link), {TECHNICAL} (link).")
    _the_owner_read_one_message(real_send, telegram, text)
    assert _extraction_leaves(text)
    roles = ledger.last_skill_delivery(conn)["roles"]
    assert roles[0]["kept"] == [{"name": first, "reason": "changed"}, {"name": second, "reason": "changed"}]
    assert roles[0]["refused"] == [{"name": first, "reason": "link"}, {"name": second, "reason": "link"}]


def test_a_directive_in_a_reason_is_sent_as_the_one_line_form_on_the_real_send_command(
        conn, served, real_send, telegram, monkeypatch):
    released = _released(conn, "released")
    reason = 'old MEDIA:"r.pdf" copy'
    monkeypatch.setattr(release_cmd, "_PLAIN_REASONS", release_cmd._PLAIN_REASONS | {reason})
    _children(monkeypatch, {str(served.root): _result(kept=[("alpha", reason)])})

    release_cmd._deliver_skills(released, _Actions([served.root]))

    assert real_send.codes == [0]
    assert real_send.texts() == [telegram.formatted(_one_line(released)), _one_line(released)]
    assert _extraction_leaves(_one_line(released))
    assert ledger.last_skill_delivery(conn)["roles"][0]["kept"] == [{"name": "alpha", "reason": reason}]


def test_a_directive_in_a_fixed_part_is_sent_as_the_one_line_form_on_the_real_send_command(
        conn, served, real_send, telegram, monkeypatch):
    released = _released(conn, "released")
    coder = served.home("coder")
    monkeypatch.setattr(release_cmd, "_OTHER_ROLE", 'Role MEDIA:"x.pdf" team')
    _children(monkeypatch, {str(served.root): _result(), str(coder): _result(kept=[("alpha", "changed")])})

    release_cmd._deliver_skills(released, _Actions([served.root, coder]))

    assert real_send.texts() == [telegram.formatted(_one_line(released)), _one_line(released)]
    assert ledger.last_skill_delivery(conn)["roles"][1]["kept"] == [{"name": "alpha", "reason": "changed"}]


def test_a_notice_that_the_extraction_leaves_untouched_is_sent_unchanged_on_the_real_send_command(
        conn, served, real_send, telegram, monkeypatch):
    released = _released(conn, "released")
    _children(monkeypatch, {str(served.root): _result(updated=["u"], kept=[("alpha", "changed"), ("Media kit", "link")])})

    release_cmd._deliver_skills(released, _Actions([served.root]))

    text = _message(released, "Raphael CEO: 1 skill updated.", f"Raphael CEO: kept as it is: alpha (changed), Media kit (link).")
    assert _extraction_leaves(text)
    _the_owner_read_one_message(real_send, telegram, text)


def _entry(**fields):
    return {"role": "default", "status": "refreshed", "updated": 0, "kept": [], "refused": [],
            "not_seeded_by_marker": 0, "reason": "", **fields}


def test_the_text_only_form_is_checked_too_and_an_unsaved_record_keeps_its_sentence(monkeypatch):
    roles = [_entry(kept=[{"name": 'Notes MEDIA:"a', "reason": "changed"}, {"name": 'b" guide', "reason": "changed"}])]
    full = release_cmd._skills_message(7, roles, False)

    sent = release_cmd._skills_to_send(7, roles, False, full)

    assert sent == _message(7, f"Raphael CEO: kept as it is: {TECHNICAL} (changed), {TECHNICAL} (changed).",
                            UNSAVED)
    assert _extraction_leaves(sent)
    monkeypatch.setattr(release_cmd, "_TECHNICAL_SKILL", 'a MEDIA:"x.pdf" skill')
    assert release_cmd._skills_to_send(7, roles, False, full) == _one_line(7, saved=False)


def test_an_extraction_that_raises_sends_the_one_line_form(monkeypatch):
    roles = [_entry(kept=[{"name": "alpha", "reason": "changed"}])]
    full = release_cmd._skills_message(7, roles, True)

    def raising(text):
        raise ValueError("boom")

    monkeypatch.setattr(BasePlatformAdapter, "extract_media", staticmethod(raising))

    assert release_cmd._skills_to_send(7, roles, True, full) == _one_line(7)


def test_an_empty_notice_stays_empty_and_a_clean_one_that_is_too_long_still_gets_the_short_form(telegram):
    assert release_cmd._skills_to_send(7, [], True, "") == ""
    names = [{"name": f"skill-{n}-{'x' * 40}", "reason": "changed"} for n in range(200)]
    roles = [_entry(kept=names)]
    short = release_cmd._skills_to_send(7, roles, True, release_cmd._skills_message(7, roles, True))
    assert short == _message(7, "Raphael CEO: 0 skills updated, 200 kept, 0 not updated.")
