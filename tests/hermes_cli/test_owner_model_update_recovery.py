"""An Update that was cut off is settled as a whole by the next start: finished, or as before the click.

Each cut is a real process that ends without any cleanup, and each start is a real execution of the
CLI's main module, over a real board, real role settings and the real update record.
"""

from __future__ import annotations

import contextlib
import errno
import importlib
import json
import logging
import os
import select
import shutil
import signal
import sqlite3
import subprocess
import sys
import traceback
from pathlib import Path

import pytest

from hermes_cli import config as hermes_config
from hermes_cli import kanban_db, owner_workspace as ow
from hermes_cli import owner_model_update_recovery as recovery
from hermes_cli import owner_model_updates as omu
from hermes_cli.profiles import get_profile_dir
from plugins.dashboard_auth.raphael_workspace import model_policy
from tests.gateway.test_api_server_owner_model_updates import (  # noqa: F401  (fixtures)
    _CURRENT as A, _NEWER as B, _PRACTICE_SUBJECT, _SUBJECT, _decision, _events, _suggestion, live_models, owner, roles,
)
from tests.hermes_cli._kanban_fence_support import close_fence
from tests.hermes_cli.test_web_router_model_updates import (  # noqa: F401  (fixtures)
    C, MOVED, PLANNER, ROLE, _board_file, _configs, _exit_after, _exit_before, _model, _practice, _practice_cards,
    _record_bytes, _record_path, _restore_route_latch, _revision, _unchanged, _undo, dash, home, team,
)

pytestmark = pytest.mark.linux_only

# Cut point -> its stop, and what the cut leaves: the decision, this update in the record, both roles, the journal.
BACK = {
    "after the note": (
        lambda: _exit_after(recovery, "begin"), ("pending", False, [A, A], None)),
    "after the decision": (
        lambda: _exit_after(kanban_db, "decide_recommendation_on_owner_screen"), ("accepted", False, [A, A], None)),
    "after the record": (
        lambda: _exit_after(model_policy, "apply_model_update_record"), ("accepted", True, [A, A], None)),
    "after the journal": (
        lambda: _exit_after(hermes_config, "_write_route_batch_journal"), ("accepted", True, [A, A], "prepared")),
    "after the first role": (
        lambda: _exit_after(omu, "_write_model"), ("accepted", True, [B, A], "prepared")),
    "after every role": (
        lambda: _exit_before(hermes_config, "_advance_route_batch_journal"), ("accepted", True, [B, B], "prepared")),
    "before the enrollment": (
        lambda: _exit_before(model_policy, "enroll_profiles"), ("accepted", True, [B, B], "config-written")),
    "before the commit mark": (
        lambda: _exit_before(hermes_config, "mark_route_batch_audit_committed"),
        ("accepted", True, [B, B], "enrollment-written")),
}
FORWARD = {
    "after the commit mark": (
        lambda: _exit_after(hermes_config, "mark_route_batch_audit_committed"),
        ("accepted", True, [B, B], "audit-committed")),
    "before the receipt": (lambda: _exit_before(omu, "_append_receipt"), ("accepted", True, [B, B], None)),
    "after the receipt": (lambda: _exit_after(omu, "_append_receipt"), ("accepted", True, [B, B], None)),
    "before the note is removed": (lambda: _exit_before(recovery, "clear"), ("accepted", True, [B, B], None)),
}
CUTS = {**BACK, **FORWARD}
# First cut -> a second cut, inside the recovery itself.
AGAIN = [
    ("after the first role", lambda: _exit_after(hermes_config, "reconcile_profile_route_batch_journal")),
    ("after the first role", lambda: _exit_after(model_policy, "restore_model_update_record")),
    ("after the first role", lambda: _exit_after(recovery, "_reopen")),
    ("after the first role", lambda: _exit_before(recovery, "clear")),
    ("after the commit mark", lambda: _exit_after(recovery, "_finish")),
    ("after the commit mark", lambda: _exit_before(recovery, "clear")),
]


def _eio(*_args, **_kwargs):
    raise OSError(errno.EIO, "synthetic")


def _fails_for(patch, owner_of, name, path) -> None:
    """``owner_of.name`` fails for ``path`` alone, also when only its last argument names it."""
    original = getattr(owner_of, name)

    def failing(*args, **kwargs):
        return _eio() if str(path) in map(str, args) else original(*args, **kwargs)

    patch.setattr(owner_of, name, failing)


def _spawn(run) -> int:
    child = os.fork()
    if child == 0:
        signal.alarm(60)
        try:
            run()
        except BaseException:
            traceback.print_exc()
            os._exit(98)
        os._exit(0)
    return child


def _ended(child: int) -> int:
    return os.waitstatus_to_exitcode(os.waitpid(child, 0)[1])


def _forked(run) -> int:
    return _ended(_spawn(run))


def _run_main() -> None:
    # One execution, never two: a second one would hide what the first start left undone.
    loaded = sys.modules.get("hermes_cli.main")
    importlib.reload(loaded) if loaded else importlib.import_module("hermes_cli.main")


def _start(log: Path | None = None, **env) -> None:
    def run():
        os.environ.update(env)
        if log is not None:
            logging.getLogger().addHandler(logging.FileHandler(log))
        _run_main()

    assert _forked(run) == 0


def _note() -> bytes | None:
    path = recovery.intent_path()
    return path.read_bytes() if path.exists() else None


def _phase() -> str | None:
    journal = hermes_config._read_route_batch_journal()
    return journal and journal["phase"]


class _Offer:
    def __init__(self, team, subject=_SUBJECT):
        self.team, self.id = team, _suggestion(team.project, subject)
        self.board = team.project["board"]
        self.ref = ow._owner_decision_ref(team.owner, authority="recommendation", native_id=self.id)
        self.before = self.stored()

    def stored(self):
        return _configs(), _record_bytes(), self.decision(), self.listed()

    def decision(self):
        return _decision(self.team.project, self.id)

    def listed(self):
        data = ow.list_owner_decisions(self.team.owner, model_update=True)["data"]
        return [item for item in data if item["decision_ref"] == self.ref]

    def kinds(self):
        with contextlib.closing(kanban_db.connect(board=self.board)) as conn:
            return [row[0] for row in conn.execute(
                "SELECT kind FROM task_events WHERE task_id = ? ORDER BY id", (self.id,))]

    def everything(self):
        return _unchanged(), _note(), self.decision(), self.kinds()

    def click(self):
        return omu.apply_model_update(self.team.owner, decision_ref=self.ref, reason="Update")

    def cut(self, name, left=None):
        stop, stored = CUTS[name]
        assert _forked(lambda: (stop(), self.click())) == 77
        in_record = self.ref in [entry["decision_ref"] for entry in model_policy.read_model_updates()]
        assert (self.decision()["decision"], in_record, [_model(role) for role in MOVED], _phase()) == (left or stored)
        assert _note() is not None

    def is_back(self):
        assert self.stored() == self.before and len(self.listed()) == 1
        assert _note() is None and _phase() is None
        assert model_policy.resolve_task_assignment(ROLE, "routine").model == A
        assert "recommendation_decided" not in self.kinds()

    def is_complete(self):
        assert [_model(role) for role in MOVED] == [B, B]
        last = model_policy.read_model_updates()[-1]
        assert (last["decision_ref"], last["state"]) == (self.ref, "active")
        assert self.decision()["decision"] == "accepted" and self.listed() == []
        assert _note() is None and _phase() is None
        assert model_policy.resolve_task_assignment(ROLE, "routine").model == B
        [receipt] = _events(self.team.project, self.id, "model_update_applied")
        assert receipt["revisions"] == {role: _revision(role) for role in MOVED}
        assert self.kinds().count("recommendation_decided") == 1


def _earlier(team) -> _Offer:
    """An earlier update of the planner alone, complete."""
    team.listed["anthropic"].append("claude-opus-5-6")
    first = _Offer(team, "model-update:anthropic:claude-opus-5-5:claude-opus-5-6:2026-11")
    assert first.click()["message"] == omu.DONE
    return first


def _second_role_fails() -> None:
    write = omu._write_model

    def failing(*args, **kwargs):
        return _eio() if _model(MOVED[0]) == B else write(*args, **kwargs)

    omu._write_model = failing


def _sql(offer, statement, *args) -> None:
    with contextlib.closing(sqlite3.connect(_board_file(offer.board))) as conn, conn:
        assert conn.execute(statement, args).rowcount == 1


@pytest.mark.parametrize("point", list(BACK))
def test_a_cut_before_the_commit_is_put_back_and_can_be_accepted_again(team, point):
    offer = _Offer(team)
    offer.cut(point)
    decided = int(BACK[point][1][0] == "accepted")

    _start()

    offer.is_back()
    assert [offer.kinds().count(kind) for kind in ("model_update_decision_cut", "model_update_put_back")] == [decided] * 2
    after = offer.everything()
    _start()
    assert offer.everything() == after
    assert offer.click()["message"] == omu.DONE
    offer.is_complete()
    assert _undo(team).json()["state"] == "undone"
    assert [_model(role) for role in MOVED] == [A, A]


@pytest.mark.parametrize("point", list(FORWARD))
def test_a_cut_after_the_commit_is_finished_and_undo_works(team, point):
    offer = _Offer(team)
    offer.cut(point)

    _start()

    offer.is_complete()
    after = offer.everything()
    _start()
    assert offer.everything() == after
    assert _undo(team).json()["state"] == "undone"
    assert [_model(role) for role in MOVED] == [A, A]


@pytest.mark.parametrize("case", range(len(AGAIN)))
def test_a_recovery_that_is_cut_itself_is_finished_by_the_next_start(team, case):
    first, stop = AGAIN[case]
    offer = _Offer(team)
    offer.cut(first)
    assert _forked(lambda: (stop(), recovery.settle())) == 77
    assert _note() is not None

    _start()

    if first in FORWARD:
        offer.is_complete()
    else:
        offer.is_back()
        assert offer.kinds().count("model_update_put_back") == 1


def test_a_complete_update_stays_through_two_starts(team):
    offer = _Offer(team)
    assert offer.click()["message"] == omu.DONE
    offer.is_complete()
    before = offer.everything()
    _start()
    _start()
    assert offer.everything() == before


@pytest.mark.parametrize("waits_in", ["its journal step", "the settling"])
def test_a_start_during_a_running_update_waits_for_its_end(team, waits_in):
    offer = _Offer(team)
    past, on, inside, go, at_the_lock, found = (os.pipe() for _ in range(6))

    def say(pipe, what=b"."):
        os.write(pipe[1], what)

    def hear(pipe):
        assert select.select([pipe[0]], [], [], 50)[0], "nothing came"
        return os.read(pipe[0], 1)

    def update():
        write, calls = omu._write_model, []

        def held(*args, **kwargs):
            calls.append(args)
            if len(calls) == 2:
                say(inside), hear(go)
            return write(*args, **kwargs)

        omu._write_model = held
        assert offer.click()["message"] == omu.DONE

    def start():
        lock, reconcile = hermes_config._route_batch_journal_lock, hermes_config.reconcile_profile_route_batch_journal

        @contextlib.contextmanager
        def telling():
            outermost = not hermes_config._route_journal_lock_held()
            if outermost:
                say(at_the_lock)
            with lock():
                if outermost:
                    say(found, b"0" if _note() is None else b"1")
                yield

        def journal_step_first():
            hermes_config.reconcile_profile_route_batch_journal = reconcile
            outcome = reconcile()
            say(past), hear(on)
            hermes_config._route_batch_journal_lock = telling
            return outcome

        if waits_in == "the settling":
            hermes_config.reconcile_profile_route_batch_journal = journal_step_first
        else:
            hermes_config._route_batch_journal_lock = telling
        _run_main()

    if waits_in == "the settling":
        starting = _spawn(start)
        hear(past)
        updating = _spawn(update)
        hear(inside), say(on)
    else:
        updating = _spawn(update)
        hear(inside)
        starting = _spawn(start)
    held = offer.everything()
    hear(at_the_lock)
    assert [_model(role) for role in MOVED] == [B, A] and _note() is not None
    assert os.waitpid(starting, os.WNOHANG) == (0, 0) and not select.select([found[0]], [], [], 0)[0]
    assert offer.everything() == held
    say(go)

    assert [_ended(updating), _ended(starting)] == [0, 0]
    assert hear(found) == b"0"
    offer.is_complete()


@pytest.mark.parametrize("next_call", ["update", "undo", "practice"])
def test_the_next_call_settles_first_without_a_start(team, next_call):
    offer = _Offer(team)
    offer.cut("after the first role")
    if next_call == "undo":
        assert _undo(team).json() == {"state": "none"}
        offer.is_back()
    elif next_call == "practice":
        assert _practice(team).status_code == 200 and len(_practice_cards(team)) == 1
        offer.is_back()
    else:
        assert offer.click()["message"] == omu.DONE
        offer.is_complete()


def test_an_undo_finishes_a_committed_update_and_then_undoes_it(team):
    offer = _Offer(team)
    offer.cut("after the commit mark")
    answer = _undo(team).json()
    assert (answer["state"], answer["roles"]) == ("undone", MOVED)
    assert [_model(role) for role in MOVED] == [A, A] and _note() is None
    assert [offer.kinds().count(kind) for kind in ("model_update_applied", "model_update_rolled_back")] == [1, 1]


@pytest.mark.parametrize("not_applied", [False, True])
def test_an_undo_that_ends_a_cut_update_without_effect_leaves_the_earlier_update_alone(team, not_applied):
    first = _earlier(team)
    offer = _Offer(team)
    if not_applied:
        assert _forked(lambda: (_second_role_fails(), _exit_after(omu, "_append_receipt"), offer.click())) == 77
    else:
        offer.cut("before the commit mark")
    assert _undo(team).json() == {"state": "none"} and _note() is None
    if not_applied:
        assert (_configs(), _record_bytes(), offer.decision()["decision"]) == (*offer.before[:2], "accepted")
    else:
        offer.is_back()
    assert [(e["decision_ref"], e["state"]) for e in model_policy.read_model_updates()] == [(first.ref, "active")]
    assert _model(PLANNER) == "claude-opus-5-6" and "model_update_rolled_back" not in first.kinds()


@pytest.mark.parametrize("pinned", [
    ("HERMES_KANBAN_TASK", "HERMES_KANBAN_DB", "HERMES_KANBAN_BOARD"), ("HERMES_KANBAN_TASK",), ("HERMES_KANBAN_DB",),
])
def test_the_start_of_a_worker_settles_nothing_and_the_platform_start_does(team, tmp_path, pinned):
    offer = _Offer(team)
    offer.cut("after the first role")
    note, kinds, record = _note(), offer.kinds(), _record_bytes()
    worker = {"HERMES_KANBAN_TASK": "t_00000000", "HERMES_KANBAN_DB": str(tmp_path / "own.db"), "HERMES_KANBAN_BOARD": "own"}
    profile_home = {"HERMES_HOME": str(get_profile_dir(PLANNER))}

    _start(**profile_home, **{name: worker[name] for name in pinned})
    assert (_note(), offer.kinds(), _record_bytes(), offer.decision()["decision"]) == (note, kinds, record, "accepted")

    _start(**profile_home)
    offer.is_back()


def test_an_earlier_update_stays_and_its_record_comes_back_byte_for_byte(team):
    first = _earlier(team)
    text = json.dumps({**json.loads(_record_bytes()), "team": "Équipe — 日本語 ✓"}, ensure_ascii=False, indent=1)
    _record_path().write_bytes(text.replace("\n", "\r\n").encode("utf-8"))
    offer = _Offer(team)
    offer.cut("before the commit mark")
    _start()
    offer.is_back()
    assert _record_bytes() == text.replace("\n", "\r\n").encode("utf-8")
    assert [entry["decision_ref"] for entry in model_policy.read_model_updates()] == [first.ref]


@pytest.mark.parametrize("point", ["after the note", "after the decision", "after the receipt"])
def test_a_cut_practice_is_offered_again_and_a_receipted_one_stays(team, point):
    offer = _Offer(team, _PRACTICE_SUBJECT)
    offer.cut(point, left=(BACK.get(point, FORWARD.get(point))[1][0], False, [A, A], None))
    kinds = offer.kinds()
    _start()
    if point in BACK:
        offer.is_back()
    else:
        assert (offer.kinds(), _note(), offer.decision()["decision"]) == (kinds, None, "accepted")


FAULTS = {
    "the record cannot be read": ("after the record", lambda patch: _fails_for(patch, Path, "read_bytes", _record_path())),
    "the board cannot be read": ("after the record", lambda patch: patch.setattr(kanban_db, "connect", _eio)),
    "a role cannot be read": ("after the record", lambda patch: patch.setattr(omu, "_strict_route", _eio)),
    "the record cannot be written": ("after the record", lambda patch: _fails_for(patch, os, "replace", _record_path())),
    "the suggestion cannot be written": ("after the record", lambda patch: patch.setattr(kanban_db, "_append_event", _eio)),
    "the receipt cannot be written": ("after the commit mark", lambda patch: patch.setattr(kanban_db, "_append_event", _eio)),
    "the note cannot be removed": ("after the record", lambda patch: _fails_for(patch, Path, "unlink", recovery.intent_path())),
}


@pytest.mark.parametrize("fault", list(FAULTS))
def test_a_store_that_fails_keeps_the_note_and_the_next_start_ends_the_update(team, fault):
    _earlier(team)
    offer = _Offer(team)
    point, broken = FAULTS[fault]
    offer.cut(point)
    note = _note()
    with pytest.MonkeyPatch.context() as patch:
        broken(patch)
        with pytest.raises(omu.Unavailable):
            recovery.settle()
    assert _note() == note
    _start()
    offer.is_complete() if point in FORWARD else offer.is_back()


def test_a_record_that_did_not_exist_and_cannot_be_removed_keeps_the_note(team):
    offer = _Offer(team)
    offer.cut("after the record")
    note = _note()
    with pytest.MonkeyPatch.context() as patch:
        _fails_for(patch, Path, "unlink", _record_path())
        with pytest.raises(omu.Unavailable):
            recovery.settle()
    assert _note() == note
    _start()
    offer.is_back()
    assert _record_bytes() is None


def test_a_board_that_is_being_removed_is_not_taken_for_a_gone_one(team):
    offer = _Offer(team)
    offer.cut("after the record")
    before = offer.everything()
    close_fence(offer.board)
    with pytest.raises(omu.Unavailable) as refused:
        recovery.settle()
    assert isinstance(refused.value.__cause__, kanban_db.BoardFenceClosedError)
    assert offer.everything() == before


@pytest.mark.parametrize("gone", ["board", "suggestion"])
@pytest.mark.parametrize("point", ["after the first role", "after the commit mark"])
def test_a_note_without_its_suggestion_still_settles_the_record_and_the_settings(team, tmp_path, gone, point):
    offer = _Offer(team)
    offer.cut(point)
    if gone == "board":
        shutil.rmtree(kanban_db.board_dir(offer.board))
    else:
        _sql(offer, "DELETE FROM tasks WHERE id = ?", offer.id)

    _start(log=tmp_path / "start.log")

    assert "has no suggestion any more" in (tmp_path / "start.log").read_text(encoding="utf-8")
    assert _note() is None and _phase() is None
    if point in BACK:
        assert (_configs(), _record_bytes()) == offer.before[:2]
    else:
        assert [_model(role) for role in MOVED] == [B, B]
        assert [(e["decision_ref"], e["state"]) for e in model_policy.read_model_updates()] == [(offer.ref, "active")]


def _damaged(good: dict) -> dict[str, bytes]:
    text, receipt = json.dumps(good).encode("utf-8"), good["receipt"]

    def note(**changed):
        return json.dumps({**good, **changed}).encode("utf-8")

    def without(name):
        return json.dumps({key: value for key, value in good.items() if key != name}).encode("utf-8")

    def with_receipt(**changed):
        return note(receipt={**receipt, **changed})

    return {
        "empty": b"", "cut-off JSON": text[: len(text) // 2], "NUL bytes": b"\0" * len(text),
        "not UTF-8": b"\xff\xfe" + text, "a list": b"[]", "a null": b"null", "no field": b"{}",
        **{f"without {name}": without(name) for name in good},
        "an extra field": note(more=1),
        "an empty board": note(board=""), "a board with a NUL": note(board="a\0b"), "a number as board": note(board=3),
        "an empty suggestion": note(suggestion_id=""), "a number as decision": note(decision_ref=7),
        "a negative version": note(lifecycle_version=-1), "a bool version": note(lifecycle_version=False),
        "a text version": note(lifecycle_version="0"), "no version": note(lifecycle_version=None),
        "an earlier record that is no record": note(prior="{}"), "a cut-off earlier record": note(prior='{"version": 1'),
        "an empty earlier record": note(prior=""), "an earlier record of another type": note(prior=[]),
        "no receipt": note(receipt=None),
        **{f"a receipt without {name}": note(receipt={k: v for k, v in receipt.items() if k != name}) for name in receipt},
        "a receipt with an extra field": with_receipt(more=1), "an empty model": with_receipt(to_model=""),
        "one model twice": with_receipt(to_model=receipt["from_model"]),
        "no role": with_receipt(roles=[], prior_revisions={}), "a role twice": with_receipt(roles=[ROLE, ROLE]),
        "roles as a text": with_receipt(roles=ROLE), "revisions of other roles": with_receipt(prior_revisions={PLANNER: "r"}),
        "a revision that is no text": with_receipt(prior_revisions={role: 1 for role in receipt["roles"]}),
        "a practice between two models": with_receipt(practice=True), "a number as practice": with_receipt(practice=0),
    }


def test_a_note_that_an_update_did_not_write_is_refused_before_any_change(team):
    offer = _Offer(team)
    offer.cut("after the first role")
    good = _note()
    for name, damaged in _damaged(json.loads(good)).items():
        recovery.intent_path().write_bytes(damaged)
        before = offer.everything()
        with pytest.raises(omu.Unavailable, match="the note of a cut model update"):
            recovery.settle()
            pytest.fail(name)
        assert offer.everything() == before, name
    recovery.intent_path().write_bytes(good)
    before = offer.everything()
    with pytest.MonkeyPatch.context() as patch:
        _fails_for(patch, Path, "read_text", recovery.intent_path())
        with pytest.raises(omu.Unavailable, match="could not be read"):
            recovery.settle()
    assert offer.everything() == before
    _start()
    offer.is_back()


def test_a_damaged_note_stops_no_start_and_every_call_reports_unavailable(team, tmp_path):
    offer = _Offer(team)
    offer.cut("after the decision")
    recovery.intent_path().write_bytes(b"")
    before = offer.everything()

    _start(log=tmp_path / "start.log")

    log = (tmp_path / "start.log").read_text(encoding="utf-8")
    assert "a model update that was cut off could not be settled" in log and "could not be read" in log
    with pytest.raises(ow.OwnerWorkspaceError) as refused:
        offer.click()
    assert (refused.value.code, refused.value.message) == ("model_update_undo_pending", omu.NOT_APPLIED)
    assert [_undo(team).status_code, _practice(team).status_code] == [503, 503]
    assert _practice_cards(team) == [] and offer.everything() == before


def _later_entry(offer) -> None:
    document = json.loads(_record_bytes())
    document["updates"].append({**document["updates"][-1], "decision_ref": "decision:later"})
    _record_path().write_text(json.dumps(document), encoding="utf-8")


def _one_role_back(offer) -> None:
    (get_profile_dir(MOVED[1]) / "config.yaml").write_bytes(offer.before[0][MOVED[1]])


def _no_record(_offer) -> None:
    _record_path().unlink()


REFUSED = [
    ("holds a later entry", "after the record", _later_entry),
    ("the record does not hold this update", "before the receipt", _no_record),
    ("the record does not hold this update", "after the commit mark", _no_record),
    ("the suggestion does not carry this decision", "before the receipt", lambda offer: _sql(
        offer, "UPDATE task_events SET kind = 'other' WHERE task_id = ? AND kind = 'recommendation_decided'", offer.id)),
    ("split between both models", "before the receipt", _one_role_back),
    ("an unfinished Undo", "after the record",
     lambda _offer: model_policy._model_update_undo_path().write_text("{}", encoding="utf-8")),
]


@pytest.mark.parametrize(("reason", "point", "change"), REFUSED, ids=[f"{case[0]}, {case[1]}" for case in REFUSED])
def test_stores_that_show_no_whole_outcome_are_left_alone_with_the_note(team, tmp_path, reason, point, change):
    offer = _Offer(team)
    offer.cut(point)
    change(offer)
    before = offer.everything()
    with pytest.raises(omu.Unavailable, match=reason):
        recovery.settle()
    assert offer.everything() == before
    _start(log=tmp_path / "start.log")
    assert reason in (tmp_path / "start.log").read_text(encoding="utf-8")
    (*stores, _journal), *rest = offer.everything()  # The start's own journal step ends a committed journal.
    assert (stores, rest) == (list(before[0][:2]), list(before[1:]))


def test_a_role_that_moved_on_after_the_update_does_not_stop_its_receipt(team):
    offer = _Offer(team)
    offer.cut("before the receipt")
    config = get_profile_dir(MOVED[1]) / "config.yaml"
    config.write_text(config.read_text(encoding="utf-8").replace(B, C), encoding="utf-8")
    _start()
    assert ([_model(role) for role in MOVED], _note()) == ([B, C], None)
    assert len(_events(team.project, offer.id, "model_update_applied")) == 1


def test_a_waiting_card_that_the_cut_update_paused_stays_paused(team, monkeypatch):
    offer = _Offer(team)
    with contextlib.closing(kanban_db.connect(board=offer.board)) as conn:
        card = kanban_db.create_task(
            conn, title="Waiting", assignee=MOVED[0], model_override="claude-sonnet-5", reasoning_effort="high",
            board=offer.board)
    monkeypatch.setattr(ow, "_owner_receipt_task_ids", lambda: {offer.board: {card}})

    def stored():
        with contextlib.closing(kanban_db.connect(board=offer.board)) as conn:
            return kanban_db.get_task(conn, card), kanban_db.list_events(conn, card)

    assert stored()[0].status == "ready"
    offer.cut("after the first role")
    paused = stored()
    assert (paused[0].status, paused[0].block_kind) == ("blocked", "needs_input")
    _start()
    offer.is_back()
    assert stored() == paused


@pytest.mark.parametrize("fails", ["the lock", "the settling", "the note", "the disk under the opened note"])
def test_an_update_that_cannot_start_decides_nothing_and_the_offer_stays(team, caplog, fails):
    offer, available = _Offer(team), omu.model_available
    folder = recovery.intent_path().parent
    before, files = offer.everything(), sorted(folder.iterdir()) if folder.exists() else []
    with pytest.MonkeyPatch.context() as patch:
        breaks = {
            "the lock": lambda: patch.setattr(hermes_config, "_route_batch_journal_lock", _eio),
            "the settling": lambda: patch.setattr(recovery, "settle", _eio),
            "the note": lambda: _fails_for(patch, os, "replace", recovery.intent_path()),
            "the disk under the opened note": lambda: patch.setattr(os, "fsync", _eio),
        }

        def then_broken(*args):
            answer = available(*args)
            breaks[fails]()
            return answer

        patch.setattr(omu, "model_available", then_broken)
        with pytest.raises(ow.OwnerWorkspaceError) as refused:
            offer.click()
    assert (refused.value.code, refused.value.message) == ("model_update_undo_pending", omu.NOT_APPLIED)
    assert len([record for record in caplog.records if "a model update could not start" in record.getMessage()]) == 1
    assert offer.everything() == before and len(offer.listed()) == 1
    assert [path for path in folder.iterdir() if path not in files and path.name.startswith(".")] == []
    assert offer.click()["message"] == omu.DONE
    offer.is_complete()


def test_a_note_that_cannot_be_removed_leaves_the_answer_and_goes_at_the_next_start(team):
    offer = _Offer(team)
    with pytest.MonkeyPatch.context() as patch:
        _fails_for(patch, Path, "unlink", recovery.intent_path())
        assert offer.click()["message"] == omu.DONE
    stores, note, *suggestion = offer.everything()
    assert note is not None
    _start()
    assert offer.everything() == (stores, None, *suggestion)
    offer.is_complete()


def test_an_answer_that_the_owner_gave_after_the_cut_stays(team):
    offer = _Offer(team)
    offer.cut("after the note")
    with contextlib.closing(kanban_db.connect(board=offer.board)) as conn:
        kanban_db.decide_recommendation_on_owner_screen(
            conn, offer.id, decision="deferred", reason="Later", actor=team.owner.actor,
            owner_screen_ref=f"owner-workspace:decisions:{offer.ref}",
            expected_lifecycle_version=json.loads(_note())["lifecycle_version"])
    stores, _, *suggestion = offer.everything()
    assert suggestion[0]["decision"] == "deferred"
    _start()
    assert offer.everything() == (stores, None, *suggestion)


def test_an_update_that_the_previous_version_cut_is_not_repaired(team):
    offer = _Offer(team)
    offer.cut("after the record")
    recovery.intent_path().unlink()
    before = offer.everything()
    _start()
    assert offer.everything() == before


@pytest.mark.parametrize("end", ["whole", "cut after its receipt", "its roles stay"])
def test_an_update_that_fails_stays_decided_and_a_start_removes_only_its_note(team, end):
    offer = _Offer(team)

    def fail():
        _second_role_fails()
        if end == "cut after its receipt":
            _exit_after(omu, "_append_receipt")
        elif end == "its roles stay":
            hermes_config._restore_config_snapshot = lambda *_args: False
        with pytest.raises(ow.OwnerWorkspaceError) as refused:
            offer.click()
        assert (refused.value.code, refused.value.message) == ("model_update_not_applied", omu.NOT_APPLIED)

    assert _forked(fail) == (77 if end == "cut after its receipt" else 0)
    assert (_note() is None) == (end == "whole")
    decision, kinds = offer.decision(), offer.kinds()
    assert decision["decision"] == "accepted" and kinds.count("model_update_not_applied") == 1
    _start()
    assert (_configs(), _record_bytes()) == offer.before[:2]
    assert (offer.decision(), offer.kinds(), _note(), _phase()) == (decision, kinds, None, None)


def test_a_start_inside_the_updating_thread_leaves_the_running_update_alone(team, monkeypatch):
    offer, same, write = _Offer(team), [], omu._write_model

    def with_a_start(*args, **kwargs):
        before = offer.everything()
        recovery.recover_at_start()
        same.append(before[1] is not None and offer.everything() == before)
        return write(*args, **kwargs)

    monkeypatch.setattr(omu, "_write_model", with_a_start)
    assert offer.click()["message"] == omu.DONE
    assert same == [True, True]
    offer.is_complete()


def test_the_stored_lifecycle_still_satisfies_the_recommendation_reader(team):
    from plugins.kanban.dashboard import plugin_api

    offer = _Offer(team)
    offer.cut("after the decision")
    _start()
    with contextlib.closing(kanban_db.connect(board=offer.board)) as conn:
        row = conn.execute("SELECT * FROM tasks WHERE id = ?", (offer.id,)).fetchone()
        events = [plugin_api._recommendation_event_projection(
            kind=event["kind"], payload_text=event["payload"], created_at=event["created_at"]) for event in conn.execute(
            "SELECT * FROM task_events WHERE task_id = ? AND kind IN ('recommendation_created', "
            "'recommendation_decided', 'recommendation_transitioned') ORDER BY id", (offer.id,))]
    plugin_api._validate_recommendation_lifecycle_projection(row, events)
    [kept] = _events(team.project, offer.id, "model_update_decision_cut")
    assert kept["reason"] == "Update"


def test_a_start_without_a_note_loads_nothing_heavy():
    code = (
        "import sys; from hermes_cli import owner_model_update_recovery as r; r.recover_at_start(); "
        "print([m for m in ('hermes_cli.config', 'hermes_cli.kanban_db', 'hermes_cli.owner_workspace', "
        "'plugins.dashboard_auth.raphael_workspace') if m in sys.modules])"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert (done.returncode, done.stdout.strip()) == (0, "[]"), done.stderr
