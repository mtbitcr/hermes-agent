"""Card 2 of the model update flow: ``hermes model update-check``.

For every model in use the check looks for a higher version of the same
family, runs the three checks (every sign-in lists it, the effort is
supported, the probe passes), files at most one suggestion through Decisions
and writes one receipt for each run.

Every run here happens under the exact environment the dispatcher injects into
a worker: it is captured from the real spawn with ``Popen`` faked. Routes,
sign-ins, account lists, capability rows and probes are fakes, and no sign-in
value exists anywhere in this file.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import errno
import fcntl
import hashlib
import importlib
import json
import logging
import os
import runpy
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
import tomllib
import warnings
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from hermes_cli import fallback_config
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli import projects_db
from hermes_cli.owner_text import check_owner_text
from hermes_cli.sqlite_util import InitLockUnavailable
from plugins.dashboard_auth.raphael_workspace import model_policy

OPUS, OPUS_NEW, OPUS_NEWER = "claude-opus-5-5", "claude-opus-5-6", "claude-opus-5-7"
SONNET, SONNET_NEW = "claude-sonnet-5-5", "claude-sonnet-5-6"
SOL, SOL_NEW = "gpt-6.1-sol", "gpt-6.2-sol"
DEFAULT, PLANNER, BUSINESS = "default", "raphael-planner", "raphael-business"
DESIGNER, WORKER = "raphael-designer", "raphael-claude-worker"
MONTH = "2026-11"
RECEIPT = "model_update_checked"
# The one filing guard every real check on every Project shares: an empty lock file beside the boards.
GUARD = "kanban/model-update-filing.init.lock"
# Text a fake sign-in reader or probe puts in its error; it must never be written.
LEAK = "fake-sign-in-value-never-written"
# Every effort a fake capability row accepts when it supports reasoning.
EFFORTS = frozenset({"low", "medium", "high", "xhigh", "max"})


def _muc():
    """The module under test, imported only after a test's setup has run."""
    return importlib.import_module("hermes_cli.model_update_check")


def _update(provider, old, new, month=MONTH):
    return f"model-update:{provider}:{old}:{new}:{month}"


def _at(year, month, day=2):
    return datetime(year, month, day, 9, 0, tzinfo=timezone.utc)


class Fake:
    """Fake routes, sign-ins, account lists, capability rows and probes."""

    def __init__(self, routes, lists, *, sign_ins=None, capabilities=None, answers=None):
        self.routes = [tuple(route) for route in routes]  # (role, provider, model, effort, tier)
        self.lists = dict(lists)  # (provider, sign-in name) -> ids, or the error the reader raises
        self.sign_ins = dict(sign_ins or {})  # role -> (sign-in names | None, reason)
        self.capabilities = dict(capabilities or {})  # model -> (reasoning, context window[, efforts])
        self.answers = dict(answers or {})  # model -> probe reply text, or the error the probe raises
        self.when = _at(2026, 11)
        self.list_calls = []
        self.probe_calls = []

    def seams(self, muc):
        def routes(role):
            return tuple(muc.Route(*route) for route in self.routes if route[0] == role)

        def sign_ins(role, provider):
            if role in self.sign_ins:
                return self.sign_ins[role]
            return ("gateway",) if provider == "anthropic" else ("codex",), ""

        def account_models(provider, sign_in):
            self.list_calls.append((provider, sign_in))
            listed = self.lists.get((provider, sign_in), ())
            if isinstance(listed, Exception):
                raise listed
            return tuple(listed)

        def capabilities(provider, model):
            # (reasoning, context window[, accepted efforts]); None is unknown.
            reasoning, context, *efforts = self.capabilities.get(model, (True, 200_000))
            if not efforts:
                efforts = [None if reasoning is None else EFFORTS if reasoning else frozenset()]
            return muc.Capability(reasoning=reasoning, context_window=context, efforts=efforts[0])

        def probe(provider, model, sign_in, effort, question):
            self.probe_calls.append(
                (provider, model, sign_in, effort, question, fallback_config.fallbacks_disabled())
            )
            right = muc.PROBE_ANSWER if question == muc.PROBE_QUESTION else "?"
            answer = self.answers.get(model, right)
            if isinstance(answer, Exception):
                raise answer
            return muc.ProbeReply(text=answer, input_tokens=40, output_tokens=2)

        return muc.Seams(
            routes=routes,
            sign_ins=sign_ins,
            account_models=account_models,
            capabilities=capabilities,
            probe=probe,
            route_revision=lambda role: f"rev-{role}",
            now=lambda: self.when,
        )


@dataclass
class World:
    root: Path
    card: str
    run_id: int
    shop: str
    garden: str
    env: dict
    after: dict = field(default_factory=dict)


def _dispatcher_env(task, workspace, board="planning"):
    """The env the dispatcher injects into this card's worker, from the real spawn."""
    captured = {}

    class _Proc:
        pid = 4242

    def _popen(cmd, *args, **kwargs):
        captured["env"] = dict(kwargs["env"])
        return _Proc()

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(subprocess, "Popen", _popen)
        kbd._default_spawn(task, str(workspace), board=board)
    return captured["env"]


# The boards, the root registry and the unclaimed card, made once per module by
# the real APIs in the first test's home and copied into every later one. Making
# them costs seconds per test; the claim and the spawn below stay per test.
_TEMPLATE: dict = {}


@pytest.fixture
def world(fence_home, monkeypatch, tmp_path_factory):
    """Root home with four boards, a root registry and a claimed planning card.

    The card runs on the ``planning`` board; its project is registered to the
    ``shop`` board, so only the root registry links the two.
    """
    for var in ("HERMES_KANBAN_TASK", "HERMES_KANBAN_RUN_ID", "HERMES_PROFILE",
                fallback_config.FALLBACKS_DISABLED_ENV):
        monkeypatch.delenv(var, raising=False)
    root = fence_home
    if _TEMPLATE:
        shutil.copytree(_TEMPLATE["home"], root, dirs_exist_ok=True)
        shop, garden, card = _TEMPLATE["shop"], _TEMPLATE["garden"], _TEMPLATE["card"]
    else:
        kb.init_db()
        for slug in ("planning", "shop", "garden"):
            kb.create_board(slug)
        with projects_db.connect_closing(root / "projects.db") as conn:
            shop = projects_db.create_project(conn, name="Shop", board_slug="shop")
            garden = projects_db.create_project(conn, name="Garden", board_slug="garden")
        (root / "profiles" / PLANNER).mkdir(parents=True)
        with kb.connect_closing(board="planning") as conn:
            card = kb.create_task(conn, title="Monthly model check", assignee=PLANNER, project_id=shop)
        home = tmp_path_factory.mktemp("world") / "home"
        shutil.copytree(root, home, ignore=shutil.ignore_patterns("*.lock", "state.db*", "cache"))
        _TEMPLATE.update(home=home, shop=shop, garden=garden, card=card)
    with kb.connect_closing(board="planning") as conn:
        assert kb.get_task(conn, card).project_id == shop
        task = kb.claim_task(conn, card)
    assert task is not None and task.current_run_id is not None
    workspace = root / "kanban" / "boards" / "planning" / "workspaces" / card
    workspace.mkdir(parents=True)
    env = _dispatcher_env(task, workspace)
    assert env["HERMES_KANBAN_DB"] == str(root / "kanban" / "boards" / "planning" / "kanban.db")
    assert env["HERMES_KANBAN_BOARD"] == "planning"
    assert env["HERMES_KANBAN_TASK"] == card
    assert env["HERMES_KANBAN_RUN_ID"] == str(task.current_run_id)
    assert env["HERMES_HOME"] == str(root / "profiles" / PLANNER)
    return World(root=root, card=card, run_id=task.current_run_id, shop=shop, garden=garden, env=env)


def _run(world, fake, *, practice_role=None):
    """Run the check as the card's worker: the dispatcher's env and nothing else."""
    muc = _muc()
    seams = fake.seams(muc)
    with pytest.MonkeyPatch.context() as patch:
        for key in [key for key in os.environ if key not in world.env]:
            patch.delenv(key)
        for key, value in world.env.items():
            if os.environ.get(key) != value:
                patch.setenv(key, value)
        receipt = muc.run_update_check(practice_role=practice_role, seams=seams)
        world.after = {
            "env": dict(os.environ),
            "fallbacks_disabled": fallback_config.fallbacks_disabled(),
        }
    return receipt


def _board_files(root):
    """Every board database on disk, found by globbing, not through kanban_db."""
    files = {"default": root / "kanban.db"}
    for path in sorted((root / "kanban" / "boards").glob("*/kanban.db")):
        files[path.parent.name] = path
    return files


def _rows(path, sql, args=()):
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    try:
        return [dict(row) for row in conn.execute(sql, args)]
    finally:
        conn.close()


def _suggestions(world):
    """Every model update suggestion on every board, in filing order per board."""
    found = []
    for board, path in _board_files(world.root).items():
        rows = _rows(
            path,
            "SELECT * FROM tasks WHERE task_kind = 'recommendation' "
            "AND recommendation_subject_id LIKE 'model-update:%' ORDER BY rowid",
        )
        found.extend({**row, "board": board} for row in rows)
    return found


def _receipts(world):
    """The receipts on the card, read straight from its board."""
    rows = _rows(
        _board_files(world.root)["planning"],
        "SELECT run_id, payload FROM task_events WHERE task_id = ? AND kind = ? ORDER BY id",
        (world.card, RECEIPT),
    )
    return [{"run_id": row["run_id"], "payload": json.loads(row["payload"])} for row in rows]


def _count(boards):
    """Independent count per board: model update suggestions and receipts."""
    return {
        board: (
            _rows(path, "SELECT COUNT(*) AS n FROM tasks WHERE task_kind = 'recommendation' "
                        "AND recommendation_subject_id LIKE 'model-update:%'")[0]["n"],
            _rows(path, "SELECT COUNT(*) AS n FROM task_events WHERE kind = ?", (RECEIPT,))[0]["n"],
        )
        for board, path in boards.items()
    }


def _dump(world):
    """Every task row and event on every board, as text."""
    parts = []
    for path in _board_files(world.root).values():
        for table in ("tasks", "task_events"):
            parts.extend(json.dumps(row, default=str) for row in _rows(path, f"SELECT * FROM {table}"))
    return "\n".join(parts)


def _files(root):
    """A hash of every file under the root home that is not a database."""
    return {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*"))
        if path.is_file() and ".db" not in path.name
    }


_PAST_EVIDENCE = dict(
    schema_version=1,
    need="An earlier monthly check found a newer version for part of the team.",
    expected_benefit="New work could use the newer version.",
    requested_scope={flag: False for flag in kb.RECOMMENDATION_SCOPE_FLAGS},
    risks="The newer version may behave a little differently.",
    cost="Deciding costs nothing.",
    rollback="You can undo it in Settings.",
)


def _past_suggestion(world, board, subject, decision, *, project=None):
    """A suggestion an earlier run filed, decided by the owner on the Decisions screen.

    ``"pending"`` leaves it waiting for the owner.
    """
    with kb.connect_closing(board=board) as conn:
        task_id = kb.create_recommendation(
            conn,
            project_id=project or world.shop,
            target_profile=PLANNER,
            recommendation_kind="provider_model_policy",
            recommendation_subject_id=subject,
            recommendation_label="A newer version of an AI model is ready for part of your team.",
            recommendation_rationale="An earlier monthly check filed this.",
            recommendation_evidence=_PAST_EVIDENCE,
            provenance_authority=f"hermes-profile:{PLANNER}",
            provenance_ref="kanban-task:t_earlier",
        )
        if decision == "pending":
            return task_id
        kb.decide_recommendation_on_owner_screen(
            conn,
            task_id,
            decision=decision,
            reason="Owner choice on the Decisions screen.",
            actor="raphael-owner",
            owner_screen_ref=f"owner-workspace:decisions:{_decision_ref(task_id)}",
            expected_lifecycle_version=0,
        )
    return task_id


def _decision_ref(task_id):
    """The owner decision key the Decisions screen gives a suggestion, in ``_owner_decision_ref``'s shape."""
    return "decision_" + hashlib.sha256(f"raphael-owner\x00recommendation\x00{task_id}".encode()).hexdigest()[:32]


def test_monthly_check_finds_a_newer_astra_review_model(world):
    role, provider = "raphael-verifier", "openai-codex"
    route = model_policy.assignment_for(role, provider)
    newer = "gpt-6.4-astra"
    fake = Fake(
        routes=[(role, provider, route.model, route.reasoning_effort, "routine")],
        lists={(provider, "codex"): [route.model, newer, "gpt-6.5-sol"]},
    )
    receipt = _run(world, fake)
    assert _results(receipt) == [("gpt-6.3-astra", newer, "passed")]
    assert receipt["result"] == "filed"
    assert [call[3] for call in fake.probe_calls] == ["xhigh"]


def test_higher_version_passing_all_three_checks_files_one_suggestion_and_one_receipt(world):
    fake = Fake(
        routes=[(PLANNER, "anthropic", OPUS, "max", "routine"), (DESIGNER, "anthropic", OPUS, "max", "routine")],
        lists={("anthropic", "gateway"): [SONNET, OPUS, OPUS_NEW]},
    )

    receipt = _run(world, fake)

    muc = _muc()
    (row,) = _suggestions(world)
    assert (row["board"], row["project_id"]) == ("shop", world.shop)
    assert row["recommendation_kind"] == "provider_model_policy"
    assert row["recommendation_subject_id"] == _update("anthropic", OPUS, OPUS_NEW)
    assert row["target_profile"] == PLANNER
    assert (row["status"], row["review_policy"]) == ("review", "owner")
    assert row["provenance_authority"] == f"hermes-profile:{PLANNER}"
    assert row["provenance_ref"] == f"kanban-task:{world.card}"

    assert _receipts(world) == [{"run_id": world.run_id, "payload": receipt}]
    assert (receipt["result"], receipt["practice"], receipt["month"]) == ("filed", False, MONTH)
    assert receipt["filed"]["task_id"] == row["id"]
    (checked,) = receipt["candidates"]
    assert (checked["provider"], checked["from_model"], checked["to_model"]) == ("anthropic", OPUS, OPUS_NEW)
    assert checked["result"] == "passed"
    assert checked["roles"] == [PLANNER, DESIGNER]
    assert checked["account"] == {"gateway": True}
    assert (checked["compatibility"]["effort"], checked["compatibility"]["context"]) == (True, True)
    assert [
        (probe["sign_in"], probe["passed"], probe["input_tokens"], probe["output_tokens"])
        for probe in checked["probe"]
    ] == [("gateway", True, 40, 2)]
    assert checked["route_revisions"] == {PLANNER: f"rev-{PLANNER}", DESIGNER: f"rev-{DESIGNER}"}
    assert [call[:5] for call in fake.probe_calls] == [
        ("anthropic", OPUS_NEW, "gateway", "max", muc.PROBE_QUESTION)
    ]
    assert str(world.root) not in json.dumps(row) + json.dumps(receipt)


@pytest.mark.parametrize(
    "build_list", [[SONNET], RuntimeError(f"401 for {LEAK}")], ids=["missing", "list-error"]
)
def test_candidate_one_sign_in_does_not_list_files_nothing(world, build_list):
    fake = Fake(
        routes=[(BUSINESS, "anthropic", SONNET, "high", "routine"), (WORKER, "anthropic", SONNET, "max", "routine")],
        lists={("anthropic", "gateway"): [SONNET, SONNET_NEW], ("anthropic", "build"): build_list},
        sign_ins={WORKER: (("build",), "")},
    )

    receipt = _run(world, fake)

    assert _suggestions(world) == []
    assert receipt["result"] == "nothing_filed"
    (checked,) = receipt["candidates"]
    assert (checked["to_model"], checked["result"]) == (SONNET_NEW, "not_listed")
    assert checked["account"] == {"gateway": True, "build": False}
    assert fake.probe_calls == []
    assert [event["payload"] for event in _receipts(world)] == [receipt]
    assert LEAK not in _dump(world)


def test_unsupported_effort_files_nothing(world):
    fake = Fake(
        routes=[(PLANNER, "anthropic", OPUS, "max", "routine")],
        lists={("anthropic", "gateway"): [OPUS, OPUS_NEW]},
        capabilities={OPUS_NEW: (False, 200_000)},
    )

    receipt = _run(world, fake)

    assert _suggestions(world) == []
    assert receipt["result"] == "nothing_filed"
    (checked,) = receipt["candidates"]
    assert checked["result"] == "effort_unsupported"
    assert checked["compatibility"]["effort"] is False
    assert fake.probe_calls == []
    assert len(_receipts(world)) == 1


@pytest.mark.parametrize(
    "answer", ["I would rather not say.", RuntimeError(f"401 for {LEAK}")], ids=["wrong-answer", "error"]
)
def test_failed_probe_files_nothing(world, caplog, answer):
    caplog.set_level(logging.DEBUG)
    fake = Fake(
        routes=[(PLANNER, "anthropic", OPUS, "max", "routine")],
        lists={("anthropic", "gateway"): [OPUS, OPUS_NEW]},
        answers={OPUS_NEW: answer},
    )

    receipt = _run(world, fake)

    assert _suggestions(world) == []
    assert receipt["result"] == "nothing_filed"
    (checked,) = receipt["candidates"]
    assert checked["result"] == "probe_failed"
    assert [probe["passed"] for probe in checked["probe"]] == [False]
    assert len(fake.probe_calls) == 1
    assert len(_receipts(world)) == 1
    assert LEAK not in _dump(world) + caplog.text


@pytest.mark.parametrize(
    ("routes", "listed", "winner"),
    [
        pytest.param(
            [(PLANNER, "anthropic", SONNET, "high", "routine"), (BUSINESS, "anthropic", OPUS, "max", "routine")],
            [OPUS_NEW, SONNET_NEW],
            (SONNET, SONNET_NEW),
            id="role-order",
        ),
        pytest.param(
            [(BUSINESS, "anthropic", OPUS, "high", "routine"), (BUSINESS, "anthropic", SONNET, "max", "deep")],
            [OPUS_NEW, SONNET_NEW],
            (SONNET, SONNET_NEW),
            id="deep-before-routine",
        ),
        pytest.param(
            [(PLANNER, "anthropic", OPUS, "max", "routine")],
            [OPUS_NEW, OPUS_NEWER],
            (OPUS, OPUS_NEWER),
            id="newest-first",
        ),
    ],
)
def test_two_candidates_file_one_in_rank_order(world, routes, listed, winner):
    fake = Fake(routes=routes, lists={("anthropic", "gateway"): [OPUS, SONNET, *listed]})

    receipt = _run(world, fake)

    (row,) = _suggestions(world)
    assert row["recommendation_subject_id"] == _update("anthropic", *winner)
    assert [checked["to_model"] for checked in receipt["candidates"]] == [winner[1]]
    assert [call[1] for call in fake.probe_calls] == [winner[1]]


def test_rejected_pair_is_never_filed_again(world):
    rejected = _update("anthropic", OPUS, OPUS_NEW, "2026-09")
    _past_suggestion(world, "shop", rejected, "rejected")
    fake = Fake(
        routes=[(PLANNER, "anthropic", OPUS, "max", "routine")],
        lists={("anthropic", "gateway"): [OPUS, OPUS_NEW]},
    )

    for when in (_at(2026, 11), _at(2027, 1)):
        fake.when = when
        receipt = _run(world, fake)
        assert receipt["result"] == "nothing_filed"
        assert [(c["to_model"], c["result"]) for c in receipt["candidates"]] == [(OPUS_NEW, "rejected_before")]

    assert [row["recommendation_subject_id"] for row in _suggestions(world)] == [rejected]
    assert fake.probe_calls == []
    assert len(_receipts(world)) == 2


def test_deferred_pair_is_filed_again_only_in_a_new_month(world):
    _past_suggestion(world, "shop", _update("anthropic", OPUS, OPUS_NEW), "deferred")
    fake = Fake(
        routes=[(PLANNER, "anthropic", OPUS, "max", "routine")],
        lists={("anthropic", "gateway"): [OPUS, OPUS_NEW]},
    )

    receipt = _run(world, fake)
    assert receipt["result"] == "nothing_filed"
    assert [(c["to_model"], c["result"]) for c in receipt["candidates"]] == [(OPUS_NEW, "deferred_this_month")]
    assert fake.probe_calls == []

    fake.when = _at(2026, 12, 1)
    receipt = _run(world, fake)
    assert receipt["result"] == "filed"
    assert [row["recommendation_subject_id"] for row in _suggestions(world)] == [
        _update("anthropic", OPUS, OPUS_NEW),
        _update("anthropic", OPUS, OPUS_NEW, "2026-12"),
    ]
    assert len(_receipts(world)) == 2


def test_owner_label_reason_and_evidence_pass_the_owner_text_check_and_name_no_model(world):
    fake = Fake(
        routes=[(PLANNER, "anthropic", OPUS, "max", "routine"), (BUSINESS, "anthropic", SONNET, "high", "routine")],
        lists={("anthropic", "gateway"): [OPUS, OPUS_NEW, SONNET]},
    )

    _run(world, fake)

    muc = _muc()
    (row,) = _suggestions(world)
    label, reason = row["recommendation_label"], row["recommendation_rationale"]
    evidence = json.loads(row["recommendation_evidence"])
    assert label == muc.OWNER_TITLE == "A newer version of an AI model is ready for part of your team."
    assert reason == muc.OWNER_REASON == (
        "Raphael checked that your account can use it, that it works with Raphael, and that it did one "
        "sample piece of work correctly. Update uses it for new work only. Work already started or "
        "waiting keeps its current setting. You can undo it in Settings."
    )
    assert check_owner_text(label, "title") == label
    assert check_owner_text(reason, "planner_prose") == reason
    texts = [evidence[key] for key in ("need", "expected_benefit", "risks", "cost", "rollback")]
    for text in texts:
        assert check_owner_text(text, "planner_prose") == text
    owner_text = " ".join([label, reason, *texts]).lower()
    for name in (OPUS, OPUS_NEW, SONNET, "anthropic", "openai", "codex", "claude", "opus", "sonnet", "gpt"):
        assert name not in owner_text


def test_probe_runs_with_fallbacks_disabled(world):
    assert fallback_config.FALLBACKS_DISABLED_ENV not in world.env
    fake = Fake(
        routes=[(BUSINESS, "anthropic", SONNET, "high", "routine"), (WORKER, "anthropic", SONNET, "max", "routine")],
        lists={("anthropic", "gateway"): [SONNET, SONNET_NEW], ("anthropic", "build"): [SONNET, SONNET_NEW]},
        sign_ins={WORKER: (("build",), "")},
    )

    receipt = _run(world, fake)

    assert receipt["result"] == "filed"
    # One short call for each sign-in, each one with fallbacks disabled.
    assert sorted(call[2] for call in fake.probe_calls) == ["build", "gateway"]
    assert [call[-1] for call in fake.probe_calls] == [True, True]
    # The run leaves the worker's process as it found it.
    assert fallback_config.FALLBACKS_DISABLED_ENV not in world.after["env"]
    assert world.after["fallbacks_disabled"] is False


def test_practice_files_a_suggestion_marked_as_practice_and_changes_no_route(world, monkeypatch):
    from hermes_cli import config as hermes_config

    def _refuse(*_args, **_kwargs):
        raise AssertionError("a practice run must not change a route, the configuration or the record")

    for owner, name in (
        (hermes_config, "apply_profile_route_batch"),
        (hermes_config, "save_config"),
        (model_policy, "apply_model_update_record"),
        (model_policy, "restore_model_update_record"),
    ):
        monkeypatch.setattr(owner, name, _refuse)
    fake = Fake(
        routes=[(PLANNER, "anthropic", OPUS, "max", "routine"), (BUSINESS, "anthropic", SONNET, "high", "routine")],
        lists={("anthropic", "gateway"): [OPUS, OPUS_NEW, SONNET]},
    )
    before = _files(world.root)

    receipt = _run(world, fake, practice_role=PLANNER)

    muc = _muc()
    assert _files(world.root) == before
    assert model_policy.read_model_updates() == ()
    (row,) = _suggestions(world)
    assert row["recommendation_subject_id"] == _update("anthropic", OPUS, OPUS)
    assert row["target_profile"] == PLANNER
    assert muc.PRACTICE_SENTENCE == "This is a practice run. Clicking Update changes nothing."
    assert muc.PRACTICE_SENTENCE in row["recommendation_rationale"]
    assert not any(json.loads(row["recommendation_evidence"])["requested_scope"].values())
    assert (receipt["result"], receipt["practice"]) == ("filed", True)
    assert receipt["filed"]["task_id"] == row["id"]
    # The probe still runs, on the role's current model.
    assert [call[:3] for call in fake.probe_calls] == [("anthropic", OPUS, "gateway")]


def test_unproven_sign_in_files_nothing_for_that_model_and_the_receipt_says_why(world):
    reason = "The worker uses the build sign-in or the gateway sign-in, and the check cannot tell which."
    fake = Fake(
        routes=[
            (PLANNER, "anthropic", OPUS, "max", "routine"),
            (BUSINESS, "anthropic", SONNET, "high", "routine"),
            (WORKER, "anthropic", OPUS, "max", "routine"),
        ],
        lists={
            ("anthropic", "gateway"): [OPUS, OPUS_NEW, SONNET, SONNET_NEW],
            ("anthropic", "build"): [OPUS, OPUS_NEW, SONNET, SONNET_NEW],
        },
        sign_ins={WORKER: (None, reason)},
    )

    receipt = _run(world, fake)

    assert [row["recommendation_subject_id"] for row in _suggestions(world)] == [
        _update("anthropic", SONNET, SONNET_NEW)
    ]
    (entry,) = [model for model in receipt["models"] if model["model"] == OPUS]
    assert entry["result"] == "sign_in_unproven"
    assert reason in entry["reason"]
    assert [call[1] for call in fake.probe_calls] == [SONNET_NEW]


def test_worker_env_reaches_every_board_and_the_root_registry(world):
    # Past decisions sit on boards the worker is not pinned to.
    _past_suggestion(world, "garden", _update("anthropic", OPUS, OPUS_NEW, "2026-08"), "rejected",
                     project=world.garden)
    _past_suggestion(world, "default", _update("openai-codex", SOL, SOL_NEW), "deferred")
    fake = Fake(
        routes=[
            (DEFAULT, "openai-codex", SOL, "max", "routine"),
            (PLANNER, "anthropic", OPUS, "max", "routine"),
            (BUSINESS, "anthropic", SONNET, "high", "routine"),
        ],
        lists={
            ("openai-codex", "codex"): [SOL, SOL_NEW],
            ("anthropic", "gateway"): [OPUS, OPUS_NEW, SONNET, SONNET_NEW],
        },
    )
    boards = _board_files(world.root)
    assert set(boards) == {"default", "planning", "shop", "garden"}
    before = _count(boards)

    receipt = _run(world, fake)

    after = _count(boards)
    # The receipt is the production proof; the counts above are read independently.
    assert sorted(receipt["boards_read"]) == sorted(boards)
    assert {board: after[board][0] - before[board][0] for board in boards} == {
        "default": 0, "planning": 0, "shop": 1, "garden": 0,
    }
    assert {board: after[board][1] - before[board][1] for board in boards} == {
        "default": 0, "planning": 1, "shop": 0, "garden": 0,
    }
    assert receipt["filed"]["board"] == "shop"
    assert receipt["filed"]["subject_id"] == _update("anthropic", SONNET, SONNET_NEW)
    assert [(c["to_model"], c["result"]) for c in receipt["candidates"]] == [
        (SOL_NEW, "deferred_this_month"),
        (OPUS_NEW, "rejected_before"),
        (SONNET_NEW, "passed"),
    ]
    assert [call[1] for call in fake.probe_calls] == [SONNET_NEW]


def test_update_check_command_runs_the_check_with_the_practice_role(monkeypatch):
    from hermes_cli.subcommands import model as model_subcommand

    muc = _muc()
    calls = []

    def run_update_check(*, practice_role=None, seams=None):
        calls.append(practice_role)
        return {"result": "nothing_filed", "reason": "No newer version was found.", "filed": None}

    monkeypatch.setattr(muc, "run_update_check", run_update_check)

    assert model_subcommand.cmd_model_update_check(argparse.Namespace(practice=None)) == 0
    assert model_subcommand.cmd_model_update_check(argparse.Namespace(practice=PLANNER)) == 0
    assert calls == [None, PLANNER]


# ---------------------------------------------------------------------------
# Review regressions: every run below goes through the command, in-process.
# ---------------------------------------------------------------------------


def _command(world, seams, *argv):
    """``hermes model update-check`` through the model parser and its handler, as the worker."""
    from hermes_cli.subcommands.model import build_model_parser

    muc = _muc()
    parser = argparse.ArgumentParser(prog="hermes")
    build_model_parser(parser.add_subparsers(dest="command"), cmd_model=lambda args: 0)
    with pytest.MonkeyPatch.context() as patch:
        for key in [key for key in os.environ if key not in world.env]:
            patch.delenv(key)
        for key, value in world.env.items():
            if os.environ.get(key) != value:
                patch.setenv(key, value)
        patch.setattr(muc, "default_seams", lambda: seams)
        args = parser.parse_args(["model", "update-check", *argv])
        assert args.func(args) == 0
    return _receipts(world)[-1]["payload"]


@pytest.mark.parametrize(
    "answer",
    [
        "The expression evaluates to 99, not 45.",
        "Not 45.",
        "It adds the whole numbers from 0 to 9.",
        "-45",
        "45.0",
    ],
    ids=["contradictory", "negated", "explanation-only", "near-negative", "near-decimal"],
)
def test_probe_answer_that_is_not_the_bare_number_files_nothing(world, answer):
    fake = Fake(
        routes=[(PLANNER, "anthropic", OPUS, "max", "routine")],
        lists={("anthropic", "gateway"): [OPUS, OPUS_NEW]},
        answers={OPUS_NEW: answer},
    )

    receipt = _command(world, fake.seams(_muc()))

    assert _suggestions(world) == []
    assert receipt["result"] == "nothing_filed"
    (checked,) = receipt["candidates"]
    assert checked["result"] == "probe_failed"
    assert [probe["passed"] for probe in checked["probe"]] == [False]


@pytest.mark.parametrize("answer", ["45", "45.", " 45 \n"], ids=["bare", "full-stop", "whitespace"])
def test_probe_answer_of_the_bare_number_passes(world, answer):
    fake = Fake(
        routes=[(PLANNER, "anthropic", OPUS, "max", "routine")],
        lists={("anthropic", "gateway"): [OPUS, OPUS_NEW]},
        answers={OPUS_NEW: answer},
    )

    receipt = _command(world, fake.seams(_muc()))

    assert receipt["result"] == "filed"
    assert [row["recommendation_subject_id"] for row in _suggestions(world)] == [
        _update("anthropic", OPUS, OPUS_NEW)
    ]


def test_probe_answer_format_is_the_whole_reply():
    muc = _muc()
    for text in ("45", "45.", "45!", "45\n", "  45  "):
        assert muc._answered(text), text
    for text in ("The expression evaluates to 99, not 45.", "Not 45", "45, not 99", "45 or 46",
                 "Answer: 45", "145", "450", "4.5", "45.5", "45.0", "-45", "forty-five", "", None):
        assert not muc._answered(text), text


def _catalog(monkeypatch, rows, contexts):
    """The catalog the default capability reader sees: ``rows`` models and ``contexts`` windows."""
    from agent import models_dev

    def capabilities(provider, model, **_kwargs):
        return models_dev.ModelCapabilities(supports_reasoning=True) if model in rows else None

    monkeypatch.setattr(models_dev, "get_model_capabilities", capabilities)
    monkeypatch.setattr(models_dev, "lookup_models_dev_context", lambda provider, model, **_: contexts.get(model))


@pytest.mark.parametrize(
    ("rows", "contexts", "result", "compatibility"),
    [
        pytest.param({OPUS}, {OPUS: 200_000}, "capability_unknown", (None, None), id="no-candidate-row"),
        pytest.param(set(), {}, "capability_unknown", (None, None), id="no-rows-at-all"),
        pytest.param({OPUS, OPUS_NEW}, {OPUS: 200_000}, "context_unknown", (True, None), id="no-candidate-context"),
        pytest.param({OPUS, OPUS_NEW}, {OPUS_NEW: 200_000}, "context_unknown", (True, None), id="no-current-context"),
    ],
)
def test_missing_compatibility_evidence_files_nothing_and_says_why(world, monkeypatch, rows, contexts,
                                                                   result, compatibility):
    muc = _muc()
    _catalog(monkeypatch, rows, contexts)
    fake = Fake(routes=[(PLANNER, "anthropic", OPUS, "max", "routine")],
                lists={("anthropic", "gateway"): [OPUS, OPUS_NEW]})

    receipt = _command(world, replace(fake.seams(muc), capabilities=muc._capability_row))

    assert _suggestions(world) == []
    assert receipt["result"] == "nothing_filed"
    (checked,) = receipt["candidates"]
    assert checked["result"] == result
    assert (checked["compatibility"]["effort"], checked["compatibility"]["context"]) == compatibility
    assert checked["compatibility"]["reason"]
    assert fake.probe_calls == []


def test_effort_the_role_uses_must_be_accepted_exactly(world):
    # The candidate reasons, but does not accept the exact effort the role runs at.
    fake = Fake(
        routes=[(PLANNER, "anthropic", OPUS, "max", "routine"), (DESIGNER, "anthropic", OPUS, "high", "deep")],
        lists={("anthropic", "gateway"): [OPUS, OPUS_NEW]},
        capabilities={OPUS_NEW: (True, 200_000, frozenset({"low", "medium", "high"}))},
    )

    receipt = _command(world, fake.seams(_muc()))

    assert _suggestions(world) == []
    (checked,) = receipt["candidates"]
    assert checked["result"] == "effort_unsupported"
    assert checked["compatibility"]["effort"] is False
    assert checked["compatibility"]["efforts"] == ["high", "max"]
    assert "max" in checked["compatibility"]["reason"]
    assert fake.probe_calls == []


def test_known_compatible_candidate_passes_through_the_default_reader(world, monkeypatch):
    muc = _muc()
    _catalog(monkeypatch, {OPUS, OPUS_NEW}, {OPUS: 200_000, OPUS_NEW: 1_000_000})
    fake = Fake(routes=[(PLANNER, "anthropic", OPUS, "max", "routine")],
                lists={("anthropic", "gateway"): [OPUS, OPUS_NEW]})

    receipt = _command(world, replace(fake.seams(muc), capabilities=muc._capability_row))

    assert receipt["result"] == "filed"
    (checked,) = receipt["candidates"]
    assert (checked["compatibility"]["effort"], checked["compatibility"]["context"]) == (True, True)
    assert [call[1:4] for call in fake.probe_calls] == [(OPUS_NEW, "gateway", "max")]


@contextlib.contextmanager
def _every_log_record():
    """Every record any logger creates, at DEBUG: raw message, args and exception, not a formatted view."""
    records = []
    factory = logging.getLogRecordFactory()

    def capture(*args, **kwargs):
        record = factory(*args, **kwargs)
        records.append(record)
        return record

    loggers = [logging.getLogger()] + [
        found for found in logging.root.manager.loggerDict.values() if isinstance(found, logging.Logger)
    ]
    prior = [(found, found.level, found.disabled) for found in loggers]
    logging.setLogRecordFactory(capture)
    # Each setLevel clears every logger's cache, so setting them one by one grows with the square of the loggers
    # a long run has made. The levels are assigned directly and the root's one setLevel clears the caches once.
    for found in loggers:
        found.level, found.disabled = logging.DEBUG, False
    logging.getLogger().setLevel(logging.DEBUG)
    try:
        yield records
    finally:
        logging.setLogRecordFactory(factory)
        for found, level, disabled in prior:
            found.level, found.disabled = level, disabled
        logging.getLogger().setLevel(prior[0][1])


def _raw_text(records):
    parts = []
    for record in records:
        parts += [str(record.msg), repr(record.args), str(record.exc_text), str(record.stack_info)]
        if record.exc_info:
            parts.append(logging.Formatter().formatException(record.exc_info))
        try:
            parts.append(record.getMessage())
        except Exception:  # noqa: BLE001 - a bad record still has its raw parts above
            pass
    return "\n".join(parts)


@pytest.mark.parametrize("provider", ["anthropic", "openai-codex"])
def test_default_account_list_error_never_logs_the_sign_in_value(world, monkeypatch, provider):
    import httpx

    from hermes_cli import models

    muc = _muc()
    monkeypatch.setattr(muc, "_sign_in_value", lambda *_: LEAK)

    def echoing(*_args, **kwargs):
        headers = kwargs.get("headers") or {}
        raise RuntimeError("Account response echoed " + " ".join(headers.values()))

    monkeypatch.setattr(models, "_get_json", echoing)
    monkeypatch.setattr(httpx, "get", echoing)
    role = (PLANNER, "anthropic", OPUS) if provider == "anthropic" else (DEFAULT, "openai-codex", SOL)
    fake = Fake(routes=[(*role, "max", "routine")], lists={})

    with _every_log_record() as records:
        receipt = _command(world, replace(fake.seams(muc), account_models=muc._account_model_ids))

    assert receipt["result"] == "nothing_filed"
    (entry,) = receipt["models"]
    assert entry["result"] == "list_unreadable"
    # The capture works: the check's own type-only line is there, the value is not.
    assert any("account list could not be read" in str(record.msg) for record in records)
    assert LEAK not in _raw_text(records)
    assert LEAK not in json.dumps(receipt) + _dump(world)


def test_repeated_run_under_one_planning_card_files_no_second_suggestion(world):
    fake = Fake(routes=[(PLANNER, "anthropic", OPUS, "max", "routine")],
                lists={("anthropic", "gateway"): [OPUS, OPUS_NEW, OPUS_NEWER]})
    boards = _board_files(world.root)
    before = _count(boards)

    first = _command(world, fake.seams(_muc()))
    second = _command(world, fake.seams(_muc()))

    after = _count(boards)
    assert [row["recommendation_subject_id"] for row in _suggestions(world)] == [
        _update("anthropic", OPUS, OPUS_NEWER)
    ]
    assert {board: after[board][0] - before[board][0] for board in boards} == {
        "default": 0, "planning": 0, "shop": 1, "garden": 0,
    }
    assert [event["payload"] for event in _receipts(world)] == [first, second]
    assert (first["result"], second["result"]) == ("filed", "nothing_filed")
    # The budget is checked before any further pair is chosen or probed.
    assert second["candidates"] == [] and second["models"] == []
    assert second["budget"]["filed_before"] == [
        {"board": "shop", "task_id": first["filed"]["task_id"], "subject_id": first["filed"]["subject_id"]}
    ]
    assert [call[1] for call in fake.probe_calls] == [OPUS_NEWER]


def test_concurrent_runs_under_one_planning_card_file_at_most_one(world, monkeypatch):
    from hermes_cli.subcommands.model import build_model_parser

    muc = _muc()
    barrier = threading.Barrier(2, timeout=60)
    seams = {}
    for name in ("monthly", "practice"):
        base = Fake(routes=[(PLANNER, "anthropic", OPUS, "max", "routine")],
                    lists={("anthropic", "gateway"): [OPUS, OPUS_NEWER]}).seams(muc)

        def probe(*args, _base=base):
            barrier.wait()  # both runs are past every check before either files
            return _base.probe(*args)

        seams[name] = replace(base, probe=probe)
    for key in [key for key in os.environ if key not in world.env]:
        monkeypatch.delenv(key)
    for key, value in world.env.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(muc, "default_seams", lambda: seams[threading.current_thread().name])
    parser = argparse.ArgumentParser(prog="hermes")
    build_model_parser(parser.add_subparsers(dest="command"), cmd_model=lambda args: 0)
    codes = {}

    def command(name, *argv):
        args = parser.parse_args(["model", "update-check", *argv])
        codes[name] = args.func(args)

    threads = [threading.Thread(target=command, name="monthly", args=("monthly",)),
               threading.Thread(target=command, name="practice", args=("practice", "--practice", PLANNER))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(120)

    assert codes == {"monthly": 0, "practice": 0}
    assert len(_suggestions(world)) == 1
    receipts = [event["payload"] for event in _receipts(world)]
    assert sorted(receipt["result"] for receipt in receipts) == ["filed", "nothing_filed"]


# ---------------------------------------------------------------------------
# Second review: the real probe and each role's own sign-in, through the
# installed ``hermes`` entry point as the worker. Fakes sit only at the client
# and account boundaries; every value below is a placeholder, not a sign-in.
# ---------------------------------------------------------------------------


def _cli(world, seams, *argv, env=None):
    """``hermes model update-check`` through the installed entry point, as the worker.

    Where no ``hermes`` script is installed next to this Python, the target
    the script would call (``[project.scripts]`` in pyproject.toml) runs.
    """
    muc = _muc()
    env = dict(world.env if env is None else env)
    script = Path(sys.executable).parent / "hermes"
    with pytest.MonkeyPatch.context() as patch:
        for key in [key for key in os.environ if key not in env]:
            patch.delenv(key)
        for key, value in env.items():
            patch.setenv(key, value)
        patch.setattr(muc, "default_seams", lambda: seams)
        patch.setattr(sys, "argv", ["hermes", "model", "update-check", *argv])
        try:
            if script.exists():
                runpy.run_path(str(script), run_name="__main__")
            else:
                from hermes_cli.main import main

                sys.exit(main())
        except SystemExit as exc:
            assert exc.code in (None, 0), f"the command exited with {exc.code}"
    return _receipts(world)[-1]["payload"]


def _planner_pinned(world):
    """The planning profile runs on another model and the dispatcher's fallback switch is on."""
    (world.root / "profiles" / PLANNER / "config.yaml").write_text(json.dumps({
        "model": {"provider": "anthropic", "default": OPUS},
        "agent": {"reasoning_effort": "max"},
        "fallback_providers": [],
        "fallback_model": None,
    }))
    return {**world.env, fallback_config.FALLBACKS_DISABLED_ENV: "1"}


class _Http:
    """The fake HTTP boundary under the real provider SDKs: every request sent, and its answer.

    It answers each request in the format it asks for (a stream or one body),
    with 7 input and 1 output tokens. A refusal (``status``) echoes the sign-in
    the request carried, as a careless provider would. While a request is in
    flight the check's own clock moves ``after`` seconds, so no test waits.
    """

    def __init__(self, monkeypatch, *, status=200, after=1.0):
        import httpx

        self.requests = []
        self.status, self.after, self.now = status, after, 5000.0
        monkeypatch.setattr(httpx.Client, "send", lambda _client, request, **_kwargs: self.answer(request))
        monkeypatch.setattr(_muc(), "_clock", lambda: self.now, raising=False)

    def sent(self):
        return [json.loads(request.content) for request in self.requests]

    @staticmethod
    def credential(request):
        return request.headers.get("x-api-key") or request.headers.get("authorization", "").removeprefix("Bearer ")

    def answer(self, request):
        import httpx

        self.requests.append(request)
        self.now += self.after
        body = json.loads(request.content)
        if self.status != 200:
            error = {"type": "invalid_request_error",
                     "message": f"stream not supported for {self.credential(request)}"}
            return httpx.Response(self.status, json={"type": "error", "error": error}, request=request)
        if request.url.path.endswith("/responses"):
            item = {"type": "message", "id": "msg_fake", "role": "assistant", "status": "completed",
                    "content": [{"type": "output_text", "text": "45", "annotations": []}]}
            reply = {"id": "resp_fake", "object": "response", "created_at": 0, "status": "completed",
                     "model": body["model"], "output": [item],
                     "usage": {"input_tokens": 7, "output_tokens": 1, "total_tokens": 8}}
            events = [{"type": "response.output_item.done", "output_index": 0, "item": item},
                      {"type": "response.completed", "response": reply}]
            stream = "".join(f"data: {json.dumps(event)}\n\n" for event in events) + "data: [DONE]\n\n"
        else:
            reply = {"id": "msg_fake", "type": "message", "role": "assistant", "model": body["model"],
                     "content": [{"type": "text", "text": "45"}], "stop_reason": "end_turn",
                     "stop_sequence": None, "usage": {"input_tokens": 7, "output_tokens": 1}}
            events = [
                {"type": "message_start", "message": {**reply, "content": [], "stop_reason": None,
                                                      "usage": {"input_tokens": 7, "output_tokens": 0}}},
                {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
                {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "45"}},
                {"type": "content_block_stop", "index": 0},
                {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                 "usage": {"output_tokens": 1}},
                {"type": "message_stop"},
            ]
            stream = "".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events)
        if body.get("stream"):
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=stream,
                                  request=request)
        return httpx.Response(200, json=reply, request=request)


def _probes(checked):
    return [(probe["sign_in"], probe["passed"], probe["input_tokens"], probe["output_tokens"])
            for probe in checked["probe"]]


def test_newer_candidate_probe_reaches_the_client_with_its_route_effort_and_sign_in(world, monkeypatch):
    muc = _muc()
    env = _planner_pinned(world)
    http = _Http(monkeypatch)
    monkeypatch.setattr(muc, "_sign_in_value", lambda provider, name: f"placeholder-{name}")
    fake = Fake(routes=[(PLANNER, "anthropic", OPUS, "max", "routine")],
                lists={("anthropic", "gateway"): [OPUS, OPUS_NEW]})

    receipt = _cli(world, replace(fake.seams(muc), probe=muc._probe_call), env=env)

    assert receipt["result"] == "filed"
    # One request, to the candidate, with that sign-in's exact value and the route's effort.
    assert [http.credential(request) for request in http.requests] == ["placeholder-gateway"]
    (sent,) = http.sent()
    assert sent["model"] == OPUS_NEW
    assert (sent["thinking"]["type"], sent["output_config"]) == ("adaptive", {"effort": "max"})
    (checked,) = receipt["candidates"]
    assert _probes(checked) == [("gateway", True, 7, 1)]
    assert "placeholder-gateway" not in json.dumps(receipt) + _dump(world)


def test_practice_probe_sends_each_sign_ins_exact_value_once_in_order(world, monkeypatch):
    muc = _muc()
    env = _planner_pinned(world)
    http = _Http(monkeypatch)
    monkeypatch.setattr(muc, "_sign_in_value", lambda provider, name: f"placeholder-{name}")
    fake = Fake(routes=[(WORKER, "anthropic", OPUS, "max", "deep")],
                lists={("anthropic", "gateway"): [OPUS], ("anthropic", "build"): [OPUS]},
                sign_ins={WORKER: (("gateway", "build"), "")})

    receipt = _cli(world, replace(fake.seams(muc), probe=muc._probe_call), "--practice", WORKER, env=env)

    assert receipt["result"] == "filed"
    assert [http.credential(request) for request in http.requests] == ["placeholder-gateway", "placeholder-build"]
    assert [sent["model"] for sent in http.sent()] == [OPUS, OPUS]
    assert _probes(receipt["candidates"][0]) == [("gateway", True, 7, 1), ("build", True, 7, 1)]


def test_codex_probe_builds_its_client_from_that_sign_ins_exact_value(world, monkeypatch):
    from agent import auxiliary_client as aux

    muc = _muc()
    env = _planner_pinned(world)
    http = _Http(monkeypatch)

    def refuse(*_args, **_kwargs):
        raise AssertionError("the probe never reads the pool, the stored login or the shared client cache")

    for name in ("_read_codex_access_token", "_select_pool_entry", "_peek_pool_entry", "_get_cached_client"):
        monkeypatch.setattr(aux, name, refuse)
    monkeypatch.setattr(muc, "_sign_in_value", lambda provider, name: f"placeholder-{name}")
    fake = Fake(routes=[(DEFAULT, "openai-codex", SOL, "max", "routine")],
                lists={("openai-codex", "codex"): [SOL, SOL_NEW]})

    receipt = _cli(world, replace(fake.seams(muc), probe=muc._probe_call), env=env)

    assert receipt["result"] == "filed"
    assert [http.credential(request) for request in http.requests] == ["placeholder-codex"]
    assert [(sent["model"], sent["stream"]) for sent in http.sent()] == [(SOL_NEW, True)]
    assert _probes(receipt["candidates"][0]) == [("codex", True, 7, 1)]


def _scoped_values(monkeypatch, module, name, answer):
    """Replace one sign-in resolver; it answers from the profile scope it runs in."""
    from hermes_constants import get_hermes_home

    scopes = []

    def resolver(*_args):
        scopes.append(get_hermes_home().name)
        return answer(get_hermes_home().name)

    monkeypatch.setattr(module, name, resolver)
    return scopes


def test_each_roles_own_gateway_account_must_list_the_candidate(world, monkeypatch):
    from agent import credential_pool

    from hermes_cli import models

    muc = _muc()
    values = {PLANNER: "placeholder-planner-account", DESIGNER: "placeholder-designer-account"}
    scopes = _scoped_values(
        monkeypatch, credential_pool, "preview_runtime_selection",
        lambda scope: (SimpleNamespace(runtime_api_key=values.get(scope), access_token=""), False),
    )
    listed = {values[PLANNER]: [OPUS, OPUS_NEW], values[DESIGNER]: [OPUS]}
    asked = []
    monkeypatch.setattr(models, "_fetch_anthropic_models",
                        lambda *, api_key, **_kwargs: asked.append(api_key) or listed[api_key])
    fake = Fake(routes=[(PLANNER, "anthropic", OPUS, "max", "routine"), (DESIGNER, "anthropic", OPUS, "max", "routine")],
                lists={})

    receipt = _cli(world, replace(fake.seams(muc), sign_ins=muc._role_sign_ins, account_models=muc._account_model_ids))

    assert receipt["result"] == "nothing_filed" and _suggestions(world) == []
    assert set(scopes) == {PLANNER, DESIGNER}
    (checked,) = receipt["candidates"]
    assert (checked["to_model"], checked["result"]) == (OPUS_NEW, "not_listed")
    assert sorted(checked["account"].values()) == [False, True]
    assert sorted(asked) == sorted(values.values())
    assert fake.probe_calls == []
    written = json.dumps(receipt) + _dump(world)
    assert not any(value in written for value in values.values())


def test_each_roles_own_codex_pool_account_must_list_the_candidate(world, monkeypatch):
    from agent import credential_pool

    from hermes_cli import codex_models

    muc = _muc()
    root = world.root.name
    values = {root: "placeholder-default-pool", BUSINESS: "placeholder-business-pool"}
    scopes = _scoped_values(
        monkeypatch, credential_pool, "preview_runtime_selection",
        lambda scope: (SimpleNamespace(runtime_api_key=values[scope], access_token=""), False),
    )
    listed = {values[root]: [SOL, SOL_NEW], values[BUSINESS]: [SOL]}
    monkeypatch.setattr(codex_models, "_fetch_models_from_api", lambda value: listed[value])
    fake = Fake(routes=[(DEFAULT, "openai-codex", SOL, "max", "routine"),
                        (BUSINESS, "openai-codex", SOL, "max", "routine")], lists={})

    receipt = _cli(world, replace(fake.seams(muc), sign_ins=muc._role_sign_ins, account_models=muc._account_model_ids))

    assert receipt["result"] == "nothing_filed" and _suggestions(world) == []
    assert set(scopes) == {root, BUSINESS}
    (checked,) = receipt["candidates"]
    assert (checked["to_model"], checked["result"]) == (SOL_NEW, "not_listed")
    assert sorted(checked["account"].values()) == [False, True]
    assert fake.probe_calls == []
    written = json.dumps(receipt) + _dump(world)
    assert not any(value in written for value in values.values())


@pytest.mark.parametrize("borrowed", [False, True], ids=["own-scope-empty", "only-planner-env"])
def test_role_whose_own_sign_in_cannot_be_proven_files_nothing_for_that_model(world, monkeypatch, borrowed):
    from agent import credential_pool
    from agent.secret_scope import get_secret

    from hermes_cli import models

    muc = _muc()
    # The planner and the business role have their own value; the designer has none.
    for role in (PLANNER, BUSINESS):
        home = world.root / "profiles" / role
        home.mkdir(parents=True, exist_ok=True)
        (home / ".env").write_text(f"ANTHROPIC_TOKEN=placeholder-{role}\n")
    env = dict(world.env)
    if borrowed:
        # The worker's own process environment holds the planner's value.
        env["ANTHROPIC_TOKEN"] = f"placeholder-{PLANNER}"
    else:
        env.pop("ANTHROPIC_TOKEN", None)
    scopes = _scoped_values(
        monkeypatch, credential_pool, "preview_runtime_selection",
        lambda _scope: (SimpleNamespace(runtime_api_key=get_secret("ANTHROPIC_TOKEN"), access_token=""), False),
    )
    asked = []
    monkeypatch.setattr(models, "_fetch_anthropic_models",
                        lambda *, api_key, **_kwargs: asked.append(api_key) or [OPUS, OPUS_NEW, SONNET, SONNET_NEW])
    fake = Fake(routes=[(PLANNER, "anthropic", OPUS, "max", "routine"),
                        (DESIGNER, "anthropic", OPUS, "max", "routine"),
                        (BUSINESS, "anthropic", SONNET, "high", "routine")], lists={})

    receipt = _cli(world, replace(fake.seams(muc), sign_ins=muc._role_sign_ins, account_models=muc._account_model_ids),
                   env=env)

    assert DESIGNER in scopes
    (opus,) = [entry for entry in receipt["models"] if entry["model"] == OPUS]
    assert (opus["result"], opus["role"]) == ("sign_in_unproven", DESIGNER)
    assert opus["reason"]
    # The other model still runs its checks, on its own role's account only.
    assert [row["recommendation_subject_id"] for row in _suggestions(world)] == [
        _update("anthropic", SONNET, SONNET_NEW)
    ]
    assert asked == [f"placeholder-{BUSINESS}"]
    assert [call[1] for call in fake.probe_calls] == [SONNET_NEW]
    written = json.dumps(receipt) + _dump(world)
    assert "placeholder-raphael" not in written and str(world.root) not in written


def test_every_proven_account_lists_the_candidate_files_with_one_list_and_probe_per_account(world, monkeypatch):
    from agent import credential_pool

    from hermes_cli import models

    muc = _muc()
    # The planner and the designer share one account; the business role has its own.
    values = {PLANNER: "placeholder-shared-account", DESIGNER: "placeholder-shared-account",
              BUSINESS: "placeholder-business-account"}
    scopes = _scoped_values(
        monkeypatch, credential_pool, "preview_runtime_selection",
        lambda scope: (SimpleNamespace(runtime_api_key=values.get(scope), access_token=""), False),
    )
    asked = []
    monkeypatch.setattr(models, "_fetch_anthropic_models",
                        lambda *, api_key, **_kwargs: asked.append(api_key) or [OPUS, OPUS_NEW])
    http = _Http(monkeypatch)
    fake = Fake(routes=[(role, "anthropic", OPUS, "max", "routine") for role in (PLANNER, DESIGNER, BUSINESS)],
                lists={})
    seams = replace(fake.seams(muc), sign_ins=muc._role_sign_ins, account_models=muc._account_model_ids,
                    probe=muc._probe_call)

    receipt = _cli(world, seams, env=_planner_pinned(world))

    assert receipt["result"] == "filed"
    assert set(scopes) == {PLANNER, DESIGNER, BUSINESS}
    distinct = sorted(set(values.values()))
    assert sorted(asked) == distinct
    assert sorted(http.credential(request) for request in http.requests) == distinct
    assert len(http.requests) == 2
    (entry,) = receipt["models"]
    assert sorted(sorted(group["roles"]) for group in entry["sign_ins"]) == [
        [BUSINESS], sorted([PLANNER, DESIGNER])
    ]
    (checked,) = receipt["candidates"]
    assert list(checked["account"].values()) == [True, True]
    assert [probe["passed"] for probe in checked["probe"]] == [True, True]
    written = json.dumps(receipt) + _dump(world)
    assert not any(value in written for value in values.values())


# ---------------------------------------------------------------------------
# The owner rule of 2026-11-17, contracts A to D, each as a whole class. The
# probe runs on the real provider SDKs; only the HTTP send is fake.
# ---------------------------------------------------------------------------


def _probed(provider):
    """One route whose newer candidate every sign-in lists, so only the probe decides."""
    if provider == "anthropic":
        return Fake(routes=[(PLANNER, "anthropic", OPUS, "max", "routine")],
                    lists={("anthropic", "gateway"): [OPUS, OPUS_NEW]})
    return Fake(routes=[(DEFAULT, "openai-codex", SOL, "max", "routine")],
                lists={("openai-codex", "codex"): [SOL, SOL_NEW]})


def _probe_run(world, monkeypatch, provider, value=None, **http):
    muc = _muc()
    env = _planner_pinned(world)
    wire = _Http(monkeypatch, **http)
    monkeypatch.setattr(muc, "_sign_in_value", lambda _provider, name: value or f"placeholder-{name}")
    with _every_log_record() as records:
        receipt = _cli(world, replace(_probed(provider).seams(muc), probe=muc._probe_call), env=env)
    return receipt, wire, records


@pytest.mark.parametrize("active_lists_it", [False, True], ids=["active-unlisted", "active-listed"])
def test_account_check_lists_the_account_the_roles_runtime_selects(world, monkeypatch, active_lists_it):
    """Contract A: the runtime takes the pool's choice before the legacy env resolver; so does the check."""
    from agent import credential_pool

    from hermes_cli import auth, models, runtime_provider

    muc = _muc()
    home = world.root / "profiles" / PLANNER
    active, other = "placeholder-active-pool-account", "placeholder-other-env-account"
    (home / ".env").write_text(f"ANTHROPIC_API_KEY={other}\n")
    row = {"id": "placeholder-active-row", "label": "placeholder active account", "auth_type": "api_key",
           "priority": 0, "source": "manual", "access_token": active, "base_url": "https://api.anthropic.com"}

    def in_planner_scope(reader):
        from agent.secret_scope import build_profile_secret_scope

        return muc._in_scope(home, build_profile_secret_scope(home), reader)

    store = []
    in_planner_scope(lambda: store.append(auth.write_credential_pool("anthropic", [row])) or "")
    # The real runtime and the read-only preview both run on the active pool account.
    assert in_planner_scope(lambda: runtime_provider.resolve_runtime_provider(
        requested="anthropic", target_model=OPUS)["api_key"]) == active
    assert in_planner_scope(lambda: credential_pool.preview_runtime_selection("anthropic")[0].runtime_api_key) == active
    before = store[0].read_bytes()
    asked = []

    def listed(*, api_key, **_kwargs):
        asked.append({active: "active", other: "other"}.get(api_key, "unexpected"))
        return [OPUS, OPUS_NEW] if (api_key == active) == active_lists_it else [OPUS]

    monkeypatch.setattr(models, "_fetch_anthropic_models", listed)
    fake = Fake(routes=[(PLANNER, "anthropic", OPUS, "max", "routine")], lists={})

    receipt = _cli(world, replace(fake.seams(muc), sign_ins=muc._role_sign_ins, account_models=muc._account_model_ids))

    assert asked == ["active"]
    assert receipt["result"] == ("filed" if active_lists_it else "nothing_filed")
    assert len(_suggestions(world)) == int(active_lists_it)
    assert [call[1] for call in fake.probe_calls] == ([OPUS_NEW] if active_lists_it else [])
    # Reading the choice wrote nothing to the store.
    assert store[0].read_bytes() == before
    written = json.dumps(receipt) + _dump(world)
    assert active not in written and other not in written


@pytest.mark.parametrize("provider", ["anthropic", "openai-codex"])
def test_role_whose_runtime_choice_cannot_be_read_files_nothing_for_that_model(world, monkeypatch, provider):
    """Contract A: no read of the choice, no proof; no other source stands in for it."""
    from agent import anthropic_credentials, credential_pool

    from hermes_cli import codex_models, models

    muc = _muc()

    def unreadable(_provider):
        raise PermissionError("the fake store cannot be read")

    monkeypatch.setattr(credential_pool, "preview_runtime_selection", unreadable)
    monkeypatch.setattr(anthropic_credentials, "resolve_anthropic_token", lambda *_: "placeholder-env-account")
    asked = []
    monkeypatch.setattr(models, "_fetch_anthropic_models",
                        lambda *, api_key, **_kwargs: asked.append(api_key) or [OPUS, OPUS_NEW])
    monkeypatch.setattr(codex_models, "_fetch_models_from_api", lambda value: asked.append(value) or [SOL, SOL_NEW])
    fake = Fake(routes=[(PLANNER, provider, OPUS if provider == "anthropic" else SOL, "max", "routine")], lists={})

    receipt = _cli(world, replace(fake.seams(muc), sign_ins=muc._role_sign_ins, account_models=muc._account_model_ids))

    (entry,) = receipt["models"]
    assert (entry["result"], entry["role"]) == ("sign_in_unproven", PLANNER)
    assert "PermissionError" in entry["reason"] and "fake store" not in json.dumps(receipt)
    assert receipt["result"] == "nothing_filed" and _suggestions(world) == []
    assert asked == [] and fake.probe_calls == []


@pytest.mark.parametrize("provider,status", [("anthropic", 400), ("anthropic", 529),
                                             ("openai-codex", 400), ("openai-codex", 500)])
def test_probe_refusal_is_one_request_and_a_failed_probe(world, monkeypatch, provider, status):
    """Contract B: no SDK retry, no repeat in another format, no other model or sign-in."""
    receipt, wire, _records = _probe_run(world, monkeypatch, provider, status=status)

    name, candidate = ("gateway", OPUS_NEW) if provider == "anthropic" else ("codex", SOL_NEW)
    assert [(http_sent["model"], _Http.credential(request))
            for http_sent, request in zip(wire.sent(), wire.requests)] == [(candidate, f"placeholder-{name}")]
    (checked,) = receipt["candidates"]
    assert [(probe["sign_in"], probe["passed"]) for probe in checked["probe"]] == [(name, False)]
    assert receipt["result"] == "nothing_filed" and _suggestions(world) == []


@pytest.mark.parametrize("provider", ["anthropic", "openai-codex"])
def test_probe_wire_carries_the_output_cap_and_a_two_minute_timeout(world, monkeypatch, provider):
    """Contract C: Anthropic sends max_tokens 8000; each provider's transport is bound to 120 s."""
    receipt, wire, _records = _probe_run(world, monkeypatch, provider)

    (request,) = wire.requests
    (sent,) = wire.sent()
    if provider == "anthropic":
        assert sent["max_tokens"] == 8000
    timeout = request.extensions["timeout"]
    assert set(timeout) == {"connect", "read", "write", "pool"}
    assert all(seconds is not None and 0 < seconds <= 120 for seconds in timeout.values()), timeout
    assert receipt["result"] == "filed"


@pytest.mark.parametrize("after,in_time", [(1.0, True), (121.0, False)], ids=["in-time", "late"])
@pytest.mark.parametrize("provider", ["anthropic", "openai-codex"])
def test_probe_reply_after_two_minutes_by_the_checks_clock_is_failed(world, monkeypatch, provider, after, in_time):
    """Contract C: the check's own clock decides; a late reply files nothing and keeps its real tokens."""
    receipt, wire, _records = _probe_run(world, monkeypatch, provider, after=after)

    name = "gateway" if provider == "anthropic" else "codex"
    assert len(wire.requests) == 1
    (checked,) = receipt["candidates"]
    assert _probes(checked) == [(name, in_time, 7, 1)]
    assert receipt["result"] == ("filed" if in_time else "nothing_filed")
    assert len(_suggestions(world)) == int(in_time)


@pytest.mark.parametrize("provider", ["anthropic", "openai-codex"])
def test_probe_deadline_runs_from_the_send_to_the_reply(world, monkeypatch, provider):
    """Contract C: a slow first client build (the SDK's import) is no late reply."""
    from agent import anthropic_adapter
    from agent import auxiliary_client as aux

    muc = _muc()
    env = _planner_pinned(world)
    wire = _Http(monkeypatch, after=2.0)
    owner, name = (anthropic_adapter, "build_anthropic_client") if provider == "anthropic" else (aux, "_create_openai_client")
    build = getattr(owner, name)

    def slow_build(*args, **kwargs):
        wire.now += 119.0
        return build(*args, **kwargs)

    monkeypatch.setattr(owner, name, slow_build)
    monkeypatch.setattr(muc, "_sign_in_value", lambda _provider, sign_in: f"placeholder-{sign_in}")
    receipt = _cli(world, replace(_probed(provider).seams(muc), probe=muc._probe_call), env=env)

    label = "gateway" if provider == "anthropic" else "codex"
    assert len(wire.requests) == 1
    (checked,) = receipt["candidates"]
    assert _probes(checked) == [(label, True, 7, 1)]
    assert [probe["seconds"] for probe in checked["probe"]] == [2.0]
    assert receipt["result"] == "filed"


@pytest.mark.parametrize("provider", ["anthropic", "openai-codex"])
def test_probe_refusal_echoing_the_sign_in_leaves_no_raw_log_record(world, monkeypatch, provider):
    """Contract D: no record from the client build to the reply read, nested errors included."""
    receipt, wire, records = _probe_run(world, monkeypatch, provider, value=LEAK, status=400)

    assert [_Http.credential(request) for request in wire.requests] == [LEAK]
    assert receipt["result"] == "nothing_filed" and _suggestions(world) == []
    (checked,) = receipt["candidates"]
    assert [probe["error"] for probe in checked["probe"]] == ["BadRequestError"]
    assert LEAK not in _raw_text(records)
    assert LEAK not in json.dumps(receipt) + _dump(world)


# ---------------------------------------------------------------------------
# The owner's two corrections of candidate 0d223b17: the account proof has one
# source, and one request reaches the transport. HTTPX's own send and redirect
# handling stay real here; only the transport below them is fake.
# ---------------------------------------------------------------------------


def _transport_wire(after=1.0):
    """``_Http``'s answers without its patch of ``httpx.Client.send``."""
    wire = object.__new__(_Http)
    wire.requests, wire.status, wire.after, wire.now = [], 200, after, 5000.0
    return wire


def _transport_run(world, monkeypatch, provider, wire, respond):
    """The probe through the real SDKs and HTTPX's own send; ``respond`` is the fake transport."""
    import httpx

    muc = _muc()
    transport = httpx.MockTransport(respond)
    monkeypatch.setattr(httpx.Client, "_transport_for_url", lambda _client, _url: transport)
    monkeypatch.setattr(muc, "_clock", lambda: wire.now)
    monkeypatch.setattr(muc, "_sign_in_value", lambda _provider, name: f"placeholder-{name}")
    return _cli(world, replace(_probed(provider).seams(muc), probe=muc._probe_call), env=_planner_pinned(world))


@pytest.mark.parametrize("provider", ["anthropic", "openai-codex"])
@pytest.mark.parametrize("answer", ["success", "refusal", "server-error", "redirect", "timeout"])
def test_cli_probe_sends_at_most_one_http_request(world, monkeypatch, provider, answer):
    """Contract B at the transport: one request whatever the provider answers, a redirect included."""
    import httpx

    wire = _transport_wire()

    def respond(request):
        first = not wire.requests
        # A repeat gets a valid answer, so a probe that repeated its request would pass and file.
        wire.status = {"refusal": 400, "server-error": 500}.get(answer, 200) if first else 200
        if first and answer == "redirect":
            wire.requests.append(request)
            location = str(request.url.copy_with(query=b"probe-hop=1"))
            return httpx.Response(307, headers={"location": location}, request=request)
        if first and answer == "timeout":
            wire.requests.append(request)
            raise httpx.ReadTimeout("the fake provider did not answer in time", request=request)
        return wire.answer(request)

    receipt = _transport_run(world, monkeypatch, provider, wire, respond)

    passed = answer == "success"
    name, candidate = ("gateway", OPUS_NEW) if provider == "anthropic" else ("codex", SOL_NEW)
    assert len(wire.requests) == 1, "one probe sent more than one HTTP request"
    assert [(sent["model"], _Http.credential(request))
            for sent, request in zip(wire.sent(), wire.requests)] == [(candidate, f"placeholder-{name}")]
    (checked,) = receipt["candidates"]
    assert [(probe["sign_in"], probe["passed"]) for probe in checked["probe"]] == [(name, passed)]
    assert receipt["result"] == ("filed" if passed else "nothing_filed")
    assert len(_suggestions(world)) == int(passed)


@pytest.mark.parametrize("provider", ["anthropic", "openai-codex"])
def test_cli_late_reply_fails_under_real_httpx_dispatch(world, monkeypatch, provider):
    """Contract C at the transport: a reply after two minutes by the check's clock files nothing."""
    wire = _transport_wire(after=121.0)

    receipt = _transport_run(world, monkeypatch, provider, wire, wire.answer)

    assert len(wire.requests) == 1
    assert receipt["result"] == "nothing_filed" and _suggestions(world) == []
    (checked,) = receipt["candidates"]
    (probe,) = checked["probe"]
    assert (probe["passed"], probe["late"], probe["input_tokens"], probe["output_tokens"]) == (False, True, 7, 1)


def _stale_login_row():
    """A naturally stale singleton-seeded row: its login file has since been removed."""
    return {"id": "placeholder-stale-row", "label": "placeholder stale login", "auth_type": "oauth",
            "source": "claude_code", "priority": 0, "access_token": "placeholder-stale-token",
            "base_url": "https://api.anthropic.com"}


def _in_profile_scope(home, reader):
    from agent.secret_scope import build_profile_secret_scope

    return _muc()._in_scope(home, build_profile_secret_scope(home), reader)


def test_cli_unprovable_legacy_fallback_does_not_rewrite_the_auth_store(world):
    """Contract A: no usable runtime choice is no proof, and no resolver behind the preview is asked."""
    from agent import credential_pool

    from hermes_cli import auth

    muc = _muc()
    env = _planner_pinned(world)
    home = world.root / "profiles" / PLANNER
    store = []
    _in_profile_scope(home, lambda: store.append(auth.write_credential_pool("anthropic", [_stale_login_row()])) or "")
    before = store[0].read_bytes()
    selected = []
    _in_profile_scope(home, lambda: selected.append(credential_pool.preview_runtime_selection("anthropic")[0]) or "")
    assert selected == [None], "the fake store must have no usable runtime choice"
    assert store[0].read_bytes() == before, "the preview itself is read-only"
    fake = Fake(routes=[(PLANNER, "anthropic", OPUS, "max", "routine")],
                lists={("anthropic", "gateway"): [OPUS, OPUS_NEW]})

    receipt = _cli(world, replace(fake.seams(muc), sign_ins=muc._role_sign_ins), env=env)

    assert store[0].read_bytes() == before, "a read-only update check rewrote the auth store"
    (entry,) = receipt["models"]
    assert (entry["result"], entry["role"]) == ("sign_in_unproven", PLANNER)
    assert receipt["result"] == "nothing_filed" and _suggestions(world) == []
    assert fake.probe_calls == []


def test_worker_sign_in_is_its_own_runtime_choice_and_no_store_is_rewritten(world, monkeypatch):
    """Contract A for the coding worker too: the preview's choice in its own scope, and no other source."""
    from hermes_cli import auth, models

    muc = _muc()
    planner, worker = world.root / "profiles" / PLANNER, world.root / "profiles" / WORKER
    worker.mkdir(parents=True, exist_ok=True)
    account = "placeholder-worker-account"
    row = {"id": "placeholder-worker-row", "label": "placeholder worker account", "auth_type": "api_key",
           "priority": 0, "source": "manual", "access_token": account, "base_url": "https://api.anthropic.com"}
    stores = []
    # The process's own store has no usable choice; the worker's own store has one account.
    _in_profile_scope(planner, lambda: stores.append(auth.write_credential_pool("anthropic", [_stale_login_row()])) or "")
    _in_profile_scope(worker, lambda: stores.append(auth.write_credential_pool("anthropic", [row])) or "")
    before = [store.read_bytes() for store in stores]
    asked = []
    monkeypatch.setattr(models, "_fetch_anthropic_models",
                        lambda *, api_key, **_kwargs: asked.append(api_key) or [OPUS, OPUS_NEW])
    fake = Fake(routes=[(WORKER, "anthropic", OPUS, "max", "deep")], lists={})

    receipt = _cli(world, replace(fake.seams(muc), sign_ins=muc._role_sign_ins, account_models=muc._account_model_ids))

    assert [store.read_bytes() for store in stores] == before, "a read-only update check rewrote an auth store"
    assert asked == [account]
    assert receipt["result"] == "filed" and len(_suggestions(world)) == 1
    assert account not in json.dumps(receipt) + _dump(world)


@pytest.mark.parametrize("build_state", ["different-unlisted", "different-listed", "same-account", "absent"])
def test_cli_worker_build_sign_in_must_list_the_candidate_and_gets_its_own_probe(world, monkeypatch, build_state):
    """The erratum: the coding worker's build sign-in, read only by ``read_build_token``, is a second account.

    Each distinct account must list the candidate and gets one probe; an equal
    value is the same account. No resolver is asked and nothing is rewritten.
    """
    from agent import anthropic_credentials
    from hermes_cli import auth, models, runtime_provider
    from plugins.dashboard_auth.raphael_workspace import build_sign_in_file, sandbox_dispatch

    muc = _muc()
    env = _planner_pinned(world)
    worker = world.root / "profiles" / WORKER
    worker.mkdir(parents=True, exist_ok=True)
    gateway = "placeholder-worker-gateway"
    build = gateway if build_state == "same-account" else "placeholder-worker-build"
    row = {"id": "placeholder-worker-row", "label": "placeholder worker account", "auth_type": "api_key",
           "priority": 0, "source": "manual", "access_token": gateway, "base_url": "https://api.anthropic.com"}
    stores = []
    _in_profile_scope(worker, lambda: stores.append(auth.write_credential_pool("anthropic", [row])) or "")
    if build_state == "absent":
        assert build_sign_in_file.read_build_token() is None
    else:
        build_sign_in_file.write_build_token(build)
        assert build_sign_in_file.read_build_token()[0] == build

    def held():
        # The worker's auth store and the root's build sign-in file; a file made by the run shows too.
        return {str(path): path.read_bytes()
                for path in [*stores, *(world.root / "secrets").glob("build-sign-in.json")]}

    before = held()
    resolved = []

    def resolver(*_args, **_kwargs):
        resolved.append(True)
        raise AssertionError("the update check called a resolver")

    # The adapter's resolve_anthropic_token is only a lazy pointer to this one.
    monkeypatch.setattr(sandbox_dispatch, "_resolve_host_credential", resolver)
    monkeypatch.setattr(anthropic_credentials, "resolve_anthropic_token", resolver)
    monkeypatch.setattr(runtime_provider, "_anthropic_env_runtime", resolver)
    listed = []

    def fetch(*, api_key, **_kwargs):
        listed.append(api_key)
        return [OPUS] if api_key == build and build_state == "different-unlisted" else [OPUS, OPUS_NEW]

    monkeypatch.setattr(models, "_fetch_anthropic_models", fetch)
    fake = Fake(routes=[(WORKER, "anthropic", OPUS, "max", "deep")], lists={})

    receipt = _cli(world, replace(fake.seams(muc), sign_ins=muc._role_sign_ins,
                                  account_models=muc._account_model_ids), env=env)

    probed = [call[2].value for call in fake.probe_calls]
    assert held() == before, "a read-only update check rewrote an auth store or the build sign-in file"
    assert resolved == [], "the update check called a resolver"
    for value in (gateway, build):
        assert value not in json.dumps(receipt) + _dump(world)
    if build_state == "different-unlisted":
        assert receipt["result"] == "nothing_filed", "an unlisted build account was ignored and a suggestion was filed"
        assert _suggestions(world) == [] and probed == []
        assert listed == [gateway, build]
        (checked,) = receipt["candidates"]
        assert (checked["result"], checked["account"]) == ("not_listed", {"gateway": True, "build": False})
        return
    assert receipt["result"] == "filed" and len(_suggestions(world)) == 1
    accounts = [gateway, build] if build_state == "different-listed" else [gateway]
    assert listed == accounts, "each distinct account is listed once"
    assert probed == accounts, "each distinct account is probed once"
    if build_state == "different-listed":
        # The receipt names the build sign-in by its name, never by its value.
        (entry,) = receipt["models"]
        assert entry["sign_ins"] == [{"sign_in": "gateway", "roles": [WORKER]},
                                     {"sign_in": "build", "roles": [WORKER]}]
        (checked,) = receipt["candidates"]
        assert [probe["sign_in"] for probe in checked["probe"]] == ["gateway", "build"]


# ---------------------------------------------------------------------------
# The catalog: a run judges a candidate only from a catalog refreshed in that
# run, once and before its first capability read. No test reaches the service.
# ---------------------------------------------------------------------------

CATALOG_NOT_REFRESHED = "The model catalog could not be refreshed."


def _catalog_copy(*models):
    """A copy of the model catalog with a capability row for each of ``models`` and no other."""
    row = {"reasoning": True, "tool_call": True, "limit": {"context": 200_000, "output": 64_000}}
    return {"anthropic": {"id": "anthropic", "models": {model: dict(row, id=model) for model in models}}}


def _no_held_catalog(monkeypatch, models_dev):
    """The process holds no copy of the catalog yet; the module's own values come back after the test."""
    for name, value in (("_models_dev_cache", {}), ("_models_dev_cache_time", 0), ("_models_dev_retry_after", 0)):
        monkeypatch.setattr(models_dev, name, value)


def _recorded(muc, fake, events, *, refreshed):
    """``fake``'s seams with a refresh that answers ``refreshed``; each refresh and row read goes to ``events``."""
    seams = fake.seams(muc)

    def refresh_catalog():
        events.append("refresh")
        return refreshed

    def capabilities(provider, model):
        events.append(("capabilities", model))
        return seams.capabilities(provider, model)

    return replace(seams, capabilities=capabilities, refresh_catalog=refresh_catalog)


def test_practice_run_judges_the_catalog_refreshed_in_the_run_not_its_old_copy(world, monkeypatch):
    from agent import models_dev

    muc = _muc()
    # The worker's own copy on disk is old: it has no row for the model the role uses now.
    old, refreshed = _catalog_copy("claude-opus-4-1"), _catalog_copy(OPUS)
    Path(world.env["HERMES_HOME"], "models_dev_cache.json").write_text(json.dumps(old), encoding="utf-8")
    _no_held_catalog(monkeypatch, models_dev)

    def refresh_catalog():
        # The service answered: the refreshed copy is the one the process holds.
        monkeypatch.setattr(models_dev, "_models_dev_cache", refreshed)
        return True

    fake = Fake(routes=[(PLANNER, "anthropic", OPUS, "max", "routine")], lists={("anthropic", "gateway"): [OPUS]})
    # A namespace, not a Seams: on the code before the refresh seam, this test still runs the check and fails.
    seams = SimpleNamespace(**{**vars(fake.seams(muc)), "capabilities": muc._capability_row,
                               "refresh_catalog": refresh_catalog})

    receipt = _command(world, seams, "--practice", PLANNER)

    (checked,) = receipt["candidates"]
    assert (checked["to_model"], checked["result"]) == (OPUS, "passed")
    assert (receipt["result"], receipt["practice"]) == ("filed", True)
    assert [row["recommendation_subject_id"] for row in _suggestions(world)] == [_update("anthropic", OPUS, OPUS)]


def test_failed_catalog_refresh_files_nothing_and_reads_no_capability_row_and_sends_no_probe(world):
    muc = _muc()
    fake = Fake(routes=[(PLANNER, "anthropic", OPUS, "max", "routine")],
                lists={("anthropic", "gateway"): [OPUS, OPUS_NEW]})
    events = []

    receipt = _command(world, _recorded(muc, fake, events, refreshed=False))

    assert _suggestions(world) == []
    assert (receipt["result"], receipt["reason"], receipt["filed"]) == ("nothing_filed", CATALOG_NOT_REFRESHED, None)
    # No candidate is judged from an old copy: no row is read and no probe is sent.
    assert events == ["refresh"]
    assert receipt["candidates"] == [] and fake.probe_calls == []
    # The receipt keeps its keys and its schema version.
    assert sorted(receipt) == ["boards_read", "budget", "candidates", "error", "filed", "models", "month",
                               "practice", "practice_role", "reason", "result", "schema_version", "unread_roles"]
    assert receipt["schema_version"] == 1
    # The board tool shows the reason, so it passes the owner text check and names no model, provider or address.
    reason = receipt["reason"]
    assert check_owner_text(reason, "planner_prose") == reason
    for name in (OPUS, OPUS_NEW, "anthropic", "openai", "codex", "claude", "opus", "gpt", "models.dev", "http"):
        assert name not in reason.lower()


def test_two_candidates_refresh_the_catalog_once_before_the_first_capability_read(world):
    muc = _muc()
    # The higher candidate has no row, so the lower one is judged too.
    fake = Fake(routes=[(PLANNER, "anthropic", OPUS, "max", "routine")],
                lists={("anthropic", "gateway"): [OPUS, OPUS_NEW, OPUS_NEWER]},
                capabilities={OPUS_NEWER: (None, None)})
    events = []

    receipt = _command(world, _recorded(muc, fake, events, refreshed=True))

    assert [checked["to_model"] for checked in receipt["candidates"]] == [OPUS_NEWER, OPUS_NEW]
    assert [checked["result"] for checked in receipt["candidates"]] == ["capability_unknown", "passed"]
    assert receipt["result"] == "filed"
    assert events == ["refresh", ("capabilities", OPUS_NEWER), ("capabilities", OPUS),
                      ("capabilities", OPUS_NEW), ("capabilities", OPUS)]


def test_run_with_no_candidate_makes_no_catalog_refresh(world):
    muc = _muc()
    fake = Fake(routes=[(PLANNER, "anthropic", OPUS, "max", "routine")], lists={("anthropic", "gateway"): [OPUS]})
    events = []

    receipt = _command(world, _recorded(muc, fake, events, refreshed=True))

    assert (receipt["result"], receipt["reason"]) == ("nothing_filed", "No newer version was found.")
    assert receipt["candidates"] == [] and events == []


@pytest.mark.parametrize(
    ("answer", "refreshed"),
    [(answer, answer != "no-answer") for answer in ("new-data", "not-modified", "no-answer")],
    ids=["new-data", "not-modified", "no-answer-old-copy-served"],
)
def test_default_catalog_refresh_is_the_catalogs_own_forced_fetch(tmp_path, monkeypatch, answer, refreshed):
    from agent import models_dev

    muc = _muc()
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    old, new = _catalog_copy("claude-opus-4-1"), _catalog_copy(OPUS)
    models_dev._get_cache_path().write_text(json.dumps(old), encoding="utf-8")
    _no_held_catalog(monkeypatch, models_dev)

    def request(*, conditional=False):
        # The one request the fetch sends, standing in for the service.
        if answer == "new-data":
            return new, ""
        if answer == "not-modified":
            raise models_dev._NotModified()
        raise ConnectionError("the catalog service did not answer")

    forced_fetch, calls, served = models_dev.fetch_models_dev, [], []

    def fetch_models_dev(*args, **kwargs):
        calls.append((args, kwargs))
        served.append(forced_fetch(*args, **kwargs))
        return served[-1]

    monkeypatch.setattr(models_dev, "_fetch_models_dev_from_network", request)
    monkeypatch.setattr(models_dev, "fetch_models_dev", fetch_models_dev)

    assert muc.default_seams().refresh_catalog() is refreshed
    assert calls == [((), {"force_refresh": True})]
    # Not modified and no answer both serve the old copy: only the service's answer tells them apart.
    assert served == [new if answer == "new-data" else old]


def test_default_seams_refresh_is_the_real_forced_fetch_not_the_field_default(monkeypatch):
    from agent import models_dev

    muc = _muc()
    calls = []

    def fetch_models_dev(*args, **kwargs):
        # The stand-in for the forced fetch: the catalog service does not answer.
        calls.append((args, kwargs))
        raise ConnectionError("the catalog service did not answer")

    monkeypatch.setattr(models_dev, "fetch_models_dev", fetch_models_dev)

    # The field default would report a fresh catalog and make no call.
    assert muc.default_seams().refresh_catalog() is False
    assert calls == [((), {"force_refresh": True})]


def test_no_production_code_builds_seams_outside_default_seams():
    """Holds the owner's decision on the refresh seam's field default until that default is removed."""
    root = Path(__file__).resolve().parents[2]
    pyproject = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    include = pyproject["tool"]["setuptools"]["packages"]["find"]["include"]
    # The production packages, then the root's single-file modules as setup.py derives them.
    files = [path for package in sorted({name.split(".")[0] for name in include})
             for path in sorted((root / package).rglob("*.py"))]
    files += [path for path in sorted(root.glob("*.py")) if path.name != "setup.py"]
    builders, importers = set(), set()
    for path in files:
        source = path.read_bytes()
        if b"Seams" not in source and b"refresh_catalog" not in source:
            continue
        name = path.relative_to(root).as_posix()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(source, filename=name)
        # Each call that builds Seams or passes a refresh seam, with its innermost enclosing function.
        nodes = [(tree, None)]
        while nodes:
            node, function = nodes.pop()
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                function = node.name
            if isinstance(node, ast.Call):
                callee = node.func.id if isinstance(node.func, ast.Name) else getattr(node.func, "attr", None)
                if callee == "Seams" or any(keyword.arg == "refresh_catalog" for keyword in node.keywords):
                    builders.add((name, function))
            if isinstance(node, ast.ImportFrom) and any(alias.name == "Seams" for alias in node.names):
                importers.add(name)
            nodes.extend((child, function) for child in ast.iter_child_nodes(node))

    assert builders == {("hermes_cli/model_update_check.py", "default_seams")}
    assert importers <= {"hermes_cli/model_update_check.py"}


# ---------------------------------------------------------------------------
# Effort agreement: every proven Codex account's one live list, read before any
# predecessor can pass, must agree on the efforts a destination advertises.
# Sign-ins and the list request are the real ones down to the HTTP boundary.
# ---------------------------------------------------------------------------

SOL_OLD = "gpt-6-sol"
SOL_NEWER = "gpt-6.3-sol"
ALL_LEVELS = ("low", "medium", "high", "xhigh", "max")
LOW_TO_HIGH = ("low", "medium", "high")
# Text only the raw catalog response carries; it must never be written.
RAW = "raw-catalog-text-never-written"


def _bearer(account):
    """A placeholder bearer shaped like the Codex OAuth token: it carries ``account`` as its account id."""
    import base64

    claims = {"https://api.openai.com/auth": {"chatgpt_account_id": account}}
    payload = base64.urlsafe_b64encode(json.dumps(claims).encode()).decode().rstrip("=")
    return f"placeholder-head.{payload}.placeholder-signature"


def _row(slug, *levels, **extra):
    """One row of the live Codex catalog; each level as the backend sends it, raw text beside it."""
    row = {"slug": slug, "priority": 1, "description": RAW, **extra}
    if levels:
        row["supported_reasoning_levels"] = [{"effort": level, "description": RAW} for level in levels]
    return row


def _codex_run(world, monkeypatch, routes, accounts, catalogs, *, argv=(), capabilities=None, capability_row=None,
               answers=None, when=None, real_probe=False):
    """One real run on Codex accounts: each role's own pool account and its live list over HTTP.

    ``accounts`` maps a role to its placeholder bearer; ``catalogs`` maps a
    bearer to the rows its list answers, or to an error its request raises,
    echoing the request's headers as a careless backend would. Capability rows
    are the fake's (``capabilities``) unless ``capability_row`` replaces that
    reader. Returns the receipt, the fake (probes) and the timeline of list
    requests and probes.
    """
    import httpx

    from agent import credential_pool

    muc = _muc()
    scoped = {world.root.name if role == DEFAULT else role: bearer for role, bearer in accounts.items()}
    _scoped_values(monkeypatch, credential_pool, "preview_runtime_selection",
                   lambda scope: (SimpleNamespace(runtime_api_key=scoped.get(scope), access_token=""), False))
    timeline = []

    def get(url, headers=None, timeout=None):
        bearer = headers["Authorization"].removeprefix("Bearer ")
        timeline.append(("list", bearer))
        answer = catalogs[bearer]
        if isinstance(answer, Exception):
            raise type(answer)(f"{answer} {LEAK} {headers}")
        if isinstance(answer, httpx.Response):  # a status or a body the backend sent as it is
            return answer
        return httpx.Response(200, json={"models": answer})

    monkeypatch.setattr(httpx, "get", get)
    fake = Fake(routes=routes, lists={}, capabilities=capabilities, answers=answers)
    fake.when = when or fake.when
    seams = fake.seams(muc)

    def probe(provider, model, sign_in, effort, question):
        timeline.append(("probe", model))
        return (muc._probe_call if real_probe else seams.probe)(provider, model, sign_in, effort, question)

    receipt = _command(world, replace(seams, sign_ins=muc._role_sign_ins, account_models=muc._account_model_ids,
                                      capabilities=capability_row or seams.capabilities, probe=probe), *argv)
    return receipt, fake, timeline


def _asked(timeline):
    return sorted(bearer for kind, bearer in timeline if kind == "list")


def _results(receipt):
    return [(checked["from_model"], checked["to_model"], checked["result"]) for checked in receipt["candidates"]]


def _spy_agreement(monkeypatch):
    """Every set of facts the comparison is given."""
    muc = _muc()
    decided = []
    agreement = muc._agreement
    monkeypatch.setattr(muc, "_agreement", lambda facts: decided.append(facts) or agreement(facts))
    return decided


@pytest.mark.parametrize("first,second", [(SOL, SOL_OLD), (SOL_OLD, SOL)], ids=["newer-first", "older-first"])
def test_conflicting_destination_files_nothing_in_either_predecessor_order(world, monkeypatch, first, second):
    """Each predecessor's own account advertises its role's effort; only the two lists together disagree."""
    x, y = _bearer("acct-placeholder-x"), _bearer("acct-placeholder-y")

    receipt, fake, timeline = _codex_run(
        world, monkeypatch,
        routes=[(DEFAULT, "openai-codex", first, "high", "routine"),
                (BUSINESS, "openai-codex", second, "high", "routine")],
        accounts={DEFAULT: x, BUSINESS: y},
        catalogs={x: [_row(first, *ALL_LEVELS), _row(SOL_NEW, *ALL_LEVELS)],
                  y: [_row(second, *ALL_LEVELS), _row(SOL_NEW, *LOW_TO_HIGH)]},
    )

    assert receipt["result"] == "nothing_filed" and _suggestions(world) == []
    assert _results(receipt) == [(first, SOL_NEW, "efforts_disagree"), (second, SOL_NEW, "efforts_disagree")]
    assert fake.probe_calls == []
    # A plain reason, in the receipt's own reason field and in each refused candidate's.
    assert "disagree" in receipt["reason"]
    assert all("disagree" in checked["compatibility"]["reason"] for checked in receipt["candidates"])
    # The receipt keeps its keys and schema version; a refusal keeps the transport gate's compatibility keys.
    assert sorted(receipt) == ["boards_read", "budget", "candidates", "error", "filed", "models", "month",
                               "practice", "practice_role", "reason", "result", "schema_version", "unread_roles"]
    assert receipt["schema_version"] == 1
    assert all(sorted(checked["compatibility"]) == ["context", "effort", "efforts", "reason"]
               for checked in receipt["candidates"])
    assert _asked(timeline) == sorted([x, y])


def test_duplicate_visible_rows_in_one_response_that_disagree_refuse_the_destination(world, monkeypatch):
    x = _bearer("acct-placeholder-x")

    receipt, fake, timeline = _codex_run(
        world, monkeypatch,
        routes=[(DEFAULT, "openai-codex", SOL, "high", "routine")],
        accounts={DEFAULT: x},
        catalogs={x: [_row(SOL, *ALL_LEVELS), _row(SOL_NEW, *ALL_LEVELS), _row(SOL_NEW, *LOW_TO_HIGH)]},
    )

    assert _results(receipt) == [(SOL, SOL_NEW, "efforts_disagree")]
    assert receipt["result"] == "nothing_filed" and _suggestions(world) == []
    assert fake.probe_calls == [] and _asked(timeline) == [x]


def test_matching_sets_in_different_orders_agree_and_file_on_the_project_board(world, monkeypatch):
    """Under the dispatcher's env pinned to the planning board, the suggestion reaches the project's board."""
    decided = _spy_agreement(monkeypatch)
    x, y = _bearer("acct-placeholder-x"), _bearer("acct-placeholder-y")
    boards = _board_files(world.root)
    assert world.env["HERMES_KANBAN_BOARD"] == "planning" and world.env["HERMES_KANBAN_TASK"] == world.card
    before, files = _count(boards), _files(world.root)

    receipt, fake, timeline = _codex_run(
        world, monkeypatch,
        routes=[(DEFAULT, "openai-codex", SOL, "max", "routine"),
                (BUSINESS, "openai-codex", SOL_OLD, "high", "routine")],
        accounts={DEFAULT: x, BUSINESS: y},
        catalogs={
            x: [_row(SOL), _row(SOL_NEW, "max", "high", "low", "xhigh", "medium"),
                _row(SOL_NEW, "Low", " MEDIUM ", "high", "xhigh", "max")],
            y: [_row(SOL_OLD), _row(SOL_NEW, "xhigh", "low", "max", "medium", "high"),
                # A hidden row is not a visible one and is never compared.
                _row(SOL_NEW, "low", visibility="hide")],
        },
    )

    assert receipt["result"] == "filed"
    assert _results(receipt) == [(SOL, SOL_NEW, "passed")]
    assert [row["recommendation_subject_id"] for row in _suggestions(world)] == [
        _update("openai-codex", SOL, SOL_NEW)
    ]
    after = _count(boards)
    # The receipt is the production proof that every board was read; the counts are read independently.
    assert set(boards) == {"default", "planning", "shop", "garden"}
    assert sorted(receipt["boards_read"]) == sorted(boards)
    assert {board: (after[board][0] - before[board][0], after[board][1] - before[board][1]) for board in boards} == {
        "default": (0, 0), "planning": (0, 1), "shop": (1, 0), "garden": (0, 0),
    }
    # Both lists were read before the first probe; the one decision saw both.
    first_probe = timeline.index(("probe", SOL_NEW))
    assert _asked(timeline[:first_probe]) == sorted([x, y]) and _asked(timeline) == sorted([x, y])
    assert decided == [[(ALL_LEVELS, ALL_LEVELS), (ALL_LEVELS,)]]
    # The agreed levels are the one file written: the learned record at the root, beside its own empty lock and
    # the filing guard. Nothing else was written, backfilled or migrated.
    written = _files(world.root)
    assert written.pop("model_efforts.json") == hashlib.sha256((world.root / "model_efforts.json").read_bytes()).hexdigest()
    assert written == {**files, GUARD: hashlib.sha256(b"").hexdigest(),
                       "model_efforts.json.init.lock": hashlib.sha256(b"").hexdigest()}
    assert _learned(world) == {"schema_version": 1, "models": {
        "openai-codex:gpt-6.2-sol": _entry(("low", "medium", "high", "xhigh", "max"), ("none",), fake.when)}}
    assert model_policy.read_model_updates() == ()


def test_agreed_set_rejects_only_the_predecessor_whose_effort_is_missing(world, monkeypatch):
    decided = _spy_agreement(monkeypatch)
    x, y = _bearer("acct-placeholder-x"), _bearer("acct-placeholder-y")

    receipt, fake, timeline = _codex_run(
        world, monkeypatch,
        routes=[(DEFAULT, "openai-codex", SOL, "max", "routine"),
                (BUSINESS, "openai-codex", SOL_OLD, "high", "routine")],
        accounts={DEFAULT: x, BUSINESS: y},
        catalogs={x: [_row(SOL), _row(SOL_NEW, *LOW_TO_HIGH)],
                  y: [_row(SOL_OLD), _row(SOL_NEW, "high", "medium", "low")]},
    )

    # The transport accepts max for the new version; only the agreed set lacks it.
    assert _results(receipt) == [(SOL, SOL_NEW, "effort_not_offered"), (SOL_OLD, SOL_NEW, "passed")]
    refused = receipt["candidates"][0]["compatibility"]
    assert refused["effort"] is False and refused["efforts"] == ["max"] and "max" in refused["reason"]
    assert [row["recommendation_subject_id"] for row in _suggestions(world)] == [
        _update("openai-codex", SOL_OLD, SOL_NEW)
    ]
    assert [call[1] for call in fake.probe_calls] == [SOL_NEW]
    # Decided once for the provider and destination and reused for both predecessors,
    # from normalized facts only: no sign-in, account, bearer or raw text reaches it.
    assert decided == [[(LOW_TO_HIGH,), (LOW_TO_HIGH,)]]
    assert not any(text in repr(decided) for text in (x, y, "acct-placeholder", RAW, "codex"))


@pytest.mark.parametrize("effort,result", [("high", "passed"), ("max", "effort_not_offered")])
def test_rows_without_levels_neither_veto_nor_rescue_the_agreed_set(world, monkeypatch, effort, result):
    x, y = _bearer("acct-placeholder-x"), _bearer("acct-placeholder-y")

    receipt, fake, timeline = _codex_run(
        world, monkeypatch,
        routes=[(DEFAULT, "openai-codex", SOL, effort, "routine"),
                (BUSINESS, "openai-codex", SOL, effort, "routine")],
        accounts={DEFAULT: x, BUSINESS: y},
        catalogs={x: [_row(SOL), _row(SOL_NEW, *LOW_TO_HIGH)],
                  y: [_row(SOL), _row(SOL_NEW), _row(SOL_NEW, supported_reasoning_levels=[]),
                      _row(SOL_NEW, "turbo")]},
    )

    assert _results(receipt) == [(SOL, SOL_NEW, result)]
    assert receipt["result"] == ("filed" if result == "passed" else "nothing_filed")
    assert len(_suggestions(world)) == int(result == "passed")
    assert _asked(timeline) == sorted([x, y])


@pytest.mark.parametrize("effort,result", [("max", "passed"), ("minimal", "effort_unsupported")],
                         ids=["name-rule-accepts", "name-rule-refuses"])
def test_no_row_with_levels_leaves_the_existing_name_rule(world, monkeypatch, effort, result):
    """No visible row advertises a level, so the efforts come from the route's name rule as before."""
    decided = _spy_agreement(monkeypatch)
    x = _bearer("acct-placeholder-x")
    _catalog(monkeypatch, {SOL, SOL_NEW}, {SOL: 272_000, SOL_NEW: 272_000})

    receipt, fake, timeline = _codex_run(
        world, monkeypatch,
        routes=[(DEFAULT, "openai-codex", SOL, effort, "routine")],
        accounts={DEFAULT: x},
        catalogs={x: [_row(SOL), _row(SOL_NEW), _row(SOL_NEW, supported_reasoning_levels=[])]},
        capability_row=_muc()._capability_row,
    )

    assert _results(receipt) == [(SOL, SOL_NEW, result)]
    assert len(_suggestions(world)) == int(result == "passed")
    assert decided == [[((), ())]]


@pytest.mark.parametrize("advertised", [(), ALL_LEVELS], ids=["readable-rows-without-levels", "readable-rows-agree"])
def test_unreadable_applicable_list_never_turns_into_a_pass(world, monkeypatch, advertised):
    """The older model's own list cannot be read; it is not a list without levels."""
    x, y = _bearer("acct-placeholder-x"), _bearer("acct-placeholder-y")

    receipt, fake, timeline = _codex_run(
        world, monkeypatch,
        routes=[(DEFAULT, "openai-codex", SOL, "high", "routine"),
                (BUSINESS, "openai-codex", SOL_OLD, "high", "routine")],
        accounts={DEFAULT: x, BUSINESS: y},
        catalogs={x: [_row(SOL), _row(SOL_NEW, *advertised)], y: OSError("list down")},
    )

    assert _results(receipt) == [(SOL, SOL_NEW, "efforts_unproven")]
    assert receipt["result"] == "nothing_filed" and _suggestions(world) == [] and fake.probe_calls == []
    assert [entry["result"] for entry in receipt["models"]] == ["candidates", "list_unreadable"]
    assert receipt["candidates"][0]["compatibility"]["reason"] in receipt["reason"]
    # The failed request was made once and not repeated.
    assert _asked(timeline) == sorted([x, y])


def test_unreadable_list_of_a_predecessors_own_account_is_still_not_listed(world, monkeypatch):
    x, y = _bearer("acct-placeholder-x"), _bearer("acct-placeholder-y")

    receipt, fake, timeline = _codex_run(
        world, monkeypatch,
        routes=[(DEFAULT, "openai-codex", SOL, "high", "routine"),
                (BUSINESS, "openai-codex", SOL, "high", "routine")],
        accounts={DEFAULT: x, BUSINESS: y},
        catalogs={x: [_row(SOL), _row(SOL_NEW)], y: OSError("list down")},
    )

    (checked,) = receipt["candidates"]
    assert checked["result"] == "not_listed" and sorted(checked["account"].values()) == [False, True]
    assert receipt["result"] == "nothing_filed" and fake.probe_calls == []
    assert _asked(timeline) == sorted([x, y])


def test_one_live_list_request_per_distinct_proven_account_in_a_real_run(world, monkeypatch):
    """Both predecessors use both accounts; the failing account's request is made once and not repeated."""
    x, y = _bearer("acct-placeholder-x"), _bearer("acct-placeholder-y")

    receipt, fake, timeline = _codex_run(
        world, monkeypatch,
        routes=[(DEFAULT, "openai-codex", SOL, "high", "routine"),
                (PLANNER, "openai-codex", SOL_OLD, "high", "routine"),
                (BUSINESS, "openai-codex", SOL, "high", "routine"),
                (DESIGNER, "openai-codex", SOL_OLD, "high", "routine")],
        accounts={DEFAULT: x, PLANNER: x, BUSINESS: y, DESIGNER: y},
        catalogs={x: [_row(SOL_OLD), _row(SOL_NEW, *ALL_LEVELS)], y: OSError("list down")},
    )

    asked = [bearer for kind, bearer in timeline if kind == "list"]
    assert (asked.count(x), asked.count(y), len(asked)) == (1, 1, 2)
    assert _results(receipt) == [(SOL, SOL_NEW, "not_listed"), (SOL_OLD, SOL_NEW, "not_listed")]
    assert receipt["result"] == "nothing_filed" and _suggestions(world) == [] and fake.probe_calls == []


# Mixed proof: predecessor A (SOL_OLD) has one role, on account X; predecessor B (SOL) is shared by a role
# on account Y and a role whose sign-in is unavailable. Per order: (A's role, B's role on Y, B's other role).
_MIXED_ORDERS = {"A-first": (DEFAULT, DESIGNER, BUSINESS), "B-first": (BUSINESS, DEFAULT, DESIGNER)}


def _mixed_run(world, monkeypatch, order, y_answer, **kwargs):
    """A and B through the command, Y answering ``y_answer``: the receipt, the fake and the timeline."""
    a, b, unavailable = _MIXED_ORDERS[order]
    x, y = _bearer("acct-placeholder-x"), _bearer("acct-placeholder-y")
    return _codex_run(
        world, monkeypatch,
        routes=[(a, "openai-codex", SOL_OLD, "high", "routine"),
                (b, "openai-codex", SOL, "high", "routine"),
                (unavailable, "openai-codex", SOL, "high", "routine")],
        accounts={a: x, b: y},
        catalogs={x: [_row(SOL_OLD, *ALL_LEVELS), _row(SOL_NEW, *ALL_LEVELS)], y: y_answer},
        **kwargs,
    )


def _mixed_holds(receipt, timeline, order):
    """Each proven account was asked once, and B stays out exactly as before."""
    x, y = _bearer("acct-placeholder-x"), _bearer("acct-placeholder-y")
    asked = [bearer for kind, bearer in timeline if kind == "list"]
    assert (asked.count(x), asked.count(y), len(asked)) == (1, 1, 2)
    assert [checked["from_model"] for checked in receipt["candidates"]] == [SOL_OLD]
    models = [entry["model"] for entry in receipt["models"]]
    if order == "A-first" and receipt["filed"] is not None:
        # As before, a run ends at its one filing: A filed first, so B's entry is never reached.
        assert models == [SOL_OLD]
        return
    assert models == ([SOL_OLD, SOL] if order == "A-first" else [SOL, SOL_OLD])
    # B's entry is the unproven one it was: its unavailable role, and no account or candidate of its own.
    (entry,) = [entry for entry in receipt["models"] if entry["model"] == SOL]
    assert sorted(entry) == ["model", "provider", "reason", "result", "role", "roles"]
    assert (entry["result"], entry["role"]) == ("sign_in_unproven", _MIXED_ORDERS[order][2])


@pytest.mark.parametrize("order", list(_MIXED_ORDERS))
def test_conflicting_list_of_a_proven_account_beside_an_unproven_role_refuses_the_destination(world, monkeypatch,
                                                                                               order):
    """B cannot be offered anything, yet its proven account's list still joins the one decision."""
    receipt, fake, timeline = _mixed_run(world, monkeypatch, order,
                                         [_row(SOL, *ALL_LEVELS), _row(SOL_NEW, *LOW_TO_HIGH)])

    assert _results(receipt) == [(SOL_OLD, SOL_NEW, "efforts_disagree")]
    assert receipt["result"] == "nothing_filed" and _suggestions(world) == [] and fake.probe_calls == []
    assert "The account lists disagree on which efforts the new version accepts" in receipt["reason"]
    _mixed_holds(receipt, timeline, order)


@pytest.mark.parametrize("order", list(_MIXED_ORDERS))
def test_failed_list_of_a_proven_account_beside_an_unproven_role_files_nothing(world, monkeypatch, order):
    """The failed request is not a list without levels; its raw text reaches no receipt, board or log."""
    with _every_log_record() as records:
        receipt, fake, timeline = _mixed_run(world, monkeypatch, order, OSError("list down"))

    assert _results(receipt) == [(SOL_OLD, SOL_NEW, "efforts_unproven")]
    assert receipt["result"] == "nothing_filed" and _suggestions(world) == [] and fake.probe_calls == []
    assert "An account list could not be read, so the efforts the new version accepts are not proven." in (
        receipt["reason"])
    assert any("account list could not be read" in str(record.msg) for record in records)
    written = [_raw_text(records), json.dumps(receipt), _dump(world)]
    for excluded in ("list down", LEAK, "Bearer", "acct-placeholder",
                     _bearer("acct-placeholder-x"), _bearer("acct-placeholder-y")):
        assert not any(excluded in text for text in written), excluded
    _mixed_holds(receipt, timeline, order)


@pytest.mark.parametrize("order", list(_MIXED_ORDERS))
@pytest.mark.parametrize("capability,result", [(None, "passed"), ((True, 100_000), "context_smaller")],
                         ids=["transport-compatible", "transport-incompatible"])
def test_matching_list_of_a_proven_account_beside_an_unproven_role_leaves_the_other_predecessor_as_before(
        world, monkeypatch, order, capability, result):
    """Y agrees with X: A still files only through the existing checks, transport compatibility included."""
    decided = _spy_agreement(monkeypatch)
    x = _bearer("acct-placeholder-x")

    receipt, fake, timeline = _mixed_run(world, monkeypatch, order,
                                         [_row(SOL, *ALL_LEVELS), _row(SOL_NEW, *reversed(ALL_LEVELS))],
                                         capabilities={SOL_NEW: capability} if capability else None)

    assert _results(receipt) == [(SOL_OLD, SOL_NEW, result)]
    assert decided == [[(ALL_LEVELS,), (ALL_LEVELS,)]]
    if result == "passed":
        assert receipt["result"] == "filed"
        assert [row["recommendation_subject_id"] for row in _suggestions(world)] == [
            _update("openai-codex", SOL_OLD, SOL_NEW)
        ]
        # A is probed on its own account only: B's sign-in stands in for no other role.
        assert [call[2].value for call in fake.probe_calls] == [x]
    else:
        assert receipt["result"] == "nothing_filed" and _suggestions(world) == [] and fake.probe_calls == []
    _mixed_holds(receipt, timeline, order)


@pytest.mark.parametrize("refused_first", ["not_listed", "rejected_before"])
def test_known_disagreement_stays_in_the_receipt_reason_when_another_check_refuses_first(world, monkeypatch,
                                                                                          refused_first):
    """One response's two visible rows disagree; the account check or a past rejection still gives the outcome."""
    x, y = _bearer("acct-placeholder-x"), _bearer("acct-placeholder-y")
    past = _update("openai-codex", SOL, SOL_NEW, "2026-09")
    if refused_first == "rejected_before":
        _past_suggestion(world, "shop", past, "rejected")

    receipt, fake, timeline = _codex_run(
        world, monkeypatch,
        routes=[(DEFAULT, "openai-codex", SOL, "high", "routine"),
                (BUSINESS, "openai-codex", SOL, "high", "routine")],
        accounts={DEFAULT: x, BUSINESS: y},
        catalogs={x: [_row(SOL), _row(SOL_NEW, *ALL_LEVELS), _row(SOL_NEW, *LOW_TO_HIGH)],
                  # Readable; it omits the destination unless only the past rejection is under test.
                  y: [_row(SOL)] + ([_row(SOL_NEW, *ALL_LEVELS)] if refused_first == "rejected_before" else [])},
    )

    assert _results(receipt) == [(SOL, SOL_NEW, refused_first)]
    # The candidate's own record keeps the known disagreement beside the other check's result.
    assert receipt["candidates"][0]["compatibility"] == {
        "effort": None, "context": None, "efforts": ["high"],
        "reason": "The account lists disagree on which efforts the new version accepts, so it is not offered."}
    assert receipt["result"] == "nothing_filed" and fake.probe_calls == []
    assert [row["recommendation_subject_id"] for row in _suggestions(world)] == (
        [past] if refused_first == "rejected_before" else [])
    assert receipt["reason"].startswith("No newer version passed all three checks.")
    assert "The account lists disagree on which efforts the new version accepts" in receipt["reason"]
    assert _asked(timeline) == sorted([x, y])


@pytest.mark.parametrize("ending", ["filed", "catalog_refresh_failed", "budget_spent"])
@pytest.mark.parametrize("refused_first", ["not_listed", "rejected_before"])
def test_known_disagreement_stays_on_its_destination_however_the_run_ends(world, monkeypatch, refused_first, ending):
    """The higher version's rows disagree and another check refuses it first; the lower version ends the run."""
    muc = _muc()
    x, y = _bearer("acct-placeholder-x"), _bearer("acct-placeholder-y")
    past = _update("openai-codex", SOL, SOL_NEWER, "2026-09")
    held = [past] if refused_first == "rejected_before" else []
    if held:
        _past_suggestion(world, "shop", past, "rejected")
    if ending == "catalog_refresh_failed":
        # The run's one catalog refresh, which only the lower version reaches, fails.
        built = Fake.seams
        monkeypatch.setattr(Fake, "seams",
                            lambda fake, module: replace(built(fake, module), refresh_catalog=lambda: False))
    others = []

    def another_run_files_first(provider, model):
        # Past this run's budget check and before its filing, a second run of the card, as in the
        # one-offer tests, files the card's one suggestion.
        if not others:
            others.append(_command(world, Fake(routes=[(PLANNER, "anthropic", OPUS, "max", "routine")],
                                               lists={("anthropic", "gateway"): [OPUS, OPUS_NEW]}).seams(muc)))
        return muc.Capability(reasoning=True, context_window=200_000, efforts=EFFORTS)

    receipt, fake, timeline = _codex_run(
        world, monkeypatch,
        routes=[(DEFAULT, "openai-codex", SOL, "high", "routine"),
                (BUSINESS, "openai-codex", SOL, "high", "routine")],
        accounts={DEFAULT: x, BUSINESS: y},
        # x's two visible rows of the higher version disagree; both lists agree on the lower one.
        catalogs={x: [_row(SOL), _row(SOL_NEWER, *ALL_LEVELS), _row(SOL_NEWER, *LOW_TO_HIGH),
                      _row(SOL_NEW, *ALL_LEVELS)],
                  # Readable; it omits the higher version unless only the past rejection is under test.
                  y: [_row(SOL), _row(SOL_NEW, *ALL_LEVELS)]
                  + ([_row(SOL_NEWER, *ALL_LEVELS)] if refused_first == "rejected_before" else [])},
        capability_row=another_run_files_first if ending == "budget_spent" else None,
    )

    # The higher version keeps the result of the check that refused it first, and its own plain disagreement.
    assert receipt["candidates"][0]["compatibility"] == {
        "effort": None, "context": None, "efforts": ["high"],
        "reason": "The account lists disagree on which efforts the new version accepts, so it is not offered."}
    subjects = [row["recommendation_subject_id"] for row in _suggestions(world)]
    probed = [model for kind, model in timeline if kind == "probe"]
    # The run ends exactly as before; only the lower version is probed, once per account.
    if ending == "filed":
        assert _results(receipt) == [(SOL, SOL_NEWER, refused_first), (SOL, SOL_NEW, "passed")]
        assert (receipt["result"], receipt["reason"]) == ("filed", "One suggestion was filed.")
        assert receipt["filed"]["subject_id"] == _update("openai-codex", SOL, SOL_NEW)
        assert subjects == held + [_update("openai-codex", SOL, SOL_NEW)] and probed == [SOL_NEW, SOL_NEW]
    elif ending == "catalog_refresh_failed":
        assert _results(receipt) == [(SOL, SOL_NEWER, refused_first)]
        assert (receipt["result"], receipt["reason"], receipt["filed"]) == (
            "nothing_filed", CATALOG_NOT_REFRESHED, None)
        assert subjects == held and probed == []
    else:
        assert _results(receipt) == [(SOL, SOL_NEWER, refused_first), (SOL, SOL_NEW, "budget_spent")]
        assert (receipt["result"], receipt["reason"], receipt["filed"]) == (
            "nothing_filed", "Another run of this planning card filed its one suggestion first.", None)
        # The other run's suggestion stays the card's only one: no second suggestion.
        assert [other["result"] for other in others] == ["filed"]
        assert subjects == held + [_update("anthropic", OPUS, OPUS_NEW)] and probed == [SOL_NEW, SOL_NEW]
    assert _asked(timeline) == sorted([x, y])


@pytest.mark.parametrize("conflicting,agreeing", [(SOL_NEWER, SOL_NEW), (SOL_NEW, SOL_NEWER)],
                         ids=["conflict-on-the-higher", "conflict-on-the-lower"])
def test_of_two_unlisted_destinations_only_the_one_that_disagrees_carries_the_reason(world, monkeypatch,
                                                                                    conflicting, agreeing):
    """A readable list omits both new versions; only the one whose rows disagree says so in its own record."""
    x, y = _bearer("acct-placeholder-x"), _bearer("acct-placeholder-y")

    receipt, fake, timeline = _codex_run(
        world, monkeypatch,
        routes=[(DEFAULT, "openai-codex", SOL, "high", "routine"),
                (BUSINESS, "openai-codex", SOL, "high", "routine")],
        accounts={DEFAULT: x, BUSINESS: y},
        catalogs={x: [_row(SOL), _row(conflicting, *ALL_LEVELS), _row(conflicting, *LOW_TO_HIGH),
                      _row(agreeing, *ALL_LEVELS)],
                  y: [_row(SOL)]},
    )

    disagree = "The account lists disagree on which efforts the new version accepts, so it is not offered."
    assert _results(receipt) == [(SOL, SOL_NEWER, "not_listed"), (SOL, SOL_NEW, "not_listed")]
    assert {checked["to_model"]: checked["compatibility"] for checked in receipt["candidates"]} == {
        conflicting: {"effort": None, "context": None, "efforts": ["high"], "reason": disagree},
        agreeing: {"effort": None, "context": None},
    }
    assert receipt["result"] == "nothing_filed" and _suggestions(world) == [] and fake.probe_calls == []
    # The receipt's own reason stays as before, whichever version disagrees.
    assert receipt["reason"] == "No newer version passed all three checks. " + disagree
    assert _asked(timeline) == sorted([x, y])


@pytest.mark.parametrize("capability,result", [((True, 100_000), "context_smaller"),
                                               ((None, None), "capability_unknown"),
                                               ((False, 200_000), "effort_unsupported")])
def test_agreement_never_bypasses_the_transport_compatibility_gate(world, monkeypatch, capability, result):
    x = _bearer("acct-placeholder-x")

    receipt, fake, timeline = _codex_run(
        world, monkeypatch,
        routes=[(DEFAULT, "openai-codex", SOL, "max", "routine")],
        accounts={DEFAULT: x},
        catalogs={x: [_row(SOL), _row(SOL_NEW, *ALL_LEVELS), _row(SOL_NEW, *reversed(ALL_LEVELS))]},
        capabilities={SOL_NEW: capability},
    )

    assert _results(receipt) == [(SOL, SOL_NEW, result)]
    assert receipt["result"] == "nothing_filed" and _suggestions(world) == [] and fake.probe_calls == []
    # A refused candidate writes no learned record and takes no record lock.
    assert not list(world.root.glob("model_efforts.json*"))


def test_effort_agreement_writes_no_credential_account_id_raw_response_or_raw_error(world, monkeypatch):
    accounts = {DEFAULT: "acct-placeholder-x", BUSINESS: "acct-placeholder-y", DESIGNER: "acct-placeholder-z"}
    bearers = {role: _bearer(account) for role, account in accounts.items()}
    x, y, z = bearers[DEFAULT], bearers[BUSINESS], bearers[DESIGNER]

    with _every_log_record() as records:
        receipt, fake, timeline = _codex_run(
            world, monkeypatch,
            routes=[(DEFAULT, "openai-codex", SOL, "high", "routine"),
                    (BUSINESS, "openai-codex", SOL_OLD, "high", "routine"),
                    (DESIGNER, "openai-codex", SOL, "high", "routine")],
            accounts=bearers,
            catalogs={x: [_row(SOL), _row(SOL_NEW, *ALL_LEVELS)], y: [_row(SOL_OLD), _row(SOL_NEW, *LOW_TO_HIGH)],
                      z: RuntimeError("catalog refused")},
        )

    assert _results(receipt) == [(SOL, SOL_NEW, "not_listed"), (SOL_OLD, SOL_NEW, "efforts_disagree")]
    assert receipt["result"] == "nothing_filed" and _suggestions(world) == []
    # The capture works: the check's own type-only line is there.
    assert any("account list could not be read" in str(record.msg) for record in records)
    written = [_raw_text(records), json.dumps(receipt), _dump(world)]
    for excluded in (*bearers.values(), *accounts.values(), RAW, LEAK, "catalog refused", "Bearer"):
        assert not any(excluded in text for text in written), excluded


def test_practice_run_never_compares_advertised_efforts(world, monkeypatch):
    """The practice model's own rows disagree; a practice run files it as before."""
    decided = _spy_agreement(monkeypatch)
    x = _bearer("acct-placeholder-x")

    receipt, fake, timeline = _codex_run(
        world, monkeypatch,
        routes=[(DEFAULT, "openai-codex", SOL, "high", "routine")],
        accounts={DEFAULT: x},
        catalogs={x: [_row(SOL, *ALL_LEVELS), _row(SOL, *LOW_TO_HIGH)]},
        argv=("--practice", DEFAULT),
    )

    assert receipt["result"] == "filed" and _results(receipt) == [(SOL, SOL, "passed")]
    assert decided == [] and _asked(timeline) == [x]


def test_anthropic_run_never_compares_advertised_efforts(world, monkeypatch):
    decided = _spy_agreement(monkeypatch)
    fake = Fake(routes=[(PLANNER, "anthropic", OPUS, "max", "routine"), (BUSINESS, "anthropic", SONNET, "high", "routine")],
                lists={("anthropic", "gateway"): [OPUS, OPUS_NEW, OPUS_NEW, SONNET, SONNET_NEW]},
                capabilities={OPUS_NEW: (True, 200_000, frozenset(LOW_TO_HIGH))})

    receipt = _command(world, fake.seams(_muc()))

    # Checked and filed one model after another, exactly as before.
    assert _results(receipt) == [(OPUS, OPUS_NEW, "effort_unsupported"), (SONNET, SONNET_NEW, "passed")]
    assert receipt["result"] == "filed" and decided == []
    assert fake.list_calls == [("anthropic", "gateway")]


@pytest.mark.parametrize("effort,result", [("max", "passed"), ("minimal", "effort_unsupported")],
                         ids=["name-rule-accepts", "name-rule-refuses"])
def test_previous_version_account_list_of_ids_only_keeps_the_name_rule(world, monkeypatch, effort, result):
    """A seam answering a plain tuple of ids, as before (and as the board tool's tests do), advertises no level."""
    decided = _spy_agreement(monkeypatch)
    muc = _muc()
    _catalog(monkeypatch, {SOL, SOL_NEW}, {SOL: 272_000, SOL_NEW: 272_000})
    fake = Fake(routes=[(DEFAULT, "openai-codex", SOL, effort, "routine")],
                lists={("openai-codex", "codex"): (SOL, SOL_NEW, SOL_NEW)})

    receipt = _command(world, replace(fake.seams(muc), capabilities=muc._capability_row))

    assert _results(receipt) == [(SOL, SOL_NEW, result)]
    assert decided == [[()]] and fake.list_calls == [("openai-codex", "codex")]


def test_agreement_compares_only_nonempty_normalized_sets():
    muc = _muc()

    assert muc._agreement([]) == ("unadvertised", None)
    assert muc._agreement([(), ((),)]) == ("unadvertised", None)
    assert muc._agreement([(("high", "low"),), (("low", "high"),)]) == ("agreed", frozenset({"low", "high"}))
    assert muc._agreement([(("low", "high"),), (("low", "high"), ())]) == ("agreed", frozenset({"low", "high"}))
    assert muc._agreement([(("low", "high"), ("low",))])[0] == "efforts_disagree"
    assert muc._agreement([None, (("low", "high"),)]) == ("efforts_unproven", None)
    assert muc._agreement([None, ((),)]) == ("efforts_unproven", None)
    # Two nonempty sets that differ refuse the destination even where a list is unreadable.
    assert muc._agreement([None, (("low",), ("high",))]) == ("efforts_disagree", None)


# ---------------------------------------------------------------------------
# A completed Undo: the Later rule the Founder confirmed on 2026-12-01
# ---------------------------------------------------------------------------
#
# A suggestion whose Undo is proved counts like a Later answer: it holds its
# pair through its own offer month, and the wait never restarts from the month
# the Undo completed. The proof is the current record and the native receipt
# on the suggestion's own row; anything less keeps the hold.

ROLLED_BACK = "model_update_rolled_back"
PAIR = ("anthropic", OPUS, OPUS_NEW)


def _undo_record(*entries):
    """The update record as Update and Undo store it: one ``(pair, state[, suggestion id])`` per entry, in order.

    An entry naming a suggestion carries that suggestion's owner decision, as
    Update writes it; any other entry carries a decision no suggestion names.
    """
    path = model_policy._model_updates_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    updates = [
        {"provider": provider, "from_model": old, "to_model": new,
         "decision_ref": _decision_ref(rest[0]) if rest else f"decision:{index}",
         "approved_at": "2026-11-03T09:00:00+00:00", "state": state}
        for index, ((provider, old, new), state, *rest) in enumerate(entries)
    ]
    path.write_text(json.dumps({"version": 1, "updates": updates}), encoding="utf-8")
    assert [(entry["from_model"], entry["state"]) for entry in model_policy.read_model_updates()] == [
        (old, state) for (_provider, old, _new), state, *_rest in entries
    ]
    return path.read_bytes()


def _undo_state(ref, pair=PAIR, phase="committed"):
    """The undo state an Undo of decision ``ref`` keeps until its whole outcome is read back."""
    entry = {"provider": pair[0], "from_model": pair[1], "to_model": pair[2], "decision_ref": ref,
             "approved_at": "2026-11-03T09:00:00+00:00", "state": "active"}
    path = model_policy._model_update_undo_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"phase": phase, "undo_id": "0" * 32, "entry": entry, "roles": {PLANNER: "rev-1"}}),
                    encoding="utf-8")


def _undo_receipt(board, task_id, provider=PAIR[0], old=PAIR[1], new=PAIR[2]):
    """The receipt a completed Undo appends on its suggestion's own row, by the Undo's own writer."""
    from hermes_cli import owner_model_updates as omu

    entry = {"provider": provider, "from_model": old, "to_model": new}
    omu._append_receipt(board, task_id, ROLLED_BACK, omu._receipt(entry, {PLANNER: "rev-1"}, {PLANNER: "rev-2"}))


def _raw_receipt(world, board, task_id, text, *, at=None):
    """A receipt row with exactly ``text`` as its payload, which no writer of this build stores."""
    conn = sqlite3.connect(_board_files(world.root)[board])
    try:
        with conn:
            conn.execute(
                "INSERT INTO task_events (task_id, run_id, kind, payload, created_at) VALUES (?, NULL, ?, ?, ?)",
                (task_id, ROLLED_BACK, text, int((at or _at(2026, 11, 20)).timestamp())),
            )
    finally:
        conn.close()


def _undone(world, board="shop", month=MONTH, *, project=None):
    """An accepted real suggestion of PAIR whose Undo completed: its own receipt; the record is written apart."""
    task_id = _past_suggestion(world, board, _update(*PAIR, month), "accepted", project=project)
    _undo_receipt(board, task_id)
    return task_id


def _undo_fake(**kwargs):
    return Fake(routes=[(PLANNER, "anthropic", OPUS, "max", "routine")],
                lists={("anthropic", "gateway"): [OPUS, OPUS_NEW]}, **kwargs)


def _held(receipt):
    return [(checked["to_model"], checked["result"]) for checked in receipt["candidates"]]


def _receipts_of(world, board, task_id):
    return _rows(_board_files(world.root)[board],
                 "SELECT payload FROM task_events WHERE task_id = ? AND kind = ?", (task_id, ROLLED_BACK))


def _another_card(world, project=None):
    """A second planning card of the same Project, or of ``project``, claimed and spawned for real."""
    with kb.connect_closing(board="planning") as conn:
        card = kb.create_task(conn, title="Monthly model check", assignee=PLANNER, project_id=project or world.shop)
        task = kb.claim_task(conn, card)
    workspace = world.root / "kanban" / "boards" / "planning" / "workspaces" / card
    workspace.mkdir(parents=True)
    return replace(world, card=card, run_id=task.current_run_id, env=_dispatcher_env(task, workspace))


def test_proved_undo_holds_the_pair_through_its_offer_month_and_files_it_fresh_the_next_month(world):
    undone = _undone(world)
    record = _undo_record((PAIR, "rolled_back", undone))
    fake = _undo_fake()

    receipt = _run(world, fake)

    # The offer month: held under the Later month rule, with its existing result.
    assert (receipt["result"], _held(receipt)) == ("nothing_filed", [(OPUS_NEW, "accepted_this_month")])
    assert fake.probe_calls == []
    before = _files(world.root)

    fake.when = _at(2026, 12, 1)
    receipt = _run(world, fake)

    assert receipt["result"] == "filed"
    old, new = _suggestions(world)
    assert (old["id"], old["recommendation_decision"]) == (undone, "accepted")
    assert new["recommendation_subject_id"] == _update(*PAIR, "2026-12")
    assert (new["board"], new["project_id"], new["recommendation_decision"]) == ("shop", world.shop, "pending")
    assert (new["status"], new["review_policy"]) == ("review", "owner")
    assert new["provenance_ref"] == f"kanban-task:{world.card}"
    assert json.loads(new["recommendation_evidence"])["requested_scope"]["production_effect"] is True
    assert receipt["filed"] == {"board": "shop", "task_id": new["id"],
                                "subject_id": _update(*PAIR, "2026-12"), "target_profile": PLANNER}
    # All three checks ran and passed before the filing.
    (checked,) = receipt["candidates"]
    assert (checked["result"], checked["account"]) == ("passed", {"gateway": True})
    assert (checked["compatibility"]["effort"], checked["compatibility"]["context"]) == (True, True)
    assert [(probe["sign_in"], probe["passed"]) for probe in checked["probe"]] == [("gateway", True)]
    assert [call[:3] for call in fake.probe_calls] == [("anthropic", OPUS_NEW, "gateway")]
    # A fresh owner decision, never an update: no record, route, history or receipt is rewritten.
    # The filing step's one new file is the empty lock file of the shared filing guard.
    assert _files(world.root) == {**before, GUARD: hashlib.sha256(b"").hexdigest()}
    assert model_policy._model_updates_path().read_bytes() == record
    assert len(_receipts_of(world, "shop", undone)) == 1

    # The card's one suggestion is spent: another run that month files nothing more.
    receipt = _run(world, fake)
    assert (receipt["result"], receipt["candidates"]) == ("nothing_filed", [])
    assert receipt["reason"] == "This planning card already filed its one suggestion."
    assert len(_suggestions(world)) == 2 and len(_receipts(world)) == 3


def test_undo_completed_months_after_the_offer_makes_the_pair_eligible_at_once(world):
    """The wait runs from the offer month, never from the month the Undo completed."""
    accepted = _past_suggestion(world, "shop", _update(*PAIR, "2026-09"), "accepted")
    _raw_receipt(world, "shop", accepted, json.dumps({"from_model": OPUS, "to_model": OPUS_NEW, "provider": "anthropic",
                                                      "roles": [PLANNER], "revisions": {}, "prior_revisions": {}}),
                 at=_at(2026, 11, 20))
    _undo_record((PAIR, "rolled_back", accepted))
    fake = _undo_fake()

    receipt = _run(world, fake)  # November, the month the Undo completed

    assert (receipt["result"], _held(receipt)) == ("filed", [(OPUS_NEW, "passed")])
    assert receipt["filed"]["subject_id"] == _update(*PAIR, MONTH)


_UNPROVED = (
    "no-receipt", "receipt-of-another-pair", "receipt-of-another-provider", "two-receipts",
    "no-rolled-back-entry", "entry-active-again", "active-entry-beside-the-rolled-back-one",
    "entry-of-another-shape", "two-acceptances-one-rolled-back-entry", "undo-pending", "undo-presence-unreadable",
    "payload-not-json", "payload-empty", "payload-null", "payload-not-an-object", "payload-nul",
    "payload-multibyte", "payload-without-provider", "receipt-read-raises", "receipt-on-another-board",
    "unrelated-receipt-on-another-board",
)


def _flaky_receipt_reads(monkeypatch, store):
    """Every read of task events on ``store`` raises, as a locked or damaged board does."""
    real = kb.connect_closing

    class _Conn:
        def __init__(self, conn):
            self._conn = conn

        def execute(self, sql, *args):
            if "task_events" in sql and sql.lstrip().upper().startswith("SELECT"):
                raise sqlite3.OperationalError("database is locked")
            return self._conn.execute(sql, *args)

        def __getattr__(self, name):
            return getattr(self._conn, name)

    @contextlib.contextmanager
    def connect_closing(*args, **kwargs):
        with real(*args, **kwargs) as conn:
            path = kwargs.get("db_path")
            yield _Conn(conn) if path and Path(path).resolve() == store.resolve() else conn

    monkeypatch.setattr(kb, "connect_closing", connect_closing)


@pytest.mark.parametrize("case", _UNPROVED)
def test_acceptance_whose_undo_is_not_proved_keeps_its_hold_in_a_later_month(world, monkeypatch, case):
    accepted = _past_suggestion(world, "shop", _update(*PAIR), "accepted")
    entries = {
        "no-rolled-back-entry": [],
        "entry-active-again": [(PAIR, "active", accepted)],
        "active-entry-beside-the-rolled-back-one": [(PAIR, "rolled_back", accepted), (PAIR, "active")],
        "unrelated-receipt-on-another-board": [(PAIR, "rolled_back", accepted),
                                               (("anthropic", SONNET, SONNET_NEW), "rolled_back")],
    }.get(case, [(PAIR, "rolled_back", accepted)])
    _undo_record(*entries)
    if case == "entry-of-another-shape":
        # An entry outside this build's record boundary is left out of the record read.
        path = model_policy._model_updates_path()
        document = json.loads(path.read_text(encoding="utf-8"))
        document["updates"][0]["undone_at"] = "2026-11-20T09:00:00+00:00"
        path.write_text(json.dumps(document), encoding="utf-8")
        assert model_policy.read_model_updates() == ()
    if case == "receipt-of-another-pair":
        _undo_receipt("shop", accepted, new=OPUS_NEWER)
    elif case == "receipt-of-another-provider":
        _undo_receipt("shop", accepted, provider="openai-codex")
    elif case == "payload-not-json":
        _raw_receipt(world, "shop", accepted, '{"provider": "anthropic", "from_model": ')
    elif case == "payload-empty":
        _raw_receipt(world, "shop", accepted, "")
    elif case == "payload-null":
        _raw_receipt(world, "shop", accepted, None)
    elif case == "payload-not-an-object":
        _raw_receipt(world, "shop", accepted, json.dumps(list(PAIR)))
    elif case == "payload-nul":
        _undo_receipt("shop", accepted, new=OPUS_NEW + "\x00")
    elif case == "payload-multibyte":
        _undo_receipt("shop", accepted, new=OPUS_NEW.replace("o", "о"))  # a Cyrillic look-alike
    elif case == "payload-without-provider":
        _raw_receipt(world, "shop", accepted, json.dumps({"from_model": OPUS, "to_model": OPUS_NEW}))
    elif case == "receipt-on-another-board":
        # The same pair and the same id, on another Project's board: not this suggestion's row.
        _undo_receipt("garden", accepted)
    elif case == "unrelated-receipt-on-another-board":
        _undo_receipt("garden", _past_suggestion(world, "garden", _update("anthropic", SONNET, SONNET_NEW),
                                                 "accepted", project=world.garden), "anthropic", SONNET, SONNET_NEW)
    elif case != "no-receipt":
        _undo_receipt("shop", accepted)
        if case == "two-receipts":
            _undo_receipt("shop", accepted)
        elif case == "two-acceptances-one-rolled-back-entry":
            _undone(world, month="2026-10")
        elif case == "undo-pending":
            _undo_state(_decision_ref(accepted))  # the Undo of this very decision is not settled yet
        elif case == "undo-presence-unreadable":
            blocker = world.root / "raphael" / "not-a-directory"
            blocker.write_text("", encoding="utf-8")
            monkeypatch.setattr(model_policy, "_model_update_undo_path",
                                lambda: blocker / "model_policy_updates.undo.json")
        elif case == "receipt-read-raises":
            _flaky_receipt_reads(monkeypatch, _board_files(world.root)["shop"])
    fake = _undo_fake()
    fake.when = _at(2026, 12, 1)
    before = _suggestions(world)

    receipt = _run(world, fake)

    assert (receipt["result"], receipt["error"]) == ("nothing_filed", None)
    assert _held(receipt) == [(OPUS_NEW, "accepted_before")]
    assert _suggestions(world) == before
    assert fake.probe_calls == []


@pytest.mark.parametrize(
    "decision, month, held",
    [
        ("rejected", "2026-10", "rejected_before"),
        ("pending", "2026-10", "waiting_for_owner"),
        ("accepted", "2026-10", "accepted_before"),
        ("deferred", "2026-12", "deferred_this_month"),
    ],
)
def test_proved_undo_leaves_every_other_hold_of_the_pair_standing(world, decision, month, held):
    undone = _undone(world, month="2026-09")
    _past_suggestion(world, "garden", _update(*PAIR, month), decision, project=world.garden)
    _undo_record((PAIR, "rolled_back", undone))
    fake = _undo_fake()
    fake.when = _at(2026, 12, 1)

    receipt = _run(world, fake)

    assert (receipt["result"], _held(receipt)) == ("nothing_filed", [(OPUS_NEW, held)])
    assert len(_suggestions(world)) == 2
    assert fake.probe_calls == []


@pytest.mark.parametrize("refusal", ["not_listed", "effort_unsupported", "probe_failed"])
def test_eligible_reoffer_still_needs_all_three_checks(world, refusal):
    undone = _undone(world)
    _undo_record((PAIR, "rolled_back", undone))
    routes = [(PLANNER, "anthropic", OPUS, "max", "routine")]
    lists = {("anthropic", "gateway"): [OPUS, OPUS_NEW]}
    kwargs = {}
    if refusal == "not_listed":
        routes.append((WORKER, "anthropic", OPUS, "max", "routine"))
        lists[("anthropic", "build")] = [OPUS]
        kwargs["sign_ins"] = {WORKER: (("build",), "")}
    elif refusal == "effort_unsupported":
        kwargs["capabilities"] = {OPUS_NEW: (False, 200_000)}
    else:
        kwargs["answers"] = {OPUS_NEW: "I would rather not say."}
    fake = Fake(routes=routes, lists=lists, **kwargs)
    fake.when = _at(2026, 12, 1)

    receipt = _run(world, fake)

    assert (receipt["result"], _held(receipt)) == ("nothing_filed", [(OPUS_NEW, refusal)])
    assert [row["recommendation_subject_id"] for row in _suggestions(world)] == [_update(*PAIR)]
    assert len(fake.probe_calls) == (refusal == "probe_failed")


def test_eligible_reoffer_stays_within_the_cards_one_suggestion(world):
    undone = _undone(world)
    _undo_record((PAIR, "rolled_back", undone))
    fake = Fake(
        routes=[(PLANNER, "anthropic", OPUS, "max", "routine"), (BUSINESS, "anthropic", SONNET, "high", "routine")],
        lists={("anthropic", "gateway"): [OPUS, OPUS_NEW, SONNET, SONNET_NEW]},
    )

    first = _run(world, fake)  # the offer month: the card spends its one suggestion on another pair
    fake.when = _at(2026, 12, 1)
    second = _run(world, fake)

    assert first["filed"]["subject_id"] == _update("anthropic", SONNET, SONNET_NEW)
    assert (second["result"], second["candidates"]) == ("nothing_filed", [])
    assert second["reason"] == "This planning card already filed its one suggestion."
    assert [row["recommendation_subject_id"] for row in _suggestions(world)] == [
        _update(*PAIR), _update("anthropic", SONNET, SONNET_NEW),
    ]


@pytest.mark.parametrize(
    "decision, december, january",
    [
        ("rejected", "rejected_before", "rejected_before"),
        ("deferred", "deferred_this_month", "passed"),
        ("accepted", "accepted_before", "accepted_before"),
    ],
)
def test_owner_decision_on_the_reoffer_is_honored_as_before(world, decision, december, january):
    undone = _undone(world)
    _undo_record((PAIR, "rolled_back", undone))
    fake = _undo_fake()
    fake.when = _at(2026, 12, 1)
    reoffer = _run(world, fake)["filed"]["task_id"]
    with kb.connect_closing(board="shop") as conn:
        kb.decide_recommendation_on_owner_screen(
            conn, reoffer, decision=decision, reason="Owner choice on the Decisions screen.",
            actor="raphael-owner", owner_screen_ref="owner-workspace:decisions", expected_lifecycle_version=0,
        )
    if decision == "accepted":
        _undo_record((PAIR, "rolled_back", undone), (PAIR, "active", reoffer))  # Update recorded it; no Undo followed
    later = _another_card(world)

    in_december = _run(later, fake)
    fake.when = _at(2027, 1, 4)
    in_january = _run(later, fake)

    assert _held(in_december) == [(OPUS_NEW, december)]
    assert _held(in_january) == [(OPUS_NEW, january)]
    filed = [row["recommendation_subject_id"] for row in _suggestions(world)]
    assert filed == [_update(*PAIR), _update(*PAIR, "2026-12")] + (
        [_update(*PAIR, "2027-01")] if january == "passed" else []
    )


def test_practice_run_is_unchanged_by_undo_receipts_and_a_pending_undo(world):
    undone = _undone(world)
    _undo_record((PAIR, "rolled_back", undone))
    practice = _past_suggestion(world, "shop", _update("anthropic", OPUS, OPUS), "accepted")
    _undo_receipt("shop", practice, new=OPUS)
    model_policy._model_update_undo_path().write_text('{"phase": "committed"}', encoding="utf-8")
    fake = _undo_fake()

    receipt = _run(world, fake, practice_role=PLANNER)
    assert (receipt["result"], _held(receipt)) == ("nothing_filed", [(OPUS, "accepted_this_month")])

    fake.when = _at(2026, 12, 1)
    receipt = _run(world, fake, practice_role=PLANNER)
    assert (receipt["result"], _held(receipt)) == ("filed", [(OPUS, "passed")])
    assert receipt["filed"]["subject_id"] == _update("anthropic", OPUS, OPUS, "2026-12")
    assert [call[1] for call in fake.probe_calls] == [OPUS]


def test_proved_undo_on_another_projects_board_is_read_from_the_workers_pinned_env(world):
    undone = _undone(world, "garden", project=world.garden)
    _undo_record((PAIR, "rolled_back", undone))
    fake = _undo_fake()
    boards = _board_files(world.root)
    assert set(boards) == {"default", "planning", "shop", "garden"}
    before = _count(boards)

    held = _run(world, fake)
    fake.when = _at(2026, 12, 1)
    _undo_record((PAIR, "rolled_back"))  # only a same-pair entry of another decision
    unmatched = _run(world, fake)
    _undo_record((PAIR, "rolled_back"), (PAIR, "rolled_back", undone))  # and its own entry beside it
    filed = _run(world, fake)

    after = _count(boards)
    env = world.after["env"]
    assert (env["HERMES_KANBAN_BOARD"], env["HERMES_KANBAN_TASK"]) == ("planning", world.card)
    assert env["HERMES_KANBAN_DB"] == str(world.root / "kanban" / "boards" / "planning" / "kanban.db")
    assert env["HERMES_HOME"] == str(world.root / "profiles" / PLANNER)
    # The receipts are the production proof; the counts are read independently, straight off disk.
    assert sorted(held["boards_read"]) == sorted(unmatched["boards_read"]) == sorted(filed["boards_read"]) == sorted(
        boards
    )
    assert _held(held) == [(OPUS_NEW, "accepted_this_month")]
    # The garden receipt and a same-pair rolled-back entry of another decision prove nothing.
    assert (unmatched["result"], _held(unmatched)) == ("nothing_filed", [(OPUS_NEW, "accepted_before")])
    assert {board: after[board][0] - before[board][0] for board in boards} == {
        "default": 0, "planning": 0, "shop": 1, "garden": 0,
    }
    assert {board: after[board][1] - before[board][1] for board in boards} == {
        "default": 0, "planning": 3, "shop": 0, "garden": 0,
    }
    assert (filed["filed"]["board"], filed["filed"]["subject_id"]) == ("shop", _update(*PAIR, "2026-12"))
    assert len(_receipts_of(world, "garden", undone)) == 1


def test_unreadable_record_proves_no_undo_and_files_nothing(world):
    _undone(world)
    path = model_policy._model_updates_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('{"version": 1, "updates": [', encoding="utf-8")
    fake = _undo_fake()
    fake.when = _at(2026, 12, 1)

    receipt = _run(world, fake)

    assert (receipt["result"], receipt["candidates"]) == ("nothing_filed", [])
    assert receipt["reason"] == "The approved update record could not be read."
    assert len(_suggestions(world)) == 1


# ---------------------------------------------------------------------------
# One Undo exactly: its owner decision, its receipt and its own record entry
# ---------------------------------------------------------------------------
#
# The proof follows the owner decision Update recorded on the suggestion's own
# row (``owner-workspace:decisions:<ref>``) to the one record entry with that
# reference; an undo state holds only the decision it names. Anything missing,
# unparsable or ambiguous keeps the hold; a same-pair entry is never substituted.

NEWER_PAIR = ("anthropic", OPUS, OPUS_NEWER)


def _decision_events(world, board, task_id, *texts):
    """The suggestion's owner decision events become exactly ``texts``, stored as given."""
    conn = sqlite3.connect(_board_files(world.root)[board])
    try:
        with conn:
            conn.execute("DELETE FROM task_events WHERE task_id = ? AND kind = 'recommendation_decided'", (task_id,))
            for text in texts:
                conn.execute(
                    "INSERT INTO task_events (task_id, run_id, kind, payload, created_at) "
                    "VALUES (?, NULL, 'recommendation_decided', ?, ?)",
                    (task_id, text, int(_at(2026, 11, 3).timestamp())),
                )
    finally:
        conn.close()


def _decided(world, board, task_id):
    """The suggestion's one owner decision event, as the Decisions screen stored it."""
    [row] = _rows(_board_files(world.root)[board],
                  "SELECT payload FROM task_events WHERE task_id = ? AND kind = 'recommendation_decided'", (task_id,))
    return json.loads(row["payload"])


def _held_in_december(world, fake=None):
    """A December run that must file nothing: the pair stays ``accepted_before``."""
    fake = fake or _undo_fake()
    fake.when = _at(2026, 12, 1)
    before = _suggestions(world)
    receipt = _run(world, fake)
    assert (receipt["result"], receipt["error"]) == ("nothing_filed", None)
    assert _held(receipt) == [(OPUS_NEW, "accepted_before")]
    assert _suggestions(world) == before
    assert fake.probe_calls == []


@pytest.mark.parametrize("case", [
    "entry-and-receipt-of-two-decisions", "receipt-beside-another-decisions-entry", "two-rows-name-one-decision",
    "a-deferred-row-names-the-same-decision", "decisions-unread-on-another-board",
    "an-unparsable-decision-on-another-row",
])
def test_a_receipt_and_a_rolled_back_entry_of_two_distinct_decisions_keep_the_hold(world, monkeypatch, case):
    receipted = _undone(world, "garden", project=world.garden)  # its own Undo receipt, on its own row
    if case == "entry-and-receipt-of-two-decisions":
        # One decision has its own rolled-back entry but no receipt; the other a receipt but no entry of its own.
        entry_only = _past_suggestion(world, "shop", _update(*PAIR, "2026-10"), "accepted")
        _undo_record((PAIR, "rolled_back", entry_only))
    elif case == "receipt-beside-another-decisions-entry":
        # The other decision's suggestion is on no board: an older backup brought back only its entry.
        _undo_record((PAIR, "rolled_back"))
    elif case == "two-rows-name-one-decision":
        twin = _undone(world, "shop", month="2026-10")
        _decision_events(world, "shop", twin, json.dumps(_decided(world, "garden", receipted)))
        _undo_record((PAIR, "rolled_back", receipted), (PAIR, "rolled_back", twin))
    elif case == "a-deferred-row-names-the-same-decision":
        twin = _past_suggestion(world, "shop", _update(*PAIR, "2026-09"), "deferred")
        screen = _decided(world, "garden", receipted)["owner_screen_ref"]
        _decision_events(world, "shop", twin, json.dumps({**_decided(world, "shop", twin), "owner_screen_ref": screen}))
        _undo_record((PAIR, "rolled_back", receipted))
    elif case == "an-unparsable-decision-on-another-row":
        # Which decision that row names cannot be told, so neither can whether it names the same one.
        twin = _past_suggestion(world, "shop", _update(*PAIR, "2026-09"), "deferred")
        _decision_events(world, "shop", twin, '{"decision": "deferred", "owner_screen_ref": ')
        _undo_record((PAIR, "rolled_back", receipted))
    else:
        # Another board's decisions cannot be read, so no reference can be shown to be named once.
        _undo_record((PAIR, "rolled_back", receipted))
        _flaky_receipt_reads(monkeypatch, _board_files(world.root)["shop"])

    _held_in_december(world)


_DECISIONS = (
    "no-decision-event", "without-screen-ref", "operator-command", "another-prefix", "empty-ref", "blank-ref", "ref-not-a-string",
    "ref-multibyte", "ref-nul", "payload-not-json", "payload-empty", "payload-null", "payload-not-an-object",
    "decision-not-a-string", "two-accepted-decisions", "an-unparsable-second-decision",
)


@pytest.mark.parametrize("case", _DECISIONS)
def test_an_accepted_decision_without_one_exact_reference_proves_no_undo(world, case):
    accepted = _undone(world)
    _undo_record((PAIR, "rolled_back", accepted))
    native = _decided(world, "shop", accepted)
    ref = _decision_ref(accepted)
    assert native["owner_screen_ref"] == f"owner-workspace:decisions:{ref}"
    screens = {
        "another-prefix": f"owner-workspace:projects:{ref}",
        "empty-ref": "owner-workspace:decisions:",
        "blank-ref": "owner-workspace:decisions: ",
        "ref-not-a-string": 7,
        "ref-multibyte": "owner-workspace:decisions:" + ref.replace("o", "о"),  # a Cyrillic look-alike
        "ref-nul": f"owner-workspace:decisions:{ref}\x00",
    }
    if case in screens:
        texts = [json.dumps({**native, "owner_screen_ref": screens[case]}, ensure_ascii=False)]
    elif case == "no-decision-event":
        texts = []
    elif case == "without-screen-ref":
        texts = [json.dumps({key: value for key, value in native.items() if key != "owner_screen_ref"})]
    elif case == "operator-command":
        # The operator command's payload, as every decision stored before the Decisions screen also is.
        texts = [json.dumps({"lifecycle_version": 1, "decision": "accepted", "effective_state": "none",
                             "authority": "owner_approved", "gate_ref": "gate:model-update", "reason": "Owner choice.",
                             "actor": "operator", "governance_task_id": "t_governance", "governance_run_id": 1})]
    elif case == "payload-not-json":
        texts = ['{"decision": "accepted", "owner_screen_ref": ']
    elif case == "payload-empty":
        texts = [""]
    elif case == "payload-null":
        texts = [None]
    elif case == "payload-not-an-object":
        texts = [json.dumps(["accepted", native["owner_screen_ref"]])]
    elif case == "decision-not-a-string":
        texts = [json.dumps({**native, "decision": ["accepted"]})]
    elif case == "two-accepted-decisions":
        texts = [json.dumps(native)] * 2
    else:
        texts = [json.dumps(native), '{"decision": ']
    _decision_events(world, "shop", accepted, *texts)

    _held_in_december(world)


@pytest.mark.parametrize("case", [
    "entry-without-decision-ref", "two-entries-of-its-decision", "its-entry-names-another-pair",
])
def test_the_record_must_hold_one_rolled_back_entry_of_that_decision_and_pair(world, case):
    accepted = _undone(world)
    if case == "entry-without-decision-ref":
        # As a record of an earlier version could hold it: the record read leaves it out.
        _undo_record((PAIR, "rolled_back", accepted))
        path = model_policy._model_updates_path()
        document = json.loads(path.read_text(encoding="utf-8"))
        del document["updates"][0]["decision_ref"]
        path.write_text(json.dumps(document), encoding="utf-8")
        assert model_policy.read_model_updates() == ()
    elif case == "two-entries-of-its-decision":
        _undo_record((PAIR, "rolled_back", accepted), (PAIR, "rolled_back", accepted))
    else:
        _undo_record((NEWER_PAIR, "rolled_back", accepted), (PAIR, "rolled_back"))

    _held_in_december(world)


def _two_pair_fake():
    return Fake(routes=[(PLANNER, "anthropic", OPUS, "max", "routine")],
                lists={("anthropic", "gateway"): [OPUS, OPUS_NEW, OPUS_NEWER]})


@pytest.mark.parametrize("other", ["pending-after-its-receipt", "failed-with-its-state-kept"])
def test_an_undo_pending_for_another_decision_holds_only_that_decision(world, other):
    undone = _undone(world)
    held = _past_suggestion(world, "garden", _update(*NEWER_PAIR), "accepted", project=world.garden)
    if other == "pending-after-its-receipt":
        _undo_receipt("garden", held, new=OPUS_NEWER)
    _undo_record((PAIR, "rolled_back", undone),
                 (NEWER_PAIR, "rolled_back" if other == "pending-after-its-receipt" else "active", held))
    _undo_state(_decision_ref(held), NEWER_PAIR)
    fake = _two_pair_fake()

    in_november = _run(world, fake)
    fake.when = _at(2026, 12, 1)
    in_december = _run(world, fake)

    assert _held(in_november) == [(OPUS_NEWER, "accepted_before"), (OPUS_NEW, "accepted_this_month")]
    assert _held(in_december) == [(OPUS_NEWER, "accepted_before"), (OPUS_NEW, "passed")]
    assert in_december["filed"]["subject_id"] == _update(*PAIR, "2026-12")
    assert [call[1] for call in fake.probe_calls] == [OPUS_NEW]
    assert model_policy._model_update_undo_path().exists()


class _Unreadable(type(Path())):
    """The undo state's path, whose every read is refused, as root never sees from permission bits."""

    def open(self, *args, **kwargs):
        raise PermissionError(errno.EACCES, "Permission denied", str(self))


_UNCERTAIN = {
    "a-directory": None,
    "permission-denied": None,  # it names another decision, but cannot be read
    "empty": b"",
    "not-utf8": b'\xff{"entry": {}}',
    "not-json": b'{"entry": {"decision_ref": ',
    "not-an-object": b'["decision_0"]',
    "null": b"null",
    "without-entry": b'{"phase": "committed"}',
    "entry-not-an-object": b'{"entry": "decision_0"}',
    "without-decision-ref": b'{"entry": {"provider": "anthropic"}}',
    "decision-ref-empty": b'{"entry": {"decision_ref": ""}}',
    "decision-ref-blank": b'{"entry": {"decision_ref": "  "}}',
    "decision-ref-not-a-string": b'{"entry": {"decision_ref": 7}}',
    "decision-ref-null": b'{"entry": {"decision_ref": null}}',
}


@pytest.mark.parametrize("case", sorted(_UNCERTAIN))
def test_an_undo_state_without_a_readable_decision_keeps_every_hold(world, monkeypatch, case):
    undone = _undone(world)
    _undo_record((PAIR, "rolled_back", undone))
    path = model_policy._model_update_undo_path()
    if case == "a-directory":
        path.mkdir()
    elif case == "permission-denied":
        _undo_state(_decision_ref("t_another"), NEWER_PAIR)
        monkeypatch.setattr(model_policy, "_model_update_undo_path", lambda: _Unreadable(path))
    else:
        path.write_bytes(_UNCERTAIN[case])

    _held_in_december(world)


@pytest.mark.parametrize("text", ["multibyte", "nul"])
def test_an_undo_state_names_one_exact_decision_never_a_look_alike(world, text):
    undone = _undone(world)
    _undo_record((PAIR, "rolled_back", undone))
    ref = _decision_ref(undone)
    _undo_state(ref.replace("o", "о") if text == "multibyte" else f"{ref}\x00")  # another decision's Undo
    fake = _undo_fake()
    fake.when = _at(2026, 12, 1)

    receipt = _run(world, fake)

    assert (receipt["result"], _held(receipt)) == ("filed", [(OPUS_NEW, "passed")])
    assert receipt["filed"]["subject_id"] == _update(*PAIR, "2026-12")


def test_a_proved_undo_still_yields_to_an_active_update_to_the_same_version(world):
    """The proof lifts only the pair's own past hold: an active update of another model to that version holds."""
    undone = _undone(world)
    _undo_record((PAIR, "rolled_back", undone), (("anthropic", "claude-opus-5-4", OPUS_NEW), "active"))
    fake = _undo_fake()
    fake.when = _at(2026, 12, 1)
    before = _suggestions(world)

    receipt = _run(world, fake)

    assert (receipt["result"], _held(receipt)) == ("nothing_filed", [(OPUS_NEW, "already_approved")])
    assert _suggestions(world) == before
    assert fake.probe_calls == []


# ---------------------------------------------------------------------------
# The filing step reads the holds again: a re-offer never outlives its evidence
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def _as(env):
    """Exactly ``env`` for a while, restored after: the owner's own env inside a worker's in-flight check."""
    with pytest.MonkeyPatch.context() as patch:
        for key in [key for key in os.environ if key not in env]:
            patch.delenv(key)
        for key, value in env.items():
            if os.environ.get(key) != value:
                patch.setenv(key, value)
        yield


class _InFlight(Fake):
    """A Fake whose sample check waits for its reply while ``meanwhile`` runs: another check, an owner's choice."""

    def __init__(self, *args, meanwhile, **kwargs):
        super().__init__(*args, **kwargs)
        self.meanwhile = meanwhile

    def seams(self, muc):
        seams = super().seams(muc)

        def probe(*args):
            self.meanwhile()
            return seams.probe(*args)

        return replace(seams, probe=probe)


def _filed_meanwhile(decision):
    """Another Project's check files the same pair on Garden in 2026-12; the owner leaves or decides it."""
    def land(world, undone, monkeypatch):
        new = _past_suggestion(world, "garden", _update(*PAIR, "2026-12"), decision, project=world.garden)
        if decision == "accepted":  # Update wrote its active entry
            _undo_record((PAIR, "rolled_back", undone), (PAIR, "active", new))
    return land


def _record_text(text):
    def land(world, undone, monkeypatch):
        model_policy._model_updates_path().write_text(text, encoding="utf-8")
    return land


def _previous_version_record(world, undone, monkeypatch):
    """The record as an earlier version stores it: its entry names no decision, and the record read leaves it out."""
    _undo_record((PAIR, "rolled_back", undone))
    path = model_policy._model_updates_path()
    document = json.loads(path.read_text(encoding="utf-8"))
    del document["updates"][0]["decision_ref"]
    path.write_text(json.dumps(document), encoding="utf-8")


def _row_gone(world, undone, monkeypatch):
    """Garden's board is restored from before the undone suggestion was filed."""
    conn = sqlite3.connect(_board_files(world.root)["garden"])
    try:
        with conn:
            conn.execute("DELETE FROM task_events WHERE task_id = ?", (undone,))
            conn.execute("DELETE FROM tasks WHERE id = ?", (undone,))
    finally:
        conn.close()


def _undo_state_text(text):
    def land(world, undone, monkeypatch):
        path = model_policy._model_update_undo_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return land


def _decide_on_screen(board, task_id, decision):
    """The owner's choice on a waiting suggestion, as the Decisions screen records it."""
    with kb.connect_closing(board=board) as conn:
        kb.decide_recommendation_on_owner_screen(
            conn, task_id, decision=decision, reason="Owner choice on the Decisions screen.", actor="raphael-owner",
            owner_screen_ref=f"owner-workspace:decisions:{_decision_ref(task_id)}", expected_lifecycle_version=0,
        )


_MEANWHILE = {
    # case: (what lands while the sample check waits for its reply, the hold the filing step finds)
    "left-waiting": (_filed_meanwhile("pending"), "waiting_for_owner"),
    "chosen-later": (_filed_meanwhile("deferred"), "deferred_this_month"),
    "rejected": (_filed_meanwhile("rejected"), "rejected_before"),
    "applied": (_filed_meanwhile("accepted"), "accepted_before"),
    "another-model-updated-to-it": (
        lambda world, undone, monkeypatch: _undo_record(
            (PAIR, "rolled_back", undone), (("anthropic", "claude-opus-5-4", OPUS_NEW), "active")),
        "already_approved",
    ),
    "its-undo-pending-again": (lambda world, undone, monkeypatch: _undo_state(_decision_ref(undone)),
                               "accepted_before"),
    "an-empty-undo-state": (_undo_state_text(""), "accepted_before"),
    "the-record-unreadable": (_record_text('{"version": 1, "updates": ['), "accepted_before"),
    "the-record-empty": (_record_text(""), "accepted_before"),
    "a-record-of-the-previous-version": (_previous_version_record, "accepted_before"),
    "its-events-read-raises": (
        lambda world, undone, monkeypatch: _flaky_receipt_reads(monkeypatch, _board_files(world.root)["garden"]),
        "accepted_before",
    ),
    "its-row-gone": (_row_gone, "accepted_before"),
    "the-undo-state-unreadable": (
        lambda world, undone, monkeypatch: model_policy._model_update_undo_path().mkdir(parents=True),
        "accepted_before",
    ),
    # Controls: nothing lands, or an Undo of a look-alike decision is pending; the re-offer is filed.
    "nothing": (lambda world, undone, monkeypatch: None, None),
    "a-look-alike-pending-multibyte": (
        lambda world, undone, monkeypatch: _undo_state(_decision_ref(undone).replace("o", "о")), None),
    "a-look-alike-pending-nul": (
        lambda world, undone, monkeypatch: _undo_state(f"{_decision_ref(undone)}\x00"), None),
}


@pytest.mark.parametrize("case", list(_MEANWHILE))
def test_a_hold_recorded_while_the_sample_check_is_in_flight_stops_the_reoffer(world, monkeypatch, case):
    """Review round 2: the holds a proved Undo lifted are read again, fresh, at the guarded filing step."""
    undone = _undone(world, "garden", project=world.garden)  # another Project's board
    _undo_record((PAIR, "rolled_back", undone))
    land, held = _MEANWHILE[case]
    owner_env = dict(os.environ)

    def meanwhile():
        with _as(owner_env):  # the other check and the owner write as themselves, never as this worker
            land(world, undone, monkeypatch)

    fake = _InFlight(routes=[(PLANNER, "anthropic", OPUS, "max", "routine")],
                     lists={("anthropic", "gateway"): [OPUS, OPUS_NEW]}, meanwhile=meanwhile)
    fake.when = _at(2026, 12, 1)
    before = _suggestions(world)

    receipt = _run(world, fake)

    # The sample check ran once and passed; the first read is reported once, as before.
    assert [(call[1], call[2]) for call in fake.probe_calls] == [(OPUS_NEW, "gateway")]
    assert [probe["passed"] for probe in receipt["candidates"][0]["probe"]] == [True]
    assert sorted(receipt["boards_read"]) == sorted(_board_files(world.root))
    assert receipt["budget"]["filed_before"] == []
    landed = [row for row in _suggestions(world) if row["id"] not in {old["id"] for old in before}]
    if held is None:
        assert (receipt["result"], _held(receipt)) == ("filed", [(OPUS_NEW, "passed")])
        assert receipt["filed"]["subject_id"] == _update(*PAIR, "2026-12")
        assert [(row["board"], row["recommendation_subject_id"]) for row in landed] == [
            ("shop", _update(*PAIR, "2026-12"))]
        return
    # Nothing is filed on stale evidence: the candidate takes the existing result of the hold that now stands.
    assert (receipt["result"], receipt["filed"], _held(receipt)) == ("nothing_filed", None, [(OPUS_NEW, held)])
    assert receipt["reason"] == "No newer version passed all three checks."
    assert [row["board"] for row in landed] == (["garden"] if case in (
        "left-waiting", "chosen-later", "rejected", "applied") else [])
    assert [row["board"] for row in _suggestions(world)].count("shop") == 0
    assert len(_receipts(world)) == 1


def test_every_real_filing_reads_its_holds_again_a_first_offer_as_a_reoffer_and_practice_never(world, monkeypatch):
    """Review round 4: a first offer, with no Undo, reads the boards again at its filing step, as a re-offer does.

    A practice run takes no guard and files on its one read.
    """
    muc = _muc()
    reads = []
    real = muc._past_suggestions
    monkeypatch.setattr(muc, "_past_suggestions", lambda receipt, card: reads.append(card) or real(receipt, card))
    fake = _undo_fake()
    fake.when = _at(2026, 12, 1)

    receipt = _run(world, fake)

    assert (receipt["result"], _held(receipt), len(reads)) == ("filed", [(OPUS_NEW, "passed")], 2)

    world = _another_card(world)
    for row in _suggestions(world):  # the first offer was accepted, then undone in full
        _decide_on_screen(row["board"], row["id"], "accepted")
        _undo_receipt(row["board"], row["id"])
        _undo_record((PAIR, "rolled_back", row["id"]))
    fake.when = _at(2027, 1, 4)
    reads.clear()

    receipt = _run(world, fake)

    assert (receipt["result"], _held(receipt), len(reads)) == ("filed", [(OPUS_NEW, "passed")], 2)
    assert receipt["filed"]["subject_id"] == _update(*PAIR, "2027-01")

    world = _another_card(world)
    reads.clear()

    receipt = _run(world, Fake(routes=[(PLANNER, "anthropic", OPUS, "max", "routine")],
                               lists={("anthropic", "gateway"): [OPUS]}), practice_role=PLANNER)

    assert (receipt["result"], receipt["practice"], len(reads)) == ("filed", True, 1)


def _in_flight_reoffer(world, land):
    """A proved November Undo on Garden; in 2026-12 ``land`` runs, as the owner, while the sample check waits."""
    undone = _undone(world, "garden", project=world.garden)
    _undo_record((PAIR, "rolled_back", undone))
    owner_env = dict(os.environ)

    def meanwhile():
        with _as(owner_env):
            land()

    fake = _InFlight(routes=[(PLANNER, "anthropic", OPUS, "max", "routine")],
                     lists={("anthropic", "gateway"): [OPUS, OPUS_NEW]}, meanwhile=meanwhile)
    fake.when = _at(2026, 12, 1)
    return fake


def _in_flight_first(land):
    """No prior offer and no Undo; in 2026-12 ``land`` runs, as the owner, while the sample check waits."""
    owner_env = dict(os.environ)

    def meanwhile():
        with _as(owner_env):
            land()

    fake = _InFlight(routes=[(PLANNER, "anthropic", OPUS, "max", "routine")],
                     lists={("anthropic", "gateway"): [OPUS, OPUS_NEW]}, meanwhile=meanwhile)
    fake.when = _at(2026, 12, 1)
    return fake


@pytest.mark.parametrize("prior", ["a-proved-undo", "none"])
def test_a_board_read_that_raises_at_the_filing_step_stops_the_run_and_files_nothing(world, monkeypatch, prior):
    """As in the first read, a board list that cannot be read stops the run on its error; the filing rolls back.

    Review round 4: a first offer, with no prior offer and no Undo, reads the boards again too.
    """
    def land():
        def unreadable(**kwargs):
            raise sqlite3.OperationalError("database is locked")

        monkeypatch.setattr(kb, "list_boards", unreadable)

    fake = _in_flight_reoffer(world, land) if prior == "a-proved-undo" else _in_flight_first(land)

    with pytest.raises(sqlite3.OperationalError):
        _run(world, fake)

    # Only the undone November offer, or none at all.
    assert [row["board"] for row in _suggestions(world)] == (["garden"] if prior == "a-proved-undo" else [])
    [stored] = _receipts(world)
    assert (stored["payload"]["result"], stored["payload"]["filed"], stored["payload"]["error"]) == (
        "nothing_filed", None, "OperationalError",
    )
    assert stored["payload"]["reason"] == "The check stopped on an unexpected error."
    assert [call[1] for call in fake.probe_calls] == [OPUS_NEW]
    assert not _guard_is_held(world)


def _first_filed_meanwhile(decision):
    """Another Project's check files the pair first, on Garden in 2026-12; the owner leaves or decides it."""
    def land(world, monkeypatch):
        new = _past_suggestion(world, "garden", _update(*PAIR, "2026-12"), decision, project=world.garden)
        if decision == "accepted":  # Update wrote its active entry
            _undo_record((PAIR, "active", new))
    return land


def _first_filed_meanwhile_its_events_unread(world, monkeypatch):
    """The pair filed on Garden and left waiting; every read of Garden's events raises from then on."""
    _first_filed_meanwhile("pending")(world, monkeypatch)
    _flaky_receipt_reads(monkeypatch, _board_files(world.root)["garden"])


def _look_alike_filed_meanwhile(to_model):
    """Another Project's check files a look-alike pair on Garden in 2026-12; it is left waiting."""
    def land(world, monkeypatch):
        _past_suggestion(world, "garden", _update(PAIR[0], PAIR[1], to_model, "2026-12"), "pending",
                         project=world.garden)
    return land


def _previous_version_active(world, monkeypatch):
    """An active entry of the pair as an earlier version stores it: it names no decision, so the record read
    leaves it out, at the filing step as at the first read."""
    _undo_record((PAIR, "active"))
    path = model_policy._model_updates_path()
    document = json.loads(path.read_text(encoding="utf-8"))
    del document["updates"][0]["decision_ref"]
    path.write_text(json.dumps(document), encoding="utf-8")
    assert model_policy.read_model_updates() == ()


_FIRST_MEANWHILE = {
    # case: (what lands while a first offer's sample check waits for its reply, the hold the filing step finds)
    "left-waiting": (_first_filed_meanwhile("pending"), "waiting_for_owner"),
    "chosen-later": (_first_filed_meanwhile("deferred"), "deferred_this_month"),
    "rejected": (_first_filed_meanwhile("rejected"), "rejected_before"),
    "applied": (_first_filed_meanwhile("accepted"), "accepted_before"),
    "another-model-updated-to-it": (
        lambda world, monkeypatch: _undo_record((("anthropic", "claude-opus-5-4", OPUS_NEW), "active")),
        "already_approved",
    ),
    "left-waiting-its-events-read-raises": (_first_filed_meanwhile_its_events_unread, "waiting_for_owner"),
    # Controls: nothing lands (an empty history, no record), or nothing of this pair; the first offer files once.
    "nothing": (lambda world, monkeypatch: None, None),
    "a-look-alike-offer-multibyte": (_look_alike_filed_meanwhile(OPUS_NEW.replace("o", "о")), None),
    "a-look-alike-offer-nul": (_look_alike_filed_meanwhile(f"{OPUS_NEW}\x00"), None),
    "a-record-of-the-previous-version": (_previous_version_active, None),
}


@pytest.mark.parametrize("case", list(_FIRST_MEANWHILE))
def test_a_hold_recorded_while_a_first_offers_sample_check_is_in_flight_stops_it(world, monkeypatch, case):
    """Review round 4: no prior offer and no Undo; the holds are read again, fresh, at the guarded filing step."""
    land, held = _FIRST_MEANWHILE[case]
    assert _suggestions(world) == [] and not model_policy._model_updates_path().exists()
    fake = _in_flight_first(lambda: land(world, monkeypatch))

    receipt = _run(world, fake)

    # The sample check ran once and passed; the first read is reported once, as before.
    assert [(call[1], call[2]) for call in fake.probe_calls] == [(OPUS_NEW, "gateway")]
    assert sorted(receipt["boards_read"]) == sorted(_board_files(world.root))
    assert receipt["budget"]["filed_before"] == []
    landed = [(row["board"], row["recommendation_subject_id"]) for row in _suggestions(world)]
    assert len(_receipts(world)) == 1 and not _guard_is_held(world)
    if held is None:
        # An empty history or nothing of this pair: the first offer files once, on its own Project's board.
        assert (receipt["result"], _held(receipt)) == ("filed", [(OPUS_NEW, "passed")])
        assert receipt["filed"]["subject_id"] == _update(*PAIR, "2026-12")
        assert [board for board, subject in landed if subject == _update(*PAIR, "2026-12")] == ["shop"]
        return
    # Nothing is filed on stale evidence: the candidate takes the existing result of the hold that now stands.
    assert (receipt["result"], receipt["filed"], receipt["error"], _held(receipt)) == (
        "nothing_filed", None, None, [(OPUS_NEW, held)])
    assert receipt["reason"] == "No newer version passed all three checks."
    assert [board for board, _subject in landed] == ([] if case == "another-model-updated-to-it" else ["garden"])


@pytest.mark.parametrize("text", ['{"version": 1, "updates": [', "", "ünïcödé\x00"],
                         ids=["cut-short", "empty", "multibyte-and-nul"])
def test_a_record_that_cannot_be_read_at_a_first_offers_filing_step_files_nothing_and_names_no_hold(world, text):
    """As at the first read: the run ends on that reason and files nothing; no hold is named, for none happened."""
    def land():
        path = model_policy._model_updates_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    fake = _in_flight_first(land)

    receipt = _run(world, fake)

    assert (receipt["result"], receipt["filed"], receipt["error"], _held(receipt)) == (
        "nothing_filed", None, None, [(OPUS_NEW, "passed")])
    assert receipt["reason"] == "The approved update record could not be read."
    assert _suggestions(world) == [] and not _guard_is_held(world)
    assert [stored["payload"] for stored in _receipts(world)] == [receipt]

    model_policy._model_updates_path().unlink()  # the record reads again: the next run files the offer once
    fake = _undo_fake()
    fake.when = _at(2026, 12, 1)
    receipt = _run(world, fake)

    assert (receipt["result"], receipt["filed"]["subject_id"]) == ("filed", _update(*PAIR, "2026-12"))
    assert [row["board"] for row in _suggestions(world)] == ["shop"]


def test_the_cards_one_suggestion_is_still_checked_first_at_the_filing_step(world):
    """Another run of this planning card files while the sample check waits: the budget answers, as before."""
    def land():
        with kb.connect_closing(board="shop") as conn:
            kb.create_recommendation(
                conn, project_id=world.shop, target_profile=PLANNER, recommendation_kind="provider_model_policy",
                recommendation_subject_id=_update(*PAIR, "2026-12"),
                recommendation_label="A newer version of an AI model is ready for part of your team.",
                recommendation_rationale="Another run of this card filed this.", recommendation_evidence=_PAST_EVIDENCE,
                provenance_authority=f"hermes-profile:{PLANNER}", provenance_ref=f"kanban-task:{world.card}",
            )

    fake = _in_flight_reoffer(world, land)

    receipt = _run(world, fake)

    assert (receipt["result"], receipt["filed"], _held(receipt)) == ("nothing_filed", None,
                                                                     [(OPUS_NEW, "budget_spent")])
    assert receipt["reason"] == "Another run of this planning card filed its one suggestion first."
    assert [row["board"] for row in _suggestions(world)] == ["garden", "shop"]
    assert receipt["budget"]["filed_before"] == []


# ---------------------------------------------------------------------------
# Review round 3: every real check on every Project files under one guard
# ---------------------------------------------------------------------------

# The test's own lock calls go straight to the OS, never through a watch below.
_FLOCK = fcntl.flock
# Another process that holds the guard until its stdin closes.
_HOLDER = ("import fcntl, sys\nhandle = open(sys.argv[1], 'a+b')\nfcntl.flock(handle.fileno(), fcntl.LOCK_EX)\n"
           "print('held', flush=True)\nsys.stdin.read()\n")


def _guard(world):
    return world.root / GUARD


def _on_guard(world, fd):
    """Whether ``fd`` is an open of the filing guard."""
    try:
        return os.path.samestat(os.fstat(fd if isinstance(fd, int) else fd.fileno()), os.stat(_guard(world)))
    except OSError:
        return False


def _guard_is_held(world):
    """Whether something holds the filing guard now: one try on an open of its own, let go at once."""
    if not _guard(world).is_file():
        return False
    with open(_guard(world), "a+b") as handle:
        try:
            _FLOCK(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        _FLOCK(handle.fileno(), fcntl.LOCK_UN)
    return False


@contextlib.contextmanager
def _guard_held(world, by="another-open"):
    """The filing guard, held until the block ends: by another open of it in this process, or by another process."""
    if by == "another-open":
        with open(_guard(world), "a+b") as handle:
            _FLOCK(handle.fileno(), fcntl.LOCK_EX)
            yield
        return
    holder = subprocess.Popen([sys.executable, "-c", _HOLDER, str(_guard(world))],
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        assert holder.stdout.readline() == "held\n"
        yield
    finally:
        holder.stdin.close()
        holder.wait(60)
        holder.stdout.close()


class _GuardWatch:
    """The check's lock calls on the filing guard, in order, seen through ``fcntl.flock``.

    ``taken`` runs right after the guard is taken; ``let_go`` right before it is let go.
    """

    def __init__(self, world, monkeypatch, *, taken=None, let_go=None):
        self.steps, self.waiting = [], threading.Event()

        def flock(fd, operation):
            ours = _on_guard(world, fd)
            if ours and operation == fcntl.LOCK_UN:
                self.steps.append("let go")
                if let_go:
                    let_go()
            try:
                _FLOCK(fd, operation)
            except BlockingIOError:
                if ours and self.steps[-1:] != ["waits"]:
                    self.steps.append("waits")
                    self.waiting.set()
                raise
            if ours and operation & fcntl.LOCK_EX:
                self.steps.append("taken")
                if taken:
                    taken()

        monkeypatch.setattr(fcntl, "flock", flock)


def _board_free(world, board):
    """Whether a write transaction could begin on ``board`` now, without waiting for one."""
    conn = sqlite3.connect(_board_files(world.root)[board], timeout=0)
    try:
        conn.execute("BEGIN IMMEDIATE")
        conn.rollback()
        return True
    except sqlite3.OperationalError:
        return False
    finally:
        conn.close()


@pytest.mark.parametrize("by", ["another-process", "another-open"])
def test_a_real_filing_waits_while_another_holds_the_guard_and_files_once_it_is_let_go(world, monkeypatch, by):
    """A first offer, its three checks passed: its filing step waits for the guard and files nothing meanwhile."""
    watch = _GuardWatch(world, monkeypatch)
    fake, ran = _undo_fake(), {}
    check = threading.Thread(target=lambda: ran.update(receipt=_run(world, fake)))

    with _guard_held(world, by):
        check.start()
        while check.is_alive() and not watch.waiting.wait(0.05):
            pass
        # While another holds the guard, nothing is filed: the check waits at its filing step.
        assert _suggestions(world) == []
        assert check.is_alive() and watch.steps == ["waits"]
    check.join(60)

    assert not check.is_alive()
    assert (ran["receipt"]["result"], ran["receipt"]["filed"]["subject_id"]) == ("filed", _update(*PAIR))
    assert [row["board"] for row in _suggestions(world)] == ["shop"] and len(_receipts(world)) == 1
    assert watch.steps == ["waits", "taken", "let go"] and not _guard_is_held(world)


@pytest.mark.parametrize("bound", [0.2, 0, -1])
def test_a_guard_held_past_its_bound_stops_the_run_on_its_error_and_the_next_run_files(world, monkeypatch, bound):
    """The wait is bounded (zero or less: one try): the run ends on its error path, and nothing is filed."""
    monkeypatch.setattr(_muc(), "_FILING_GUARD_SECONDS", bound, raising=False)
    fake = _undo_fake()

    with _guard_held(world), pytest.raises(InitLockUnavailable):
        _run(world, fake)

    assert _suggestions(world) == []
    [stored] = _receipts(world)
    assert (stored["payload"]["result"], stored["payload"]["filed"], stored["payload"]["error"]) == (
        "nothing_filed", None, "InitLockUnavailable",
    )
    assert stored["payload"]["reason"] == "The check stopped on an unexpected error."
    assert [call[1] for call in fake.probe_calls] == [OPUS_NEW]  # the three checks ran before the filing step

    receipt = _run(world, fake)  # the guard is free again: the next run files, under the same bound

    assert (receipt["result"], receipt["filed"]["subject_id"]) == ("filed", _update(*PAIR))
    assert [row["board"] for row in _suggestions(world)] == ["shop"] and len(_receipts(world)) == 2


def _outcome(world):
    """The one receipt's result and error, and each suggestion filed as (board, subject): what the boards say."""
    [stored] = _receipts(world)
    return stored["payload"]["result"], stored["payload"]["error"], [
        (row["board"], row["recommendation_subject_id"]) for row in _suggestions(world)]


@pytest.mark.parametrize("freed_after", [119.95, 120.02], ids=["at-119.95-seconds", "at-120.02-seconds"])
def test_a_passing_anthropic_candidate_files_when_a_competing_filing_lets_go_of_the_guard_late(
        world, monkeypatch, freed_after):
    """The filing guard keeps the lock helper's own bound: a holder let go on one overlong poll never stops it."""
    assert _muc()._FILING_GUARD_SECONDS == 120.0
    fake = _undo_fake()

    holder, clock = _competing_lock(world, monkeypatch, freed_after, name="kanban/model-update-filing")
    with holder, contextlib.suppress(InitLockUnavailable):  # a stopped run is told apart by its outcome below
        _run(world, fake)

    assert clock.freed and len(clock.slept) == 1  # the guard really was waited for
    assert [call[1] for call in fake.probe_calls] == [OPUS_NEW]  # the three checks ran before the filing step
    assert _outcome(world) == ("filed", None, [("shop", _update(*PAIR))]) and not _guard_is_held(world)
    assert not list(world.root.glob(RECORD + "*"))  # no entry, no staged file, no record lock


def _a_codex_candidate_whose_list_has_no_levels(monkeypatch):
    """A passing Codex candidate whose readable list names ids only: the name rule decides, nothing is learned."""
    muc = _muc()
    _catalog(monkeypatch, {SOL, SOL_NEW}, {SOL: 272_000, SOL_NEW: 272_000})
    fake = Fake(routes=[(DEFAULT, "openai-codex", SOL, "max", "routine")],
                lists={("openai-codex", "codex"): (SOL, SOL_NEW, SOL_NEW)})
    return fake, replace(fake.seams(muc), capabilities=muc._capability_row)


@pytest.mark.parametrize("freed_after", [119.95, 120.02], ids=["at-119.95-seconds", "at-120.02-seconds"])
def test_a_passing_codex_candidate_without_level_data_files_when_a_competing_filing_lets_go_of_the_guard_late(
        world, monkeypatch, freed_after):
    """The same guard on the name-rule path, which touches no learned record: the outcome it had before this card."""
    assert _muc()._FILING_GUARD_SECONDS == 120.0
    fake, seams = _a_codex_candidate_whose_list_has_no_levels(monkeypatch)

    holder, clock = _competing_lock(world, monkeypatch, freed_after, name="kanban/model-update-filing")
    with holder, contextlib.suppress(InitLockUnavailable):  # a stopped run is told apart by its outcome below
        _command(world, seams)

    assert clock.freed and len(clock.slept) == 1  # the guard really was waited for
    assert [call[3] for call in fake.probe_calls] == ["max"]  # the name rule accepted max; the sample ran
    assert _results(_receipts(world)[-1]["payload"]) == [(SOL, SOL_NEW, "passed")]
    assert _outcome(world) == ("filed", None, [("shop", _update("openai-codex", SOL, SOL_NEW))])
    assert not _guard_is_held(world)
    assert not list(world.root.glob(RECORD + "*"))  # no entry, no staged file, no record lock


def test_a_guard_taken_within_its_bound_after_a_wait_files(world, monkeypatch):
    monkeypatch.setattr(_muc(), "_FILING_GUARD_SECONDS", 2.0, raising=False)

    holder, clock = _competing_lock(world, monkeypatch, 1.0, name="kanban/model-update-filing")
    with holder:
        receipt = _run(world, _undo_fake())

    assert clock.freed and len(clock.slept) == 1
    assert (receipt["result"], receipt["filed"]["subject_id"]) == ("filed", _update(*PAIR))
    assert [row["board"] for row in _suggestions(world)] == ["shop"] and not _guard_is_held(world)


@pytest.mark.parametrize("ends", ["committed", "an-error-after-the-insert"])
def test_the_guard_is_held_through_the_insert_and_let_go_only_after_the_commit_or_the_rollback(world, monkeypatch,
                                                                                               ends):
    seen = {}

    def let_go():  # right before the guard is let go
        seen["let go"] = ([row["recommendation_subject_id"] for row in _suggestions(world)],
                          _board_free(world, "shop"), _guard_is_held(world))

    watch = _GuardWatch(world, monkeypatch, let_go=let_go)
    real = kb.create_recommendation

    def create(conn, **kwargs):
        seen["insert"] = _guard_is_held(world)
        task_id = real(conn, **kwargs)
        if ends != "committed":
            raise sqlite3.OperationalError("disk I/O error")
        return task_id

    monkeypatch.setattr(kb, "create_recommendation", create)
    filed = [_update(*PAIR)] if ends == "committed" else []

    with contextlib.nullcontext() if filed else pytest.raises(sqlite3.OperationalError):
        _run(world, _undo_fake())

    assert seen["insert"] is True  # the guard is held at the insert
    # The board's write transaction committed or rolled back, and the board is free, before the guard is let go.
    assert seen["let go"] == (filed, True, True)
    assert watch.steps == ["taken", "let go"] and not _guard_is_held(world)
    assert [row["recommendation_subject_id"] for row in _suggestions(world)] == filed
    [stored] = _receipts(world)
    assert stored["payload"]["error"] == (None if filed else "OperationalError")


def test_a_practice_filing_takes_no_guard_and_files_while_another_holds_it(world, monkeypatch):
    monkeypatch.setattr(_muc(), "_FILING_GUARD_SECONDS", 0.2, raising=False)
    watch = _GuardWatch(world, monkeypatch)
    fake = Fake(routes=[(PLANNER, "anthropic", OPUS, "max", "routine")], lists={("anthropic", "gateway"): [OPUS]})

    with _guard_held(world):
        receipt = _run(world, fake, practice_role=PLANNER)

    assert (receipt["result"], receipt["practice"], receipt["error"]) == ("filed", True, None)
    assert [row["recommendation_subject_id"] for row in _suggestions(world)] == [_update("anthropic", OPUS, OPUS)]
    assert watch.steps == []


@pytest.mark.parametrize("meanwhile", ["nothing", "this-cards-other-run-filed"])
def test_a_first_offer_reads_its_holds_again_under_the_guard_in_its_board_write_after_its_budget(world, monkeypatch,
                                                                                                meanwhile):
    """Review round 4: no Undo, and still a second read of the holds, under the guard and in the board write.

    The card's budget is checked first in that write: when another run of this card filed, it answers, and the
    holds are not read again.
    """
    muc, order = _muc(), []
    _GuardWatch(world, monkeypatch, taken=lambda: order.append("guard taken"),
                let_go=lambda: order.append("guard let go"))
    real_txn, real_held_now, real_create = kb.write_txn, muc._held_now, kb.create_recommendation

    @contextlib.contextmanager
    def write_txn(conn, **kwargs):
        order.append("board write begins")
        with real_txn(conn, **kwargs):
            yield
        order.append("board write ends")

    owner_env = dict(os.environ)

    def land():  # another run of this planning card files its one suggestion while the sample check waits
        if meanwhile != "nothing":
            with _as(owner_env), kb.connect_closing(board="shop") as conn:
                real_create(
                    conn, project_id=world.shop, target_profile=PLANNER, recommendation_kind="provider_model_policy",
                    recommendation_subject_id=_update(*PAIR),
                    recommendation_label="A newer version of an AI model is ready for part of your team.",
                    recommendation_rationale="Another run of this card filed this.",
                    recommendation_evidence=_PAST_EVIDENCE, provenance_authority=f"hermes-profile:{PLANNER}",
                    provenance_ref=f"kanban-task:{world.card}",
                )
        order.clear()  # the filing step's own steps follow

    monkeypatch.setattr(kb, "write_txn", write_txn)
    monkeypatch.setattr(muc, "_held_now", lambda *args: order.append("holds read again") or real_held_now(*args))
    monkeypatch.setattr(kb, "create_recommendation", lambda *args, **kwargs: order.append("insert") or real_create(
        *args, **kwargs))
    fake = _InFlight(routes=[(PLANNER, "anthropic", OPUS, "max", "routine")],
                     lists={("anthropic", "gateway"): [OPUS, OPUS_NEW]}, meanwhile=land)

    receipt = _run(world, fake)

    assert [row["board"] for row in _suggestions(world)] == ["shop"]
    if meanwhile == "nothing":
        assert (receipt["result"], receipt["filed"]["subject_id"], _held(receipt)) == (
            "filed", _update(*PAIR), [(OPUS_NEW, "passed")])
        filing = order[:order.index("guard let go") + 1]  # the insert's own write nests in the filing's
        assert filing[:4] == ["guard taken", "board write begins", "holds read again", "insert"]
        assert filing[-2:] == ["board write ends", "guard let go"]
        assert filing.count("board write begins") == filing.count("board write ends")
        return
    assert (receipt["result"], receipt["filed"], _held(receipt)) == ("nothing_filed", None,
                                                                     [(OPUS_NEW, "budget_spent")])
    assert order[:4] == ["guard taken", "board write begins", "board write ends", "guard let go"]
    assert "holds read again" not in order and "insert" not in order


def _its_open_raises(world, monkeypatch):
    real = Path.open

    def open_(path, *args, **kwargs):
        if path.name == Path(GUARD).name:
            raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(path))
        return real(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", open_)


def _its_lock_call_fails(world, monkeypatch):
    def flock(fd, operation):
        if _on_guard(world, fd):
            raise OSError(errno.ENOLCK, os.strerror(errno.ENOLCK))
        return _FLOCK(fd, operation)

    monkeypatch.setattr(fcntl, "flock", flock)


_UNUSABLE_GUARD = {
    # case: (what stands in the guard's way at the filing step, the error the run stops on)
    "a-directory-in-its-place": (lambda world, monkeypatch: _guard(world).mkdir(), "IsADirectoryError"),
    "its-open-raises": (_its_open_raises, "PermissionError"),
    "its-lock-call-fails-after-the-open": (_its_lock_call_fails, "InitLockUnavailable"),
}


@pytest.mark.parametrize("case", list(_UNUSABLE_GUARD))
def test_a_guard_that_cannot_be_opened_or_locked_stops_the_run_and_files_nothing(world, monkeypatch, case):
    """Fail closed: the filing step raises, the run ends on its error path, and the next run files."""
    monkeypatch.setattr(_muc(), "_FILING_GUARD_SECONDS", 0.2, raising=False)
    block, error = _UNUSABLE_GUARD[case]
    fake = _undo_fake()

    with monkeypatch.context() as patch:
        block(world, patch)
        with pytest.raises(Exception) as raised:
            _run(world, fake)

    assert type(raised.value).__name__ == error
    assert _suggestions(world) == []
    [stored] = _receipts(world)
    assert (stored["payload"]["result"], stored["payload"]["filed"], stored["payload"]["error"]) == (
        "nothing_filed", None, error,
    )
    if _guard(world).is_dir():
        _guard(world).rmdir()

    receipt = _run(world, fake)

    assert receipt["result"] == "filed" and [row["board"] for row in _suggestions(world)] == ["shop"]


def test_a_guard_file_left_with_bytes_in_it_is_only_locked_never_read_or_rewritten(world):
    """A lock file an earlier run or version left, multibyte text and a NUL in it: the filing goes on."""
    _guard(world).write_bytes("left by an earlier version: ünïcödé, \x00, end\n".encode())
    before = _guard(world).read_bytes()

    receipt = _run(world, _undo_fake())

    assert receipt["result"] == "filed" and [row["board"] for row in _suggestions(world)] == ["shop"]
    assert _guard(world).read_bytes() == before


def test_a_missing_guard_directory_is_made_again_and_the_real_filing_goes_on(fence_home, monkeypatch):
    """Only the default board: the directory beside it that holds the guard is gone at the filing step."""
    for var in ("HERMES_KANBAN_TASK", "HERMES_KANBAN_RUN_ID", "HERMES_PROFILE", fallback_config.FALLBACKS_DISABLED_ENV):
        monkeypatch.delenv(var, raising=False)
    root = fence_home
    kb.init_db()
    with projects_db.connect_closing(root / "projects.db") as conn:
        shop = projects_db.create_project(conn, name="Shop", board_slug=kb.DEFAULT_BOARD)
    (root / "profiles" / PLANNER).mkdir(parents=True, exist_ok=True)
    with kb.connect_closing(board=kb.DEFAULT_BOARD) as conn:
        card = kb.create_task(conn, title="Monthly model check", assignee=PLANNER, project_id=shop)
        task = kb.claim_task(conn, card)
    (root / "workspace").mkdir()
    world = World(root=root, card=card, run_id=task.current_run_id, shop=shop, garden="",
                  env=_dispatcher_env(task, root / "workspace", board=kb.DEFAULT_BOARD))
    assert world.env["HERMES_KANBAN_DB"] == str(root / "kanban.db")
    fake = _InFlight(routes=[(PLANNER, "anthropic", OPUS, "max", "routine")],
                     lists={("anthropic", "gateway"): [OPUS, OPUS_NEW]},
                     meanwhile=lambda: shutil.rmtree(root / "kanban"))

    receipt = _run(world, fake)

    assert (receipt["result"], receipt["filed"]["board"]) == ("filed", kb.DEFAULT_BOARD)
    assert [row["board"] for row in _suggestions(world)] == ["default"]
    assert _guard(world).is_file() and _guard(world).read_bytes() == b""


# ---------------------------------------------------------------------------
# A check that spans midnight UTC: each filing decides on its own month
# ---------------------------------------------------------------------------
#
# The last review's month-boundary finding: a real check read its holds again
# at the filing step, under the guard, but with the UTC month it started in,
# and saved that month in its subject; a check paused across midnight filed
# December's offer after the owner chose Later on January's. A filing now
# reads its own moment once, under the guard, and decides its holds and its
# subject on that moment's UTC month; a Later of a later month holds a
# backdated filing too.

_BEFORE = datetime(2026, 12, 31, 23, 59, 59, tzinfo=timezone.utc)  # the last second of December, UTC
_AFTER = datetime(2027, 1, 1, tzinfo=timezone.utc)  # the first second of January, UTC
_RESUMED = datetime(2027, 1, 1, 0, 0, 1, tzinfo=timezone.utc)
_UTC_MONTH = {_BEFORE: "2026-12", _AFTER: "2027-01", _RESUMED: "2027-01"}


class _Clock(Fake):
    """An undo fake whose clock gives ``moments`` one per read, in turn: the run's start, then its filing step.

    Each read notes whether the filing guard is held then. A moment that is an error is raised, and a read
    past the last moment fails the run.
    """

    def __init__(self, world, *moments):
        super().__init__(routes=[(PLANNER, "anthropic", OPUS, "max", "routine")],
                         lists={("anthropic", "gateway"): [OPUS, OPUS_NEW]})
        self.world, self.moments, self.guarded = world, list(moments), []

    def seams(self, muc):
        def now():
            self.guarded.append(_guard_is_held(self.world))
            moment = self.moments.pop(0)
            if isinstance(moment, Exception):
                raise moment
            return moment

        return replace(super().seams(muc), now=now)


def _rechecks(monkeypatch):
    """Each real filing's second read of its holds, as (its Project's board, the month it is decided on)."""
    muc, seen = _muc(), []
    real = muc._held_now
    monkeypatch.setattr(muc, "_held_now", lambda *args: seen.append((args[0].project_board, args[2])) or real(*args))
    return seen


def _paused_after_its_first_history_read(monkeypatch, meanwhile):
    """The next run's first read of every board's history returns only once ``meanwhile`` has run."""
    muc, waiting = _muc(), [meanwhile]
    real = muc._past_suggestions

    def read(receipt, card):
        past = real(receipt, card)
        if waiting:
            waiting.pop()()
        return past

    monkeypatch.setattr(muc, "_past_suggestions", read)


def _after_the_undo(world, undone):
    """(Suggestions filed after the Undo, those of them still waiting for the owner), counted straight off disk."""
    rows = [row for row in _suggestions(world) if row["id"] != undone]
    return len(rows), sum(row["recommendation_decision"] == "pending" for row in rows)


_MIDNIGHT = {
    # order: (the Project whose check is paused after its first history read, its clock: start, filing step;
    #         the Project whose check files meanwhile, its clock; whether the paused check then files)
    "before-then-after": ("garden", (_BEFORE, _AFTER), "shop", (_BEFORE, _BEFORE), True),
    "after-then-before": ("shop", (_BEFORE, _BEFORE), "garden", (_AFTER, _AFTER), False),
    # The reviewer's reproduction: the paused check resumes after midnight, behind January's Later.
    "the-reviewers-reproduction": ("shop", (_BEFORE, _RESUMED), "garden", (_AFTER, _AFTER), False),
}


@pytest.mark.parametrize("order", list(_MIDNIGHT))
def test_two_projects_filing_across_midnight_utc_each_decide_and_save_on_their_own_filing_month(world, monkeypatch,
                                                                                               order):
    """The last review's month-boundary finding: Later holds what its own month holds, whatever the filing order.

    A November offer was accepted and undone in full. One Project's real check is paused after its first history
    read; meanwhile the other Project's check files the pair and the owner chooses Later on it. Each filing reads
    its own moment once, under the guard, and decides its holds and saves its subject on that moment's UTC month.
    A January filing after December's Later is the new month's offer; a filing behind January's Later, resumed
    after midnight or backdated before it, is held and asks the owner nothing.
    """
    paused_on, paused_at, first_on, first_at, files = _MIDNIGHT[order]
    undone = _undone(world)  # November's offer on Shop, accepted and undone in full
    record = _undo_record((PAIR, "rolled_back", undone))
    assert len(_receipts_of(world, "shop", undone)) == 1  # its native rollback receipt
    cards = {"shop": world, "garden": _another_card(world, project=world.garden)}
    paused, first = cards[paused_on], cards[first_on]
    paused_clock, first_clock = _Clock(world, *paused_at), _Clock(world, *first_at)
    boards = _board_files(world.root)
    before = _count(boards)
    rechecks = _rechecks(monkeypatch)
    owner_env = dict(os.environ)
    meanwhile = {}

    def file_first_and_choose_later():
        meanwhile["receipt"] = filed = _run(first, first_clock)
        with _as(owner_env):  # the owner chooses as the owner, never as this worker
            _decide_on_screen(first_on, filed["filed"]["task_id"], "deferred")
        meanwhile["rows"] = [row for row in _suggestions(world) if row["id"] == filed["filed"]["task_id"]]
        meanwhile["counts"] = _after_the_undo(world, undone)

    _paused_after_its_first_history_read(monkeypatch, file_first_and_choose_later)

    receipt = _run(paused, paused_clock)

    first_receipt, [chosen] = meanwhile["receipt"], meanwhile["rows"]
    # The reviewer's counts: new decisions after the one proved Undo, and those of them still waiting.
    assert (meanwhile["counts"], _after_the_undo(world, undone)) == ((1, 0), (2, 1) if files else (1, 0))
    if files:  # December's Later held December; January is the new month's offer
        assert (receipt["result"], _held(receipt)) == ("filed", [(OPUS_NEW, "passed")])
        assert (receipt["filed"]["board"], receipt["filed"]["subject_id"]) == (
            paused_on, _update(*PAIR, _UTC_MONTH[paused_at[1]]))
    else:  # January's Later holds it, resumed after midnight or backdated before it: no second prompt
        assert (receipt["result"], receipt["filed"], _held(receipt)) == (
            "nothing_filed", None, [(OPUS_NEW, "deferred_this_month")])
    # Each filing decided its holds again, and saved its subject, on its own filing moment's UTC month; that
    # moment also stamps its row.
    assert rechecks == [(first_on, _UTC_MONTH[first_at[1]]), (paused_on, _UTC_MONTH[paused_at[1]])]
    assert (first_receipt["result"], first_receipt["filed"]["board"], first_receipt["filed"]["subject_id"]) == (
        "filed", first_on, _update(*PAIR, _UTC_MONTH[first_at[1]]))
    stamps = {row["id"]: (row["recommendation_decision"], row["provenance_observed_at"]) for row in _suggestions(world)}
    assert stamps[chosen["id"]] == ("deferred", int(first_at[1].timestamp()))
    if files:
        assert stamps[receipt["filed"]["task_id"]] == ("pending", int(paused_at[1].timestamp()))
    # Neither Project blocks, overwrites or re-offers the other's update: each card's budget is its own, the
    # first offer stays as the owner left it, and no subject is filed twice.
    assert first_receipt["budget"]["filed_before"] == receipt["budget"]["filed_before"] == []
    assert [row for row in _suggestions(world) if row["id"] == chosen["id"]] == [chosen]
    assert sorted((row["board"], row["recommendation_subject_id"]) for row in _suggestions(world)) == sorted(
        [("shop", _update(*PAIR)), (first_on, _update(*PAIR, _UTC_MONTH[first_at[1]]))]
        + ([(paused_on, _update(*PAIR, _UTC_MONTH[paused_at[1]]))] if files else []))
    # Each check read its clock twice: at its start, outside the guard, and at its filing step, under it.
    assert (first_clock.guarded, first_clock.moments) == (paused_clock.guarded, paused_clock.moments) == (
        [False, True], [])
    assert [call[1] for call in first_clock.probe_calls] == [call[1] for call in paused_clock.probe_calls] == [
        OPUS_NEW]
    # Both ran in their pinned worker envs and read every board; the counts off disk agree with their receipts.
    for card, its_receipt in ((first, first_receipt), (paused, receipt)):
        assert (card.after["env"]["HERMES_KANBAN_BOARD"], card.after["env"]["HERMES_KANBAN_TASK"]) == (
            "planning", card.card)
        assert sorted(its_receipt["boards_read"]) == sorted(boards)
        assert [stored["payload"]["filed"] for stored in _receipts(card)] == [its_receipt["filed"]]
    after = _count(boards)
    filed = [its_receipt["filed"]["board"] for its_receipt in (first_receipt, receipt) if its_receipt["filed"]]
    assert {board: (after[board][0] - before[board][0], after[board][1] - before[board][1]) for board in boards} == {
        board: (filed.count(board), 2 if board == "planning" else 0) for board in boards}
    # The Undo's record and its receipt are untouched, and the guard is free.
    assert model_policy._model_updates_path().read_bytes() == record
    assert len(_receipts_of(world, "shop", undone)) == 1
    assert not _guard_is_held(world)


def test_a_filing_moment_that_cannot_be_read_stops_the_run_under_the_guard_and_files_nothing(world, monkeypatch):
    """The filing moment is read once, under the guard and before the holds are read again.

    A clock that raises there stops the run on its error: the board write rolls back and the guard is let go.
    """
    undone = _undone(world)
    _undo_record((PAIR, "rolled_back", undone))
    rechecks = _rechecks(monkeypatch)
    clock = _Clock(world, _BEFORE, OSError("the clock cannot be read"))

    with pytest.raises(OSError):
        _run(world, clock)

    assert [row["id"] for row in _suggestions(world)] == [undone]
    [stored] = _receipts(world)
    assert (stored["payload"]["result"], stored["payload"]["filed"], stored["payload"]["error"]) == (
        "nothing_filed", None, "OSError",
    )
    assert stored["payload"]["reason"] == "The check stopped on an unexpected error."
    assert (clock.guarded, clock.moments, rechecks) == ([False, True], [], [])
    assert [call[1] for call in clock.probe_calls] == [OPUS_NEW]
    assert not _guard_is_held(world)


def test_a_practice_run_across_midnight_keeps_the_month_it_started_in_and_takes_no_guard(world, monkeypatch):
    """Practice is unchanged: no guard and no second read of its holds, and its subject keeps its start month.

    Its one filing moment is read in its board write, and only stamps the row.
    """
    rechecks = _rechecks(monkeypatch)
    clock = _Clock(world, _BEFORE, _AFTER)

    receipt = _run(world, clock, practice_role=PLANNER)

    assert (receipt["result"], receipt["filed"]["subject_id"]) == (
        "filed", _update("anthropic", OPUS, OPUS, "2026-12"))
    [row] = _suggestions(world)
    assert row["provenance_observed_at"] == int(_AFTER.timestamp())
    assert (clock.guarded, clock.moments, rechecks) == ([False, False], [], [])


_NO_LATER_MONTH = {
    # case: the month a deferred row's subject carries, which is no well-formed UTC month after December's
    "empty": "",
    "missing": None,  # a four-part subject: no month at all
    "zero": "0000-00",
    "negative": "-2027-01",
    "out-of-range": "2027-13",
    "multibyte": "２０２７-０１",
    "nul": "2027-01\x00",
}


@pytest.mark.parametrize("case", [*_NO_LATER_MONTH, "a-later-month-as-the-previous-version-stored-it"])
def test_only_a_well_formed_later_utc_month_holds_an_earlier_filing(world, case):
    """A stored month is text in a subject: only a well-formed UTC month after the run's own one holds it.

    The deferred row is filed and decided as the previous version did. A look-alike of a later month is no month,
    and holds nothing, as before: the December check files.
    """
    month = _NO_LATER_MONTH.get(case, "2027-01")
    subject = "model-update:" + ":".join(PAIR) if month is None else _update(*PAIR, month)
    _past_suggestion(world, "garden", subject, "deferred", project=world.garden)
    assert [row["recommendation_subject_id"] for row in _suggestions(world)] == [subject]  # stored as given
    later = case not in _NO_LATER_MONTH
    clock = _Clock(world, *([_BEFORE] if later else [_BEFORE, _BEFORE]))

    receipt = _run(world, clock)

    if later:  # held at the first read, on the month the run started in
        assert (receipt["result"], _held(receipt)) == ("nothing_filed", [(OPUS_NEW, "deferred_this_month")])
        assert clock.probe_calls == []
    else:
        assert (receipt["result"], receipt["filed"]["subject_id"]) == ("filed", _update(*PAIR, "2026-12"))
    assert clock.moments == []


# ---------------------------------------------------------------------------
# The learned effort record: the agreed levels are written once, under the filing guard,
# before the suggestion is offered. Everything here is offline: placeholder bearers,
# fake list answers and a temporary Hermes root.
# ---------------------------------------------------------------------------

RECORD = "model_efforts.json"
VOCABULARY = ("none", "low", "medium", "high", "xhigh", "max")
WRITE_FAILED = "The learned effort record could not be saved."


def _learned(world):
    """The record's parsed JSON read from the root file built by hand, or None while no file exists."""
    path = world.root / RECORD
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _entry(efforts, refused, when):
    """The entry the check writes for one agreed set: no thinking proof, the account list as its source."""
    return {"efforts": list(efforts), "refused": list(refused),
            "thinking": {"adaptive": None, "manual": None, "disable": None},
            "source": "account_list", "observed_at": int(when.timestamp())}


def _one_codex_run(world, monkeypatch, *, effort="max", rows=None, **kwargs):
    """One predecessor, one account, and a destination the account lists with ``rows`` (all levels by default)."""
    x = _bearer("acct-placeholder-x")
    rows = [_row(SOL_NEW, *ALL_LEVELS)] if rows is None else rows
    return _codex_run(world, monkeypatch, routes=[(DEFAULT, "openai-codex", SOL, effort, "routine")],
                      accounts={DEFAULT: x}, catalogs={x: [_row(SOL), *rows]}, **kwargs)


def test_agreed_exact_effort_the_capability_row_omits_is_proved_written_and_offered(world, monkeypatch):
    """The lists' agreed set is the new version's effort evidence, so max passes where the row's own set omits it."""
    receipt, fake, timeline = _one_codex_run(
        world, monkeypatch, rows=[_row(SOL_NEW, *ALL_LEVELS), _row(SOL_NEW, *reversed(ALL_LEVELS))],
        capabilities={SOL_NEW: (True, 200_000, frozenset(LOW_TO_HIGH))})

    assert _results(receipt) == [(SOL, SOL_NEW, "passed")]
    assert receipt["result"] == "filed" and len(_suggestions(world)) == 1
    assert [call[3] for call in fake.probe_calls] == ["max"]
    assert _learned(world) == {"schema_version": 1, "models": {
        "openai-codex:" + SOL_NEW: _entry(ALL_LEVELS, ("none",), fake.when)}}


def test_a_new_version_can_use_an_agreed_positive_effort_its_name_rule_omits(world, monkeypatch):
    from agent.reasoning_effort import codex_supported_efforts

    assert "max" not in codex_supported_efforts(SOL_NEWER)  # the name rule of this version stops at xhigh
    _catalog(monkeypatch, {SOL, SOL_NEWER}, {SOL: 272_000, SOL_NEWER: 272_000})
    x = _bearer("acct-placeholder-x")

    receipt, fake, timeline = _codex_run(
        world, monkeypatch, routes=[(DEFAULT, "openai-codex", SOL, "max", "routine")], accounts={DEFAULT: x},
        catalogs={x: [_row(SOL), _row(SOL_NEWER, *ALL_LEVELS)]}, capability_row=_muc()._capability_row)

    assert _results(receipt) == [(SOL, SOL_NEWER, "passed")]
    assert [call[3] for call in fake.probe_calls] == ["max"]
    assert _learned(world)["models"] == {"openai-codex:" + SOL_NEWER: _entry(ALL_LEVELS, ("none",), fake.when)}


def test_the_entry_lands_in_the_shared_root_under_the_dispatchers_env_and_the_offer_in_the_project_board(
        world, monkeypatch):
    """The worker's HERMES_HOME is a profile home: the record still goes to the root, beside the shared boards."""
    root, profile = world.root, world.root / "profiles" / PLANNER
    assert world.env["HERMES_HOME"] == str(profile) and world.env["HERMES_KANBAN_BOARD"] == "planning"
    assert world.env["HERMES_KANBAN_TASK"] == world.card
    assert world.env["HERMES_KANBAN_DB"] == str(root / "kanban" / "boards" / "planning" / "kanban.db")

    receipt, fake, timeline = _one_codex_run(world, monkeypatch)

    assert receipt["result"] == "filed" and receipt["filed"]["board"] == "shop"
    expected = root / "model_efforts.json"  # by hand: the root beside the boards, never HERMES_HOME
    assert json.loads(expected.read_text(encoding="utf-8")) == {"schema_version": 1, "models": {
        "openai-codex:gpt-6.2-sol": _entry(("low", "medium", "high", "xhigh", "max"), ("none",), fake.when)}}
    assert sorted(path.relative_to(root).as_posix() for path in root.rglob("model_efforts.json*")) == [
        "model_efforts.json", "model_efforts.json.init.lock"]
    assert not list(profile.glob("model_efforts.json*"))
    assert not (Path.home() / ".hermes" / "model_efforts.json").exists()
    subject = _update("openai-codex", SOL, SOL_NEW)
    count = "SELECT COUNT(*) AS n FROM tasks WHERE task_kind = 'recommendation' AND recommendation_subject_id = ?"
    assert _rows(_board_files(root)["shop"], count, (subject,))[0]["n"] == 1
    assert _rows(_board_files(root)["planning"], count, (subject,))[0]["n"] == 0
    # The reader, under the worker's own env, finds the very file the check wrote and the entry in it.
    from agent import model_effort_record

    with _as(world.env):
        assert model_effort_record.record_path() == expected
        assert model_effort_record.record_path().resolve() == expected.resolve()
        entry = model_effort_record.lookup("openai-codex", SOL_NEW)
    assert (entry.efforts, entry.refused) == (("low", "medium", "high", "xhigh", "max"), ("none",))


# ---------------------------------------------------------------------------
# The write's faults. Each one stops the run with the fixed reason, offers nothing and leaves the prior
# record as it was. The first candidate passes every check; a second one would too, were the first offered.
# ---------------------------------------------------------------------------

_NO_THINKING = {"adaptive": None, "manual": None, "disable": None}
EARLIER = {"schema_version": 1, "models": {"openai-codex:gpt-5.6-sol": {
    "efforts": ["low", "high"], "refused": ["max"], "thinking": _NO_THINKING, "source": "probe",
    "observed_at": 1_700_000_000}}}


def _bytes(value):
    return value if isinstance(value, bytes) else json.dumps(value).encode("utf-8")


def _stopped_run(world, monkeypatch):
    x = _bearer("acct-placeholder-x")
    return _codex_run(world, monkeypatch, routes=[(DEFAULT, "openai-codex", SOL, "high", "routine")],
                      accounts={DEFAULT: x},
                      catalogs={x: [_row(SOL), _row(SOL_NEWER, *ALL_LEVELS), _row(SOL_NEW, *ALL_LEVELS)]})


def _stopped_for_the_write(world, receipt, fake, before, *, lock=True, names=None):
    """The fixed reason, a stopped run, nothing offered, the former record as it was and no staged file."""
    assert receipt["reason"] == WRITE_FAILED
    assert (receipt["result"], receipt["filed"]) == ("nothing_filed", None)
    assert _results(receipt) == [(SOL, SOL_NEWER, "effort_record_unsaved")]
    assert len(fake.probe_calls) == 1 and _suggestions(world) == []
    path = world.root / RECORD
    if names is None:
        assert (path.read_bytes() if path.is_file() else None) == before
        names = ([RECORD] if before is not None else []) + ([RECORD + ".init.lock"] if lock else [])
    assert sorted(found.name for found in world.root.glob(RECORD + "*")) == sorted(names)


BAD_RECORDS = {
    "empty": b"",
    "malformed": b'{"schema_version": 1, "models": {',
    "a-raw-nul-byte": b'{"schema_version": 1, "models": {}}\x00',
    "invalid-utf8": b'{"schema_version": 1, "models": {}, "note": "\xff\xfe"}',
    "a-list": b"[]",
    "a-string": b'"model_efforts"',
    "null": b"null",
    "models-a-list": b'{"schema_version": 1, "models": []}',
    "models-null": b'{"schema_version": 1, "models": null}',
    "models-missing": b'{"schema_version": 1}',
    "version-missing": b'{"models": {}}',
    "version-a-string": b'{"schema_version": "1", "models": {}}',
    "version-a-bool": b'{"schema_version": true, "models": {}}',
    "version-a-float": b'{"schema_version": 1.0, "models": {}}',
    "version-two": b'{"schema_version": 2, "models": {}}',
    "version-zero": b'{"schema_version": 0, "models": {}}',
    "version-negative": b'{"schema_version": -1, "models": {}}',
    "only-white-space": b" \n\t\r\n",
    "a-byte-order-mark": b'\xef\xbb\xbf{"schema_version": 1, "models": {}}',
    "a-raw-nul-byte-inside-a-string": b'{"schema_version": 1, "models": {}, "note": "a\x00b"}',
    "data-after-the-object": b'{"schema_version": 1, "models": {}} {}',
    "version-listed-twice-the-last-counts": b'{"schema_version": 1, "models": {}, "schema_version": 2}',
}


@pytest.mark.parametrize("text", list(BAD_RECORDS.values()), ids=list(BAD_RECORDS))
def test_a_record_that_is_not_a_readable_version_one_record_is_kept_and_nothing_is_offered(world, monkeypatch, text):
    (world.root / RECORD).write_bytes(text)

    receipt, fake, timeline = _stopped_run(world, monkeypatch)

    _stopped_for_the_write(world, receipt, fake, text)


def _with_token(token, place):
    """EARLIER, an otherwise eligible version 1 record, with ``token`` (bare, so not JSON) as one value of it."""
    record = json.loads(json.dumps(EARLIER))
    entry = record["models"]["openai-codex:gpt-5.6-sol"]
    if place == "a-member-of-an-entry":
        entry["weight"] = "TOKEN"
    elif place == "an-array-of-an-entry":
        entry["history"] = [1, ["TOKEN", 2]]
    elif place == "outside-models-after":
        record["note"] = "TOKEN"
    else:
        record = {"note": ["TOKEN"], **record}
    return json.dumps(record).replace('"TOKEN"', token).encode("utf-8")


@pytest.mark.parametrize("place", ["a-member-of-an-entry", "an-array-of-an-entry", "outside-models-after",
                                   "outside-models-before"])
@pytest.mark.parametrize("token", ["NaN", "Infinity", "-Infinity"])
def test_a_record_holding_a_non_json_number_token_anywhere_is_kept_and_nothing_is_offered(world, monkeypatch, token,
                                                                                          place):
    text = _with_token(token, place)
    assert token.encode() in text
    (world.root / RECORD).write_bytes(text)

    receipt, fake, timeline = _stopped_run(world, monkeypatch)

    _stopped_for_the_write(world, receipt, fake, text)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")], ids=["nan", "infinity", "minus-infinity"])
def test_an_entry_that_would_hold_a_non_json_number_is_not_written_and_the_run_stops(world, monkeypatch, value):
    muc = _muc()
    real = muc._learned_entry
    (world.root / RECORD).write_bytes(_bytes(EARLIER))
    monkeypatch.setattr(muc, "_learned_entry", lambda projection, moment: {**real(projection, moment), "weight": value})

    receipt, fake, timeline = _stopped_run(world, monkeypatch)

    _stopped_for_the_write(world, receipt, fake, _bytes(EARLIER))


@pytest.mark.parametrize("fault", ["resolve", "record-path"])
def test_a_record_path_that_cannot_be_resolved_stops_the_run_with_no_lock_and_no_file(world, monkeypatch, fault):
    from agent import model_effort_record

    class Unresolvable:
        def resolve(self):
            raise OSError(errno.ELOOP, "too many levels of symbolic links")

    def broken():
        if fault == "record-path":
            raise RuntimeError("no root home can be resolved")
        return Unresolvable()

    monkeypatch.setattr(model_effort_record, "record_path", broken)

    receipt, fake, timeline = _stopped_run(world, monkeypatch)

    _stopped_for_the_write(world, receipt, fake, None, lock=False)


def test_a_lock_that_cannot_be_opened_stops_the_run_and_leaves_the_record(world, monkeypatch):
    (world.root / RECORD).write_bytes(_bytes(EARLIER))
    (world.root / (RECORD + ".init.lock")).mkdir()

    receipt, fake, timeline = _stopped_run(world, monkeypatch)

    _stopped_for_the_write(world, receipt, fake, _bytes(EARLIER))


def test_a_lock_held_past_the_deadline_stops_the_run_and_leaves_the_record(world, monkeypatch):
    monkeypatch.setattr(_muc(), "_FILING_GUARD_SECONDS", 0.05)
    (world.root / RECORD).write_bytes(_bytes(EARLIER))

    with (world.root / (RECORD + ".init.lock")).open("a+b") as holder:
        fcntl.flock(holder.fileno(), fcntl.LOCK_EX)
        receipt, fake, timeline = _stopped_run(world, monkeypatch)

    _stopped_for_the_write(world, receipt, fake, _bytes(EARLIER))


class _FakeTime:
    """``time`` as the lock helper and the check's own deadline see it: a fake clock that only ``sleep`` moves.

    The first sleep is one overlong poll: it moves the clock to ``freed_after`` seconds past the start and runs
    ``let_go``, which frees the competing lock. ``tick`` is what each reading of the clock adds to it.
    """

    def __init__(self, freed_after=0.0, let_go=None, tick=0.0):
        self.now = self.start = 1000.0
        self.freed_after, self.let_go, self.tick = freed_after, let_go, tick
        self.freed, self.slept = False, []

    def __getattr__(self, name):
        return getattr(time, name)

    def monotonic(self):
        self.now += self.tick
        return self.now

    def sleep(self, seconds):
        self.slept.append(seconds)
        self.now += seconds
        if self.let_go is not None and not self.freed:
            self.now = max(self.now, self.start + self.freed_after)
            self.freed = True
            self.let_go()


def _fake_time(monkeypatch, **kwargs):
    """One fake clock for the lock helper and for the check's own reading of the clock."""
    clock = _FakeTime(**kwargs)
    monkeypatch.setattr("hermes_cli.sqlite_util.time", clock)
    monkeypatch.setattr(_muc(), "time", clock)
    return clock


def _competing_lock(world, monkeypatch, freed_after, name=RECORD):
    """The competing holder of ``name``'s lock, taken now; the fake clock frees it on its first sleep."""
    holder = (world.root / (name + ".init.lock")).open("a+b")
    _FLOCK(holder.fileno(), fcntl.LOCK_EX)
    clock = _fake_time(monkeypatch, freed_after=freed_after, let_go=lambda: _FLOCK(holder.fileno(), fcntl.LOCK_UN))
    return holder, clock


def _watch_the_record(scoped, touches):
    """Note in ``touches`` each read of the record and each file staged beside it."""
    muc = _muc()
    read_bytes, mkstemp = Path.read_bytes, muc.tempfile.mkstemp

    def reading(self):
        if self.name == RECORD:
            touches.append("read")
        return read_bytes(self)

    def staging(**kwargs):
        touches.append("staged")
        return mkstemp(**kwargs)

    scoped.setattr(Path, "read_bytes", reading)
    scoped.setattr(muc, "tempfile", SimpleNamespace(mkstemp=staging))


@pytest.mark.parametrize("freed_after", [2.02, 2.0], ids=["after-the-deadline", "at-the-deadline"])
def test_a_lock_taken_only_after_the_deadline_is_let_go_and_stops_the_run_with_the_record_kept(
        world, monkeypatch, freed_after):
    """The competitor lets go on one overlong poll; the helper's next try then takes the lock, but late."""
    monkeypatch.setattr(_muc(), "_FILING_GUARD_SECONDS", 2.0)
    before = _bytes(EARLIER)
    (world.root / RECORD).write_bytes(before)

    holder, clock = _competing_lock(world, monkeypatch, freed_after)
    touches = []
    with monkeypatch.context() as scoped, holder:  # only the run is watched, not the asserts below
        _watch_the_record(scoped, touches)
        receipt, fake, timeline = _stopped_run(world, monkeypatch)

    _stopped_for_the_write(world, receipt, fake, before)
    assert clock.freed and len(clock.slept) == 1
    assert not _lock_is_held(world.root / (RECORD + ".init.lock"))
    assert touches == []  # the late lock is refused before the record is read and before anything is staged


def test_a_lock_taken_within_the_deadline_after_a_wait_writes_the_record_and_files(world, monkeypatch):
    monkeypatch.setattr(_muc(), "_FILING_GUARD_SECONDS", 2.0)
    (world.root / RECORD).write_bytes(_bytes(EARLIER))

    holder, clock = _competing_lock(world, monkeypatch, 1.0)
    touches = []
    with monkeypatch.context() as scoped, holder:
        _watch_the_record(scoped, touches)
        receipt, fake, timeline = _stopped_run(world, monkeypatch)

    assert touches == ["read", "staged"]  # the same watch sees the read and the staging when the lock is in time
    assert clock.freed and len(clock.slept) == 1
    assert receipt["result"] == "filed" and len(_suggestions(world)) == 1
    expected = json.loads(json.dumps(EARLIER))
    expected["models"]["openai-codex:" + SOL_NEWER] = _entry(ALL_LEVELS, ("none",), fake.when)
    assert _learned(world) == expected
    assert not _lock_is_held(world.root / (RECORD + ".init.lock"))


@pytest.mark.parametrize("bound", [0, -1])
def test_a_lock_bound_of_zero_or_less_is_one_try_so_a_free_lock_is_taken_and_the_record_written(
        world, monkeypatch, bound):
    monkeypatch.setattr(_muc(), "_FILING_GUARD_SECONDS", bound)
    clock = _fake_time(monkeypatch, tick=0.01)  # every reading of the clock is later than the one before

    receipt, fake, timeline = _stopped_run(world, monkeypatch)

    assert receipt["result"] == "filed" and len(_suggestions(world)) == 1 and clock.slept == []
    assert _learned(world) == {"schema_version": 1, "models": {
        "openai-codex:" + SOL_NEWER: _entry(ALL_LEVELS, ("none",), fake.when)}}


@pytest.mark.parametrize("bound", [0, -1])
def test_a_lock_held_with_a_bound_of_zero_or_less_gets_one_try_and_stops_the_run(world, monkeypatch, bound):
    monkeypatch.setattr(_muc(), "_FILING_GUARD_SECONDS", bound)
    (world.root / RECORD).write_bytes(_bytes(EARLIER))
    clock = _fake_time(monkeypatch)

    with (world.root / (RECORD + ".init.lock")).open("a+b") as holder:
        _FLOCK(holder.fileno(), fcntl.LOCK_EX)
        receipt, fake, timeline = _stopped_run(world, monkeypatch)

    _stopped_for_the_write(world, receipt, fake, _bytes(EARLIER))
    assert clock.slept == []


@pytest.mark.parametrize("fault", ["a-directory", "an-io-error"])
def test_a_record_that_cannot_be_read_stops_the_run_and_leaves_it(world, monkeypatch, fault):
    path = world.root / RECORD
    read_bytes = Path.read_bytes

    def failing(self):
        if self.name == RECORD:
            raise OSError(errno.EIO, "input/output error")
        return read_bytes(self)

    if fault == "a-directory":
        path.mkdir()
    else:
        path.write_bytes(_bytes(EARLIER))

    with monkeypatch.context() as scoped:  # only the run reads through the failing call, not the asserts below
        if fault == "an-io-error":
            scoped.setattr(Path, "read_bytes", failing)
        receipt, fake, timeline = _stopped_run(world, monkeypatch)

    _stopped_for_the_write(world, receipt, fake, None if fault == "a-directory" else _bytes(EARLIER),
                           names=[RECORD, RECORD + ".init.lock"] if fault == "a-directory" else None)
    assert path.is_dir() == (fault == "a-directory")


class _Staged:
    """The staged file once it is open; ``step`` names the one call that fails."""

    def __init__(self, real, step):
        self.real, self.step = real, step

    def __enter__(self):
        return self

    def fileno(self):
        return self.real.fileno()

    def write(self, data):
        if self.step == "write":
            raise OSError(errno.ENOSPC, "no space left on device")
        # What lands on disk instead of the payload: cut off, nothing, or valid JSON that is another record.
        data = {"cut": data[:-2], "empty": b"", "altered": data.replace(b'"account_list"', b'"account_lisp"')}.get(
            self.step, data)
        return self.real.write(data)

    def flush(self):
        if self.step == "flush":
            raise OSError(errno.EIO, "input/output error")
        return self.real.flush()

    def __exit__(self, *failure):
        self.real.close()
        if self.step == "close" and failure[0] is None:
            raise OSError(errno.EIO, "input/output error")


class _FailingOs:
    """``os`` as the module under test sees it: one staging step fails, every other call is the real one."""

    def __init__(self, step):
        self.step, self.replaced = step, []

    def __getattr__(self, name):
        return getattr(os, name)

    def fdopen(self, descriptor, mode):
        return _Staged(os.fdopen(descriptor, mode), self.step)

    def fsync(self, descriptor):
        if self.step == "sync":
            raise OSError(errno.EIO, "input/output error")
        return os.fsync(descriptor)

    def replace(self, source, target):
        self.replaced.append((source, target))
        if self.step == "replace":
            raise OSError(errno.EXDEV, "Invalid cross-device link")
        return os.replace(source, target)


@pytest.mark.parametrize("existing", [False, True], ids=["no-record", "earlier-record"])
@pytest.mark.parametrize("step", ["create", "write", "flush", "sync", "close", "replace"])
def test_a_staging_fault_stops_the_run_keeps_the_record_and_removes_the_staged_file(world, monkeypatch, step,
                                                                                    existing):
    muc = _muc()
    before = _bytes(EARLIER) if existing else None
    if existing:
        (world.root / RECORD).write_bytes(before)
    failing = _FailingOs(step)
    if step == "create":
        def mkstemp(**_kwargs):
            raise OSError(errno.ENOSPC, "no space left on device")

        monkeypatch.setattr(muc, "tempfile", SimpleNamespace(mkstemp=mkstemp))
    else:
        monkeypatch.setattr(muc, "os", failing)

    receipt, fake, timeline = _stopped_run(world, monkeypatch)

    _stopped_for_the_write(world, receipt, fake, before)
    # A refused replace is the one attempt: no copy, no truncation, no second replace follows it.
    assert len(failing.replaced) == (1 if step == "replace" else 0)


@pytest.mark.parametrize("existing", [False, True], ids=["no-record", "earlier-record"])
@pytest.mark.parametrize("step", ["cut", "empty", "altered", "unreadable", "missing"])
def test_a_staged_file_that_does_not_read_back_as_the_new_record_is_never_put_in_place(world, monkeypatch, step,
                                                                                       existing):
    muc = _muc()
    before = _bytes(EARLIER) if existing else None
    if existing:
        (world.root / RECORD).write_bytes(before)
    failing = _FailingOs(step)
    monkeypatch.setattr(muc, "os", failing)
    if step in ("unreadable", "missing"):
        def opened(name, *args, **kwargs):
            if str(name).endswith(".tmp"):
                raise (FileNotFoundError(errno.ENOENT, "No such file or directory") if step == "missing"
                       else OSError(errno.EIO, "input/output error"))
            return open(name, *args, **kwargs)

        monkeypatch.setattr(muc, "open", opened, raising=False)

    receipt, fake, timeline = _stopped_run(world, monkeypatch)

    _stopped_for_the_write(world, receipt, fake, before)
    assert failing.replaced == []


class _FailingJson:
    """``json`` as the module under test sees it: the serializer fails, every other call is the real one."""

    def __getattr__(self, name):
        return getattr(json, name)

    def dumps(self, *args, **kwargs):
        raise ValueError(f"the serializer broke {LEAK}")


@pytest.mark.parametrize("existing", [False, True], ids=["no-record", "earlier-record"])
def test_a_serializer_error_stops_the_run_keeps_the_record_and_offers_nothing(world, monkeypatch, existing):
    before = _bytes(EARLIER) if existing else None
    if existing:
        (world.root / RECORD).write_bytes(before)
    monkeypatch.setattr(_muc(), "json", _FailingJson())

    with _every_log_record() as records:
        receipt, fake, timeline = _stopped_run(world, monkeypatch)

    _stopped_for_the_write(world, receipt, fake, before)
    assert LEAK not in json.dumps(receipt) + _dump(world) + _raw_text(records)


def test_a_write_failure_puts_no_error_text_in_the_receipt_the_log_or_the_boards(world, monkeypatch):
    def mkstemp(**_kwargs):
        raise OSError(errno.EIO, f"the disk answered {LEAK}")

    monkeypatch.setattr(_muc(), "tempfile", SimpleNamespace(mkstemp=mkstemp))

    with _every_log_record() as records:
        receipt, fake, timeline = _stopped_run(world, monkeypatch)

    _stopped_for_the_write(world, receipt, fake, None)
    assert LEAK not in json.dumps(receipt) + _dump(world) + _raw_text(records)
    assert [record.getMessage() for record in records if "effort record" in record.getMessage()] == [
        "model update check: the learned effort record could not be saved (OSError)"]


def test_an_earlier_version_one_record_keeps_every_other_member_and_loses_only_the_destinations_entry(
        world, monkeypatch):
    destination = "openai-codex:" + SOL_NEW
    kept = {
        "openai-codex:gpt-5.6-sol": EARLIER["models"]["openai-codex:gpt-5.6-sol"],
        "openai-codex:gpt-6.2-sol-extra": "not an entry the reader can use",
        "anthropic:claude-opus-5-5": {"efforts": ["high"]},
        "ünï-codex:môdèl\u0000": _entry(("low",), (), _at(2026, 9)),
        destination: _entry(LOW_TO_HIGH, ("none", "xhigh", "max"), _at(2026, 10)),
    }
    seeded = {"schema_version": 1, "note": {"written by": "an earlier version ✓", "nul": "a\u0000b"}, "models": kept}
    (world.root / RECORD).write_text(json.dumps(seeded, ensure_ascii=False, indent=1), encoding="utf-8")

    receipt, fake, timeline = _one_codex_run(world, monkeypatch)

    assert receipt["result"] == "filed"
    expected = json.loads(json.dumps(seeded))
    expected["models"][destination] = _entry(ALL_LEVELS, ("none",), fake.when)
    assert _learned(world) == expected
    text = (world.root / RECORD).read_text(encoding="utf-8")
    assert "✓" in text and "môdèl" in text and "\\u0000" in text  # multibyte text stays text; NUL stays escaped


LONG_INT = "9" + "0" * 4300  # 4,301 digits: valid JSON, one digit past what int() converts
PRECISE = "0.1234567890123456789012345"  # a float keeps 17 digits of it
# Values a float conversion, an int conversion or a re-encode would change; the escapes are text, never characters.
_PRECIOUS = ('{"precise": ' + PRECISE + ', "huge": 1e400, "big": ' + LONG_INT + ', "zero": -0.0, "exp": 1E+2, '
             '"lone": "\\ud800", "multibyte": "ünï ✓ 日本", "nul": "a\\u0000b", "slash": "\\/", '
             '"NaN": "Infinity -Infinity NaN"}')  # the three words as a key and as text are not the bare tokens
_KEPT_AS_WRITTEN = (PRECISE, "1e400", LONG_INT, "-0.0", "1E+2", "\\ud800", "ünï ✓ 日本", "a\\u0000b", "\\/",
                    '"NaN": "Infinity -Infinity NaN"')


def _precious_record(destination, old):
    """A version 1 record by hand: every member outside ``destination`` holds values that only text keeps."""
    line = '    "' + destination + '": ' + old + ',\n' if old else ""
    return ('{\n  "note": ' + _PRECIOUS + ',\n  "schema_version": 1,\n  "models": {\n'
            '    "anthropic:claude-opus-5-5": ' + _PRECIOUS + ',\n' + line +
            '    "ünï-codex:môdèl": [' + _PRECIOUS + ', 1e400],\n    "zz:last": ' + PRECISE + '\n  },\n'
            '  "after": [1e400, "\\ud800"]\n}\n')


def _middle(after, head, tail):
    """What ``after`` holds between ``head``, the text it must start with, and ``tail``, the text it must end with."""
    assert after.startswith(head) and after.endswith(tail) and len(head) + len(tail) <= len(after)
    return after[len(head):len(after) - len(tail)]


@pytest.mark.parametrize("replaced", [True, False], ids=["entry-replaced", "entry-added"])
def test_an_earlier_record_keeps_every_member_outside_the_destination_exactly_as_written(world, monkeypatch,
                                                                                         replaced):
    destination = "openai-codex:" + SOL_NEW
    old = json.dumps(_entry(LOW_TO_HIGH, ("none", "xhigh", "max"), _at(2026, 10))) if replaced else None
    text = _precious_record(destination, old)
    (world.root / RECORD).write_bytes(text.encode("utf-8"))

    receipt, fake, timeline = _one_codex_run(world, monkeypatch)

    assert receipt["result"] == "filed" and len(_suggestions(world)) == 1
    after = (world.root / RECORD).read_bytes().decode("utf-8")
    new = _entry(ALL_LEVELS, ("none",), fake.when)
    if replaced:
        head, tail = text.split(old, 1)
        assert json.loads(_middle(after, head, tail)) == new
    else:
        at = text.index("\n  },\n")  # the entry follows the last member of models
        assert json.loads("{" + _middle(after, text[:at], text[at:]).removeprefix(",") + "}") == {destination: new}
    for snippet in _KEPT_AS_WRITTEN:
        assert after.count(snippet) == text.count(snippet) > 0, snippet[:40]
    assert not any(0xD800 <= ord(char) <= 0xDFFF for char in after)
    assert sorted(found.name for found in world.root.glob(RECORD + "*")) == [RECORD, RECORD + ".init.lock"]
    from agent import model_effort_record

    with _as(world.env):
        entry = model_effort_record.lookup("openai-codex", SOL_NEW)
    assert (entry.efforts, entry.refused) == (ALL_LEVELS, ("none",))


LAYOUTS = {
    "compact-and-empty": ('{"schema_version":1,"models":{}}', '{"schema_version":1,"models":{', "}}"),
    "spaced-and-empty-with-crlf": (
        '  {\r\n\t"schema_version" : 1 ,\r\n\t"models" : { }\r\n}  \r\n',
        '  {\r\n\t"schema_version" : 1 ,\r\n\t"models" : {', " }\r\n}  \r\n"),
    "compact-with-a-member": ('{"schema_version":1,"models":{"a:b":{}}}', '{"schema_version":1,"models":{"a:b":{}', "}}"),
    "models-first-with-tabs": (
        '{\n\t"models": {\n\t\t"a:b": [1e400]\n\t},\n\t"schema_version": 1\n}',
        '{\n\t"models": {\n\t\t"a:b": [1e400]', '\n\t},\n\t"schema_version": 1\n}'),
    "version-listed-twice-the-last-counts": (
        '{"schema_version": 2, "models": {}, "schema_version": 1}',
        '{"schema_version": 2, "models": {', '}, "schema_version": 1}'),
    "models-listed-twice-the-last-counts": (
        '{"models": {"a:b": 1e400}, "schema_version": 1, "models": {"c:d": ' + PRECISE + '}}',
        '{"models": {"a:b": 1e400}, "schema_version": 1, "models": {"c:d": ' + PRECISE, "}}"),
}


@pytest.mark.parametrize("text,head,tail", list(LAYOUTS.values()), ids=list(LAYOUTS))
def test_a_record_of_any_layout_gets_the_destinations_entry_added_and_nothing_else_moves(world, monkeypatch, text,
                                                                                         head, tail):
    (world.root / RECORD).write_bytes(text.encode("utf-8"))

    receipt, fake, timeline = _one_codex_run(world, monkeypatch)

    assert receipt["result"] == "filed"
    after = (world.root / RECORD).read_bytes().decode("utf-8")
    added = json.loads("{" + _middle(after, head, tail).removeprefix(",") + "}")
    assert added == {"openai-codex:" + SOL_NEW: _entry(ALL_LEVELS, ("none",), fake.when)}


def test_a_destination_listed_twice_is_replaced_where_the_reader_sees_it_and_every_other_byte_stays(world,
                                                                                                    monkeypatch):
    destination = "openai-codex:" + SOL_NEW
    first = json.dumps(_entry(("low",), (), _at(2026, 9)))
    last = json.dumps(_entry(LOW_TO_HIGH, ("none", "xhigh", "max"), _at(2026, 10)))
    text = ('{"schema_version": 1, "models": {"' + destination + '": ' + first + ', "x:y": 1e400, "' + destination
            + '": ' + last + ', "z:z": ' + PRECISE + '}}')
    (world.root / RECORD).write_bytes(text.encode("utf-8"))

    receipt, fake, timeline = _one_codex_run(world, monkeypatch)

    assert receipt["result"] == "filed"
    after = (world.root / RECORD).read_bytes().decode("utf-8")
    new = _entry(ALL_LEVELS, ("none",), fake.when)
    head, tail = text.split(last, 1)
    assert json.loads(_middle(after, head, tail)) == new
    assert after.count(first) == 1 and json.loads(after)["models"][destination] == new


@pytest.mark.parametrize("existing", ["no-record", "entry-replaced", "entry-added"])
def test_the_record_keeps_the_layout_the_previous_version_wrote(world, monkeypatch, existing):
    """Only the destination's entry differs from a whole rewrite of the same data, as the previous version made it."""
    destination = "openai-codex:" + SOL_NEW
    models = {}
    if existing != "no-record":
        models = {"openai-codex:gpt-5.6-sol": EARLIER["models"]["openai-codex:gpt-5.6-sol"],
                  "ünï:môdèl": _entry(("low",), (), _at(2026, 9))}
        if existing == "entry-replaced":
            models = {**models, destination: _entry(LOW_TO_HIGH, ("none", "xhigh", "max"), _at(2026, 10)),
                      "zz:last": _entry(("high",), (), _at(2026, 8))}
        (world.root / RECORD).write_text(json.dumps({"schema_version": 1, "models": models}, ensure_ascii=False,
                                                    indent=2) + "\n", encoding="utf-8")

    receipt, fake, timeline = _one_codex_run(world, monkeypatch)

    assert receipt["result"] == "filed"
    models[destination] = _entry(ALL_LEVELS, ("none",), fake.when)
    assert (world.root / RECORD).read_text(encoding="utf-8") == json.dumps(
        {"schema_version": 1, "models": models}, ensure_ascii=False, indent=2) + "\n"


# ---------------------------------------------------------------------------
# What writes no entry: a list that cannot be read, a failed sample check, a spent budget, a hold that
# lands in flight, each refusal the check already had, and every path this card leaves as it was.
# ---------------------------------------------------------------------------

LIST_FAULTS = ("a-timeout", "status-401", "status-503", "an-unparsable-body", "the-container-is-a-list",
               "models-is-a-string", "an-empty-live-list")


def _list_fault(kind):
    """What one account's live list answers instead of its rows; the backend's own raw text rides along."""
    import httpx

    return {
        "a-timeout": httpx.ReadTimeout("the list timed out"),
        "status-401": httpx.Response(401, json={"error": f"denied {LEAK}"}),
        "status-503": httpx.Response(503, text=f"unavailable {LEAK}"),
        "an-unparsable-body": httpx.Response(200, content=f"<html>{LEAK}".encode()),
        "the-container-is-a-list": httpx.Response(200, json=[{"slug": SOL_NEW, "note": LEAK}]),
        "models-is-a-string": httpx.Response(200, json={"models": f"{SOL_NEW} {LEAK}"}),
        "an-empty-live-list": httpx.Response(200, json={"models": []}),
    }[kind]


def _lock_is_held(path):
    """Whether something holds the advisory lock on ``path`` now: one try on an open of its own, let go at once."""
    with open(path, "a+b") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    return False


@pytest.mark.parametrize("shape", ["beside-a-readable-account", "shared-by-two-predecessors"])
@pytest.mark.parametrize("fault", LIST_FAULTS)
def test_a_failed_live_list_read_writes_no_entry_offers_nothing_and_asks_once(world, monkeypatch, shape, fault):
    x, y = _bearer("acct-placeholder-x"), _bearer("acct-placeholder-y")
    with _every_log_record() as records:
        if shape == "beside-a-readable-account":
            receipt, fake, timeline = _mixed_run(world, monkeypatch, "A-first", _list_fault(fault))
            expected = [(SOL_OLD, SOL_NEW, "efforts_unproven")]
        else:
            receipt, fake, timeline = _codex_run(
                world, monkeypatch,
                routes=[(DEFAULT, "openai-codex", SOL, "high", "routine"),
                        (PLANNER, "openai-codex", SOL_OLD, "high", "routine"),
                        (BUSINESS, "openai-codex", SOL, "high", "routine"),
                        (DESIGNER, "openai-codex", SOL_OLD, "high", "routine")],
                accounts={DEFAULT: x, PLANNER: x, BUSINESS: y, DESIGNER: y},
                catalogs={x: [_row(SOL_OLD), _row(SOL_NEW, *ALL_LEVELS)], y: _list_fault(fault)})
            expected = [(SOL, SOL_NEW, "not_listed"), (SOL_OLD, SOL_NEW, "not_listed")]

    assert _results(receipt) == expected
    assert (receipt["result"], receipt["filed"]) == ("nothing_filed", None)
    assert _suggestions(world) == [] and fake.probe_calls == []
    asked = [bearer for kind, bearer in timeline if kind == "list"]
    assert (asked.count(x), asked.count(y), len(asked)) == (1, 1, 2)  # one request per account, not per predecessor
    assert not list(world.root.glob(RECORD + "*"))  # no entry, no staged file, no record lock
    written = [_raw_text(records), json.dumps(receipt), _dump(world)]
    for excluded in (LEAK, "Bearer", "acct-placeholder", x, y):
        assert not any(excluded in text for text in written), excluded


@pytest.mark.parametrize("answer", [RuntimeError("the sample request failed"), "Not 45."],
                         ids=["the-request-fails", "the-reply-is-wrong"])
def test_a_failed_sample_check_writes_no_entry(world, monkeypatch, answer):
    receipt, fake, timeline = _one_codex_run(world, monkeypatch, answers={SOL_NEW: answer})

    assert _results(receipt) == [(SOL, SOL_NEW, "probe_failed")]
    assert (receipt["result"], receipt["filed"]) == ("nothing_filed", None)
    assert len(fake.probe_calls) == 1 and _suggestions(world) == []
    assert not list(world.root.glob(RECORD + "*"))


def test_a_spent_one_offer_budget_writes_no_entry(world, monkeypatch):
    muc = _muc()
    others = []

    def another_run_files_first(provider, model):
        # Past this run's budget check and before its filing, a second run of the card files its one suggestion.
        if not others:
            others.append(_command(world, Fake(routes=[(PLANNER, "anthropic", OPUS, "max", "routine")],
                                               lists={("anthropic", "gateway"): [OPUS, OPUS_NEW]}).seams(muc)))
        return muc.Capability(reasoning=True, context_window=200_000, efforts=EFFORTS)

    receipt, fake, timeline = _one_codex_run(world, monkeypatch, capability_row=another_run_files_first)

    assert [other["result"] for other in others] == ["filed"]
    assert _results(receipt) == [(SOL, SOL_NEW, "budget_spent")]
    assert (receipt["result"], receipt["filed"]) == ("nothing_filed", None)
    assert len(fake.probe_calls) == 1
    assert [row["recommendation_subject_id"] for row in _suggestions(world)] == [_update("anthropic", OPUS, OPUS_NEW)]
    assert not list(world.root.glob(RECORD + "*"))


def test_a_hold_that_lands_while_the_check_runs_writes_no_entry(world, monkeypatch):
    muc = _muc()
    owner_env, landed = dict(os.environ), []
    subject = _update("openai-codex", SOL, SOL_NEW)

    def pending_lands(provider, model):
        if not landed:  # another Project's check files the same pair on Garden; it waits for the owner
            with _as(owner_env):
                landed.append(_past_suggestion(world, "garden", subject, "pending", project=world.garden))
        return muc.Capability(reasoning=True, context_window=200_000, efforts=EFFORTS)

    receipt, fake, timeline = _one_codex_run(world, monkeypatch, capability_row=pending_lands)

    assert _results(receipt) == [(SOL, SOL_NEW, "waiting_for_owner")]
    assert (receipt["result"], receipt["filed"]) == ("nothing_filed", None)
    assert len(fake.probe_calls) == 1
    assert [(row["board"], row["recommendation_subject_id"]) for row in _suggestions(world)] == [("garden", subject)]
    assert not list(world.root.glob(RECORD + "*"))


_REFUSED = {
    # case: (route effort, the destination's rows, its capability row or None, the result the check already had)
    "the-lists-disagree": ("high", [_row(SOL_NEW, *ALL_LEVELS), _row(SOL_NEW, *LOW_TO_HIGH)], None, "efforts_disagree"),
    "no-level-the-version-can-be-sent": ("high", [_row(SOL_NEW, "minimal", "ultra")], None, "effort_not_offered"),
    "the-route-effort-is-not-agreed": ("low", [_row(SOL_NEW, "high", "max")], None, "effort_not_offered"),
    "the-reasoning-capability-is-unknown": ("high", [_row(SOL_NEW, *ALL_LEVELS)], (None, 200_000),
                                            "capability_unknown"),
    "the-context-is-smaller": ("high", [_row(SOL_NEW, *ALL_LEVELS)], (True, 100_000), "context_smaller"),
    "the-version-cannot-reason": ("high", [_row(SOL_NEW, *ALL_LEVELS)], (False, 200_000), "effort_unsupported"),
}


@pytest.mark.parametrize("case", list(_REFUSED))
def test_a_refused_candidate_sends_no_probe_writes_no_entry_and_takes_no_record_lock(world, monkeypatch, case):
    effort, rows, capability, result = _REFUSED[case]

    receipt, fake, timeline = _one_codex_run(world, monkeypatch, effort=effort, rows=rows,
                                             capabilities={SOL_NEW: capability} if capability else None)

    assert _results(receipt) == [(SOL, SOL_NEW, result)]
    assert (receipt["result"], receipt["filed"]) == ("nothing_filed", None)
    assert fake.probe_calls == [] and _suggestions(world) == []
    assert not list(world.root.glob(RECORD + "*"))


# ---------------------------------------------------------------------------
# The order of the write, and what a board failure after it leaves.
# ---------------------------------------------------------------------------


def test_the_entry_is_replaced_after_the_sample_check_inside_the_guard_and_before_the_board_insert(
        world, monkeypatch):
    seen = {}
    built = Fake.seams

    def seams(fake, module):
        made = built(fake, module)

        def probe(*args):
            seen["at_the_probe"] = sorted(path.name for path in world.root.glob(RECORD + "*"))
            return made.probe(*args)

        return replace(made, probe=probe)

    monkeypatch.setattr(Fake, "seams", seams)
    real = kb.create_recommendation

    def insert(*args, **kwargs):
        seen["at_the_insert"] = (_learned(world), _guard_is_held(world),
                                 _lock_is_held(world.root / (RECORD + ".init.lock")))
        return real(*args, **kwargs)

    monkeypatch.setattr(kb, "create_recommendation", insert)

    receipt, fake, timeline = _one_codex_run(world, monkeypatch)

    assert receipt["result"] == "filed" and len(fake.probe_calls) == 1
    assert seen["at_the_probe"] == []  # nothing is staged or published while the sample request is out
    record, guard_held, record_lock_held = seen["at_the_insert"]
    assert record == {"schema_version": 1, "models": {
        "openai-codex:" + SOL_NEW: _entry(ALL_LEVELS, ("none",), fake.when)}}
    assert guard_held and not record_lock_held  # inside the filing guard; the record's own lock is already let go


def test_a_board_write_that_fails_after_the_replace_leaves_the_committed_entry(world, monkeypatch):
    def refuse(*args, **kwargs):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(kb, "create_recommendation", refuse)

    with pytest.raises(sqlite3.OperationalError):
        _one_codex_run(world, monkeypatch)

    [stored] = _receipts(world)
    assert (stored["payload"]["result"], stored["payload"]["filed"], stored["payload"]["error"]) == (
        "nothing_filed", None, "OperationalError")
    assert _suggestions(world) == []
    assert _learned(world)["models"]["openai-codex:" + SOL_NEW]["efforts"] == list(ALL_LEVELS)  # whole, and kept
    assert not _guard_is_held(world) and not _lock_is_held(world.root / (RECORD + ".init.lock"))
    assert sorted(path.name for path in world.root.glob(RECORD + "*")) == [RECORD, RECORD + ".init.lock"]


# ---------------------------------------------------------------------------
# The entry itself: its levels, its key and its moment; the one resolved name of a linked record; the
# round trip to the reader and to the regular transport.
# ---------------------------------------------------------------------------

_PROJECTIONS = {
    # case: (the destination's levels as its rows send them, the route's effort, the entry's efforts and refused)
    "a-subset": (LOW_TO_HIGH, "high", ("low", "medium", "high"), ("none", "xhigh", "max")),
    "listed-in-another-order": (("max", "low", "none"), "low", ("none", "low", "max"), ("medium", "high", "xhigh")),
    "levels-outside-the-vocabulary-are-dropped": (("minimal", "low", "ultra", "high"), "high", ("low", "high"),
                                                  ("none", "medium", "xhigh", "max")),
    "every-level": (("none", *ALL_LEVELS), "max", VOCABULARY, ()),
    # Names are trimmed and lower-cased; multibyte and NUL text is no level of the ladder, so it is never written.
    "messy-level-names-read-as-ladder-levels": ((" HIGH ", "lów ✓", "hi\u0000gh", "Max\u0000", "Low"), "high",
                                                ("low", "high"), ("none", "medium", "xhigh", "max")),
}


@pytest.mark.parametrize("case", list(_PROJECTIONS))
def test_the_entry_holds_the_agreed_levels_in_the_vocabulary_order_and_refuses_the_rest(world, monkeypatch, case):
    levels, effort, efforts, refused = _PROJECTIONS[case]

    receipt, fake, timeline = _one_codex_run(world, monkeypatch, effort=effort, rows=[_row(SOL_NEW, *levels)])

    assert _results(receipt) == [(SOL, SOL_NEW, "passed")]
    assert [call[3] for call in fake.probe_calls] == [effort]
    assert _learned(world) == {"schema_version": 1, "models": {
        "openai-codex:" + SOL_NEW: _entry(efforts, refused, fake.when)}}


def _expected_seconds(moment):
    import calendar

    return calendar.timegm(moment.utctimetuple()) if moment.tzinfo else calendar.timegm(moment.timetuple())


@pytest.mark.parametrize("moment", [
    datetime(1970, 1, 1, tzinfo=timezone.utc),
    datetime(1970, 1, 1, 0, 0, 1, tzinfo=timezone.utc),
    datetime(2026, 11, 2, 9, 0, 0, 999_999, tzinfo=timezone.utc),
    datetime(2026, 11, 2, 11, 0, tzinfo=timezone(timedelta(hours=2))),
    datetime(2026, 11, 2, 9, 0),
    datetime(9999, 12, 31, 23, 59, 59, tzinfo=timezone.utc),
], ids=["epoch-zero", "one-second-after", "microseconds-dropped", "another-offset-as-utc", "naive-as-utc",
        "the-readers-last-second"])
def test_a_filing_moment_in_the_readers_range_is_stored_as_whole_utc_seconds(world, moment):
    from agent import model_effort_record

    assert _muc()._write_learned("openai-codex", SOL_NEW, ("low", "high"), moment) is True

    entry = _learned(world)["models"]["openai-codex:" + SOL_NEW]
    assert type(entry["observed_at"]) is int and entry["observed_at"] == _expected_seconds(moment)
    assert model_effort_record.lookup("openai-codex", SOL_NEW) is not None  # the reader takes it


@pytest.mark.parametrize("moment", [
    datetime(1969, 12, 31, 23, 59, 59, tzinfo=timezone.utc),
    datetime(1900, 1, 1),
    datetime(9999, 12, 31, 23, 59, 59, tzinfo=timezone(timedelta(hours=-5))),
], ids=["a-second-before-the-epoch", "long-before-the-epoch", "past-the-readers-last-second"])
def test_a_filing_moment_the_reader_would_not_accept_saves_nothing_and_takes_no_lock(world, moment):
    (world.root / RECORD).write_bytes(_bytes(EARLIER))

    with _every_log_record() as records:
        assert _muc()._write_learned("openai-codex", SOL_NEW, ("low", "high"), moment) is False

    assert (world.root / RECORD).read_bytes() == _bytes(EARLIER)
    assert sorted(path.name for path in world.root.glob(RECORD + "*")) == [RECORD]
    assert [str(record.getMessage()) for record in records if "learned effort record" in str(record.msg)] == [
        "model update check: the learned effort record could not be saved (ValueError)"]


@pytest.mark.parametrize("model,key", [
    ("gpt-6.2-sol", "gpt-6.2-sol"),
    ("GPT-6.2-Sol", "gpt-6.2-sol"),
    ("  gpt-6.2-sol\t", "gpt-6.2-sol"),
    ("openai/gpt-6.2-sol", "gpt-6.2-sol"),
    ("OpenAI/GPT-6.2-SOL-900k", "gpt-6.2-sol"),
    ("gpt-6.2-sol-900k", "gpt-6.2-sol"),
    ("gpt-6.2-sól-✓", "gpt-6.2-sól-✓"),
    ("gpt-6.2\u0000sol", "gpt-6.2\u0000sol"),
], ids=["plain", "upper-case", "whitespace", "vendor-prefix", "prefix-case-and-900k", "900k", "multibyte", "nul"])
def test_the_entry_is_stored_under_the_key_the_reader_looks_the_model_up_by(world, model, key):
    from agent import model_effort_record

    assert _muc()._write_learned("openai-codex", model, ("low", "high"), _at(2026, 11)) is True

    assert list(_learned(world)["models"]) == ["openai-codex:" + key]
    entry = model_effort_record.lookup("openai-codex", model)
    assert (entry.efforts, entry.refused) == (("low", "high"), ("none", "medium", "xhigh", "max"))


def _aliased_record(world):
    """The record's path as a link to a file in another directory; the file already holds an earlier entry."""
    real = world.root / "shared" / "learned-efforts.json"
    real.parent.mkdir()
    real.write_bytes(_bytes(EARLIER))
    (world.root / RECORD).symlink_to(real)
    return real


def test_a_record_reached_through_a_link_is_locked_read_and_replaced_at_its_one_resolved_path(world, monkeypatch):
    real = _aliased_record(world)

    receipt, fake, timeline = _one_codex_run(world, monkeypatch)

    assert receipt["result"] == "filed"
    link = world.root / RECORD
    assert link.is_symlink() and os.readlink(link) == str(real)  # the link itself is left as it was
    expected = json.loads(json.dumps(EARLIER))
    expected["models"]["openai-codex:" + SOL_NEW] = _entry(ALL_LEVELS, ("none",), fake.when)
    assert json.loads(real.read_text(encoding="utf-8")) == expected
    assert sorted(path.name for path in real.parent.iterdir()) == ["learned-efforts.json",
                                                                   "learned-efforts.json.init.lock"]
    assert sorted(path.name for path in world.root.glob(RECORD + "*")) == [RECORD]  # no lock, no staged file here


def test_two_names_of_one_record_share_one_lock(world, monkeypatch):
    monkeypatch.setattr(_muc(), "_FILING_GUARD_SECONDS", 0.05)
    real = _aliased_record(world)

    with (real.parent / (real.name + ".init.lock")).open("a+b") as holder:  # held under the record's other name
        fcntl.flock(holder.fileno(), fcntl.LOCK_EX)
        receipt, fake, timeline = _stopped_run(world, monkeypatch)

    assert receipt["reason"] == WRITE_FAILED and (receipt["result"], receipt["filed"]) == ("nothing_filed", None)
    assert _results(receipt) == [(SOL, SOL_NEWER, "effort_record_unsaved")] and _suggestions(world) == []
    assert real.read_bytes() == _bytes(EARLIER)
    assert sorted(path.name for path in real.parent.iterdir()) == ["learned-efforts.json",
                                                                   "learned-efforts.json.init.lock"]


def test_two_cooperating_writes_lose_no_entry(world):
    muc = _muc()
    models = [f"gpt-6.{number}-sol" for number in range(10, 30)]
    start, written = threading.Barrier(2), []

    def write(chunk):
        start.wait()
        written.extend(muc._write_learned("openai-codex", model, ("low", "high"), _at(2026, 11)) for model in chunk)

    threads = [threading.Thread(target=write, args=(models[0::2],)), threading.Thread(target=write, args=(models[1::2],))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert written == [True] * len(models)
    assert sorted(_learned(world)["models"]) == sorted("openai-codex:" + model for model in models)


# ---------------------------------------------------------------------------
# The sample request's final body, and the regular transport's request after the write.
# ---------------------------------------------------------------------------


def _fake_wire(monkeypatch):
    """HTTPX's own send over a fake transport that answers every request and keeps it; the check's clock is fixed."""
    import httpx

    muc = _muc()
    wire = _transport_wire()
    transport = httpx.MockTransport(wire.answer)
    monkeypatch.setattr(httpx.Client, "_transport_for_url", lambda _client, _url: transport)
    monkeypatch.setattr(muc, "_clock", lambda: wire.now)
    monkeypatch.setattr(muc, "_sign_in_value", lambda _provider, name: f"placeholder-{name}")
    return wire


@pytest.mark.parametrize("effort", ALL_LEVELS)
def test_the_sample_request_carries_the_selected_positive_effort_in_its_final_body(world, monkeypatch, effort):
    muc = _muc()
    wire = _fake_wire(monkeypatch)

    reply = muc._probe_call("openai-codex", SOL_NEW, "codex", effort, muc.PROBE_QUESTION)

    assert reply.text == "45"
    assert [(body["model"], body["reasoning"]["effort"]) for body in wire.sent()] == [(SOL_NEW, effort)]


@pytest.mark.parametrize("effort", ["none", ""])
def test_a_sample_request_with_no_effort_keeps_the_form_it_had(world, monkeypatch, effort):
    muc = _muc()
    wire = _fake_wire(monkeypatch)

    reply = muc._probe_call("openai-codex", SOL_NEW, "codex", effort, muc.PROBE_QUESTION)

    assert reply.text == "45"
    # As before this card: one request with no reasoning field and nothing asked of it.
    assert [("reasoning" in body, "include" in body) for body in wire.sent()] == [(False, False)]


def _drifting(monkeypatch, sent):
    """The request builder turns the selected effort into ``sent``: another level, the name rule's, or no level."""
    from agent import auxiliary_client as aux

    real = aux._build_call_kwargs
    levels = {"another-level": "low", "the-names-closest-level": "xhigh"}

    def drifted(provider, model, messages, **kwargs):
        kwargs["reasoning_config"] = {"enabled": True, "effort": levels[sent]} if sent in levels else None
        return real(provider, model, messages, **kwargs)

    monkeypatch.setattr(aux, "_build_call_kwargs", drifted)


@pytest.mark.parametrize("sent", ["another-level", "no-level"])
def test_a_request_whose_final_body_differs_from_the_selected_effort_is_refused_before_dispatch(
        world, monkeypatch, sent):
    muc = _muc()
    wire = _fake_wire(monkeypatch)
    _drifting(monkeypatch, sent)

    with pytest.raises(Exception) as caught:
        muc._probe_call("openai-codex", SOL_NEW, "codex", "max", muc.PROBE_QUESTION)

    texts, error = [], caught.value
    while error is not None:
        texts.append(str(error))
        error = error.__cause__ or error.__context__
    assert any("does not carry the selected effort" in text for text in texts)
    assert wire.requests == []  # the transport never saw it


def test_a_run_whose_sample_request_carries_the_selected_effort_offers_and_writes_the_entry(world, monkeypatch):
    wire = _fake_wire(monkeypatch)

    receipt, fake, timeline = _one_codex_run(world, monkeypatch, real_probe=True)

    assert _results(receipt) == [(SOL, SOL_NEW, "passed")] and receipt["result"] == "filed"
    assert [(body["model"], body["reasoning"]["effort"]) for body in wire.sent()] == [(SOL_NEW, "max")]
    assert _learned(world)["models"] == {"openai-codex:" + SOL_NEW: _entry(ALL_LEVELS, ("none",), fake.when)}


@pytest.mark.parametrize("sent", ["another-level", "no-level"])
def test_a_run_whose_sample_request_would_not_carry_the_selected_effort_fails_it_and_writes_no_entry(
        world, monkeypatch, sent):
    wire = _fake_wire(monkeypatch)
    _drifting(monkeypatch, sent)

    receipt, fake, timeline = _one_codex_run(world, monkeypatch, real_probe=True)

    assert _results(receipt) == [(SOL, SOL_NEW, "probe_failed")]
    assert (receipt["result"], receipt["filed"]) == ("nothing_filed", None)
    assert wire.requests == [] and _suggestions(world) == []
    assert not list(world.root.glob(RECORD + "*"))


# ---------------------------------------------------------------------------
# A probe of a candidate that rests on agreed effort levels must end in a confirmed completed reply: the first
# terminal frame of the stream is a response.completed that shows no contradiction. Everything else fails it.
# ---------------------------------------------------------------------------


def _sse(*frames, done=True):
    """One /responses stream body of ``frames``; ``done`` closes it with the ``data: [DONE]`` line."""
    return "".join(f"data: {json.dumps(frame)}\n\n" for frame in frames) + ("data: [DONE]\n\n" if done else "")


def _terminal(kind, reply, **changes):
    return {"type": kind, "response": {**reply, **changes}}


def _broken_after(body):
    """A stream that yields ``body`` and then raises the read error of a connection that broke."""
    import httpx

    class Broken(httpx.SyncByteStream):
        def __iter__(self):
            yield body.encode()
            raise httpx.ReadError("the connection broke while the reply was read")

    return Broken()


_GONE = object()  # in ``_completed``: leave this key out of the response


def _completed(**changes):
    """The builder of a ``response.completed`` frame whose response is the clean reply with ``changes``."""

    def build(reply):
        response = {key: value for key, value in {**reply, **changes}.items() if value is not _GONE}
        return {"type": "response.completed", "response": response}

    return build


# The lifecycle frames a stream sends before any output: each announces, by id, the response the stream is about.
_KINDS = {"created": "response.created", "in-progress": "response.in_progress", "queued": "response.queued"}
_OTHER_ID = "resp_announced_elsewhere"


def _announced(kind, reply, **changes):
    """The lifecycle frame of ``kind`` that announces the response of ``reply``; ``changes`` apply to that response.

    ``_GONE`` leaves a key of it out.
    """
    response = {**reply, "status": "in_progress", "output": [], **changes}
    return {"type": kind, "response": {key: value for key, value in response.items() if value is not _GONE}}


# A response.completed frame is no confirmed completion without a Response object that has an id, and with any
# error or incomplete-details value that is not null (a false value, zero, "", {} and [] included).
_MALFORMED = {
    "response-missing": lambda reply: {"type": "response.completed"},
    "response-null": lambda reply: {"type": "response.completed", "response": None},
    "response-a-string": lambda reply: {"type": "response.completed", "response": reply["id"]},
    "response-a-number": lambda reply: {"type": "response.completed", "response": 7},
    "response-a-list": lambda reply: {"type": "response.completed", "response": [reply]},
    "response-an-empty-object": lambda reply: {"type": "response.completed", "response": {}},
    "id-missing": _completed(id=_GONE),
    "id-null": _completed(id=None),
    "id-empty": _completed(id=""),
    "id-whitespace-only": _completed(id=" \t\n\u00a0\u3000"),
    "id-a-number": _completed(id=7),
    **{f"{field}-{name}": _completed(**{field: value})
       for field in ("error", "incomplete_details")
       for name, value in (("false", False), ("zero", 0), ("empty-string", ""), ("empty-object", {}),
                           ("empty-list", []))},
    "incomplete_details-an-object": _completed(incomplete_details={"reason": "max_output_tokens"}),
}
# A response.completed frame that still confirms: what the service may omit or send as null stays supported.
_SUPPORTED = {
    "completed-frame-without-status": _completed(status=_GONE),
    "completed-frame-with-a-null-output": _completed(output=None),
    "completed-frame-without-output": _completed(output=_GONE),
    "completed-frame-with-a-null-error-and-null-incomplete-details": _completed(error=None, incomplete_details=None),
    "completed-frame-with-a-multibyte-id": _completed(id="resp_café_日本語_\U0001f600"),
    "completed-frame-with-a-nul-in-its-id": _completed(id="resp\x00_id"),
}
_FRAMES = {**_MALFORMED, **_SUPPORTED}


def _ending(how, item, reply, text):
    """The body of the one /responses answer around the output ``item`` (the text 45), as ``how`` says.

    The terminal frame follows the item; the lifecycle frames of a ``how`` that has them come before it, as in a
    real stream, and ``text`` is the error text of a failure (the id a lifecycle frame announces, for the one that
    carries it).
    """
    if how in _FRAMES:
        return _sse(item, _FRAMES[how](reply))
    error = {"code": "server_error", "message": text}
    completed = {"type": "response.completed", "response": reply}
    failed = _terminal("response.failed", reply, status="failed", error=error)
    return {
        "a-failed-frame": lambda: _sse(item, failed),
        "b-incomplete-frame": lambda: _sse(item, _terminal(
            "response.incomplete", reply, status="incomplete", incomplete_details={"reason": "max_output_tokens"})),
        "c-stream-ends-after-the-item": lambda: _sse(item, done=False),
        "d-done-right-after-the-item": lambda: _sse(item),
        "e-completed-frame-with-status-failed": lambda: _sse(item, _terminal(
            "response.completed", reply, status="failed")),
        "e-completed-frame-with-status-incomplete": lambda: _sse(item, _terminal(
            "response.completed", reply, status="incomplete")),
        "e-completed-frame-with-an-error": lambda: _sse(item, _terminal("response.completed", reply, error=error)),
        "f-error-frame": lambda: _sse(item, {"type": "error", **error}),
        "g-failed-frame-then-completed-frame": lambda: _sse(item, failed, completed),
        "h-read-error-after-the-item": lambda: _broken_after(_sse(item, done=False)),
        "i-no-event": lambda: "",
        "j-terminal-object-names-another-type": lambda: _sse(
            item, _terminal("response.completed", reply, object="thread")),
        "j-terminal-object-is-an-array": lambda: _sse(
            item, _terminal("response.completed", reply, object=["response"])),
        **{f"k-{short}-announces-another-id": lambda kind=kind: _sse(
            _announced(kind, reply, id=_OTHER_ID), item, completed) for short, kind in _KINDS.items()},
        "l-all-three-lifecycle-frames-announce-the-terminal-id": lambda: _sse(
            *(_announced(kind, reply) for kind in _KINDS.values()), item, completed),
        "l-terminal-object-is-response": lambda: _sse(item, _terminal("response.completed", reply, object="response")),
        "m-both-contradictions": lambda: _sse(
            _announced("response.created", reply, id=_OTHER_ID), item,
            _terminal("response.completed", reply, object="thread")),
        "n-lifecycle-id-carries-the-text": lambda: _sse(
            _announced("response.created", reply, id=text), item, completed),
        "completed": lambda: _sse(item, completed),
    }[how]()


# The answers that do not end in a confirmed completed reply; the three whose stream raises while it is read
# (or delivers an error frame, or nothing) fail the probe already without this requirement.
# The terminal frame whose response names another object type (the Responses API labels a response 'response'),
# and the terminal frame whose id is not the one a lifecycle frame announced, each lifecycle kind in turn.
_CONTRADICTIONS = ["j-terminal-object-names-another-type", "j-terminal-object-is-an-array",
                   *(f"k-{short}-announces-another-id" for short in _KINDS)]
_FAULTS = ["a-failed-frame", "b-incomplete-frame", "c-stream-ends-after-the-item", "d-done-right-after-the-item",
           "e-completed-frame-with-status-failed", "e-completed-frame-with-status-incomplete",
           "e-completed-frame-with-an-error", "f-error-frame", "g-failed-frame-then-completed-frame",
           "h-read-error-after-the-item", "i-no-event", *_MALFORMED, *_CONTRADICTIONS]
_ALREADY_RAISING = {"f-error-frame", "h-read-error-after-the-item", "i-no-event"}
_CONFIRMING = ["completed", *_SUPPORTED, "l-all-three-lifecycle-frames-announce-the-terminal-id",
               "l-terminal-object-is-response"]
_FAILED_FRAME = "a-failed-frame"


def _wire_ending(monkeypatch, *hows, message="the service failed"):
    """``_fake_wire`` whose /responses stream ends as each of ``hows`` says, one per request (the last one repeats).

    Each answer is built from ``_Http.answer``'s own output item and reply.
    """
    import httpx

    wire = _fake_wire(monkeypatch)
    queue = list(hows)

    def respond(request):
        answered = wire.answer(request)
        if not request.url.path.endswith("/responses"):
            return answered
        item, completed = [json.loads(part.removeprefix("data: ")) for part in answered.text.split("\n\n")
                           if part.startswith("data: {")]
        how = queue.pop(0) if len(queue) > 1 else queue[0]
        return httpx.Response(200, headers={"content-type": "text/event-stream"},
                              content=_ending(how, item, completed["response"], message), request=request)

    transport = httpx.MockTransport(respond)
    monkeypatch.setattr(httpx.Client, "_transport_for_url", lambda _client, _url: transport)
    return wire


def _spy_required(monkeypatch, raises=None):
    """Each value of ``_COMPLETION_REQUIRED`` a Codex probe sees; the probe is then the real one, or raises ``raises``."""
    muc = _muc()
    seen = []
    real = muc._probe_call

    def probe(*args):
        seen.append(muc._COMPLETION_REQUIRED.get())
        if raises is not None:
            raise raises
        return real(*args)

    monkeypatch.setattr(muc, "_probe_call", probe)
    return seen


def _retained_run(world, monkeypatch, path):
    """One real Codex run with the real sample request that is not a candidate resting on agreed effort levels."""
    x = _bearer("acct-placeholder-x")
    if path == "a-practice-run":
        return _codex_run(
            world, monkeypatch, routes=[(DEFAULT, "openai-codex", SOL, "high", "routine")], accounts={DEFAULT: x},
            catalogs={x: [_row(SOL, *ALL_LEVELS)]}, argv=("--practice", DEFAULT), real_probe=True)
    _catalog(monkeypatch, {SOL, SOL_NEW}, {SOL: 272_000, SOL_NEW: 272_000})
    return _codex_run(
        world, monkeypatch, routes=[(DEFAULT, "openai-codex", SOL, "max", "routine")], accounts={DEFAULT: x},
        catalogs={x: [_row(SOL), _row(SOL_NEW)]}, capability_row=_muc()._capability_row, real_probe=True)


@pytest.mark.parametrize("how", _FAULTS)
def test_a_probe_of_an_agreed_candidate_that_does_not_end_in_a_completed_reply_fails_it_and_files_nothing(
        world, monkeypatch, how):
    wire = _wire_ending(monkeypatch, how)

    receipt, fake, timeline = _one_codex_run(world, monkeypatch, real_probe=True)

    assert _results(receipt) == [(SOL, SOL_NEW, "probe_failed")]
    assert (receipt["result"], receipt["filed"]) == ("nothing_filed", None)
    [probe] = receipt["candidates"][0]["probe"]
    assert probe["passed"] is False and probe.get("error")
    # The confirmation refuses it, or the stream's own reading failed it already; the type name is all that is kept.
    assert (probe["error"] == "LookupError") is (how not in _ALREADY_RAISING)
    assert _suggestions(world) == []
    assert not list(world.root.glob(RECORD + "*"))  # no entry, no staged file, no record lock
    assert len(wire.requests) == 1


@pytest.mark.parametrize("how", _CONFIRMING)
def test_a_probe_of_an_agreed_candidate_that_ends_in_a_confirmed_completed_reply_offers_and_writes_the_entry(
        world, monkeypatch, how):
    wire = _wire_ending(monkeypatch, how)

    receipt, fake, timeline = _one_codex_run(world, monkeypatch, real_probe=True)

    assert _results(receipt) == [(SOL, SOL_NEW, "passed")] and receipt["result"] == "filed"
    assert len(_suggestions(world)) == 1 and len(wire.requests) == 1
    assert _learned(world)["models"] == {"openai-codex:" + SOL_NEW: _entry(ALL_LEVELS, ("none",), fake.when)}


@pytest.mark.parametrize("how", ["response-null", *_CONTRADICTIONS])
def test_a_malformed_completed_frame_leaves_a_record_stored_by_the_previous_version_as_it_was(
        world, monkeypatch, how):
    _wire_ending(monkeypatch, how)
    kept = _bytes(EARLIER)
    (world.root / RECORD).write_bytes(kept)

    receipt, fake, timeline = _one_codex_run(world, monkeypatch, real_probe=True)

    assert _results(receipt) == [(SOL, SOL_NEW, "probe_failed")] and receipt["result"] == "nothing_filed"
    assert (world.root / RECORD).read_bytes() == kept
    assert list(world.root.glob(RECORD + "*")) == [world.root / RECORD]  # no staged file, no record lock
    assert _suggestions(world) == []


@pytest.mark.parametrize("how", [_FAILED_FRAME, "e-completed-frame-with-an-error", "n-lifecycle-id-carries-the-text"])
def test_a_frames_error_text_reaches_neither_the_receipt_nor_a_log_when_a_completed_reply_is_required(
        world, monkeypatch, caplog, how):
    text = f"{LEAK} error-text-marker café 日本語 \U0001f600 \x00 end"
    _wire_ending(monkeypatch, how, message=text)
    caplog.set_level(logging.DEBUG)

    receipt, fake, timeline = _one_codex_run(world, monkeypatch, real_probe=True)

    assert _results(receipt) == [(SOL, SOL_NEW, "probe_failed")]
    assert receipt["candidates"][0]["probe"][0]["error"] == "LookupError"
    logged = [record.getMessage() for record in caplog.records]
    assert any("a probe failed (LookupError)" in line for line in logged)  # the capture works; the type name only
    written = [json.dumps(receipt, ensure_ascii=False), json.dumps(receipt), _dump(world), *logged]
    for part in (LEAK, "error-text-marker", "café", "日本語", "\U0001f600", "\x00", "\\u0000", "\\u65e5", "\\u00e9"):
        assert not any(part in written_text for written_text in written), part


@pytest.mark.parametrize("fault", [_FAILED_FRAME, "c-stream-ends-after-the-item"])
def test_two_proven_accounts_whose_second_probe_does_not_end_in_a_completed_reply_fail_the_candidate_and_write_nothing(
        world, monkeypatch, fault):
    wire = _wire_ending(monkeypatch, "completed", fault)
    x, y = _bearer("acct-placeholder-x"), _bearer("acct-placeholder-y")

    receipt, fake, timeline = _codex_run(
        world, monkeypatch,
        routes=[(DEFAULT, "openai-codex", SOL, "high", "routine"), (BUSINESS, "openai-codex", SOL, "high", "routine")],
        accounts={DEFAULT: x, BUSINESS: y},
        catalogs={x: [_row(SOL), _row(SOL_NEW, *ALL_LEVELS)], y: [_row(SOL), _row(SOL_NEW, *ALL_LEVELS)]},
        real_probe=True)

    assert _results(receipt) == [(SOL, SOL_NEW, "probe_failed")]
    assert [probe["passed"] for probe in receipt["candidates"][0]["probe"]] == [True, False]
    assert (receipt["result"], receipt["filed"]) == ("nothing_filed", None)
    assert len(wire.requests) == 2 and _suggestions(world) == []
    assert not list(world.root.glob(RECORD + "*"))


@pytest.mark.parametrize("how", ["completed", "a-failed-frame", "b-incomplete-frame", "c-stream-ends-after-the-item",
                                 "response-null", "m-both-contradictions"])
@pytest.mark.parametrize("path", ["a-practice-run", "a-candidate-without-level-data"])
def test_a_practice_run_and_a_candidate_without_level_data_need_no_completed_reply_and_end_as_before(
        world, monkeypatch, path, how):
    wire = _wire_ending(monkeypatch, how)
    pair = (SOL, SOL) if path == "a-practice-run" else (SOL, SOL_NEW)

    receipt, fake, timeline = _retained_run(world, monkeypatch, path)

    assert _results(receipt) == [(*pair, "passed")] and receipt["result"] == "filed"
    assert len(_suggestions(world)) == 1 and len(wire.requests) == 1
    assert not list(world.root.glob(RECORD + "*"))  # no entry, no staged file, no record lock


@pytest.mark.parametrize("how", ["an-agreed-candidate", "an-agreed-candidate-whose-probe-raises", "a-practice-run",
                                 "a-candidate-without-level-data"])
def test_the_completion_requirement_is_on_only_for_the_probe_of_an_agreed_candidate_and_off_again_after_it(
        world, monkeypatch, how):
    muc = _muc()
    _wire_ending(monkeypatch, "completed")
    agreed, raises = how.startswith("an-agreed"), how.endswith("raises")
    seen = _spy_required(monkeypatch, raises=RuntimeError("a seam failed") if raises else None)
    assert muc._COMPLETION_REQUIRED.get() is False

    if agreed:
        receipt, fake, timeline = _one_codex_run(world, monkeypatch, real_probe=True)
    else:
        receipt, fake, timeline = _retained_run(world, monkeypatch, how)

    assert seen == [agreed]
    assert [result for _old, _new, result in _results(receipt)] == ["probe_failed" if raises else "passed"]
    assert muc._COMPLETION_REQUIRED.get() is False


def test_the_completion_requirement_is_off_for_the_probe_of_an_anthropic_candidate(world):
    muc = _muc()
    seen = []

    class Spy(Fake):
        def seams(self, muc):
            seams = super().seams(muc)
            inner = seams.probe

            def probe(*args):
                seen.append(muc._COMPLETION_REQUIRED.get())
                return inner(*args)

            return replace(seams, probe=probe)

    receipt = _run(world, Spy(routes=[(PLANNER, "anthropic", OPUS, "max", "routine")],
                              lists={("anthropic", "gateway"): [OPUS, OPUS_NEW]}))

    assert _results(receipt) == [(OPUS, OPUS_NEW, "passed")]
    assert seen == [False] and muc._COMPLETION_REQUIRED.get() is False


class _FakeStream:
    """The SDK's event stream as the watcher sees it: iterable and closable, with no ``output``."""

    def __init__(self, events):
        self.events, self.closed = list(events), False

    def __iter__(self):
        return iter(self.events)

    def close(self):
        self.closed = True


def _as_objects(value):
    """A dict event as an attribute-style (SDK typed) event."""
    if isinstance(value, dict):
        return SimpleNamespace(**{key: _as_objects(item) for key, item in value.items()})
    return value


def _watched(reply):
    """A client whose one ``responses.create`` answers ``reply``, the watcher on it and the call's own result."""
    calls = []
    client = SimpleNamespace(responses=SimpleNamespace(create=lambda *args, **kwargs: calls.append((args, kwargs)) or reply))
    watch = _muc()._CompletionWatch(client)
    return watch, client.responses.create("positional", model="m", stream=True), calls


_ITEM = {"type": "response.output_item.done", "output_index": 0, "item": {"type": "message"}}
_REPLY = {"id": "resp", "status": "completed", "output": []}
_DONE = {"type": "response.completed", "response": _REPLY}
_FAILED = {"type": "response.failed", "response": {"status": "failed", "error": {"message": "the service failed"}}}
# What the id of a response must not be (no string with a character that is no whitespace), and what its error
# and incomplete details must not hold (anything but null).
_NOT_AN_ID = (("missing", _GONE), ("null", None), ("empty", ""), ("spaces", "  \t"), ("a-number", 7), ("zero", 0),
              ("negative", -1), ("true", True), ("false", False), ("a-list", ["resp"]),
              ("an-object", {"id": "resp"}))
_NOT_NULL = (("false", False), ("zero", 0), ("empty-string", ""), ("empty-object", {}), ("empty-list", []),
             ("true", True), ("negative", -1), ("text", "failed"), ("a-list", ["x"]))
# What the object of a response must not be: the Responses API labels every response 'response'. A response with
# no object, or a null one, is no contradiction and stays supported.
_NOT_A_RESPONSE = (("thread", "thread"), ("chat-completion", "chat.completion"), ("capitalized", "Response"),
                   ("trailing-space", "response "), ("trailing-newline", "response\n"), ("empty", ""),
                   ("trailing-nul", "response\x00"), ("multibyte-text", "réponse_日本語_\U0001f600"),
                   ("an-array", ["response"]), ("an-empty-object", {}),
                   ("an-object-named-response", {"object": "response"}),
                   ("zero", 0), ("negative", -1), ("a-number", 7), ("false", False), ("true", True))
# What a lifecycle frame may carry without announcing an id: no response, a response that is no object, no id.
_NO_ANNOUNCEMENT = (
    ("without-a-response", lambda kind: {"type": kind}),
    ("with-a-null-response", lambda kind: {"type": kind, "response": None}),
    ("with-an-empty-response", lambda kind: {"type": kind, "response": {}}),
    ("with-a-response-without-id", lambda kind: _announced(kind, _REPLY, id=_GONE)),
    ("with-a-null-id", lambda kind: _announced(kind, _REPLY, id=None)),
    ("with-a-string-for-its-response", lambda kind: {"type": kind, "response": "resp-other"}),
    ("with-a-list-for-its-response", lambda kind: {"type": kind, "response": [{"id": "resp-other"}]}),
    ("with-a-number-for-its-response", lambda kind: {"type": kind, "response": 7}),
)
# Announced ids that differ from the terminal frame's 'resp', and by how little.
_OTHER_IDS = (("another-id", "resp-other"), ("a-different-case", "RESP"), ("a-trailing-space", "resp "),
              ("one-multibyte-character-more", "resp\u00e9"), ("a-nul-more", "resp\x00"))
# Ids that a lifecycle frame and the terminal frame may carry alike.
_ODD_IDS = (("multibyte-text", "resp_café_日本語_\U0001f600"), ("a-nul", "resp\x00_id"),
            ("a-lone-surrogate", "resp_\ud800_id"))
# After the output item: the frames the stream delivers, and whether the watcher confirms the reply.
_WATCHED = {
    "completed": ([_DONE], True),
    "completed-then-failed": ([_DONE, _FAILED], True),
    "failed": ([_FAILED], False),
    "failed-without-response": ([{"type": "response.failed"}], False),
    "incomplete": ([{"type": "response.incomplete", "response": {
        "status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"}}}], False),
    "completed-with-status-failed": ([_completed(status="failed")(_REPLY)], False),
    "completed-with-status-incomplete": ([_completed(status="incomplete")(_REPLY)], False),
    "completed-with-status-empty": ([_completed(status="")(_REPLY)], False),
    "completed-with-an-error": ([_completed(error={"message": "the service failed"})(_REPLY)], False),
    "completed-with-incomplete-details": ([_completed(
        incomplete_details={"reason": "max_output_tokens"})(_REPLY)], False),
    "failed-then-completed": ([_FAILED, _DONE], False),
    "no-terminal-frame": ([], False),
    **{name: ([build(_REPLY)], True) for name, build in _SUPPORTED.items()},
    **{name: ([build(_REPLY)], False) for name, build in _MALFORMED.items()},
    **{f"response-{name}": ([{"type": "response.completed", "response": value}], False)
       for name, value in (("false", False), ("true", True), ("zero", 0), ("negative", -1), ("empty-string", ""),
                           ("empty-list", []))},
    **{f"id-{name}": ([_completed(id=value)(_REPLY)], False) for name, value in _NOT_AN_ID},
    **{f"{field}-{name}": ([_completed(**{field: value})(_REPLY)], False)
       for field in ("error", "incomplete_details") for name, value in _NOT_NULL},
    # The object of the terminal frame's response: absent, null or exactly 'response', or no confirmed completion.
    "object-response": ([_completed(object="response")(_REPLY)], True),
    "object-null": ([_completed(object=None)(_REPLY)], True),
    "object-missing": ([_completed(object=_GONE)(_REPLY)], True),
    **{f"object-{name}": ([_completed(object=value)(_REPLY)], False) for name, value in _NOT_A_RESPONSE},
    # The lifecycle frames announce which response the stream is about; the terminal frame must be that one.
    **{f"lifecycle-{short}-announcing-the-terminal-id": ([_announced(kind, _REPLY), _DONE], True)
       for short, kind in _KINDS.items()},
    "lifecycle-all-three-kinds-announcing-the-terminal-id": (
        [*(_announced(kind, _REPLY) for kind in _KINDS.values()), _DONE], True),
    # Never required, and no contradiction when a frame announces no id at all.
    **{f"lifecycle-{short}-{name}": ([build(kind), _DONE], True)
       for short, kind in _KINDS.items() for name, build in _NO_ANNOUNCEMENT},
    "lifecycle-frames-without-an-id-around-one-announcing-the-terminal-id": ([
        _announced("response.created", _REPLY, id=None), _announced("response.in_progress", _REPLY),
        {"type": "response.queued"}, _DONE], True),
    "frames-of-other-types-announce-nothing": ([
        {"type": "response.output_text.delta", "response": {"id": "resp-other"}},
        {"type": "response.output_item.added", "response": {"id": "resp-other"}},
        {"type": "Response.Created", "response": {"id": "resp-other"}},
        {"type": "response.created ", "response": {"id": "resp-other"}}, _DONE], True),
    **{f"lifecycle-{short}-after-the-first-terminal-frame-is-not-read": (
        [_DONE, _announced(kind, _REPLY, id="resp-other")], True) for short, kind in _KINDS.items()},
    **{f"lifecycle-and-terminal-id-equal-with-{name}": (
        [_announced("response.created", _REPLY, id=value), _completed(id=value)(_REPLY)], True)
       for name, value in _ODD_IDS},
    **{f"lifecycle-{short}-announcing-{name}": ([_announced(kind, _REPLY, id=value), _DONE], False)
       for short, kind in _KINDS.items() for name, value in _OTHER_IDS},
    "lifecycle-id-differing-from-the-terminal-id-only-by-unicode-normalization": ([
        _announced("response.created", _REPLY, id="resp_cafe\u0301"), _completed(id="resp_caf\u00e9")(_REPLY)], False),
    **{f"lifecycle-{short}-announcing-an-id-that-is-{name}": ([_announced(kind, _REPLY, id=value), _DONE], False)
       for short, kind in _KINDS.items() for name, value in _NOT_AN_ID if value is not _GONE and value is not None},
    "lifecycle-id-that-is-no-id-after-one-announcing-the-terminal-id": ([
        _announced("response.created", _REPLY), _announced("response.queued", _REPLY, id=7), _DONE], False),
    "lifecycle-id-that-is-no-id-before-one-announcing-the-terminal-id": ([
        _announced("response.created", _REPLY, id=""), _announced("response.queued", _REPLY), _DONE], False),
    # Two lifecycle frames that disagree refuse the reply, whichever of the two the terminal frame is about.
    **{f"lifecycle-{first}-then-{second}-disagree-the-terminal-id-is-the-{which}": ([
        _announced(_KINDS[first], _REPLY, id="resp_a"), _announced(_KINDS[second], _REPLY, id="resp_b"),
        _completed(id=identifier)(_REPLY)], False)
       for first in _KINDS for second in _KINDS for which, identifier in (("first", "resp_a"), ("second", "resp_b"))},
    "lifecycle-frames-agreeing-twice-and-one-differing": ([
        _announced("response.created", _REPLY), _announced("response.queued", _REPLY),
        _announced("response.in_progress", _REPLY, id="resp-other"), _DONE], False),
    "lifecycle-frame-differing-after-a-frame-without-an-id": ([
        _announced("response.created", _REPLY), {"type": "response.in_progress"},
        _announced("response.queued", _REPLY, id="resp-other"), _DONE], False),
    # Both contradictions, and each alone beside a lifecycle frame that agrees.
    "object-another-type-and-a-lifecycle-id-that-differs": ([
        _announced("response.created", _REPLY, id="resp-other"), _completed(object="thread")(_REPLY)], False),
    "object-another-type-beside-a-lifecycle-id-that-agrees": ([
        _announced("response.created", _REPLY), _completed(object="thread")(_REPLY)], False),
    "object-response-beside-a-lifecycle-id-that-agrees": ([
        _announced("response.created", _REPLY), _completed(object="response")(_REPLY)], True),
}


@pytest.mark.parametrize("shape", ["dict-events", "attribute-events"])
@pytest.mark.parametrize("name", list(_WATCHED))
def test_the_completion_watcher_confirms_only_a_stream_whose_first_terminal_frame_is_a_clean_completed_frame(
        name, shape):
    frames, confirmed = _WATCHED[name]
    events = [_ITEM, *frames]
    if shape == "attribute-events":
        events = [_as_objects(event) for event in events]
    watch, wrapped, calls = _watched(_FakeStream(events))

    assert watch.confirmed is False  # nothing has been read yet
    seen = list(wrapped)

    assert watch.confirmed is confirmed
    assert len(seen) == len(events) and all(one is other for one, other in zip(seen, events))


def _response(**changes):
    """An already completed response object (it has ``output``) with ``changes``; ``_GONE`` leaves an attribute out."""
    fields = {**_REPLY, "error": None, "incomplete_details": None, **changes}
    return SimpleNamespace(**{key: value for key, value in fields.items() if value is not _GONE})


# An object that has ``output`` is the completed response itself: its status must be exactly 'completed', and it
# needs an id and no error and no incomplete details, the same as the response of a terminal frame.
_RESPONSES = {
    "completed": ({}, True),
    "with-a-null-output": ({"output": None}, True),
    "with-a-multibyte-id": ({"id": "resp_café_日本語_\U0001f600"}, True),
    "with-a-nul-in-its-id": ({"id": "resp\x00"}, True),
    **{f"with-status-{name}": ({"status": status}, False)
       for name, status in (("incomplete", "incomplete"), ("failed", "failed"), ("capitalized", "Completed"),
                            ("empty", ""), ("null", None), ("missing", _GONE), ("a-number", 1))},
    **{f"with-id-{name}": ({"id": value}, False) for name, value in _NOT_AN_ID},
    **{f"with-{field}-{name}": ({field: value}, False)
       for field in ("error", "incomplete_details") for name, value in _NOT_NULL},
    # The object of the completed response: absent, null or exactly 'response', as for a terminal frame's response.
    "with-object-response": ({"object": "response"}, True),
    "with-a-null-object": ({"object": None}, True),
    "without-object": ({"object": _GONE}, True),
    **{f"with-object-{name}": ({"object": value}, False) for name, value in _NOT_A_RESPONSE},
}


@pytest.mark.parametrize("name", list(_RESPONSES))
def test_the_completion_watcher_confirms_an_already_completed_object_only_when_it_is_a_clean_response(name):
    changes, confirmed = _RESPONSES[name]
    reply = _response(**changes)

    watch, returned, calls = _watched(reply)

    assert returned is reply  # the adapter takes an object with output as the completed response it is
    assert watch.confirmed is confirmed


def _unreadable(field, **values):
    """An object that holds ``values`` and whose ``field`` raises, with LEAK in its text, when it is read."""

    def fail(self):
        raise RuntimeError(LEAK)

    return type("Unreadable", (), {**values, field: property(fail)})()


def _clean_fields(**changes):
    return {**_REPLY, "error": None, "incomplete_details": None, **changes}


def _unreadable_frame(field):
    """A response.completed frame that would confirm, but for the one ``field`` whose read raises."""
    if field == "type":
        return _unreadable("type", response=SimpleNamespace(**_clean_fields()))
    if field == "response":
        return _unreadable("response", type="response.completed")
    return SimpleNamespace(type="response.completed", response=_unreadable(field, **_clean_fields()))


def _keeps_only_primitives(watch):
    kept = vars(watch)
    assert kept and all(isinstance(value, (bool, int, str, type(None))) for value in kept.values())
    assert LEAK not in repr(kept)


@pytest.mark.parametrize("field", ["type", "response", "id", "status", "error", "incomplete_details", "object"])
def test_a_read_that_raises_while_a_frame_is_checked_leaves_the_watch_unconfirmed_for_good(field):
    events = [_ITEM, _unreadable_frame(field), _DONE]
    watch, wrapped, calls = _watched(_FakeStream(events))

    seen = list(wrapped)  # the error does not escape into the adapter's reading of the stream

    assert watch.confirmed is False  # and the clean frame that follows cannot confirm what could not be checked
    assert len(seen) == len(events) and all(one is other for one, other in zip(seen, events))
    _keeps_only_primitives(watch)


def test_a_frame_after_the_first_terminal_frame_is_not_read_at_all():
    events = [_ITEM, _DONE, _unreadable("type"), _unreadable("response", type="response.failed")]
    watch, wrapped, calls = _watched(_FakeStream(events))

    assert len(list(wrapped)) == len(events) and watch.confirmed is True


def _unreadable_lifecycle(field, kind):
    """A lifecycle frame of ``kind`` that announces the terminal frame's id, but whose ``field`` raises when read."""
    if field == "type":
        return _unreadable("type", response=SimpleNamespace(id=_REPLY["id"]))
    if field == "response":
        return _unreadable("response", type=kind)
    return SimpleNamespace(type=kind, response=_unreadable("id"))


_UNREADABLE_LIFECYCLE = [("type", _KINDS["created"]),
                         *((field, kind) for field in ("response", "id") for kind in _KINDS.values())]


@pytest.mark.parametrize(("field", "kind"), _UNREADABLE_LIFECYCLE)
def test_a_read_that_raises_while_a_lifecycle_frame_is_checked_leaves_the_watch_unconfirmed_for_good(field, kind):
    events = [_unreadable_lifecycle(field, kind), _ITEM, _DONE]
    watch, wrapped, calls = _watched(_FakeStream(events))

    seen = list(wrapped)  # the error does not escape into the adapter's reading of the stream

    assert watch.confirmed is False  # and the clean terminal frame that follows cannot confirm what could not be read
    assert len(seen) == len(events) and all(one is other for one, other in zip(seen, events))
    _keeps_only_primitives(watch)


def test_a_lifecycle_frame_after_the_first_terminal_frame_is_not_read_at_all():
    events = [_ITEM, _DONE, *(_unreadable_lifecycle(field, kind) for field, kind in _UNREADABLE_LIFECYCLE)]
    watch, wrapped, calls = _watched(_FakeStream(events))

    assert len(list(wrapped)) == len(events) and watch.confirmed is True


@pytest.mark.parametrize("field", ["status", "id", "error", "incomplete_details", "object"])
def test_a_read_that_raises_while_an_already_completed_object_is_checked_leaves_the_watch_unconfirmed(field):
    reply = _unreadable(field, **_clean_fields())

    watch, returned, calls = _watched(reply)  # the error does not escape into the adapter's call

    assert returned is reply and watch.confirmed is False
    _keeps_only_primitives(watch)


def test_a_reply_whose_output_cannot_be_read_fails_the_call_and_confirms_nothing():
    client = SimpleNamespace(responses=SimpleNamespace(create=lambda *args, **kwargs: _unreadable("output")))
    watch = _muc()._CompletionWatch(client)

    with pytest.raises(RuntimeError):
        client.responses.create("positional", model="m", stream=True)

    assert watch.confirmed is False


def test_the_completion_watcher_passes_its_call_and_its_stream_on_forwards_close_and_has_no_output_attribute():
    stream = _FakeStream([_ITEM, _DONE])

    watch, wrapped, calls = _watched(stream)

    assert calls == [(("positional",), {"model": "m", "stream": True})]
    assert not hasattr(wrapped, "output")  # an object with output counts as an already completed response
    assert list(wrapped) == stream.events and stream.closed is False
    wrapped.close()
    assert stream.closed is True


@pytest.mark.parametrize("frame", [
    {"type": "response.failed", "response": {"status": "failed", "error": {"message": LEAK}}},
    _completed(error={"message": LEAK}, incomplete_details={"reason": LEAK})(_REPLY),
    _completed(id=LEAK, status=LEAK)(_REPLY),
    {"type": "response.completed", "response": [LEAK]},
], ids=["a-failed-frame", "a-completed-frame-with-an-error", "a-completed-frame-with-text-for-id-and-status",
        "a-completed-frame-with-a-list-for-its-response"])
def test_the_completion_watcher_keeps_only_primitives_of_the_first_terminal_frame(frame):
    watch, wrapped, calls = _watched(_FakeStream([_ITEM, frame, _DONE]))

    list(wrapped)

    _keeps_only_primitives(watch)


_TEXT_PARTS = ("café", "日本語", "\U0001f600")
_TEXT = f"{LEAK} {' '.join(_TEXT_PARTS)} \x00 end"


@pytest.mark.parametrize("shape", ["dict-events", "attribute-events"])
@pytest.mark.parametrize(("frames", "confirmed"), [
    ([_announced("response.created", _REPLY, id=_TEXT), _completed(id=_TEXT)(_REPLY)], True),
    ([_announced("response.created", _REPLY, id=_TEXT), _DONE], False),
    ([_announced("response.created", _REPLY, id=_TEXT),
      _announced("response.queued", _REPLY, id=_TEXT + "!"), _completed(id=_TEXT)(_REPLY)], False),
    ([_announced("response.in_progress", _REPLY, id=[_TEXT]), _DONE], False),
    ([_announced("response.queued", _REPLY, id={"id": _TEXT}), _DONE], False),
    ([_announced("response.created", _REPLY, id=_TEXT),
      _completed(id=_TEXT, error={"message": _TEXT})(_REPLY)], False),
], ids=["an-id-announced-and-carried-by-the-terminal-frame", "an-id-the-terminal-frame-does-not-carry",
        "two-ids-that-disagree", "a-list-for-the-id", "an-object-for-the-id",
        "an-id-and-a-terminal-frame-with-an-error"])
def test_the_completion_watcher_keeps_only_primitives_of_the_lifecycle_frames(frames, confirmed, shape):
    events = [_ITEM, *frames]
    if shape == "attribute-events":
        events = [_as_objects(event) for event in events]
    watch, wrapped, calls = _watched(_FakeStream(events))

    list(wrapped)

    assert watch.confirmed is confirmed
    _keeps_only_primitives(watch)  # nothing of the announced id's text is kept, whatever is derived from it
    kept = repr(vars(watch))
    assert not any(part in kept for part in (*_TEXT_PARTS, "\x00", "\\x00", "\\u0000"))


class _Stop(BaseException):
    """What a probe raises that ``_probe`` does not turn into a failed probe."""


def _probe_seams(muc, seen, raises=None):
    def probe(provider, model, sign_in, effort, question):
        seen.append(muc._COMPLETION_REQUIRED.get())
        if raises is not None:
            raise raises("a seam failed")
        return muc.ProbeReply(text="45", input_tokens=7, output_tokens=1, seconds=1.0)

    return replace(Fake(routes=[], lists={}).seams(muc), probe=probe)


def test_a_probe_called_without_the_completion_requirement_behaves_as_before():
    muc, seen = _muc(), []

    result = muc._probe(_probe_seams(muc, seen), "openai-codex", SOL_NEW, "a-sign-in", "max", "label")

    assert result == {"sign_in": "label", "passed": True, "input_tokens": 7, "output_tokens": 1, "seconds": 1.0}
    assert seen == [False] and muc._COMPLETION_REQUIRED.get() is False


@pytest.mark.parametrize("raises", [None, RuntimeError, _Stop], ids=["a-reply", "an-error", "a-base-exception"])
def test_the_completion_requirement_is_on_inside_the_probe_that_asks_for_it_and_off_again_after_it_also_when_it_raises(
        raises):
    muc, seen = _muc(), []
    seams = _probe_seams(muc, seen, raises)

    if raises is _Stop:
        with pytest.raises(_Stop):
            muc._probe(seams, "openai-codex", SOL_NEW, "a-sign-in", "max", "label", require_completion=True)
    else:
        result = muc._probe(seams, "openai-codex", SOL_NEW, "a-sign-in", "max", "label", require_completion=True)
        assert (result["passed"], result.get("error")) == ((True, None) if raises is None else (False, "RuntimeError"))

    assert seen == [True] and muc._COMPLETION_REQUIRED.get() is False


def _final_effort(model, ask):
    """The effort in the regular Codex transport's final serialized request of a role on ``model`` asking ``ask``."""
    import httpx
    import openai

    import agent.transports.codex  # noqa: F401 (registers the transport)
    from agent.transports import get_transport

    transport, base_url = get_transport("codex_responses"), "https://chatgpt.com/backend-api/codex"
    kwargs = transport.build_kwargs(
        model=model, messages=[{"role": "user", "content": "Hi"}], tools=[],
        reasoning_config={"enabled": True, "effort": ask}, request_overrides=None,
        provider="openai-codex", base_url=base_url, is_codex_backend=True)
    sent = []

    def handler(request):
        sent.append(request.content)
        return httpx.Response(400, json={"error": {"message": "offline", "type": "invalid_request_error"}})

    client = openai.OpenAI(api_key="placeholder", base_url=base_url, max_retries=0,
                           http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    with pytest.raises(openai.APIStatusError):
        client.responses.create(**transport.preflight_kwargs(kwargs))
    return (json.loads(sent[0]).get("reasoning") or {}).get("effort", "(no effort field)")


def test_the_regular_transport_sends_the_proved_level_only_once_the_check_has_written_it(world, monkeypatch):
    """The name rule of this version stops at xhigh; the entry the check writes lets a role on it ask for max."""
    from agent import model_effort_record

    assert _final_effort(SOL_NEWER, "max") == "xhigh"  # no entry yet: the name rule's closest level
    assert model_effort_record.lookup("openai-codex", SOL_NEWER) is None

    receipt, fake, timeline = _one_codex_run(world, monkeypatch, rows=[_row(SOL_NEWER, *ALL_LEVELS)])

    assert _results(receipt) == [(SOL, SOL_NEWER, "passed")] and [call[3] for call in fake.probe_calls] == ["max"]
    entry = model_effort_record.lookup("openai-codex", SOL_NEWER)
    assert (entry.efforts, entry.refused) == (ALL_LEVELS, ("none",))
    assert [_final_effort(SOL_NEWER, level) for level in ALL_LEVELS] == list(ALL_LEVELS)


# ---------------------------------------------------------------------------
# More proofs of the final request, the one resolved path and the lock around the read and the replace.
# ---------------------------------------------------------------------------


def _name_rule_omitted_run(world, monkeypatch):
    """One real run whose candidate rests on an agreed ``max`` that its name rule omits; the real sample request."""
    from agent.reasoning_effort import codex_supported_efforts

    assert "max" not in codex_supported_efforts(SOL_NEWER)  # the name rule of this version stops at xhigh
    _catalog(monkeypatch, {SOL, SOL_NEWER}, {SOL: 272_000, SOL_NEWER: 272_000})
    x = _bearer("acct-placeholder-x")
    return _codex_run(
        world, monkeypatch, routes=[(DEFAULT, "openai-codex", SOL, "max", "routine")], accounts={DEFAULT: x},
        catalogs={x: [_row(SOL), _row(SOL_NEWER, *ALL_LEVELS)]}, capability_row=_muc()._capability_row,
        real_probe=True)


def test_the_final_sample_request_carries_an_agreed_effort_the_name_rule_omits(world, monkeypatch):
    wire = _fake_wire(monkeypatch)

    receipt, fake, timeline = _name_rule_omitted_run(world, monkeypatch)

    assert _results(receipt) == [(SOL, SOL_NEWER, "passed")] and receipt["result"] == "filed"
    assert [(body["model"], body["reasoning"]["effort"]) for body in wire.sent()] == [(SOL_NEWER, "max")]
    assert _learned(world)["models"] == {"openai-codex:" + SOL_NEWER: _entry(ALL_LEVELS, ("none",), fake.when)}


@pytest.mark.parametrize("sent", ["the-names-closest-level", "another-level", "no-level"])
def test_an_agreed_effort_the_name_rule_omits_is_refused_before_dispatch_when_the_final_body_differs(
        world, monkeypatch, sent):
    wire = _fake_wire(monkeypatch)
    _drifting(monkeypatch, sent)

    receipt, fake, timeline = _name_rule_omitted_run(world, monkeypatch)

    assert _results(receipt) == [(SOL, SOL_NEWER, "probe_failed")]
    assert (receipt["result"], receipt["filed"]) == ("nothing_filed", None)
    assert wire.requests == [] and _suggestions(world) == []  # the transport never saw the request
    assert not list(world.root.glob(RECORD + "*"))


def test_a_practice_probe_on_codex_sends_its_request_as_before_and_writes_no_entry(world, monkeypatch):
    wire = _fake_wire(monkeypatch)
    x = _bearer("acct-placeholder-x")

    receipt, fake, timeline = _codex_run(
        world, monkeypatch, routes=[(DEFAULT, "openai-codex", SOL, "high", "routine")], accounts={DEFAULT: x},
        catalogs={x: [_row(SOL, *ALL_LEVELS)]}, argv=("--practice", DEFAULT), real_probe=True)

    assert receipt["result"] == "filed" and _results(receipt) == [(SOL, SOL, "passed")]
    assert [(body["model"], body["reasoning"]["effort"]) for body in wire.sent()] == [(SOL, "high")]
    assert not list(world.root.glob(RECORD + "*"))


@pytest.mark.parametrize("sent", ["the-names-closest-level", "another-level", "no-level"])
def test_a_practice_probe_is_not_refused_when_its_final_body_differs_from_its_selected_effort(
        world, monkeypatch, sent):
    """A practice probe is as it was: only a real run's probe must send its selected effort exactly."""
    wire = _fake_wire(monkeypatch)
    _drifting(monkeypatch, sent)
    x = _bearer("acct-placeholder-x")

    receipt, fake, timeline = _codex_run(
        world, monkeypatch, routes=[(DEFAULT, "openai-codex", SOL, "max", "routine")], accounts={DEFAULT: x},
        catalogs={x: [_row(SOL, *ALL_LEVELS)]}, argv=("--practice", DEFAULT), real_probe=True)

    assert receipt["result"] == "filed" and _results(receipt) == [(SOL, SOL, "passed")]
    levels = {"the-names-closest-level": "xhigh", "another-level": "low", "no-level": None}
    assert [(body["model"], (body.get("reasoning") or {}).get("effort")) for body in wire.sent()] == [
        (SOL, levels[sent])]
    assert not list(world.root.glob(RECORD + "*"))


@pytest.mark.parametrize("how", ["a-practice-run", "a-real-run", "a-practice-run-that-raises"])
def test_the_exact_effort_check_is_off_only_inside_a_practice_run_and_back_on_after_any_run(world, how):
    muc = _muc()
    seen = []

    class Spy(Fake):
        def seams(self, muc):
            seams = super().seams(muc)
            inner = seams.probe

            def probe(*args):
                seen.append(muc._EXACT_EFFORT.get())
                return inner(*args)

            def boom(role):
                seen.append(muc._EXACT_EFFORT.get())
                raise RuntimeError("a seam failed")

            return replace(seams, probe=probe, **({"route_revision": boom} if how.endswith("raises") else {}))

    spy = Spy(routes=[(PLANNER, "anthropic", OPUS, "max", "routine")],
              lists={("anthropic", "gateway"): [OPUS, OPUS_NEW]})
    practice = how.startswith("a-practice")
    assert muc._EXACT_EFFORT.get() is True

    if how.endswith("raises"):
        with pytest.raises(RuntimeError):
            _run(world, spy, practice_role=PLANNER)
    else:
        _run(world, spy, practice_role=PLANNER if practice else None)

    assert seen == [not practice]
    assert muc._EXACT_EFFORT.get() is True


_BODIES = {
    # case: (the request body's bytes, the effort read from it)
    "an-exact-level": (b'{"reasoning": {"effort": "max", "summary": "auto"}}', "max"),
    "multibyte-text": ('{"reasoning": {"effort": "mäx ✓"}}'.encode("utf-8"), "mäx ✓"),
    "escaped-nul-text": (b'{"reasoning": {"effort": "ma\\u0000x"}}', "ma\x00x"),
    "an-empty-level": (b'{"reasoning": {"effort": ""}}', ""),
    "a-number": (b'{"reasoning": {"effort": 5}}', None),
    "a-negative-number": (b'{"reasoning": {"effort": -1}}', None),
    "zero": (b'{"reasoning": {"effort": 0}}', None),
    "a-list": (b'{"reasoning": {"effort": ["max"]}}', None),
    "null-effort": (b'{"reasoning": {"effort": null}}', None),
    "no-effort-member": (b'{"reasoning": {"summary": "auto"}}', None),
    "empty-reasoning": (b'{"reasoning": {}}', None),
    "null-reasoning": (b'{"reasoning": null}', None),
    "reasoning-text": (b'{"reasoning": "max"}', None),
    "reasoning-list": (b'{"reasoning": ["max"]}', None),
    "no-reasoning": (b'{"model": "gpt-6.2-sol"}', None),
    "an-empty-object": (b"{}", None),
    "a-json-list": (b"[]", None),
    "a-json-string": (b'"max"', None),
    "json-null": (b"null", None),
    "an-empty-body": (b"", None),
    "a-cut-body": (b'{"reasoning": {"effort": "max"', None),
    "a-raw-nul-after-the-object": (b'{"reasoning": {"effort": "max"}}\x00', None),
    "invalid-utf8": (b'{"reasoning": {"effort": "\xff"}}', None),
}


@pytest.mark.parametrize("case", list(_BODIES))
def test_the_effort_a_request_body_carries_is_read_exactly_or_not_at_all(case):
    import httpx

    body, effort = _BODIES[case]
    request = httpx.Request("POST", "https://chatgpt.com/backend-api/codex/responses", content=body)

    assert _muc()._wire_effort(request) == effort


def test_a_request_body_that_cannot_be_read_carries_no_effort():
    import httpx

    stream = iter([b'{"reasoning": {"effort": "max"}}'])
    request = httpx.Request("POST", "https://chatgpt.com/backend-api/codex/responses", content=stream)
    with pytest.raises(httpx.RequestNotRead):
        request.content

    assert _muc()._wire_effort(request) is None


def test_the_record_path_is_asked_for_and_resolved_once_and_that_one_path_serves_the_write(world, monkeypatch):
    from agent import model_effort_record

    calls = []

    class Counted(type(Path())):
        def resolve(self, strict=False):
            calls.append("resolve")
            return Counted(super().resolve(strict=strict))

    def record_path():
        calls.append("record_path")
        return Counted(world.root / RECORD)

    monkeypatch.setattr(model_effort_record, "record_path", record_path)

    receipt, fake, timeline = _one_codex_run(world, monkeypatch)

    assert receipt["result"] == "filed"
    assert calls == ["record_path", "resolve"]  # asked once, resolved once, nothing resolved again after that
    assert _learned(world)["models"] == {"openai-codex:" + SOL_NEW: _entry(ALL_LEVELS, ("none",), fake.when)}
    assert sorted(path.name for path in world.root.glob(RECORD + "*")) == [RECORD, RECORD + ".init.lock"]


@pytest.mark.parametrize("existing", [False, True], ids=["no-record", "earlier-record"])
def test_the_record_lock_is_held_from_before_the_read_through_the_replace_and_let_go_after(
        world, monkeypatch, existing):
    muc = _muc()
    lock = world.root / (RECORD + ".init.lock")
    if existing:
        (world.root / RECORD).write_bytes(_bytes(EARLIER))
    seen = []
    read_bytes = Path.read_bytes

    def reading(self):
        if self.name == RECORD:
            seen.append(("read", _lock_is_held(lock)))
        return read_bytes(self)

    class Replacing:
        def __getattr__(self, name):
            return getattr(os, name)

        def replace(self, source, target):
            seen.append(("replace", _lock_is_held(lock)))
            return os.replace(source, target)

    monkeypatch.setattr(muc, "os", Replacing())
    with monkeypatch.context() as scoped:  # only the run reads through the spy, not the asserts below
        scoped.setattr(Path, "read_bytes", reading)
        receipt, fake, timeline = _one_codex_run(world, monkeypatch)

    assert receipt["result"] == "filed"
    assert seen == [("read", True), ("replace", True)]
    assert not _lock_is_held(lock)


@pytest.mark.parametrize("content", [
    {"schema_version": 1, "models": {}},
    {"models": {"openai-codex:gpt-9": "kept"}, "schema_version": 1, "z": [1, {"a": None}], "ä": "✓\u0000"},
], ids=["no-entries", "other-members-only"])
def test_a_valid_version_one_record_without_the_destination_gains_its_entry_and_keeps_the_rest(world, content):
    (world.root / RECORD).write_text(json.dumps(content, ensure_ascii=False), encoding="utf-8")

    assert _muc()._write_learned("openai-codex", SOL_NEW, ("low", "high"), _at(2026, 11)) is True

    expected = json.loads(json.dumps(content))
    expected["models"]["openai-codex:" + SOL_NEW] = _entry(("low", "high"), ("none", "medium", "xhigh", "max"),
                                                           _at(2026, 11))
    assert _learned(world) == expected


def test_an_entry_the_reader_ignores_at_the_destination_is_replaced_and_its_look_alikes_are_kept(world):
    from agent import model_effort_record

    destination = "openai-codex:" + SOL_NEW
    kept = {"openai-codex:GPT-6.2-Sol": "a look-alike key, not the reader's normalized one",
            "openai-codex:gpt-6.2-sol ": {"efforts": ["low"]},
            "anthropic:" + SOL_NEW: _entry(("low",), (), _at(2026, 9))}
    (world.root / RECORD).write_text(json.dumps({"schema_version": 1, "models": {**kept, destination: "not an entry"}}),
                                     encoding="utf-8")
    assert model_effort_record.lookup("openai-codex", SOL_NEW) is None  # the reader ignores what is stored there

    assert _muc()._write_learned("openai-codex", SOL_NEW, ("high",), _at(2026, 11)) is True

    assert _learned(world)["models"] == {
        **kept, destination: _entry(("high",), ("none", "low", "medium", "xhigh", "max"), _at(2026, 11))}
    assert model_effort_record.lookup("openai-codex", SOL_NEW).efforts == ("high",)


# ---------------------------------------------------------------------------
# The paths this card leaves as they were: no entry is written and no record lock is taken.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("effort,result", [("max", "passed"), ("minimal", "effort_unsupported")],
                         ids=["name-rule-accepts", "name-rule-refuses"])
def test_rows_without_level_data_keep_the_name_rule_and_write_no_entry_and_take_no_record_lock(
        world, monkeypatch, effort, result):
    x = _bearer("acct-placeholder-x")
    _catalog(monkeypatch, {SOL, SOL_NEW}, {SOL: 272_000, SOL_NEW: 272_000})

    receipt, fake, timeline = _codex_run(
        world, monkeypatch, routes=[(DEFAULT, "openai-codex", SOL, effort, "routine")], accounts={DEFAULT: x},
        catalogs={x: [_row(SOL), _row(SOL_NEW), _row(SOL_NEW, supported_reasoning_levels=[])]},
        capability_row=_muc()._capability_row)

    assert _results(receipt) == [(SOL, SOL_NEW, result)]
    assert receipt["result"] == ("filed" if result == "passed" else "nothing_filed")
    assert [call[3] for call in fake.probe_calls] == ([effort] if result == "passed" else [])
    assert not list(world.root.glob(RECORD + "*"))  # no entry, no staged file, no record lock


def test_a_list_of_ids_only_keeps_the_name_rule_and_writes_no_entry_and_takes_no_record_lock(world, monkeypatch):
    muc = _muc()
    _catalog(monkeypatch, {SOL, SOL_NEW}, {SOL: 272_000, SOL_NEW: 272_000})
    fake = Fake(routes=[(DEFAULT, "openai-codex", SOL, "max", "routine")],
                lists={("openai-codex", "codex"): (SOL, SOL_NEW, SOL_NEW)})

    receipt = _command(world, replace(fake.seams(muc), capabilities=muc._capability_row))

    assert _results(receipt) == [(SOL, SOL_NEW, "passed")] and receipt["result"] == "filed"
    assert [call[3] for call in fake.probe_calls] == ["max"]
    assert not list(world.root.glob(RECORD + "*"))


def test_another_providers_offer_writes_no_entry_and_takes_no_record_lock(world):
    fake = Fake(routes=[(PLANNER, "anthropic", OPUS, "max", "routine"), (BUSINESS, "anthropic", SONNET, "high", "routine")],
                lists={("anthropic", "gateway"): [OPUS, OPUS_NEW, OPUS_NEW, SONNET, SONNET_NEW]},
                capabilities={OPUS_NEW: (True, 200_000, frozenset(LOW_TO_HIGH))})

    receipt = _command(world, fake.seams(_muc()))

    assert _results(receipt) == [(OPUS, OPUS_NEW, "effort_unsupported"), (SONNET, SONNET_NEW, "passed")]
    assert receipt["result"] == "filed" and len(_suggestions(world)) == 1
    assert not list(world.root.glob(RECORD + "*"))


def test_a_codex_practice_run_with_an_agreed_set_writes_no_entry_and_takes_no_record_lock(world, monkeypatch):
    receipt, fake, timeline = _one_codex_run(world, monkeypatch, effort="high", argv=("--practice", DEFAULT),
                                             rows=[_row(SOL, *ALL_LEVELS)])

    assert receipt["result"] == "filed" and _results(receipt) == [(SOL, SOL, "passed")]
    assert [call[3] for call in fake.probe_calls] == ["high"]
    assert not list(world.root.glob(RECORD + "*"))
