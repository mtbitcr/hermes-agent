"""``kanban_ask_owner`` — real registry dispatch, real boards.

Every test runs under the exact environment the dispatcher injects into a
worker: ``HERMES_KANBAN_DB`` and ``HERMES_KANBAN_BOARD`` pinned to the worker's
own board, ``HERMES_KANBAN_TASK`` set to its card and ``HERMES_HOME`` pointing at
its profile home under the root, with two more boards beside its own. The
worker asks its one question through the registry. Each proof is read again
from the board store files by a separate read-only connection, never from the
tool's own answer. The tool is built as ``kanban_offer_design_options`` is
built, so a refusal is compared with that tool's refusal for the same caller,
and a refused value with the plain error of ``declare_owner_question`` itself.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import sqlite3
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from hermes_cli import kanban_added_test_file as atf
from hermes_cli.owner_questions import (
    MAX_CHOICE_LENGTH,
    MAX_CHOICES,
    MAX_QUESTION_LENGTH,
    REVIEW_LIMIT_CHOICES,
    STOPS,
    WORDS,
)

TOOL = "kanban_ask_owner"
MODEL = "kanban_offer_design_options"
DECLARED_EVENT = "owner_question_declared"
QUESTION = "Which page should I build first, the home page or the shop page?"
CHOICES = [
    {"n": 1, "sentence": "Build the home page first."},
    {"n": 2, "sentence": "Build the shop page first."},
]
ASK = {"question": QUESTION, "choices": CHOICES, "words": "optional"}
BOARDS = ("default", "own-board", "other-board")
CALLERS = ("worker", "delegated child", "no card", "not spawned by the dispatcher", "review task")
REFUSED_CALLERS = CALLERS[1:]
LISTED = {
    "worker": True,
    "delegated child": False,
    "no card": False,
    "not spawned by the dispatcher": False,
    "review task": True,
}


# ---------------------------------------------------------------------------
# Copied verbatim from tests/tools/test_kanban_tools.py (copied, not imported,
# so this file stands on its own).
# ---------------------------------------------------------------------------

def _kanban_worker_schema_names(monkeypatch):
    """Tool names a dispatcher-spawned worker actually sees.

    Mirrors model_tools' worker path: the ``kanban`` toolset is folded in for
    a dispatcher-owned worker, then each entry's own check_fn decides.
    """
    import tools.kanban_tools  # noqa: F401  (ensure registered)
    from tools.registry import invalidate_check_fn_cache, registry
    from toolsets import resolve_toolset

    invalidate_check_fn_cache()
    schema = registry.get_definitions(set(resolve_toolset("kanban")), quiet=True)
    names = {s["function"].get("name") for s in schema if "function" in s}
    invalidate_check_fn_cache()
    return {n for n in names if n and n.startswith("kanban_")}


# ---------------------------------------------------------------------------
# Helpers for this file
# ---------------------------------------------------------------------------

def _store_path(slug):
    """The board's own store file, resolved from its slug alone."""
    from hermes_cli import kanban_db as kb

    if slug == kb.DEFAULT_BOARD:
        return kb.kanban_home() / "kanban.db"
    return kb.board_dir(slug) / "kanban.db"


def _claimed_card(slug, title):
    """One card on board ``slug``, claimed by the dispatcher and running."""
    from hermes_cli import kanban_db as kb

    conn = kb.connect(board=slug)
    try:
        task_id = kb.create_task(conn, title=title, assignee="builder", board=slug)
        claimed = kb.claim_task(conn, task_id)
    finally:
        conn.close()
    assert claimed is not None and claimed.status == "running"
    return claimed


def _read(store, query, *params):
    """Rows of ``query`` as a separate read-only connection to ``store`` sees them."""
    conn = sqlite3.connect(f"{Path(store).resolve().as_uri()}?mode=ro", uri=True)
    try:
        return conn.execute(query, params).fetchall()
    finally:
        conn.close()


def _board_state(stores):
    """Per board: each card's (id, status, block_kind) and its declaration events."""
    return {
        slug: (
            _read(store, "SELECT id, status, block_kind FROM tasks ORDER BY id"),
            _read(
                store, "SELECT task_id, payload FROM task_events WHERE kind = ? ORDER BY id",
                DECLARED_EVENT,
            ),
        )
        for slug, store in stores.items()
    }


def _every_row(stores):
    """Per board: every row of every table, so that no write of any kind goes unseen."""
    whole = {}
    for slug, store in stores.items():
        tables = [
            name for (name,) in _read(
                store,
                "SELECT name FROM sqlite_master WHERE type = 'table' "
                "AND name NOT LIKE 'sqlite_%' ORDER BY name",
            )
        ]
        whole[slug] = {
            name: sorted(repr(row) for row in _read(store, f'SELECT * FROM "{name}"'))
            for name in tables
        }
    return whole


def _dispatch(name, args):
    from tools.registry import registry

    return json.loads(registry.dispatch(name, args))


def _the_one_declaration(worker):
    """The card and the four values of the only declaration on any board."""
    state = _board_state(worker.stores)
    assert state["default"][1] == [] and state["other-board"][1] == []
    ((declared_on, payload),) = state["own-board"][1]
    recorded = json.loads(payload)
    return declared_on, (
        recorded["stop"], recorded["question"], recorded["choices"], recorded["words"],
    )


def _the_kernels_message(worker, args):
    """What ``declare_owner_question`` itself says to the same four values, on the
    worker's own card with the worker's own run."""
    from hermes_cli import kanban_db as kb
    from hermes_cli.owner_questions import declare_owner_question

    conn = kb.connect(board="own-board")
    try:
        with pytest.raises(ValueError) as refused:
            declare_owner_question(
                conn, worker.mine.id, args.get("stop", "question"), args.get("question"),
                args.get("choices"), args.get("words"),
                board="own-board", expected_run_id=worker.mine.current_run_id,
            )
    finally:
        conn.close()
    return str(refused.value)


def _text_of(length, lead=""):
    """Plain words of exactly ``length`` characters, ending on a letter."""
    unit = "more words "
    text = (lead + unit * (length // len(unit) + 2))[:length]
    return text if text[-1].isalpha() else text[:-1] + "e"


def _question_at_the_limit():
    """A question of exactly the longest length, over two lines."""
    text = _text_of(MAX_QUESTION_LENGTH)
    at = text.index(" ", 120)
    return text[:at] + "\n" + text[at + 1:]


def _choices_at_the_limit():
    return [
        {"n": n, "sentence": _text_of(MAX_CHOICE_LENGTH, f"Choice {n} is ")}
        for n in range(1, MAX_CHOICES + 1)
    ]


def _numbered(count):
    return [{"n": n, "sentence": f"Build page number {n} first."} for n in range(1, count + 1)]


def _become_the_worker_of(card, monkeypatch):
    """Point the dispatcher's env at ``card``, a claimed card on ``own-board``."""
    from hermes_cli import kanban_db as kb

    monkeypatch.setenv("HERMES_KANBAN_TASK", card.id)
    monkeypatch.setenv("HERMES_KANBAN_RUN_ID", str(card.current_run_id))
    monkeypatch.setenv("HERMES_KANBAN_CLAIM_LOCK", card.claim_lock)
    monkeypatch.setenv(
        "HERMES_KANBAN_WORKSPACE", str(kb.workspaces_root(board="own-board") / card.id),
    )


def _become_the_worker_of_a_review_task(monkeypatch):
    """The dispatcher's worker of a review task of a pull request, on ``own-board``."""
    from hermes_cli import kanban_db as kb

    conn = kb.connect(board="own-board")
    try:
        task_id = kb.create_task(
            conn, title="review of the home page", assignee="builder",
            created_by=kb.REVIEW_TASK_CREATOR,
            idempotency_key="project-review:prj_home:2026-11-27:0", board="own-board",
        )
        review = kb.claim_task(conn, task_id)
    finally:
        conn.close()
    assert review is not None and review.status == "running"
    _become_the_worker_of(review, monkeypatch)
    return review


@pytest.fixture
def worker(tmp_path, monkeypatch):
    """Three boards under one root and the env the dispatcher's spawn gives
    the builder for its card on ``own-board``.
    """
    from hermes_cli import kanban_db as kb
    from hermes_cli.profiles import get_active_profile_name, resolve_profile_env
    from tools.registry import discover_builtin_tools

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    root = tmp_path / ".hermes"
    root.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(root))
    for key in (
        "HERMES_KANBAN_TASK", "HERMES_KANBAN_DB", "HERMES_KANBAN_BOARD",
        "HERMES_KANBAN_RUN_ID", "HERMES_KANBAN_CLAIM_LOCK",
        "HERMES_KANBAN_WORKSPACE", "HERMES_KANBAN_WORKSPACES_ROOT",
        "HERMES_KANBAN_ATTACHMENTS_ROOT", "HERMES_PROFILE", "HERMES_SESSION_ID",
    ):
        monkeypatch.delenv(key, raising=False)

    kb._INITIALIZED_PATHS.clear()
    kb.init_db()
    kb.create_board("own-board")
    kb.create_board("other-board")
    mine = _claimed_card("own-board", "home page build")
    sibling = _claimed_card("own-board", "menu page build")
    foreign = _claimed_card("other-board", "shop page build")
    default_card = _claimed_card(kb.DEFAULT_BOARD, "about page build")
    stores = {slug: _store_path(slug) for slug in BOARDS}
    workspaces = kb.workspaces_root(board="own-board")

    (root / "profiles" / "builder").mkdir(parents=True)
    profile_home = Path(resolve_profile_env("builder"))
    # The env the dispatcher's spawn gives a worker for a card on own-board.
    monkeypatch.setenv("HERMES_HOME", str(profile_home))
    monkeypatch.setenv("HERMES_KANBAN_TASK", mine.id)
    monkeypatch.setenv("HERMES_KANBAN_WORKSPACE", str(workspaces / mine.id))
    monkeypatch.setenv("HERMES_SESSION_SOURCE", "kanban")
    monkeypatch.setenv("HERMES_KANBAN_RUN_ID", str(mine.current_run_id))
    monkeypatch.setenv("HERMES_KANBAN_CLAIM_LOCK", mine.claim_lock)
    monkeypatch.setenv("HERMES_KANBAN_DB", str(stores["own-board"]))
    monkeypatch.setenv("HERMES_KANBAN_WORKSPACES_ROOT", str(workspaces))
    monkeypatch.setenv("HERMES_KANBAN_BOARD", "own-board")
    monkeypatch.setenv("HERMES_PROFILE", "builder")

    # Positive controls: the pin is live (the resolver hands back the own
    # store for any slug), the profile resolves from the env alone, the
    # built-in discovery imports the tool's module by name, and the worker's
    # schema lists the tool.
    assert kb.kanban_db_path(board="other-board") == stores["own-board"]
    assert get_active_profile_name() == "builder"
    assert "tools.kanban_ask_owner" in discover_builtin_tools()
    assert TOOL in _kanban_worker_schema_names(monkeypatch)
    return SimpleNamespace(
        root=root, profile_home=profile_home, stores=stores, mine=mine,
        sibling=sibling, foreign=foreign, default_card=default_card,
    )


@pytest.fixture
def caller(request, worker, monkeypatch):
    """The caller of the tool as one case of ``CALLERS``, for the whole test."""
    from agent.delegation_context import delegated_child_context, non_dispatcher_owned_context

    kind = request.param
    if kind == "no card":
        monkeypatch.delenv("HERMES_KANBAN_TASK")
    elif kind == "review task":
        _become_the_worker_of_a_review_task(monkeypatch)
    with contextlib.ExitStack() as contexts:
        if kind == "delegated child":
            contexts.enter_context(delegated_child_context())
        elif kind == "not spawned by the dispatcher":
            contexts.enter_context(non_dispatcher_owned_context())
        yield kind


# ---------------------------------------------------------------------------
# A worker on its own card
# ---------------------------------------------------------------------------

def test_the_worker_asks_the_owner_on_its_own_card_on_its_own_board(worker):
    before = _every_row(worker.stores)

    out = _dispatch(TOOL, ASK)

    assert out == {
        "ok": True,
        "task_id": worker.mine.id,
        "status": "blocked",
        "block_kind": "needs_input",
    }
    after = _every_row(worker.stores)
    # Only the worker's own board changed: its card alone is held, with one
    # declaration; every other card on every board is as it was.
    assert {slug: after[slug] for slug in ("default", "other-board")} == {
        slug: before[slug] for slug in ("default", "other-board")
    }
    own_cards, _ = _board_state(worker.stores)["own-board"]
    assert own_cards == sorted([
        (worker.mine.id, "blocked", "needs_input"),
        (worker.sibling.id, "running", None),
    ])
    declared_on, values = _the_one_declaration(worker)
    assert declared_on == worker.mine.id
    assert values == ("question", QUESTION, CHOICES, "optional")
    assert not (worker.profile_home / "kanban").exists()


def test_the_stop_is_question_when_it_is_not_given(worker):
    assert "stop" not in ASK

    out = _dispatch(TOOL, ASK)

    assert "error" not in out, out
    _, (stop, *_rest) = _the_one_declaration(worker)
    assert stop == "question"


def test_the_stop_review_limit_records_the_two_fixed_choices(worker):
    summary = (
        "The reviewer asked for three corrections: the title, the colours and "
        "the order of the menu."
    )

    out = _dispatch(TOOL, {
        "stop": "review_limit", "question": summary,
        "choices": CHOICES, "words": "required",
    })

    assert "error" not in out, out
    declared_on, values = _the_one_declaration(worker)
    assert declared_on == worker.mine.id
    # The worker's own choices and words are ignored; the two fixed choices
    # and optional words are recorded.
    assert values == (
        "review_limit",
        summary,
        [{"n": n, "sentence": sentence} for n, sentence in enumerate(REVIEW_LIMIT_CHOICES, start=1)],
        "optional",
    )
    own_cards, _ = _board_state(worker.stores)["own-board"]
    assert (worker.mine.id, "blocked", "needs_input") in own_cards


def test_a_question_with_no_choices_and_the_words_required_is_recorded(worker):
    out = _dispatch(TOOL, {"question": QUESTION, "choices": [], "words": "required"})

    assert "error" not in out, out
    declared_on, values = _the_one_declaration(worker)
    assert declared_on == worker.mine.id
    assert values == ("question", QUESTION, [], "required")
    own_cards, _ = _board_state(worker.stores)["own-board"]
    assert (worker.mine.id, "blocked", "needs_input") in own_cards


def test_the_recorded_question_is_exactly_the_four_values_the_worker_gave(worker):
    question, choices = _question_at_the_limit(), _choices_at_the_limit()
    assert len(question) == MAX_QUESTION_LENGTH and len(choices) == MAX_CHOICES
    assert {len(choice["sentence"]) for choice in choices} == {MAX_CHOICE_LENGTH}

    out = _dispatch(TOOL, {
        "stop": "question", "question": question, "choices": choices, "words": "required",
    })

    assert "error" not in out, out
    declared_on, values = _the_one_declaration(worker)
    assert declared_on == worker.mine.id
    assert values == ("question", question, choices, "required")


# Texts the kernel accepts and keeps as they come; a tool that tidies them up
# (strips, joins lines, squeezes spaces) records something the worker did not give.
VERBATIM = [
    pytest.param(f"  {QUESTION}  ", CHOICES, id="a-question-with-spaces-at-both-ends"),
    pytest.param(f"{QUESTION}\n", CHOICES, id="a-question-ending-on-a-new-line"),
    pytest.param("Quelle page faut-il construire d'abord ?", CHOICES, id="a-question-with-accents"),
    pytest.param(
        QUESTION,
        [
            {"n": 1, "sentence": "  Build the home page first.  "},
            {"n": 2, "sentence": "Build the shop  page first."},
        ],
        id="choices-with-extra-spaces",
    ),
]


@pytest.mark.parametrize(("question", "choices"), VERBATIM)
def test_a_text_the_kernel_keeps_as_it_comes_is_recorded_as_it_came(worker, question, choices):
    out = _dispatch(TOOL, {"question": question, "choices": choices, "words": "optional"})

    assert "error" not in out, out
    assert _the_one_declaration(worker) == (worker.mine.id, ("question", question, choices, "optional"))


def test_the_card_held_is_the_one_the_dispatcher_named_in_hermes_kanban_task(worker, monkeypatch):
    _become_the_worker_of(worker.sibling, monkeypatch)

    out = _dispatch(TOOL, ASK)

    assert "error" not in out, out
    own_cards, _ = _board_state(worker.stores)["own-board"]
    assert own_cards == sorted([
        (worker.mine.id, "running", None),
        (worker.sibling.id, "blocked", "needs_input"),
    ])
    assert _the_one_declaration(worker)[0] == worker.sibling.id


def test_under_the_dispatchers_env_the_question_lands_once_on_the_pinned_boards_own_card(
    worker, monkeypatch,
):
    from hermes_cli import kanban_db as kb

    # The exact env of a dispatcher's worker.
    assert os.environ["HERMES_KANBAN_DB"] == str(worker.stores["own-board"])
    assert os.environ["HERMES_KANBAN_BOARD"] == "own-board"
    assert os.environ["HERMES_KANBAN_TASK"] == worker.mine.id
    assert os.environ["HERMES_HOME"] == str(worker.profile_home)
    assert worker.profile_home.parent == worker.root / "profiles"
    hooks = []
    fire = kb._fire_kanban_lifecycle_hook

    def spy(event, task_id, **fields):
        hooks.append((event, task_id, fields.get("board")))
        return fire(event, task_id, **fields)

    monkeypatch.setattr(kb, "_fire_kanban_lifecycle_hook", spy)

    out = _dispatch(TOOL, ASK)

    assert "error" not in out, out
    # An independent count: every board store under the home, found by walking
    # the tree and not through the fixture's own list of stores.
    found = sorted(path.resolve() for path in worker.root.parent.rglob("kanban.db"))
    assert found == sorted(store.resolve() for store in worker.stores.values())
    declared = [
        (store, task_id)
        for store in found
        for (task_id,) in _read(
            store, "SELECT task_id FROM task_events WHERE kind = ?", DECLARED_EVENT,
        )
    ]
    assert declared == [(worker.stores["own-board"].resolve(), worker.mine.id)]
    assert not (worker.profile_home / "kanban").exists()
    # The owner's side is told the board the card is on.
    assert hooks == [("kanban_task_blocked", worker.mine.id, "own-board")]


# ---------------------------------------------------------------------------
# Callers and cards the tool refuses; nothing is written
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("caller", REFUSED_CALLERS, indirect=True)
def test_a_caller_the_design_options_tool_refuses_is_refused_the_same_way(worker, caller):
    before = _every_row(worker.stores)

    out = _dispatch(TOOL, ASK)
    model = _dispatch(MODEL, {})

    assert "error" in model and "ok" not in model  # the caller is one that tool refuses
    assert out == {"error": model["error"].replace(MODEL, TOOL)}
    assert _every_row(worker.stores) == before


@pytest.mark.parametrize("caller", CALLERS, indirect=True)
def test_the_checks_come_in_the_order_of_the_design_options_tool(worker, caller):
    # A stray task_id on top of the caller's own fault: the answer shows which check
    # comes first, and it is the one the design options tool gives for the same call.
    stray = worker.sibling.id
    before = _every_row(worker.stores)

    out = _dispatch(TOOL, {"task_id": stray, **ASK})
    model = _dispatch(MODEL, {"task_id": stray})

    assert "error" in model and "ok" not in model
    assert out == {"error": model["error"].replace(MODEL, TOOL)}
    assert _every_row(worker.stores) == before


def test_the_tool_takes_its_helpers_from_kanban_tools_as_the_design_options_tool_does():
    import tools.kanban_ask_owner as ask
    import tools.kanban_design_options as model
    import tools.kanban_tools as kanban_tools

    for name in (
        "_board_of_connection", "_connect", "_enforce_worker_task_ownership",
        "_is_delegated_child_context", "_is_dispatcher_owned_worker", "_ok",
        "_reject_delegated_child_mutation", "_worker_run_id",
    ):
        assert getattr(model, name) is getattr(kanban_tools, name), name
        assert getattr(ask, name) is getattr(kanban_tools, name), name


@pytest.mark.parametrize("target", ["sibling", "foreign", "default_card"])
def test_a_stray_task_id_naming_another_card_is_refused_and_nothing_is_written(worker, target):
    stray = {"task_id": getattr(worker, target).id, **ASK}
    before = _every_row(worker.stores)

    out = _dispatch(TOOL, stray)
    model = _dispatch(MODEL, {"task_id": stray["task_id"]})

    assert "error" in model and "ok" not in model
    assert out == {"error": model["error"].replace(MODEL, TOOL)}
    assert _every_row(worker.stores) == before


@pytest.mark.parametrize("run", ["stale", "absent"])
def test_a_run_that_is_not_the_cards_current_run_is_refused_and_nothing_is_written(
    worker, monkeypatch, run,
):
    if run == "absent":
        monkeypatch.delenv("HERMES_KANBAN_RUN_ID")
    else:
        monkeypatch.setenv("HERMES_KANBAN_RUN_ID", str(worker.mine.current_run_id + 1))
    before = _every_row(worker.stores)

    out = _dispatch(TOOL, ASK)

    assert "error" in out and "ok" not in out
    assert _every_row(worker.stores) == before


def test_a_second_question_on_a_held_card_is_refused_and_the_first_stays_alone(worker):
    first = _dispatch(TOOL, ASK)
    assert "error" not in first, first
    held = _every_row(worker.stores)

    out = _dispatch(TOOL, {
        "question": "Which colour should the buttons be?", "choices": [], "words": "required",
    })

    assert "error" in out and "ok" not in out
    assert _every_row(worker.stores) == held
    assert _the_one_declaration(worker) == (worker.mine.id, ("question", QUESTION, CHOICES, "optional"))


# ---------------------------------------------------------------------------
# Values the kernel refuses come back as its plain error; nothing is written
# ---------------------------------------------------------------------------

def test_five_choices_come_back_as_the_plain_error_and_nothing_is_written(worker):
    args = {**ASK, "choices": _numbered(MAX_CHOICES + 1)}
    before = _every_row(worker.stores)

    out = _dispatch(TOOL, args)

    assert _every_row(worker.stores) == before
    message = _the_kernels_message(worker, args)
    assert f"0 to {MAX_CHOICES}" in message
    assert out == {"error": f"{TOOL}: {message}"}
    assert _every_row(worker.stores) == before


REFUSED_VALUES = [
    pytest.param({**ASK, "stop": "pause"}, id="a-stop-that-is-not-offered"),
    pytest.param({"question": QUESTION, "choices": CHOICES}, id="no-words"),
    pytest.param({"question": QUESTION, "words": "required"}, id="no-choices-key"),
    pytest.param({**ASK, "choices": [], "words": "optional"}, id="no-choices-and-optional-words"),
    pytest.param(
        {**ASK, "choices": [{**CHOICES[0], "picture": "calm"}]}, id="a-choice-with-an-extra-key",
    ),
    pytest.param(
        {**ASK, "choices": [{"n": 2, "sentence": CHOICES[0]["sentence"]}]},
        id="choices-not-numbered-from-one",
    ),
    pytest.param(
        {**ASK, "choices": [{"n": 1, "sentence": "Build the home page.\nThen the shop page."}]},
        id="a-choice-over-two-lines",
    ),
    pytest.param({**ASK, "question": _text_of(MAX_QUESTION_LENGTH + 1)}, id="a-question-over-the-limit"),
    pytest.param(
        {**ASK, "question": "Please open /home/user/site/index.html and tell me what to fix first."},
        id="a-path-in-the-question",
    ),
]


@pytest.mark.parametrize("args", REFUSED_VALUES)
def test_a_value_the_kernel_refuses_comes_back_as_its_plain_error(worker, args):
    before = _every_row(worker.stores)

    out = _dispatch(TOOL, args)

    assert _every_row(worker.stores) == before
    assert out == {"error": f"{TOOL}: {_the_kernels_message(worker, args)}"}
    assert _every_row(worker.stores) == before


def test_an_unexpected_failure_comes_back_as_the_tool_error_and_nothing_is_written(
    worker, monkeypatch,
):
    import hermes_cli.owner_questions as owner_questions

    def unavailable(*args, **kwargs):
        raise RuntimeError("the board store is busy")

    monkeypatch.setattr(owner_questions, "declare_owner_question", unavailable)
    before = _every_row(worker.stores)

    out = _dispatch(TOOL, ASK)

    assert out == {"error": f"{TOOL}: the board store is busy"}
    assert _every_row(worker.stores) == before


# ---------------------------------------------------------------------------
# Listing, schema and toolsets
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("caller", CALLERS, indirect=True)
def test_the_tool_is_listed_to_the_same_callers_as_the_design_options_tool(
    worker, caller, monkeypatch,
):
    from tools.registry import registry

    ask, model = registry.get_entry(TOOL).check_fn, registry.get_entry(MODEL).check_fn
    assert bool(model()) is LISTED[caller]  # the case really is the case it names
    assert bool(ask()) == bool(model())
    names = _kanban_worker_schema_names(monkeypatch)
    assert (TOOL in names) == (MODEL in names) == LISTED[caller]


def _schema():
    from tools.kanban_tools_schemas import KANBAN_ASK_OWNER_SCHEMA

    return KANBAN_ASK_OWNER_SCHEMA


def _descriptions_of(schema):
    """Every description in the schema, joined, in lower case."""
    found = []

    def walk(node):
        if isinstance(node, dict):
            for key, value in node.items():
                if key == "description" and isinstance(value, str):
                    found.append(value)
                else:
                    walk(value)
        elif isinstance(node, (list, tuple)):
            for item in node:
                walk(item)

    walk(schema)
    return " ".join(found).lower()


def test_the_schema_names_the_five_parameters_and_no_other():
    schema = _schema()

    assert schema["name"] == TOOL
    parameters = schema["parameters"]
    properties = parameters["properties"]
    assert set(properties) == {"question", "choices", "words", "stop", "path"}
    assert "task_id" not in properties and "board" not in properties
    assert set(parameters["required"]) == {"question", "choices", "words"}
    assert properties["question"]["type"] == "string"
    assert properties["choices"]["type"] == "array"
    entry = properties["choices"]["items"]
    assert set(entry["properties"]) == {"n", "sentence"}
    assert set(entry["required"]) == {"n", "sentence"}
    assert all(value in properties["words"]["description"] for value in WORDS)
    assert all(value in properties["stop"]["description"] for value in STOPS)


def test_the_schema_tells_the_worker_the_rules_of_the_owner():
    text = _descriptions_of(_schema())

    for phrase in (
        "plain words", "not a programmer",
        "file path", "card id", "model name",
        f"at most {MAX_QUESTION_LENGTH} characters",
        f"at most {MAX_CHOICES} choices",
        f"one line of at most {MAX_CHOICE_LENGTH} characters",
        "review_limit", "review round limit", "summary of the corrections",
        "held for the owner", "end the turn",
    ):
        assert phrase in text, phrase
    assert str(MAX_QUESTION_LENGTH) in re.findall(r"\d+", text)
    assert str(MAX_CHOICE_LENGTH) in re.findall(r"\d+", text)


def test_the_schema_says_one_line_and_not_one_sentence():
    text = _descriptions_of(_schema())

    assert "one line" in text
    assert "one sentence" not in text


def _lists_holding(name):
    import toolsets

    return sorted(
        [f"TOOLSETS[{key!r}]" for key, spec in toolsets.TOOLSETS.items() if name in spec.get("tools", ())]
        + [
            attr for attr in ("_HERMES_CORE_TOOLS", "_HERMES_WEBHOOK_SAFE_TOOLS")
            if name in getattr(toolsets, attr)
        ]
    )


def test_the_name_is_in_the_kanban_toolset_and_in_the_lists_of_the_design_options_tool():
    from tools.registry import registry
    from toolsets import resolve_toolset

    import tools.kanban_ask_owner  # noqa: F401  (ensure registered)

    assert registry.get_toolset_for_tool(TOOL) == "kanban"
    assert TOOL in resolve_toolset("kanban", include_registry=False)
    # The design options tool is in the core list and in the kanban toolset;
    # the new name is in those two lists and in no other.
    assert {"TOOLSETS['kanban']", "_HERMES_CORE_TOOLS"} <= set(_lists_holding(MODEL))
    assert _lists_holding(TOOL) == _lists_holding(MODEL)


@pytest.mark.usefixtures("worker")
@pytest.mark.parametrize("platform", ["cli", "cron"])
def test_a_saved_toolset_list_still_recovers_the_kanban_toolset(platform):
    from hermes_cli.tools_config import _get_platform_tools
    from toolsets import resolve_toolset

    # The worker's spawn pin and a cron run take their toolsets from the
    # platform resolution. With the tool in the kanban toolset, a profile
    # that saved its own list still gets kanban back, and every kanban tool with it.
    saved = {"platform_toolsets": {platform: ["terminal", "web"]}}

    enabled = _get_platform_tools(saved, platform)

    assert {"terminal", "web", "kanban"} <= enabled
    offered = {name for toolset in enabled for name in resolve_toolset(toolset)}
    assert {"kanban_complete", "kanban_block", TOOL} <= offered


# ---------------------------------------------------------------------------
# Card F2: the stop test_file, through the registry, on the worker's own card.
# The platform checks the path with the check of card F1 against a real git
# repository, and records the path, the blob and the base as data of the
# declaration, never as text.
# ---------------------------------------------------------------------------

TEST_FILE = "tests/hermes_cli/test_sign_up_form.py"
MULTIBYTE_FILE = "tests/hermes_cli/test_café_日本語.py"
FILE_QUESTION = (
    "Raphael wants to add the check of the sign up form to this work, "
    "because the form cannot be shown without it. May it?"
)
FILE_CHOICES = [{"n": 1, "sentence": "Add this one check to this work."}]
FILE_KEYS = [
    "object", "schema_version", "stop", "question", "choices", "words", "path", "blob", "base",
]
REVIEW_RUN_SENTENCE = (
    "This work is in a review, so no check can be added to it and the work needs a replacement as before."
)
NEEDS_A_PATH = "the stop test_file needs the path of one test file"
ONLY_FOR_A_FILE = "the path is only for the stop test_file"
# What a model sends: the schema asks for choices and words on every call.
ASK_FILE = {
    "stop": "test_file", "question": FILE_QUESTION, "choices": CHOICES, "words": "required",
    "path": TEST_FILE,
}


def _git(root, *args):
    """One real git command in *root*, with a configuration of its own."""
    env = {name: value for name, value in os.environ.items() if not name.startswith("GIT_")}
    env.update(
        GIT_CONFIG_GLOBAL="/dev/null", GIT_CONFIG_NOSYSTEM="1",
        GIT_AUTHOR_NAME="Builder", GIT_AUTHOR_EMAIL="builder@example.com",
        GIT_COMMITTER_NAME="Builder", GIT_COMMITTER_EMAIL="builder@example.com",
    )
    done = subprocess.run(["git", "-C", str(root), *args], env=env, capture_output=True, check=True)
    return done.stdout.decode("utf-8").strip()


def _blob_id_of(data):
    """The id git gives a file of these bytes, worked out without git."""
    return hashlib.sha1(b"blob %d\x00" % len(data) + data).hexdigest()


@pytest.fixture
def site(tmp_path):
    """A real git repository. Its first commit, the card's base, holds the card's source
    file, a test file, a test file with a multibyte name, an executable test file and a
    link named like a test file; a second commit adds one more test file."""
    root = tmp_path / "site"
    (root / "hermes_cli").mkdir(parents=True)
    (root / "tests" / "hermes_cli").mkdir(parents=True)
    _git(root, "init", "-q")
    contents = {
        "hermes_cli/sign_up_form.py": b"def form():\n    return 'form'\n",
        TEST_FILE: b"def test_form():\n    assert True\n",
        MULTIBYTE_FILE: b"def test_accents():\n    assert True\n",
        "tests/hermes_cli/test_run_script.py": b"def test_script():\n    assert True\n",
    }
    for name, data in contents.items():
        (root / name).write_bytes(data)
    (root / "tests/hermes_cli/test_run_script.py").chmod(0o755)
    (root / "tests/hermes_cli/test_link.py").symlink_to("test_sign_up_form.py")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "base")
    base = _git(root, "rev-parse", "HEAD")
    (root / "tests/hermes_cli/test_added_later.py").write_bytes(b"def test_later():\n    assert True\n")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "later")
    return SimpleNamespace(root=os.path.realpath(root), base=base, contents=contents)


def _set_columns(card_id, *, base, workspace, owned=("hermes_cli/sign_up_form.py",), project="site"):
    """The columns the check of an added test file reads, set with SQL on the worker's own
    board: the card's scope (a list, or None for the whole project), its project, its base
    commit and its checkout."""
    from hermes_cli import kanban_db as kb

    conn = kb.connect(board="own-board")
    try:
        with kb.write_txn(conn):
            conn.execute(
                "UPDATE tasks SET owned_paths = ?, project_id = ?, base_commit = ?,"
                " workspace_path = ? WHERE id = ?",
                (None if owned is None else json.dumps(list(owned)), project, base, workspace, card_id),
            )
    finally:
        conn.close()


@pytest.fixture
def file_worker(worker, site):
    """The worker, whose card is a card of the project ``site`` that owns one source file,
    with the repository ``site`` as its checkout and the first commit as its base."""
    _set_columns(worker.mine.id, base=site.base, workspace=site.root)
    return worker


def _the_one_payload(worker):
    """The card and the whole payload of the only declaration on any board."""
    state = _board_state(worker.stores)
    assert state["default"][1] == [] and state["other-board"][1] == []
    ((declared_on, payload),) = state["own-board"][1]
    return declared_on, json.loads(payload)


def _the_hold_reason(worker, card):
    """The reason of the event that held *card*, as a separate connection reads it."""
    payloads = _read(
        worker.stores["own-board"],
        "SELECT payload FROM task_events WHERE task_id = ? AND kind = 'blocked' ORDER BY id",
        card.id,
    )
    ((payload,),) = payloads
    return json.loads(payload)["reason"]


def _cells_holding(stores, text):
    """(board, table, column) of every cell of every board that holds *text*, as it was
    typed or as JSON writes it, read by separate read-only connections."""
    wanted = {text, json.dumps(text)[1:-1]}
    found = []
    for slug, store in stores.items():
        tables = [
            name for (name,) in _read(
                store,
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'",
            )
        ]
        for table in tables:
            for column in [row[1] for row in _read(store, f'PRAGMA table_info("{table}")')]:
                for (value,) in _read(store, f'SELECT "{column}" FROM "{table}"'):
                    if isinstance(value, bytes):
                        value = value.decode("utf-8", "replace")
                    if isinstance(value, str) and any(piece in value for piece in wanted):
                        found.append((slug, table, column))
    return found


def _git_reads(monkeypatch, entry=("100644", "ab" * 20)):
    """Stand in for git's read of the base: every call, and the entry it answers, or the
    error it raises."""
    seen = SimpleNamespace(calls=[], entry=entry)

    def read(worktree, base_commit, path):
        seen.calls.append((worktree, base_commit, path))
        if isinstance(seen.entry, BaseException):
            raise seen.entry
        return seen.entry

    monkeypatch.setattr(atf, "_git_read_base_entry", read)
    return seen


def _the_kernels_message_for_a_file(worker, args):
    """What ``declare_owner_question`` itself says to the same values for the stop
    test_file, on the worker's own card with the worker's own run."""
    from hermes_cli import kanban_db as kb
    from hermes_cli.owner_questions import declare_owner_question

    conn = kb.connect(board="own-board")
    try:
        with pytest.raises(ValueError) as refused:
            declare_owner_question(
                conn, worker.mine.id, "test_file", args.get("question"),
                args.get("choices"), args.get("words"), path=args.get("path"),
                board="own-board", expected_run_id=worker.mine.current_run_id,
            )
    finally:
        conn.close()
    return str(refused.value)


def _a_card_a_reviewer_claimed(monkeypatch, site):
    """The card of a worker whose run a reviewer claimed from the review lane, on
    ``own-board``, with the columns of :func:`file_worker`, so that only the lane stands in
    the way. The env is that of its worker."""
    from hermes_cli import kanban_db as kb

    conn = kb.connect(board="own-board")
    try:
        card_id = kb.create_task(conn, title="rework of the form", assignee="builder", board="own-board")
        first = kb.claim_task(conn, card_id)
        assert first is not None
        kb.request_review(conn, card_id, summary="ready", expected_run_id=first.current_run_id)
        claimed = kb.claim_review_task(conn, card_id)
        assert claimed is not None and claimed.status == "running"
        assert kb.run_claimed_from_review(conn, card_id, claimed.current_run_id) is True
    finally:
        conn.close()
    _set_columns(card_id, base=site.base, workspace=site.root)
    monkeypatch.setenv("HERMES_KANBAN_TASK", card_id)
    monkeypatch.setenv("HERMES_KANBAN_RUN_ID", str(claimed.current_run_id))
    return claimed


def test_card_f2_the_worker_asks_for_one_test_file_and_the_platform_records_it_and_holds_the_card(
    file_worker, site,
):
    """Card F2, points 8, 10, 11 and 13: the tool gives the path through; the card is held
    with the question as the reason; one declaration of nine keys, in order, holds the path,
    the blob git gives for it at the base and the base; no other board changes."""
    worker = file_worker
    before = _every_row(worker.stores)

    out = _dispatch(TOOL, ASK_FILE)

    assert out == {
        "ok": True,
        "task_id": worker.mine.id,
        "status": "blocked",
        "block_kind": "needs_input",
    }
    after = _every_row(worker.stores)
    assert {slug: after[slug] for slug in ("default", "other-board")} == {
        slug: before[slug] for slug in ("default", "other-board")
    }
    own_cards, _ = _board_state(worker.stores)["own-board"]
    assert own_cards == sorted([
        (worker.mine.id, "blocked", "needs_input"),
        (worker.sibling.id, "running", None),
    ])
    declared_on, payload = _the_one_payload(worker)
    assert declared_on == worker.mine.id
    assert list(payload) == FILE_KEYS
    assert payload == {
        "object": "hermes.owner_workspace.owner_question",
        "schema_version": 1,
        "stop": "test_file",
        "question": FILE_QUESTION,
        "choices": FILE_CHOICES,
        "words": "optional",
        "path": TEST_FILE,
        "blob": _git(site.root, "rev-parse", f"{site.base}:{TEST_FILE}"),
        "base": site.base,
    }
    assert payload["blob"] == _blob_id_of(site.contents[TEST_FILE])
    assert _the_hold_reason(worker, worker.mine) == FILE_QUESTION
    assert not (worker.profile_home / "kanban").exists()


@pytest.mark.parametrize(
    "extra",
    [
        pytest.param({}, id="no-choices-and-no-words"),
        pytest.param({"choices": [], "words": "required"}, id="no-choices-and-the-words-required"),
        pytest.param({"choices": CHOICES, "words": "optional"}, id="two-choices-of-its-own"),
        pytest.param({"choices": None, "words": None}, id="choices-and-words-that-are-none"),
    ],
)
def test_card_f2_the_worker_s_choices_and_words_are_ignored_for_the_stop_test_file(
    file_worker, extra,
):
    """Card F2, point 10: the one fixed choice and the words ``optional`` are recorded
    whatever the worker sent for them, or left out."""
    args = {"stop": "test_file", "question": FILE_QUESTION, "path": TEST_FILE, **extra}

    out = _dispatch(TOOL, args)

    assert "error" not in out, out
    _, payload = _the_one_payload(file_worker)
    assert payload["choices"] == FILE_CHOICES and payload["words"] == "optional"
    assert list(payload) == FILE_KEYS


def test_card_f2_the_path_the_blob_and_the_base_are_data_of_the_declaration_and_in_no_text(
    file_worker, site,
):
    """Card F2, point 13: no reason, question, event of the hold or comment of any board
    holds the path or the blob, and the base is in the declaration and in the card's own
    column only."""
    worker = file_worker
    blob = _blob_id_of(site.contents[TEST_FILE])
    comments_before = [
        _read(store, "SELECT COUNT(*) FROM task_comments") for store in worker.stores.values()
    ]

    out = _dispatch(TOOL, ASK_FILE)

    assert "error" not in out, out
    assert _cells_holding(worker.stores, TEST_FILE) == [("own-board", "task_events", "payload")]
    assert _cells_holding(worker.stores, blob) == [("own-board", "task_events", "payload")]
    assert sorted(_cells_holding(worker.stores, site.base)) == [
        ("own-board", "task_events", "payload"), ("own-board", "tasks", "base_commit"),
    ]
    assert [
        _read(store, "SELECT COUNT(*) FROM task_comments") for store in worker.stores.values()
    ] == comments_before
    assert TEST_FILE not in _the_hold_reason(worker, worker.mine)


def test_card_f2_a_multibyte_path_is_recorded_as_it_was_given_and_is_in_no_text(file_worker, site):
    """Card F2, points 11 d and 13, multibyte text: git is asked for the path as given, and
    the declaration holds it code point for code point, wherever JSON writes it."""
    worker = file_worker

    out = _dispatch(TOOL, {**ASK_FILE, "path": MULTIBYTE_FILE})

    assert "error" not in out, out
    _, payload = _the_one_payload(worker)
    assert list(payload) == FILE_KEYS
    assert payload["path"] == MULTIBYTE_FILE
    assert payload["blob"] == _git(site.root, "rev-parse", f"{site.base}:{MULTIBYTE_FILE}")
    assert payload["blob"] == _blob_id_of(site.contents[MULTIBYTE_FILE])
    assert _cells_holding(worker.stores, MULTIBYTE_FILE) == [("own-board", "task_events", "payload")]


# case -> (columns of the card, path, code of the closed list that refuses it).
REFUSED_FILES = {
    "a source file": ({}, "hermes_cli/sign_up_form_helper.py", "not_test_file"),
    "a helper of the tests": ({}, "tests/hermes_cli/conftest.py", "not_test_file"),
    "a path with a dot in front": ({}, "./" + TEST_FILE, "not_canonical"),
    "an absolute path": ({}, "/" + TEST_FILE, "not_canonical"),
    "an empty path": ({}, "", "not_canonical"),
    "a path with a NUL": ({}, "tests/hermes_cli/test_sign\x00_up_form.py", "not_canonical"),
    "a file the card owns": (
        {"owned": ("hermes_cli/sign_up_form.py", TEST_FILE)}, TEST_FILE, "already_owned",
    ),
    "a file in a folder the card owns": (
        {"owned": ("hermes_cli/sign_up_form.py", "tests/hermes_cli")}, TEST_FILE, "already_owned",
    ),
    "a file added after the base": ({}, "tests/hermes_cli/test_added_later.py", "not_at_base"),
    "a file that is nowhere": ({}, "tests/hermes_cli/test_nothing.py", "not_at_base"),
    "a link named like a test file": ({}, "tests/hermes_cli/test_link.py", "not_at_base"),
    "an executable test file": ({}, "tests/hermes_cli/test_run_script.py", "not_at_base"),
}


@pytest.mark.parametrize("case", sorted(REFUSED_FILES))
def test_card_f2_a_path_the_closed_list_refuses_comes_back_as_its_code_and_sentence(
    file_worker, site, case,
):
    """Card F2, points 11 d and 12: the tool error is ``"<code>: <sentence>"`` of the check
    of card F1, and no board holds a new row of any table."""
    columns, path, code = REFUSED_FILES[case]
    _set_columns(file_worker.mine.id, base=site.base, workspace=site.root, **columns)
    before = _every_row(file_worker.stores)

    out = _dispatch(TOOL, {**ASK_FILE, "path": path})

    assert out == {"error": f"{TOOL}: {code}: {atf.SENTENCES[code]}"}
    assert _every_row(file_worker.stores) == before
    own_cards, declarations = _board_state(file_worker.stores)["own-board"]
    assert (file_worker.mine.id, "running", None) in own_cards
    assert declarations == []


def test_card_f2_a_run_claimed_from_the_review_lane_comes_back_as_review_run(
    file_worker, site, monkeypatch,
):
    """Card F2, points 11 c and 12: the reviewer's run may not ask for a file, though the
    check of the path would pass on this card; nothing is written on any board."""
    from hermes_cli import kanban_db as kb

    claimed = _a_card_a_reviewer_claimed(monkeypatch, site)
    conn = kb.connect(board="own-board")
    try:
        assert atf.check_added_test_file(conn, claimed.id, TEST_FILE) == atf.AddedTestFileCheck(
            True, "ok", _blob_id_of(site.contents[TEST_FILE]),
        )
    finally:
        conn.close()
    before = _every_row(file_worker.stores)

    out = _dispatch(TOOL, ASK_FILE)

    assert out == {"error": f"{TOOL}: review_run: {REVIEW_RUN_SENTENCE}"}
    assert _every_row(file_worker.stores) == before


@pytest.mark.parametrize("stop", [None, "question", "review_limit"])
@pytest.mark.parametrize("path", [TEST_FILE, "", 7], ids=["a test file", "an empty path", "a number"])
def test_card_f2_a_path_with_another_stop_comes_back_refused_and_nothing_is_written(
    file_worker, stop, path,
):
    """Card F2, point 9: the path is for the stop test_file alone, whatever it holds."""
    args = {**ASK, "path": path}
    if stop is not None:
        args["stop"] = stop
    before = _every_row(file_worker.stores)

    out = _dispatch(TOOL, args)

    assert out == {"error": f"{TOOL}: {ONLY_FOR_A_FILE}"}
    assert _every_row(file_worker.stores) == before


NOT_A_PATH = {
    "no path": None,
    "a path that is none": None,
    "a number": 7,
    "zero": 0,
    "a negative number": -1,
    "a boolean": True,
    "a list of paths": [TEST_FILE],
    "an object": {"path": TEST_FILE},
    "bytes": TEST_FILE.encode(),
}


@pytest.mark.parametrize("case", sorted(NOT_A_PATH))
def test_card_f2_a_path_that_is_not_a_string_comes_back_refused_and_git_is_not_asked(
    file_worker, monkeypatch, case,
):
    """Card F2, point 11 b: the stop test_file needs a path that is a string."""
    args = {key: value for key, value in ASK_FILE.items() if key != "path"}
    if case != "no path":
        args["path"] = NOT_A_PATH[case]
    git = _git_reads(monkeypatch)
    before = _every_row(file_worker.stores)

    out = _dispatch(TOOL, args)

    assert out == {"error": f"{TOOL}: {NEEDS_A_PATH}"}
    assert _every_row(file_worker.stores) == before
    assert git.calls == []


def test_card_f2_a_stop_that_is_not_offered_comes_back_with_the_three_stops_named(file_worker):
    """Card F2, point 7: the refusal of an unknown stop names the three stops."""
    before = _every_row(file_worker.stores)

    out = _dispatch(TOOL, {**ASK, "stop": "pause"})

    assert out == {"error": f'{TOOL}: stop must be "question", "review_limit" or "test_file"'}
    assert _every_row(file_worker.stores) == before


REFUSED_FILE_QUESTIONS = {
    "no question": None,
    "an empty question": "",
    "a question over 500 code points": _text_of(MAX_QUESTION_LENGTH + 1),
    "a question that names the path": f"May Raphael add {TEST_FILE} to this work, please?",
    "a question that names a file path": "May Raphael open /home/user/site/index.html first?",
    "a question with a NUL": "May Raphael add the check\x00 of the sign up form?",
    "a question that is not text": 7,
}


@pytest.mark.parametrize("case", sorted(REFUSED_FILE_QUESTIONS))
def test_card_f2_a_question_the_kernel_refuses_comes_back_as_its_plain_error_and_nothing_is_written(
    file_worker, case,
):
    """Card F2, points 10 and 11 e: the question of the stop test_file has the rules of an
    ordinary question; the path was good, and still nothing is written."""
    args = {**ASK_FILE, "question": REFUSED_FILE_QUESTIONS[case]}
    before = _every_row(file_worker.stores)

    out = _dispatch(TOOL, args)

    assert _every_row(file_worker.stores) == before
    message = _the_kernels_message_for_a_file(file_worker, args)
    assert out == {"error": f"{TOOL}: {message}"}
    assert not any(message.startswith(f"{code}:") for code in atf.SENTENCES)
    assert _every_row(file_worker.stores) == before


def test_card_f2_a_question_of_500_code_points_of_multibyte_text_is_recorded_as_it_came(file_worker):
    """Card F2, point 10: the limit counts code points, as for an ordinary question."""
    question = ("Faut-il ajouter le test de la page d'inscription à café ? " * 20)[:499] + "?"
    assert len(question) == MAX_QUESTION_LENGTH and len(question.encode()) > MAX_QUESTION_LENGTH

    out = _dispatch(TOOL, {**ASK_FILE, "question": question})

    assert "error" not in out, out
    _, payload = _the_one_payload(file_worker)
    assert payload["question"] == question
    assert _the_hold_reason(file_worker, file_worker.mine) == question


def test_card_f2_an_unexpected_failure_of_the_read_of_git_comes_back_as_the_tool_error(
    file_worker, site, monkeypatch,
):
    """Card F2, point 11 d: a read that raises ends the call, with the tool error, and
    nothing is written."""
    git = _git_reads(monkeypatch, entry=RuntimeError("git is busy"))
    before = _every_row(file_worker.stores)

    out = _dispatch(TOOL, ASK_FILE)

    assert out == {"error": f"{TOOL}: git is busy"}
    assert git.calls == [(site.root, site.base, TEST_FILE)]
    assert _every_row(file_worker.stores) == before


@pytest.mark.parametrize("failing", ["the event", "the hold"])
def test_card_f2_a_write_that_fails_after_the_check_passed_rolls_back_and_comes_back_as_the_tool_error(
    file_worker, monkeypatch, failing,
):
    """Card F2, point 11 e: the check passed and the store was opened; the write then fails,
    on the event or, with the event written, on the hold. Nothing stays on any board."""
    from hermes_cli import kanban_db as kb

    def broken(*args, **kwargs):
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(kb, "_append_event" if failing == "the event" else "_block_task_within_txn", broken)
    before = _every_row(file_worker.stores)

    out = _dispatch(TOOL, ASK_FILE)

    assert out == {"error": f"{TOOL}: disk I/O error"}
    assert _every_row(file_worker.stores) == before
    own_cards, declarations = _board_state(file_worker.stores)["own-board"]
    assert (file_worker.mine.id, "running", None) in own_cards
    assert declarations == []


def test_card_f2_a_run_id_the_dispatcher_did_not_give_is_refused_before_git_is_asked(
    file_worker, monkeypatch,
):
    """Card F2, point 11 a: the check of the run id comes first, as on main."""
    monkeypatch.delenv("HERMES_KANBAN_RUN_ID")
    git = _git_reads(monkeypatch)
    before = _every_row(file_worker.stores)

    out = _dispatch(TOOL, ASK_FILE)

    assert out == {
        "error": f"{TOOL}: the worker's run id is required: the whole number of at least 1 "
        "its dispatcher gave it",
    }
    assert _every_row(file_worker.stores) == before
    assert git.calls == []


def test_card_f2_a_run_that_is_not_the_cards_current_run_is_refused_by_the_write_transaction(
    file_worker, monkeypatch,
):
    """Card F2, points 11 a and 11 e: a whole number that is not the card's current run
    passes the check of the run id as on main, and the check of the path; the write
    transaction then refuses it with the message of main, and nothing is written."""
    monkeypatch.setenv("HERMES_KANBAN_RUN_ID", str(file_worker.mine.current_run_id + 1))
    _git_reads(monkeypatch)
    before = _every_row(file_worker.stores)

    out = _dispatch(TOOL, ASK_FILE)

    assert out == {
        "error": f"{TOOL}: task {file_worker.mine.id!r} cannot wait for the owner's answer: "
        "it is not running, or this run is not its current run",
    }
    assert _every_row(file_worker.stores) == before


@pytest.mark.parametrize("target", ["sibling", "foreign", "default_card"])
def test_card_f2_a_stray_task_id_naming_another_card_is_refused_before_git_is_asked(
    file_worker, monkeypatch, target,
):
    stray = {"task_id": getattr(file_worker, target).id, **ASK_FILE}
    git = _git_reads(monkeypatch)
    before = _every_row(file_worker.stores)

    out = _dispatch(TOOL, stray)
    model = _dispatch(MODEL, {"task_id": stray["task_id"]})

    assert "error" in model and "ok" not in model
    assert out == {"error": model["error"].replace(MODEL, TOOL)}
    assert _every_row(file_worker.stores) == before
    assert git.calls == []


def test_card_f2_a_held_card_cannot_ask_for_a_file_and_the_first_question_stays_alone(file_worker):
    first = _dispatch(TOOL, ASK_FILE)
    assert "error" not in first, first
    held = _every_row(file_worker.stores)

    out = _dispatch(TOOL, {**ASK_FILE, "question": "May Raphael add the other check as well?"})

    assert "error" in out and "ok" not in out
    assert _every_row(file_worker.stores) == held
    _, payload = _the_one_payload(file_worker)
    assert payload["question"] == FILE_QUESTION


def _cards_of_the_project(stores):
    """The cards of the project ``site`` on each of *stores*, counted by a separate
    read-only connection to each store file."""
    return {
        store: [task_id for (task_id,) in _read(
            store, "SELECT id FROM tasks WHERE project_id = ? ORDER BY id", "site",
        )]
        for store in stores
    }


def test_card_f2_under_the_dispatchers_env_the_check_finds_the_project_of_the_card_and_its_repository(
    file_worker, site, monkeypatch,
):
    """Card F2 under the exact env of a dispatcher's worker (``HERMES_KANBAN_DB`` and
    ``HERMES_KANBAN_BOARD`` pinned to its own board, ``HERMES_KANBAN_TASK`` set,
    ``HERMES_HOME`` its profile home under the root) and a real git repository.

    The check of card F1 reads the board of the connection and git, nothing else: it finds
    the other cards of the card's project on that board, and the repository the card
    works in, at the card's base. Each refusal below could only come from that reading,
    and the question lands once, on the worker's own card."""
    from hermes_cli import kanban_db as kb

    worker = file_worker
    assert os.environ["HERMES_KANBAN_DB"] == str(worker.stores["own-board"])
    assert os.environ["HERMES_KANBAN_BOARD"] == "own-board"
    assert os.environ["HERMES_KANBAN_TASK"] == worker.mine.id
    assert os.environ["HERMES_HOME"] == str(worker.profile_home)
    assert worker.profile_home.parent == worker.root / "profiles"
    hooks = []
    fire = kb._fire_kanban_lifecycle_hook

    def spy(event, task_id, **fields):
        hooks.append((event, task_id, fields.get("board")))
        return fire(event, task_id, **fields)

    monkeypatch.setattr(kb, "_fire_kanban_lifecycle_hook", spy)
    # An independent count: the store files found by walking the tree, not through the
    # fixture's own list, and in each of them the cards of the project.
    found = sorted(path.resolve() for path in worker.root.parent.rglob("kanban.db"))
    assert found == sorted(store.resolve() for store in worker.stores.values())
    own = worker.stores["own-board"].resolve()
    assert _cards_of_the_project(found) == {
        store: [worker.mine.id] if store == own else [] for store in found
    }
    start = _every_row(worker.stores)

    # 1. The repository is read at the card's base: a file added after it is not there.
    added_later = {**ASK_FILE, "path": "tests/hermes_cli/test_added_later.py"}
    assert _dispatch(TOOL, added_later) == {
        "error": f"{TOOL}: not_at_base: {atf.SENTENCES['not_at_base']}"
    }
    assert _every_row(worker.stores) == start

    # 2. A second card of the project, on the whole project: the card's project is found.
    _set_columns(worker.sibling.id, base=site.base, workspace=site.root, owned=None)
    assert _cards_of_the_project(found) == {
        store: sorted([worker.mine.id, worker.sibling.id]) if store == own else [] for store in found
    }
    with_a_sibling = _every_row(worker.stores)
    assert _dispatch(TOOL, ASK_FILE) == {
        "error": f"{TOOL}: held_by_open_card: {atf.SENTENCES['held_by_open_card']}"
    }
    assert _every_row(worker.stores) == with_a_sibling
    assert hooks == []

    # 3. The same card of the project on one source file only: the question is asked.
    _set_columns(worker.sibling.id, base=site.base, workspace=site.root, owned=("hermes_cli/menu.py",))
    out = _dispatch(TOOL, ASK_FILE)

    assert out == {
        "ok": True, "task_id": worker.mine.id, "status": "blocked", "block_kind": "needs_input",
    }
    declared = [
        (store, task_id, json.loads(payload))
        for store in found
        for (task_id, payload) in _read(
            store, "SELECT task_id, payload FROM task_events WHERE kind = ?", DECLARED_EVENT,
        )
    ]
    assert [(store, task_id) for store, task_id, _ in declared] == [(own, worker.mine.id)]
    (_, _, payload), = declared
    assert list(payload) == FILE_KEYS
    assert (payload["path"], payload["base"]) == (TEST_FILE, site.base)
    assert payload["blob"] == _git(site.root, "rev-parse", f"{site.base}:{TEST_FILE}")
    after = _every_row(worker.stores)
    assert {slug: after[slug] for slug in ("default", "other-board")} == {
        slug: start[slug] for slug in ("default", "other-board")
    }
    own_cards, _ = _board_state(worker.stores)["own-board"]
    assert own_cards == sorted([
        (worker.mine.id, "blocked", "needs_input"),
        (worker.sibling.id, "running", None),
    ])
    assert not (worker.profile_home / "kanban").exists()
    assert hooks == [("kanban_task_blocked", worker.mine.id, "own-board")]


def test_card_f2_the_schema_offers_the_stop_test_file_and_the_path_in_the_words_of_the_facts():
    """Card F2, points 7, 8 and 17: the enum, the property ``path`` and the three texts the
    model reads; the required list is as it was."""
    schema = _schema()
    parameters = schema["parameters"]
    properties = parameters["properties"]

    assert properties["stop"]["enum"] == ["question", "review_limit", "test_file"]
    assert tuple(properties["stop"]["enum"]) == STOPS
    assert properties["stop"]["description"] == (
        "'question' (the default, when you leave it out) is your own question. "
        "'review_limit' is for a review round limit: give the summary of the "
        "corrections as the question. "
        "'test_file' asks the owner to add one test file of this project to your "
        "task: give its path in path, and say in the question, in plain words, which "
        "check it is and why the work needs it."
    )
    assert properties["path"]["type"] == "string"
    assert properties["path"]["description"] == (
        "Only with the stop test_file: the path of the one test file, relative to the "
        "root of the project, e.g. 'tests/test_example.py'."
    )
    assert parameters["required"] == ["question", "choices", "words"]
    sentence = (
        "Use the stop test_file only when your rule file tells you to: give the one "
        "test file in path, never in the question."
    )
    description = schema["description"]
    assert description.count(sentence) == 1
    assert f"with the summary of the corrections as the question. {sentence} On success" in description
