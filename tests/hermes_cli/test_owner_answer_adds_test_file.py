"""The owner's one answer adds one test file to the card that asked for it (card F3).

A builder declares the stop ``test_file`` with one path. The owner's answer re-checks the
file in the transaction of the answer. A check that holds adds the one path to the card's
owned paths, writes the event ``owned_path_added`` and resumes the card; a check that
refuses records the answer with the sentence of its code, adds nothing and leaves the
card waiting. Each test builds a real board in its own temporary home and a real git
repository with one worktree for the card; the store is never replaced by a double.
"""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import hashlib
import json
import os
import re
import sqlite3
import subprocess
import time
from pathlib import Path

import pytest

from hermes_cli import kanban_added_test_file as atf
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_owned_file_grant as grant
from hermes_cli import kanban_owned_path_addition as addition
from hermes_cli import owner_questions as oq
from hermes_cli import owner_workspace as ow
from plugins.dashboard_auth.raphael_workspace import model_policy

_WORKER = "raphael-worker"
_REVIEWER = "raphael-verifier"
_CODE = "hermes_cli/sign_up_form.py"
_PAGE = "docs/unrelated_page.md"
_TEST = "tests/hermes_cli/test_sign_up_form.py"
_MENU = "tests/hermes_cli/test_sign_up_menu.py"
_CAFE = "tests/hermes_cli/test_café_日本語.py"
_QUESTION = (
    "Raphael wants to add the check of the sign up form to this work, "
    "because the form cannot be shown without it. May it?"
)
_CHOICE = "Add this one check to this work."
_BASE_FILES = {
    "README.md": "base\n",
    _CODE: "value = 1\n",
    _PAGE: "page\n",
    _TEST: "def test_form():\n    pass\n",
    _MENU: "def test_menu():\n    pass\n",
    _CAFE: "def test_cafe():\n    pass\n",
}
_ORDINARY_CHOICES = [
    {"n": 1, "sentence": "Build the short form with one field."},
    {"n": 2, "sentence": "Build the long form with every field."},
]
_ORDINARY_QUESTION = "Which sign up page should Raphael build first?"
_STAMP = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z")
_ANSWERING = ({"owner_answer": True}, {"owner_answer": True, "owner_waiting": True})
_ADDED_KEYS = ["path", "blob", "stop_ref", "actor", "added_at"]


def _added_line(path: str, blob: str) -> str:
    return (
        f"Owner added one owned path: {path}, at blob {blob} of the card's base. "
        "Change only that file beyond your earlier work."
    )


def _body(last: str, words: str | None = None, *, question: str = _QUESTION, choice: str = _CHOICE) -> str:
    """The comment of an answer as the platform writes it, with *last* as its last line."""
    lines = [f"The owner answered: {question}", f"Choice 1: {choice}"]
    if words is not None:
        lines.append(words)
    lines.append(last)
    return "\n".join(lines)


def _git(cwd: Path, *args: str) -> str:
    done = subprocess.run(["git", "-C", str(cwd), *args], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    return done.stdout.strip()


def _stop_ref(owner: ow.OwnerContext, task_id: str, event_id: int) -> str:
    canonical = "\x00".join((owner.profile, task_id, str(event_id)))
    return "stop_" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:32]


def _newest_blocked(conn, task_id: str) -> int:
    return max(event.id for event in kb.list_events(conn, task_id) if event.kind == "blocked")


def _watching(spawned: list):
    class Watching(subprocess.Popen):
        def __init__(self, *args, **kwargs):
            spawned.append(args[0] if args else kwargs.get("args"))
            super().__init__(*args, **kwargs)

    return Watching


@pytest.fixture(autouse=True)
def _hermetic_git(tmp_path, monkeypatch):
    """Neither the machine's git configuration nor a GIT_* variable of the caller reaches a test."""
    home = tmp_path / "git_home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home / "xdg"))
    for name in [name for name in os.environ if name.startswith("GIT_")]:
        monkeypatch.delenv(name)
    for name, value in {
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_AUTHOR_NAME": "A U Thor",
        "GIT_AUTHOR_EMAIL": "author@example.invalid",
        "GIT_COMMITTER_NAME": "C O Mitter",
        "GIT_COMMITTER_EMAIL": "committer@example.invalid",
    }.items():
        monkeypatch.setenv(name, value)


@pytest.fixture
def owner() -> ow.OwnerContext:
    return ow.resolve_owner_context()


@pytest.fixture
def repo(tmp_path) -> Path:
    path = tmp_path / "repo"
    path.mkdir()
    _git(path, "init", "-q", "-b", "main")
    for name, text in _BASE_FILES.items():
        (path / name).parent.mkdir(parents=True, exist_ok=True)
        (path / name).write_text(text, encoding="utf-8")
    _git(path, "add", "-A")
    _git(path, "commit", "-q", "-m", "base")
    return path


@dataclasses.dataclass
class Card:
    id: str
    run: int
    workspace: Path
    base: str
    stop_ref: str = ""


class Scene:
    """One real board with one Project, one real git repository, and the owner who answers."""

    def __init__(self, owner: ow.OwnerContext, project: dict, conn, repo: Path):
        self.owner, self.project, self.conn, self.repo = owner, project, conn, repo
        self.count = 0

    def write(self, sql: str, *params) -> None:
        with kb.write_txn(self.conn):
            self.conn.execute(sql, params)

    def build(
        self, title: str = "Builder", *, owned=(_CODE,), review: bool = False, owned_later: bool = False,
    ) -> Card:
        """A running card in its own git worktree, with its earlier work committed.

        With *owned_later* the card is created with no owned paths and one operator write gives it *owned*
        at once, so the kernel's record of its creation holds no scope.
        """
        self.count += 1
        # A card with no scope holds the whole repository, and the check would find the file held.
        self.write(
            "UPDATE tasks SET owned_paths = ? WHERE project_id = ? AND owned_paths IS NULL",
            json.dumps([_PAGE]), self.project["project_id"],
        )
        card = kb.create_task(
            self.conn, title=title, assignee=_WORKER, project_id=self.project["project_id"],
            owned_paths=None if owned_later else list(owned), workspace_kind="worktree",
            workspace_path=str(self.repo), branch_name=f"feature/sign-up-{self.count}", requires_review=review,
        )
        if owned_later:
            self.write("UPDATE tasks SET owned_paths = ? WHERE id = ?", json.dumps(list(owned)), card)
        run = kb.claim_task(self.conn, card, claimer=f"{_WORKER}:1")
        workspace, branch = kb._resolve_worktree_workspace(run)
        kb.set_workspace_path(self.conn, card, workspace)
        kb.set_branch_name(self.conn, card, branch)
        base = kb.record_worktree_base(self.conn, card, workspace)
        (workspace / _CODE).write_text("value = 2\n")
        _git(workspace, "add", _CODE)
        _git(workspace, "commit", "-q", "-m", "earlier work")
        return Card(card, run.current_run_id, workspace, base)

    def ask(self, card: Card, path: str = _TEST, question: str = _QUESTION) -> Card:
        """The card asks for *path* through the real declaration, which runs the check against real git."""
        oq.declare_owner_question(
            self.conn, card.id, "test_file", question, None, None,
            path=path, board=self.project["board"], expected_run_id=card.run,
        )
        card.stop_ref = _stop_ref(self.owner, card.id, _newest_blocked(self.conn, card.id))
        return card

    def stopped(self, title: str = "Builder", *, path: str = _TEST, **kwargs) -> Card:
        return self.ask(self.build(title, **kwargs), path)

    def answer(self, card: Card, choice=1, words=None, *, ref: str | None = None) -> str:
        """The answer; no program, git included, may run while the transaction of the answer is open."""
        spawned: list = []
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(subprocess, "Popen", _watching(spawned))
            result = oq.accept_answer(
                self.conn, card.id, card.stop_ref if ref is None else ref, choice, words, owner=self.owner,
            )
        assert spawned == []
        return result

    def state(self, card: Card) -> dict:
        status, block_kind, owned = self.conn.execute(
            "SELECT status, block_kind, owned_paths FROM tasks WHERE id = ?", (card.id,),
        ).fetchone()
        events = [
            (kind, json.loads(payload) if payload else None)
            for kind, payload in self.conn.execute(
                "SELECT kind, payload FROM task_events WHERE task_id = ? ORDER BY id", (card.id,),
            ).fetchall()
        ]
        comments = [
            (author, body) for author, body in self.conn.execute(
                "SELECT author, body FROM task_comments WHERE task_id = ? ORDER BY id", (card.id,),
            ).fetchall()
        ]
        return {"status": status, "block_kind": block_kind, "owned": owned, "events": events, "comments": comments}

    def everything(self) -> dict:
        """Every row of every table of the board, text as bytes, so that text that is no UTF-8 compares too."""
        names = [
            name for (name,) in self.conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
            ).fetchall()
        ]
        factory, self.conn.text_factory = self.conn.text_factory, bytes
        try:
            return {
                name: [tuple(row) for row in self.conn.execute(f'SELECT * FROM "{name}"').fetchall()]
                for name in names
            }
        finally:
            self.conn.text_factory = factory

    def other(self, owned) -> str:
        """Another open card of the same Project."""
        self.count += 1
        return kb.create_task(
            self.conn, title="Other work", assignee=_WORKER, project_id=self.project["project_id"],
            owned_paths=list(owned), workspace_kind="worktree", workspace_path=str(self.repo),
            branch_name=f"feature/other-work-{self.count}",
        )

    def other_commit(self) -> str:
        (self.repo / "NEWS.md").write_text("news\n")
        _git(self.repo, "add", "NEWS.md")
        _git(self.repo, "commit", "-q", "-m", "a later commit")
        return _git(self.repo, "rev-parse", "HEAD")

    def decisions(self, **flags) -> list[dict]:
        return ow.list_owner_decisions(self.owner, **flags)["data"]

    def item(self, card: Card, **flags) -> dict | None:
        ref = ow._owner_decision_ref(self.owner, authority="task", native_id=card.id)
        return next((item for item in self.decisions(**flags) if item["decision_ref"] == ref), None)


@pytest.fixture
def scene(owner, repo):
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(ow, "_confirm", lambda *_args, **_kwargs: {"approved": True})
        project = ow.bootstrap(owner, idempotency_key="setup-sign-up", name="Sign up")
    assert project["ok"] is True
    kb.write_board_dispatch_state(project["board"], dispatch_enabled=True)
    with contextlib.closing(kb.connect(board=project["board"])) as conn:
        yield Scene(owner, project, conn, repo)


def test_the_answer_adds_the_one_path_at_the_end_of_the_list_and_resumes_the_card(scene):
    """Point 6c with 5: the path, the event of five keys, the comment's last line and the resume are one answer."""
    card = scene.stopped()
    blob = _git(scene.repo, "rev-parse", f"{card.base}:{_TEST}")
    before = scene.state(card)
    assert (before["status"], before["block_kind"], before["owned"]) == ("blocked", "needs_input", json.dumps([_CODE]))

    assert scene.answer(card) == "resumed"

    after = scene.state(card)
    assert (after["status"], after["owned"]) == ("ready", json.dumps([_CODE, _TEST]))
    new = after["events"][len(before["events"]):]
    assert sorted(kind for kind, _ in new) == sorted(["owned_path_added", oq.ANSWERED_EVENT, "commented", "unblocked"])
    answer = next(payload for kind, payload in new if kind == oq.ANSWERED_EVENT)
    added = [payload for kind, payload in new if kind == "owned_path_added"]
    assert _STAMP.fullmatch(answer["answered_at"])
    assert {key: value for key, value in answer.items() if key != "answered_at"} == {
        "stop_ref": card.stop_ref, "choice": 1, "words_length": 0, "actor": scene.owner.actor,
    }
    assert added == [{
        "path": _TEST, "blob": blob, "stop_ref": card.stop_ref, "actor": scene.owner.actor,
        "added_at": answer["answered_at"],
    }]
    assert list(added[0]) == _ADDED_KEYS
    assert after["comments"][len(before["comments"]):] == [(oq.ANSWER_AUTHOR, _body(_added_line(_TEST, blob)))]


def test_the_kernel_grants_exactly_the_added_path_and_it_is_the_last_entry_of_the_stored_list(scene):
    """The kernel's rule for an owner-added file: the one event names the last entry of the stored list."""
    card = scene.stopped()
    assert grant.granted_files(scene.conn, card.id) == frozenset()

    assert scene.answer(card) == "resumed"

    stored = json.loads(scene.state(card)["owned"])
    assert (stored[-1], stored.count(_TEST), len(stored)) == (_TEST, 1, 2)
    assert [kind for kind, _ in scene.state(card)["events"]].count("owned_path_added") == 1
    assert grant.granted_files(scene.conn, card.id) == frozenset({_TEST})


@pytest.mark.parametrize(
    ("owned", "stored", "expected"),
    [
        pytest.param([_CODE, _PAGE], None, [_CODE, _PAGE, _TEST], id="a list of two"),
        pytest.param(
            [_CODE, _PAGE], json.dumps([f" {_CODE} ", _PAGE, _CODE], indent=2), [_CODE, _PAGE, _TEST],
            id="a list the previous version stored padded, repeated and indented",
        ),
        pytest.param(
            [_CODE, "tests/hermes_cli/test_sign_up_form.pyc"], None,
            [_CODE, "tests/hermes_cli/test_sign_up_form.pyc", _TEST], id="a longer name that starts like the path",
        ),
        pytest.param(
            [_CODE, "docs/日本語.md"], None, [_CODE, "docs/日本語.md", _TEST], id="a name with multibyte letters",
        ),
    ],
)
def test_the_path_goes_at_the_end_of_the_normalized_list_the_card_held(scene, owned, stored, expected):
    """The card is created with the list and keeps it: only the stored text may differ, never the list."""
    card = scene.stopped(owned=owned)
    if stored is not None:
        scene.write("UPDATE tasks SET owned_paths = ? WHERE id = ?", stored, card.id)

    assert scene.answer(card) == "resumed"

    assert scene.state(card)["owned"] == json.dumps(expected)
    assert kb.get_task(scene.conn, card.id).owned_paths == expected
    assert grant.granted_files(scene.conn, card.id) == frozenset({_TEST})


def test_a_second_answer_and_a_stale_stop_ref_are_not_waiting_and_write_nothing(scene):
    card = scene.stopped()
    owner = scene.owner
    event_id = _newest_blocked(scene.conn, card.id)
    stranger = dataclasses.replace(owner, profile=owner.profile + "-other")
    stale = [
        "stop_" + "0" * 32, "", _stop_ref(stranger, card.id, event_id),
        _stop_ref(owner, card.id, event_id + 1), _stop_ref(owner, card.id, event_id - 1),
    ]
    before = scene.everything()
    for ref in stale:
        for choice, words in ((1, None), (1, "Please add it."), (None, None)):
            assert scene.answer(card, choice, words, ref=ref) == "not_waiting"
    assert oq.accept_answer(scene.conn, "t_missing", card.stop_ref, 1, None, owner=owner) == "not_waiting"
    other = dataclasses.replace(owner, profile="x")
    assert oq.accept_answer(scene.conn, card.id, card.stop_ref, 1, None, owner=other) == "not_waiting"
    assert scene.everything() == before

    assert scene.answer(card) == "resumed"
    settled = scene.everything()
    for choice, words in ((1, None), (1, "Again."), (None, None)):
        assert scene.answer(card, choice, words) == "not_waiting"
    assert scene.everything() == settled


def test_the_reference_of_an_earlier_stop_of_the_card_is_stale(scene):
    """The earlier events of the card are an input: an answered stop of the same card is not this stop."""
    card = scene.build()
    oq.declare_owner_question(
        scene.conn, card.id, "question", _ORDINARY_QUESTION, copy.deepcopy(_ORDINARY_CHOICES), "optional",
        board=scene.project["board"], expected_run_id=card.run,
    )
    first = _stop_ref(scene.owner, card.id, _newest_blocked(scene.conn, card.id))
    assert oq.accept_answer(scene.conn, card.id, first, 1, None, owner=scene.owner) == "resumed"
    card.run = kb.claim_task(scene.conn, card.id, claimer=f"{_WORKER}:2").current_run_id
    scene.ask(card)
    assert card.stop_ref != first
    before = scene.everything()

    assert scene.answer(card, ref=first) == "not_waiting"
    assert scene.everything() == before
    assert scene.answer(card) == "resumed"
    assert scene.state(card)["owned"] == json.dumps([_CODE, _TEST])


def _owned(value):
    return lambda scene, card: scene.write("UPDATE tasks SET owned_paths = ? WHERE id = ?", value, card.id)


_MISSING = object()


def _forge(scene: Scene, card: Card, **changes) -> None:
    """The stored declaration of the card with some keys changed, or left out when the value is ``_MISSING``."""
    event_id, payload = scene.conn.execute(
        "SELECT id, payload FROM task_events WHERE task_id = ? AND kind = ?", (card.id, oq.DECLARED_EVENT),
    ).fetchone()
    declared = json.loads(payload)
    for key, value in changes.items():
        if value is _MISSING:
            del declared[key]
        else:
            declared[key] = value
    scene.write("UPDATE task_events SET payload = ? WHERE id = ?", json.dumps(declared), event_id)


def _earlier_addition(scene: Scene, card: Card) -> None:
    with kb.write_txn(scene.conn):
        kb._append_event(scene.conn, card.id, atf.OWNED_PATH_ADDED_EVENT_KIND, {
            "path": _MENU, "blob": "ab" * 20, "stop_ref": "stop_" + "1" * 32,
            "actor": scene.owner.actor, "added_at": "2026-01-01T00:00:00Z",
        })


_REFUSED = {
    "another open card owns the folder of the path": (
        "held_by_open_card", lambda scene, card: scene.other(["tests/hermes_cli"]),
    ),
    "another open card owns the path": (
        "held_by_open_card", lambda scene, card: scene.other([_PAGE, _TEST]),
    ),
    "the base moved to another commit": (
        "not_at_base",
        lambda scene, card: scene.write("UPDATE tasks SET base_commit = ? WHERE id = ?", scene.other_commit(), card.id),
    ),
    "the base is gone": (
        "not_at_base", lambda scene, card: scene.write("UPDATE tasks SET base_commit = NULL WHERE id = ?", card.id),
    ),
    "the worktree is gone": (
        "not_at_base", lambda scene, card: scene.write("UPDATE tasks SET workspace_path = NULL WHERE id = ?", card.id),
    ),
    "an earlier addition": ("second_addition", _earlier_addition),
    "the declared path is no test file": ("not_test_file", lambda scene, card: _forge(scene, card, path=_PAGE)),
}

# A change of the card's own list after the declaration ends the answer before the re-check runs, and so does a card
# whose scope the kernel never recorded; so the answer is never recorded with one of these refusals.
_FULL_LIST = [f"docs/page_{number}.md" for number in range(kb._MAX_OWNED_PATHS)]
_LIST_CHANGES = {
    "the scope is empty": ("no_write_scope", _owned("[]")),
    "the scope is NULL": ("whole_repository", _owned(None)),
    "the scope is the whole project": ("whole_repository", _owned(json.dumps(["."]))),
    "the scope does not decode": ("whole_repository", _owned("not json at all")),
    "the scope holds the path": ("already_owned", _owned(json.dumps([_CODE, _TEST]))),
    "the scope holds the folder of the path": ("already_owned", _owned(json.dumps(["tests/hermes_cli"]))),
    "the scope has no place left": ("second_addition", _owned(json.dumps(_FULL_LIST))),
}


@pytest.mark.parametrize("name", list(_REFUSED))
def test_a_check_that_fails_again_is_recorded_with_its_sentence_and_adds_nothing(scene, name):
    """Point 6d and 19: the refusal is the answer to its stop, the sentence of its code ends the comment, the card waits."""
    code, change = _REFUSED[name]
    card = scene.stopped()
    change(scene, card)
    before = scene.state(card)
    assert before["status"] == "blocked"

    assert scene.answer(card, 1, None) == "recorded"

    after = scene.state(card)
    assert (after["status"], after["block_kind"], after["owned"]) == (
        before["status"], before["block_kind"], before["owned"],
    )
    new = after["events"][len(before["events"]):]
    assert sorted(kind for kind, _ in new) == sorted([oq.ANSWERED_EVENT, "commented"])
    answer = next(payload for kind, payload in new if kind == oq.ANSWERED_EVENT)
    assert _STAMP.fullmatch(answer["answered_at"])
    assert {key: value for key, value in answer.items() if key != "answered_at"} == {
        "stop_ref": card.stop_ref, "choice": 1, "words_length": 0, "actor": scene.owner.actor,
    }
    assert after["comments"][len(before["comments"]):] == [(oq.ANSWER_AUTHOR, _body(atf.SENTENCES[code]))]
    settled = scene.everything()
    assert scene.answer(card, 1, None) == "not_waiting"
    assert scene.everything() == settled


@pytest.mark.parametrize("name", list(_LIST_CHANGES))
def test_a_list_the_check_would_refuse_on_a_card_with_no_recorded_scope_is_not_recorded_as_the_answer(scene, name):
    """Decision A: with no scope on record the answer is not_waiting, so the refusal of the re-check never consumes the stop."""
    _code, change = _LIST_CHANGES[name]
    card = scene.stopped(owned_later=True)
    change(scene, card)
    before = scene.everything()

    assert scene.answer(card, 1, None) == "not_waiting"

    assert scene.everything() == before
    _still_waiting(scene, card)


_DAMAGED = {
    "the path is missing": {"path": _MISSING},
    "the blob is missing": {"blob": _MISSING},
    "the base is missing": {"base": _MISSING},
    "all three are missing": {"path": _MISSING, "blob": _MISSING, "base": _MISSING},
    "the path is none": {"path": None},
    "the path is a number": {"path": 7},
    "the path is empty": {"path": ""},
    "the path is padded": {"path": f" {_TEST}"},
    "the path has a dot in front": {"path": f"./{_TEST}"},
    "the path climbs": {"path": f"tests/../{_TEST}"},
    "the path ends in a NUL": {"path": f"{_TEST}\x00"},
    "the blob is none": {"blob": None},
    "the blob is a number": {"blob": 7},
    "the blob is in capitals": {"blob": "AB" * 20},
    "the blob is too short": {"blob": "ab" * 19},
    "the blob is too long": {"blob": "ab" * 21},
    "the base is none": {"base": None},
    "the base is in capitals": {"base": "AB" * 20},
    "the base is too short": {"base": "ab" * 19},
    "the base is no hexadecimal": {"base": "z" * 40},
}


@pytest.mark.parametrize("name", list(_DAMAGED))
def test_a_declaration_with_a_missing_or_damaged_path_blob_or_base_is_not_waiting_and_writes_nothing(scene, name):
    """The stored record of the stop is an input: it fails closed, with no exception and no open transaction."""
    card = scene.stopped()
    _forge(scene, card, **_DAMAGED[name])
    before = scene.everything()

    assert scene.answer(card) == "not_waiting"

    assert scene.everything() == before
    assert not scene.conn.in_transaction
    assert (scene.state(card)["status"], scene.state(card)["owned"]) == ("blocked", json.dumps([_CODE]))


@pytest.mark.parametrize(
    "stored",
    [
        pytest.param("null", id="null"),
        pytest.param("[]", id="a list"),
        pytest.param("7", id="a number"),
        pytest.param(json.dumps("a text"), id="a text"),
        pytest.param("{}", id="an empty object"),
        pytest.param(json.dumps({"object": "something else", "stop": "test_file"}), id="another object"),
    ],
)
def test_a_stored_declaration_that_is_no_declaration_is_not_waiting_and_writes_nothing(scene, stored):
    """The whole record is damaged, not one key of it: the same fail-closed answer."""
    card = scene.stopped()
    (event_id,) = scene.conn.execute(
        "SELECT id FROM task_events WHERE task_id = ? AND kind = ?", (card.id, oq.DECLARED_EVENT),
    ).fetchone()
    scene.write("UPDATE task_events SET payload = ? WHERE id = ?", stored, event_id)
    before = scene.everything()

    assert scene.answer(card) == "not_waiting"

    assert scene.everything() == before
    assert not scene.conn.in_transaction


def test_the_reader_of_the_base_answers_only_for_the_declared_base_and_path_and_asks_git_nothing(scene, monkeypatch):
    """Point 6b: the check is given a reader that holds the declared blob for the declared base and path alone."""
    card = scene.stopped()
    blob = _git(scene.repo, "rev-parse", f"{card.base}:{_TEST}")
    asked, check = [], atf.check_added_test_file

    def watching(conn, task_id, path, read_base_entry=None):
        asked.append((task_id, path, read_base_entry))
        return check(conn, task_id, path, read_base_entry)

    monkeypatch.setattr(atf, "check_added_test_file", watching)

    assert scene.answer(card) == "resumed"

    ((task_id, path, reader),) = asked
    assert (task_id, path) == (card.id, _TEST)
    nowhere = str(scene.repo / "no_such_folder")
    assert reader(nowhere, card.base, _TEST) == ("100644", blob)
    assert reader(nowhere, "0" * 40, _TEST) is None
    assert reader(nowhere, scene.other_commit(), _TEST) is None
    assert reader(nowhere, card.base, _MENU) is None
    assert reader(nowhere, card.base, _TEST + "x") is None
    assert reader(nowhere, card.base, "tests/hermes_cli") is None


def test_no_choice_is_not_allowed_and_a_choice_that_is_not_offered_is_not_waiting(scene):
    """Point 6a: the choice and form checks stay as they are for every stop, with or without words."""
    card = scene.stopped()
    before = scene.everything()
    for words in (None, "", "Please add it."):
        assert scene.answer(card, None, words) == "not_allowed"
        for choice in (2, 0, -1, 5):
            assert scene.answer(card, choice, words) == "not_waiting"
    assert scene.everything() == before

    assert scene.answer(card) == "resumed"


_WORDS = {
    "no words": None,
    "empty words": "",
    "plain words": "Please add it.",
    "multibyte words": "Bitte ergänzen 🙂 — 続けて\nZweite Zeile",
    "words with a NUL": "Add it\x00 please",
    "words at the limit": "x" * oq.WORDS_LIMIT,
    "padded words": "  padded  ",
    "a newline": "\n",
}


@pytest.mark.parametrize("name", list(_WORDS))
def test_the_words_of_the_answer_stay_above_the_last_line_of_the_comment_as_for_every_stop(scene, name):
    words = _WORDS[name]
    card = scene.stopped()
    blob = _git(scene.repo, "rev-parse", f"{card.base}:{_TEST}")
    before = scene.state(card)

    assert scene.answer(card, 1, words) == "resumed"

    after = scene.state(card)
    assert after["comments"][len(before["comments"]):] == [
        (oq.ANSWER_AUTHOR, _body(_added_line(_TEST, blob), words)),
    ]
    answer = next(payload for kind, payload in after["events"][len(before["events"]):] if kind == oq.ANSWERED_EVENT)
    assert answer["words_length"] == (0 if words is None else len(words))
    assert after["owned"] == json.dumps([_CODE, _TEST])


@pytest.mark.parametrize(
    "words",
    [
        pytest.param(f"Please add {_MENU} instead of the form check.", id="another test file"),
        pytest.param(f"Add {_PAGE} as well.", id="a page of the documentation"),
        pytest.param("../../etc/passwd", id="a path out of the repository"),
        pytest.param(".", id="the whole repository"),
        pytest.param(json.dumps([_MENU, "."]), id="a list of paths"),
        pytest.param("stop_" + "0" * 32, id="another stop reference"),
        pytest.param(_added_line(_MENU, "0" * 40), id="the last line of another addition"),
    ],
)
def test_the_words_of_the_answer_cannot_change_the_path_that_is_added(scene, words):
    """The path is the declared one, re-checked; the owner's words are words and nothing else."""
    card = scene.stopped()
    blob = _git(scene.repo, "rev-parse", f"{card.base}:{_TEST}")

    assert scene.answer(card, 1, words) == "resumed"

    state = scene.state(card)
    assert state["owned"] == json.dumps([_CODE, _TEST])
    assert [payload for kind, payload in state["events"] if kind == "owned_path_added"] == [{
        "path": _TEST, "blob": blob, "stop_ref": card.stop_ref, "actor": scene.owner.actor,
        "added_at": next(p["answered_at"] for kind, p in state["events"] if kind == oq.ANSWERED_EVENT),
    }]
    body = state["comments"][-1][1]
    assert body == _body(_added_line(_TEST, blob), words)
    assert body.split("\n")[-1] == _added_line(_TEST, blob)


def test_a_path_with_multibyte_letters_is_added_as_written(scene):
    """Multibyte text in the path: the store keeps its ASCII-escaped list, the event and the comment keep the letters."""
    card = scene.stopped(path=_CAFE)
    blob = _git(scene.repo, "rev-parse", f"{card.base}:{_CAFE}")

    assert scene.answer(card, 1, "Bitte ergänzen 🙂") == "resumed"

    state = scene.state(card)
    assert state["owned"] == json.dumps([_CODE, _CAFE])
    assert kb.get_task(scene.conn, card.id).owned_paths == [_CODE, _CAFE]
    assert grant.granted_files(scene.conn, card.id) == frozenset({_CAFE})
    added = [payload for kind, payload in state["events"] if kind == "owned_path_added"]
    assert [(item["path"], item["blob"]) for item in added] == [(_CAFE, blob)]
    assert state["comments"][-1][1] == _body(_added_line(_CAFE, blob), "Bitte ergänzen 🙂")
    raw = scene.conn.execute(
        "SELECT payload FROM task_events WHERE task_id = ? AND kind = 'owned_path_added'", (card.id,),
    ).fetchone()[0]
    assert _CAFE in raw


def test_two_cards_that_ask_for_the_same_file_get_it_once(scene):
    """The first answer holds the file for its card; the second card's re-check finds it held (point 3 of F1)."""
    first = scene.stopped("First")
    second = scene.stopped("Second")
    second_before = scene.state(second)

    assert scene.answer(first) == "resumed"
    assert scene.answer(second) == "recorded"

    after = scene.state(second)
    assert (after["status"], after["owned"]) == (second_before["status"], second_before["owned"])
    assert after["comments"][-1] == (oq.ANSWER_AUTHOR, _body(atf.SENTENCES["held_by_open_card"]))
    assert [kind for kind, _ in after["events"] if kind == "owned_path_added"] == []
    assert scene.state(first)["owned"] == json.dumps([_CODE, _TEST])


@pytest.mark.parametrize(
    ("path", "code"),
    [pytest.param(_MENU, "second_addition", id="another file"), pytest.param(_TEST, "already_owned", id="the same file")],
)
def test_after_one_addition_a_new_test_file_declaration_is_refused(scene, path, code):
    """Point 18 with 10.6: one owner-added path for the life of the card; the platform's own check says so."""
    card = scene.stopped()
    assert scene.answer(card) == "resumed"
    run = kb.claim_task(scene.conn, card.id, claimer=f"{_WORKER}:2")
    before = scene.everything()

    with pytest.raises(ValueError) as refused:
        oq.declare_owner_question(
            scene.conn, card.id, "test_file", _QUESTION, None, None,
            path=path, board=scene.project["board"], expected_run_id=run.current_run_id,
        )

    assert str(refused.value) == f"{code}: {atf.SENTENCES[code]}"
    assert scene.everything() == before


def test_a_guarded_update_that_changes_no_row_writes_nothing_and_the_answer_is_not_waiting(scene):
    """Points 6e and 16: the update guarded by the old value finds the card changed, and nothing stays written."""
    card = scene.stopped()
    scene.conn.execute(
        "CREATE TRIGGER another_writer BEFORE UPDATE OF owned_paths ON tasks BEGIN SELECT RAISE(IGNORE); END"
    )
    before = scene.everything()

    assert scene.answer(card) == "not_waiting"

    assert scene.everything() == before
    scene.conn.execute("DROP TRIGGER another_writer")
    assert scene.answer(card) == "resumed"
    assert scene.state(card)["owned"] == json.dumps([_CODE, _TEST])


def _is_the_new_list(paths) -> bool:
    """The one call that builds the list with the path added; the declaration and the check normalize the path alone."""
    return isinstance(paths, list) and len(paths) > 1 and paths[-1] == _TEST


@pytest.mark.parametrize(
    ("column", "value"),
    [
        pytest.param("owned_paths", json.dumps([_CODE, _PAGE]), id="another writer changed the list"),
        pytest.param("status", "ready", id="another writer resumed the card"),
    ],
)
def test_a_card_that_changes_between_the_read_and_the_guarded_update_is_not_waiting(scene, monkeypatch, column, value):
    """Points 10.4 and 16 inside the transaction: the other writer's change is not overwritten and no path is added."""
    card = scene.stopped()
    normalize, fired = kb.normalize_owned_paths, []

    def normalizing_while_another_writer_works(paths):
        result = normalize(paths)
        if _is_the_new_list(paths) and not fired:
            fired.append(True)
            scene.conn.execute(f"UPDATE tasks SET {column} = ? WHERE id = ?", (value, card.id))
        return result

    monkeypatch.setattr(kb, "normalize_owned_paths", normalizing_while_another_writer_works)
    before = scene.everything()

    assert scene.answer(card) == "not_waiting"

    assert fired == [True]
    assert scene.everything() == before


# ---------------------------------------------------------------------------
# The scope of the declaration is the scope of the answer (review finding 1; facts 10.4 and 16)
# ---------------------------------------------------------------------------


def _owned_text(raw):
    """The stored list as the text given; bytes need not be UTF-8, which the driver cannot read back as text."""
    return lambda scene, card: scene.write(
        "UPDATE tasks SET owned_paths = CAST(? AS TEXT) WHERE id = ?", raw, card.id,
    )


def _status(scene: Scene, card: Card) -> tuple:
    """The status and the kind of the stop, read without the list, which a test may have made unreadable."""
    return tuple(scene.conn.execute("SELECT status, block_kind FROM tasks WHERE id = ?", (card.id,)).fetchone())


def _owned_now(scene: Scene, card: Card) -> str:
    """The stored list as text, read without the events of the card, which a test may have made unreadable."""
    return scene.conn.execute("SELECT owned_paths FROM tasks WHERE id = ?", (card.id,)).fetchone()[0]


def _still_waiting(scene: Scene, card: Card) -> None:
    """The stop is unanswered and current: blocked for input, its declaration is the current question, no answer on file."""
    assert not scene.conn.in_transaction
    assert _status(scene, card) == ("blocked", "needs_input")
    declared = oq.current_questions(scene.conn, [card.id]).get(card.id)
    assert declared is not None and declared[1]["stop"] == "test_file"
    assert _stop_ref(scene.owner, card.id, declared[0]) == card.stop_ref
    answered = scene.conn.execute(
        "SELECT payload FROM task_events WHERE task_id = ? AND kind = ?", (card.id, oq.ANSWERED_EVENT),
    ).fetchall()
    assert [row[0] for row in answered if json.loads(row[0])["stop_ref"] == card.stop_ref] == []


def _hand_over(scene: Scene, card: Card, owned) -> None:
    """One ``review_requested`` event, shaped as the kernel shapes the handover that parks *owned*."""
    with kb.write_txn(scene.conn):
        kb._append_event(scene.conn, card.id, "review_requested", kb._review_scope_event_fields(owned, False))


def _event_id(scene: Scene, card: Card, kind: str) -> int:
    (event_id,) = scene.conn.execute(
        "SELECT MAX(id) FROM task_events WHERE task_id = ? AND kind = ?", (card.id, kind),
    ).fetchone()
    return event_id


def _store_payload(scene: Scene, event_id: int, raw) -> None:
    """The payload of one event as given: NULL, or text that need not be UTF-8."""
    scene.write("UPDATE task_events SET payload = CAST(? AS TEXT) WHERE id = ?", raw, event_id)


def _insert_event(scene: Scene, card: Card, kind: str, raw) -> None:
    scene.write(
        "INSERT INTO task_events (task_id, kind, payload, created_at) VALUES (?, ?, CAST(? AS TEXT), ?)",
        card.id, kind, raw, int(time.time()),
    )


def test_a_card_reassigned_to_the_read_only_reviewer_before_the_answer_is_not_waiting_and_nothing_is_written(
    scene, monkeypatch,
):
    """Finding 1 with its real writer: the narrowing commits before the answer opens its transaction."""
    card = scene.stopped()
    asked, check = [], atf.check_added_test_file
    monkeypatch.setattr(atf, "check_added_test_file", lambda *args, **kwargs: asked.append(args) or check(*args, **kwargs))

    assert kb.assign_task(scene.conn, card.id, _REVIEWER) is True

    narrowed = scene.state(card)
    assert (narrowed["status"], narrowed["owned"]) == ("blocked", "[]")
    assert ("assigned", {"assignee": _REVIEWER, "read_only_scope_enforced": True}) in narrowed["events"]
    before = scene.everything()
    for choice, words in ((1, None), (1, "Please add it."), (None, None), (None, "Words only."), (2, None)):
        assert scene.answer(card, choice, words) == "not_waiting"

    assert scene.everything() == before
    assert not scene.conn.in_transaction
    assert asked == []
    assert (scene.state(card)["status"], scene.state(card)["owned"]) == ("blocked", "[]")


_STILL_ELIGIBLE = {
    "the code file and the unrelated page": _owned(json.dumps([_CODE, _PAGE])),
    "the unrelated page alone": _owned(json.dumps([_PAGE])),
    "another test file instead of the code file": _owned(json.dumps([_MENU])),
}
_UNREADABLE_LISTS = {
    "the scope is text that is no UTF-8": _owned_text(b'["hermes_cli/sign_up_form.py\xff"]'),
    "the scope has a NUL in a name": _owned_text(json.dumps([_CODE + "\x00"])),
    "the scope nests too deeply": _owned_text("[" * 100_000),
    "the scope is an object": _owned(json.dumps({"paths": [_CODE]})),
    "the scope is a text": _owned(json.dumps(_CODE)),
    "the scope holds a number": _owned(json.dumps([_CODE, 5])),
    "the scope leaves the repository": _owned(json.dumps([_CODE, "../outside.py"])),
    "the scope is the same list stored as a BLOB": lambda scene, card: scene.write(
        "UPDATE tasks SET owned_paths = ? WHERE id = ?", json.dumps([_CODE]).encode(), card.id,
    ),
}


@pytest.mark.parametrize(
    "change",
    [pytest.param(change, id=f"{name}, which the re-check would let pass") for name, change in _STILL_ELIGIBLE.items()]
    + [pytest.param(change, id=f"{name}, which the re-check refuses") for name, (_, change) in _LIST_CHANGES.items()]
    + [pytest.param(change, id=f"{name}, which the re-check cannot read") for name, change in _UNREADABLE_LISTS.items()],
)
def test_a_list_that_changed_after_the_declaration_is_not_waiting_and_the_answer_is_not_used_up(scene, change):
    """Facts 10.4 and 16: the scope of the declaration is the scope of the answer, whatever the re-check would say."""
    card = scene.stopped()
    change(scene, card)
    assert _status(scene, card) == ("blocked", "needs_input")
    before = scene.everything()

    for choice, words in ((1, None), (1, "Please add it."), (None, None), (2, None)):
        assert scene.answer(card, choice, words) == "not_waiting"

    assert scene.everything() == before
    assert not scene.conn.in_transaction
    _owned(json.dumps([_CODE]))(scene, card)
    assert scene.answer(card) == "resumed"
    assert scene.state(card)["owned"] == json.dumps([_CODE, _TEST])


def test_a_card_with_no_recorded_scope_is_not_waiting_even_when_its_list_would_pass_the_recheck(scene):
    """Decision A: with no scope on record nothing shows that the list is the scope of the stop, so the stop is not answered."""
    card = scene.stopped(owned_later=True)
    scene.write("UPDATE tasks SET owned_paths = ? WHERE id = ?", json.dumps([_CODE, _PAGE]), card.id)
    before = scene.everything()

    assert scene.answer(card) == "not_waiting"

    assert scene.everything() == before
    _still_waiting(scene, card)
    assert scene.state(card)["owned"] == json.dumps([_CODE, _PAGE])


def _created_before_the_scope_was_recorded(scene: Scene, card: Card) -> None:
    """The record of a card created by the version before the kernel wrote the scope down: no such key."""
    event_id = _event_id(scene, card, "created")
    (raw,) = scene.conn.execute("SELECT payload FROM task_events WHERE id = ?", (event_id,)).fetchone()
    record = json.loads(raw)
    del record["owned_paths"]
    _store_payload(scene, event_id, json.dumps(record))


def _created_and_handed_over_before_the_scope_was_recorded(scene: Scene, card: Card) -> None:
    """Both records of a card of the version before the scope was recorded: no key in either."""
    _created_before_the_scope_was_recorded(scene, card)
    _insert_event(scene, card, "review_requested", json.dumps({"reviewer": _REVIEWER}))


_UNRECORDED = {
    "a card created with no owned paths and given its list by an operator write": (True, lambda scene, card: None),
    "a created event of the version before the scope was recorded": (False, _created_before_the_scope_was_recorded),
    "a created event with no payload": (
        False, lambda scene, card: _store_payload(scene, _event_id(scene, card, "created"), None),
    ),
    "no created event": (
        False, lambda scene, card: scene.write("DELETE FROM task_events WHERE id = ?", _event_id(scene, card, "created")),
    ),
    "a handover of a card that held no scope, created with none": (
        True, lambda scene, card: _hand_over(scene, card, None),
    ),
    "a card and its handover of the version before the scope was recorded": (
        False, _created_and_handed_over_before_the_scope_was_recorded,
    ),
}


@pytest.mark.parametrize("name", list(_UNRECORDED))
def test_a_card_with_no_recorded_scope_is_not_waiting_and_nothing_is_written(scene, monkeypatch, name):
    """Decision A, and the record stored by the previous version: no scope on record, so the stop stays unanswered and current."""
    later, prepare = _UNRECORDED[name]
    card = scene.build(owned_later=later)
    prepare(scene, card)
    scene.ask(card)
    asked, check = [], atf.check_added_test_file
    monkeypatch.setattr(atf, "check_added_test_file", lambda *args, **kwargs: asked.append(args) or check(*args, **kwargs))
    before = scene.everything()
    assert oq.decision_questions(scene.conn, [card.id], scene.owner)[card.id]["stop_ref"] == card.stop_ref

    for choice, words in ((1, None), (1, "Please add it."), (None, None), (None, "Words only."), (2, None)):
        assert scene.answer(card, choice, words) == "not_waiting"

    assert scene.everything() == before
    assert asked == []
    _still_waiting(scene, card)
    assert oq.decision_questions(scene.conn, [card.id], scene.owner)[card.id]["stop_ref"] == card.stop_ref
    assert scene.state(card)["owned"] == json.dumps([_CODE])


@pytest.mark.parametrize(
    ("live", "answer"),
    [
        pytest.param([_CODE, _PAGE], "resumed", id="the list the handover recorded"),
        pytest.param([_CODE], "not_waiting", id="the list the card was created with"),
    ],
)
def test_the_scope_a_handover_recorded_before_the_stop_wins_over_the_scope_the_card_was_created_with(
    scene, live, answer,
):
    card = scene.build()
    _hand_over(scene, card, [_CODE, _PAGE])
    scene.write("UPDATE tasks SET owned_paths = ? WHERE id = ?", json.dumps(live), card.id)
    scene.ask(card)
    before = scene.everything()

    assert scene.answer(card) == answer

    if answer == "not_waiting":
        assert scene.everything() == before
    else:
        assert scene.state(card)["owned"] == json.dumps([*live, _TEST])


@pytest.mark.parametrize(
    ("live", "answer"),
    [
        pytest.param([_CODE], "resumed", id="the list the card was created with"),
        pytest.param([_CODE, _PAGE], "not_waiting", id="the list the later handover recorded"),
    ],
)
def test_the_scope_a_handover_recorded_after_the_stop_is_ignored(scene, live, answer):
    card = scene.stopped()
    _hand_over(scene, card, [_CODE, _PAGE])
    scene.write("UPDATE tasks SET owned_paths = ? WHERE id = ?", json.dumps(live), card.id)
    before = scene.everything()

    assert scene.answer(card) == answer

    if answer == "not_waiting":
        assert scene.everything() == before
    else:
        assert scene.state(card)["owned"] == json.dumps([*live, _TEST])


@pytest.mark.parametrize(
    ("live", "answer"),
    [
        pytest.param([_CODE], "resumed", id="the list the card was created with"),
        pytest.param([_CODE, _PAGE], "not_waiting", id="another list"),
    ],
)
def test_a_handover_that_recorded_no_scope_leaves_the_older_record_in_force(scene, live, answer):
    """The event of a handover without the key is no record: the newest event that carries the key decides."""
    card = scene.build()
    _insert_event(scene, card, "review_requested", json.dumps({"reviewer": _REVIEWER}))
    scene.write("UPDATE tasks SET owned_paths = ? WHERE id = ?", json.dumps(live), card.id)
    scene.ask(card)

    assert scene.answer(card) == answer


def test_a_handover_that_recorded_no_scope_is_the_newest_record_and_the_older_scope_no_longer_decides(scene):
    """The kernel's record that the card held no scope is the newest record: no scope is on record, so the older one is no help and the answer is not_waiting."""
    card = scene.build()
    _hand_over(scene, card, None)
    scene.write("UPDATE tasks SET owned_paths = ? WHERE id = ?", json.dumps([_CODE, _PAGE]), card.id)
    scene.ask(card)
    before = scene.everything()

    assert scene.answer(card) == "not_waiting"

    assert scene.everything() == before
    _still_waiting(scene, card)
    assert scene.state(card)["owned"] == json.dumps([_CODE, _PAGE])


@pytest.mark.parametrize("record", ["the created event", "a handover before the stop"])
def test_a_scope_recorded_as_read_only_is_a_recorded_scope(scene, record):
    """The empty list is a record, not a missing one: a list an operator wrote later is not the scope that was recorded."""
    if record == "the created event":
        card = scene.build(owned=())
    else:
        card = scene.build()
        _hand_over(scene, card, [])
    scene.write("UPDATE tasks SET owned_paths = ? WHERE id = ?", json.dumps([_CODE]), card.id)
    scene.ask(card)
    before = scene.everything()

    assert scene.answer(card) == "not_waiting"

    assert scene.everything() == before
    assert not scene.conn.in_transaction


def test_the_scope_a_real_handover_parked_and_the_return_restored_is_the_scope_of_the_stop(scene, monkeypatch):
    """The kernel's own park and restore pair keeps the list equal to the newest record of it."""
    monkeypatch.setattr(model_policy, "reviewer_profile_ids", lambda: (_REVIEWER,))
    card = scene.build(review=True)
    scene.write("UPDATE tasks SET owned_paths = ? WHERE id = ?", json.dumps([_CODE, _PAGE]), card.id)
    kb.request_review(scene.conn, card.id, summary="Ready.", reviewer=_REVIEWER, expected_run_id=card.run)
    review = kb.claim_review_task(scene.conn, card.id, claimer=f"{_REVIEWER}:1")
    changed, _ = kb.request_changes(
        scene.conn, card.id, reason="Please rename the check.", expected_run_id=review.current_run_id,
    )
    assert changed is True
    card.run = kb.claim_task(scene.conn, card.id, claimer=f"{_WORKER}:2").current_run_id
    assert kb.get_task(scene.conn, card.id).owned_paths == [_CODE, _PAGE]
    # The request for changes opened a follow-up item with no scope, which would hold the whole repository.
    scene.write(
        "UPDATE tasks SET owned_paths = ? WHERE project_id = ? AND owned_paths IS NULL",
        json.dumps([_PAGE]), scene.project["project_id"],
    )
    scene.ask(card)

    assert scene.answer(card) == "resumed"

    assert scene.state(card)["owned"] == json.dumps([_CODE, _PAGE, _TEST])


def _damaged_records(key: str) -> dict:
    """Payloads that are no record of a scope: the text as stored, bytes where it need not be UTF-8."""
    return {
        "a text": json.dumps({key: _CODE}),
        "a number": json.dumps({key: 5}),
        "zero": json.dumps({key: 0}),
        "a negative number": json.dumps({key: -1}),
        "a truth value": json.dumps({key: True}),
        "an object": json.dumps({key: {_CODE: True}}),
        "a list with a number": json.dumps({key: [_CODE, 5]}),
        "a list with an empty name": json.dumps({key: [_CODE, ""]}),
        "a list with a path that climbs": json.dumps({key: [_CODE, "../outside.py"]}),
        "a list with the whole repository and more": json.dumps({key: [".", _CODE]}),
        "a list with too many paths": json.dumps({key: [*_FULL_LIST, _CODE]}),
        "a list with a NUL in a name": json.dumps({key: [_CODE + "\x00"]}),
        "a payload that is a list": json.dumps([_CODE]),
        "a payload that is a text": json.dumps(_CODE),
        "a payload that is no JSON": "not json at all",
        "empty text": "",
        "multibyte text that is no JSON": "日本語 🙂 owned paths",
        "a NUL after the JSON": json.dumps({key: [_CODE]}) + "\x00",
        "a NUL inside a string of the JSON": '{"' + key + '": ["' + _CODE + '\x00"]}',
        "bytes that are not UTF-8": b'{"' + key.encode() + b'": ["hermes_cli/sign_up_form.py\xff"]}',
        "a multibyte letter cut in half": json.dumps({key: [_CODE, "docs/日本語"]}, ensure_ascii=False).encode()[:-4],
        "nesting that is too deep": "[" * 100_000,
    }


_DAMAGED_CREATED = _damaged_records("owned_paths")
_DAMAGED_HANDOVER = _damaged_records(kb._REVIEW_SCOPE_PATHS_KEY)
_HANDOVER_KINDS = [
    "a text", "a list with a number", "a list with a path that climbs", "a payload that is no JSON",
    "bytes that are not UTF-8", "nesting that is too deep",
]


@pytest.mark.parametrize("name", list(_DAMAGED_CREATED))
def test_a_damaged_record_of_the_scope_in_the_created_event_is_not_waiting_and_writes_nothing(scene, name):
    """Evidence that cannot be read fails closed: no exception, no open transaction, no write."""
    card = scene.stopped()
    _store_payload(scene, _event_id(scene, card, "created"), _DAMAGED_CREATED[name])
    before = scene.everything()

    assert scene.answer(card) == "not_waiting"

    assert scene.everything() == before
    assert not scene.conn.in_transaction
    assert _status(scene, card) == ("blocked", "needs_input")


@pytest.mark.parametrize("name", _HANDOVER_KINDS)
def test_a_damaged_record_of_the_scope_in_a_handover_before_the_stop_is_not_waiting_and_writes_nothing(scene, name):
    card = scene.build()
    _hand_over(scene, card, [_CODE])
    scene.ask(card)
    _store_payload(scene, _event_id(scene, card, "review_requested"), _DAMAGED_HANDOVER[name])
    before = scene.everything()

    assert scene.answer(card) == "not_waiting"

    assert scene.everything() == before
    assert not scene.conn.in_transaction
    assert _status(scene, card) == ("blocked", "needs_input")


def test_a_damaged_record_older_than_the_record_that_decides_does_not_matter(scene):
    card = scene.build()
    _store_payload(scene, _event_id(scene, card, "created"), "not json at all")
    _hand_over(scene, card, [_CODE])
    scene.ask(card)

    assert scene.answer(card) == "resumed"

    assert _owned_now(scene, card) == json.dumps([_CODE, _TEST])


def test_a_read_of_the_recorded_scope_that_raises_ends_the_answer_with_nothing_written(scene, monkeypatch):
    """A store that cannot be read is no answer: the error reaches the caller and the transaction rolls back."""
    card = scene.stopped()
    read = oq._recorded_scope

    def deny(action, table, column, database, source):
        denied = (action, table, column) == (sqlite3.SQLITE_READ, "task_events", "payload")
        return sqlite3.SQLITE_DENY if denied else sqlite3.SQLITE_OK

    def failing(*args, **kwargs):
        scene.conn.set_authorizer(deny)
        try:
            return read(*args, **kwargs)
        finally:
            scene.conn.set_authorizer(None)

    monkeypatch.setattr(oq, "_recorded_scope", failing)
    before = scene.everything()

    with pytest.raises(sqlite3.Error):
        scene.answer(card)

    assert scene.everything() == before
    assert not scene.conn.in_transaction
    monkeypatch.setattr(oq, "_recorded_scope", read)
    assert scene.answer(card) == "resumed"


@pytest.mark.parametrize(
    ("stop", "choice"),
    [pytest.param("question", 2, id="a question of the builder"), pytest.param("review_limit", 1, id="the limit of the reviews")],
)
def test_a_change_of_the_list_leaves_the_answer_to_every_other_stop_as_it_was(scene, stop, choice):
    """Point 7: only the stop test_file holds its answer to the scope of its declaration."""
    card = scene.build()
    oq.declare_owner_question(
        scene.conn, card.id, stop, _ORDINARY_QUESTION, copy.deepcopy(_ORDINARY_CHOICES), "optional",
        board=scene.project["board"], expected_run_id=card.run,
    )
    card.stop_ref = _stop_ref(scene.owner, card.id, _newest_blocked(scene.conn, card.id))
    scene.write("UPDATE tasks SET owned_paths = ? WHERE id = ?", json.dumps([_CODE, _PAGE]), card.id)

    assert scene.answer(card, choice, "The long one, please.") == "resumed"

    assert scene.state(card)["owned"] == json.dumps([_CODE, _PAGE])


_FAILING = {
    "the event of the addition": ("task_events", "owned_path_added"),
    "the event of the answer": ("task_events", oq.ANSWERED_EVENT),
    "the event of the resume": ("task_events", "unblocked"),
    "the comment": ("task_comments", None),
}


@pytest.mark.parametrize("name", list(_FAILING))
def test_a_write_that_fails_after_the_transaction_opened_leaves_the_card_as_it_was(scene, name):
    """A real trigger aborts one insert: the path list, the status and the answer are as before, and the retry works."""
    table, kind = _FAILING[name]
    card = scene.stopped()
    when = f"WHEN NEW.kind = '{kind}' " if kind else ""
    scene.conn.execute(
        f"CREATE TRIGGER disk_fault BEFORE INSERT ON {table} {when}BEGIN SELECT RAISE(ABORT, 'disk fault'); END"
    )
    before = scene.everything()

    with pytest.raises(sqlite3.IntegrityError, match="disk fault"):
        scene.answer(card)

    assert scene.everything() == before
    assert not scene.conn.in_transaction
    state = scene.state(card)
    assert (state["status"], state["owned"]) == ("blocked", json.dumps([_CODE]))
    assert [event for event, _ in state["events"] if event in ("owned_path_added", oq.ANSWERED_EVENT)] == []
    scene.conn.execute("DROP TRIGGER disk_fault")
    assert scene.answer(card) == "resumed"
    assert scene.state(card)["owned"] == json.dumps([_CODE, _TEST])


def test_a_refused_answer_whose_write_fails_records_nothing_and_the_card_still_waits(scene):
    card = scene.stopped()
    scene.write("UPDATE tasks SET base_commit = ? WHERE id = ?", scene.other_commit(), card.id)
    scene.conn.execute(
        "CREATE TRIGGER disk_fault BEFORE INSERT ON task_comments BEGIN SELECT RAISE(ABORT, 'disk fault'); END"
    )
    before = scene.everything()

    with pytest.raises(sqlite3.IntegrityError, match="disk fault"):
        scene.answer(card)

    assert scene.everything() == before
    scene.conn.execute("DROP TRIGGER disk_fault")
    assert scene.answer(card) == "recorded"
    assert scene.state(card)["comments"][-1] == (oq.ANSWER_AUTHOR, _body(atf.SENTENCES["not_at_base"]))


def _deny_reading_owned_paths(action, table, column, database, source):
    """A read of the one column fails, as a store that cannot be read does."""
    denied = (action, table, column) == (sqlite3.SQLITE_READ, "tasks", "owned_paths")
    return sqlite3.SQLITE_DENY if denied else sqlite3.SQLITE_OK


def test_a_read_that_raises_ends_the_answer_with_nothing_written(scene):
    card = scene.stopped()
    before = scene.everything()

    scene.conn.set_authorizer(_deny_reading_owned_paths)
    try:
        with pytest.raises(sqlite3.DatabaseError):
            scene.answer(card)
    finally:
        scene.conn.set_authorizer(None)

    assert scene.everything() == before
    assert scene.answer(card) == "resumed"


def test_a_card_parked_for_reapproval_gets_the_path_and_the_answer_is_recorded(scene):
    """Point 6c: the path and the answer stay written when the kernel parks the card instead of resuming it."""
    card = scene.stopped()
    blob = _git(scene.repo, "rev-parse", f"{card.base}:{_TEST}")
    scene.write("UPDATE tasks SET owner_receipt_bound = 1 WHERE id = ?", card.id)
    before = scene.state(card)

    assert scene.answer(card) == "recorded"

    after = scene.state(card)
    kinds = [kind for kind, _ in after["events"][len(before["events"]):]]
    assert "unblocked" not in kinds
    assert kinds.count("owned_path_added") == 1
    assert kinds.count(oq.ANSWERED_EVENT) == 1
    assert (after["status"], after["owned"]) == ("blocked", json.dumps([_CODE, _TEST]))
    assert grant.granted_files(scene.conn, card.id) == frozenset({_TEST})
    assert after["comments"][-1] == (oq.ANSWER_AUTHOR, _body(_added_line(_TEST, blob)))


def test_the_served_question_and_the_decisions_list_never_hold_the_path(scene):
    """Point 9: before the answer, after an answer that resumes and after an answer that is refused."""
    resumed = scene.stopped("Resumed")
    refused = scene.stopped("Refused", path=_MENU)
    scene.write("UPDATE tasks SET base_commit = ? WHERE id = ?", scene.other_commit(), refused.id)
    secrets = [
        _TEST, _MENU, "tests/", resumed.base, refused.base,
        _git(scene.repo, "rev-parse", f"{resumed.base}:{_TEST}"), _git(scene.repo, "rev-parse", f"{refused.base}:{_MENU}"),
    ]

    def listed() -> str:
        return json.dumps([scene.decisions(**flags) for flags in ({}, *_ANSWERING)], ensure_ascii=False)

    for card in (resumed, refused):
        assert "question" in scene.item(card, owner_answer=True)
    served = listed()
    assert [secret for secret in secrets if secret in served] == []

    assert scene.answer(resumed) == "resumed"
    assert scene.answer(refused) == "recorded"

    served = listed()
    assert [secret for secret in secrets if secret in served] == []
    assert [flags for flags in ({}, *_ANSWERING) if scene.item(resumed, **flags) is not None] == []


def test_a_refused_answer_leaves_the_card_waiting_on_its_ordinary_item_and_the_owner_can_resume_it(scene):
    """Point 19: the answer counts as the answer to its stop, and the owner's usual way to resume still works."""
    card = scene.stopped()
    scene.write("UPDATE tasks SET base_commit = ? WHERE id = ?", scene.other_commit(), card.id)
    assert "question" in scene.item(card, owner_answer=True)

    assert scene.answer(card) == "recorded"

    for flags in ({}, *_ANSWERING):
        item = scene.item(card, **flags)
        assert item is not None
        assert "question" not in item
    assert scene.answer(card) == "not_waiting"
    assert kb.unblock_task(scene.conn, card.id) is True
    assert scene.state(card)["status"] == "ready"
    assert scene.state(card)["owned"] == json.dumps([_CODE])


@pytest.mark.parametrize(
    ("stop", "choice", "sentence"),
    [
        pytest.param("question", 2, _ORDINARY_CHOICES[1]["sentence"], id="a question of the builder"),
        pytest.param("review_limit", 1, oq.REVIEW_LIMIT_CHOICES[0], id="the limit of the reviews"),
    ],
)
def test_the_answer_to_each_other_stop_is_taken_as_before_and_adds_no_path(scene, stop, choice, sentence):
    """Point 7: the other stops take the answer as they did."""
    card = scene.build()
    oq.declare_owner_question(
        scene.conn, card.id, stop, _ORDINARY_QUESTION, copy.deepcopy(_ORDINARY_CHOICES), "optional",
        board=scene.project["board"], expected_run_id=card.run,
    )
    card.stop_ref = _stop_ref(scene.owner, card.id, _newest_blocked(scene.conn, card.id))
    before = scene.state(card)

    assert scene.answer(card, choice, "The long one, please.") == "resumed"

    after = scene.state(card)
    new = after["events"][len(before["events"]):]
    assert sorted(kind for kind, _ in new) == sorted([oq.ANSWERED_EVENT, "commented", "unblocked"])
    assert list(next(payload for kind, payload in new if kind == oq.ANSWERED_EVENT)) == [
        "stop_ref", "choice", "words_length", "actor", "answered_at",
    ]
    assert after["owned"] == before["owned"] == json.dumps([_CODE])
    assert after["comments"][len(before["comments"]):] == [(oq.ANSWER_AUTHOR, "\n".join([
        f"The owner answered: {_ORDINARY_QUESTION}", f"Choice {choice}: {sentence}", "The long one, please.",
    ]))]


@pytest.mark.parametrize(
    ("held", "recorded", "answer", "owned"),
    [
        pytest.param(kb._MAX_OWNED_PATHS - 1, True, "resumed", kb._MAX_OWNED_PATHS, id="one place left"),
        pytest.param(
            kb._MAX_OWNED_PATHS, False, "not_waiting", kb._MAX_OWNED_PATHS,
            id="no place left, on a card with no recorded scope",
        ),
    ],
)
def test_a_list_with_one_place_left_takes_the_path_and_a_full_list_refuses_it(scene, held, recorded, answer, owned):
    pages = [f"docs/page_{number}.md" for number in range(held)]
    if recorded:
        card = scene.stopped(owned=pages)
    else:
        card = scene.stopped(owned_later=True)
        scene.write("UPDATE tasks SET owned_paths = ? WHERE id = ?", json.dumps(pages), card.id)
    before = scene.everything()

    assert scene.answer(card) == answer

    state = scene.state(card)
    assert len(json.loads(state["owned"])) == owned
    assert (_TEST in json.loads(state["owned"])) is (answer == "resumed")
    if answer == "not_waiting":
        assert scene.everything() == before
        _still_waiting(scene, card)


@pytest.fixture
def add_owned_path():
    from hermes_cli.kanban_owned_path_addition import add_owned_path as function

    return function


_GIVEN = {"blob": "ab" * 20, "stop_ref": "stop_" + "2" * 32, "actor": "Ménü 🙂", "added_at": "2026-01-01T00:00:00Z"}


def _call(scene: Scene, add_owned_path, task_id: str, path=_TEST, **overrides):
    """One call inside the write transaction of its caller, as the answer makes it."""
    with kb.write_txn(scene.conn):
        return add_owned_path(scene.conn, task_id, path, **{**_GIVEN, **overrides})


def _row(scene: Scene, task_id: str) -> dict:
    return dict(scene.conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone())


def test_add_owned_path_writes_the_one_path_and_the_one_event_and_nothing_else(scene, add_owned_path):
    """Point 5a to 5c: one guarded update of the one column, one event of five keys, and True."""
    card = scene.stopped()
    scene.write("UPDATE tasks SET owned_paths = ? WHERE id = ?", json.dumps([f" {_CODE}", _PAGE, _CODE]), card.id)
    before, row = scene.everything(), _row(scene, card.id)

    assert _call(scene, add_owned_path, card.id) is True

    after, changed = scene.everything(), _row(scene, card.id)
    assert {name for name in before if before[name] != after[name]} == {"tasks", "task_events"}
    assert {key for key in row if row[key] != changed[key]} == {"owned_paths"}
    assert changed["owned_paths"] == json.dumps([_CODE, _PAGE, _TEST])
    assert len(after["task_events"]) == len(before["task_events"]) + 1
    event = scene.state(card)["events"][-1]
    assert event == ("owned_path_added", {"path": _TEST, **_GIVEN})
    assert list(event[1]) == _ADDED_KEYS


@pytest.mark.parametrize(
    ("owned", "status"),
    [
        pytest.param(json.dumps([_CODE, _TEST]), "blocked", id="the list already holds the path"),
        pytest.param(json.dumps([_CODE]), "ready", id="the card is ready"),
        pytest.param(json.dumps([_CODE]), "todo", id="the card waits on its parents"),
        pytest.param(json.dumps([_CODE]), "done", id="the card is done"),
        pytest.param(None, "blocked", id="the list is NULL"),
        pytest.param("", "blocked", id="the list is empty text"),
        pytest.param("not json at all", "blocked", id="the list does not decode"),
        pytest.param(json.dumps({"paths": [_CODE]}), "blocked", id="the list is an object"),
        pytest.param(json.dumps(_CODE), "blocked", id="the list is a string"),
        pytest.param(json.dumps([_CODE, 5]), "blocked", id="an entry is not text"),
        pytest.param(json.dumps([_CODE, "../outside.py"]), "blocked", id="an entry leaves the repository"),
        pytest.param(json.dumps([".", _CODE]), "blocked", id="the whole repository and more"),
        pytest.param(json.dumps([]), "blocked", id="the card may not change any file"),
        pytest.param(json.dumps(["."]), "blocked", id="the list is the whole repository"),
        pytest.param(
            json.dumps([f"docs/page_{number}.md" for number in range(kb._MAX_OWNED_PATHS)]), "blocked",
            id="a list that holds as many paths as one can",
        ),
    ],
)
def test_add_owned_path_returns_false_and_writes_nothing_for_a_card_that_does_not_take_the_path(
    scene, add_owned_path, owned, status,
):
    card = scene.stopped()
    scene.write("UPDATE tasks SET owned_paths = ?, status = ? WHERE id = ?", owned, status, card.id)
    before = scene.everything()

    assert _call(scene, add_owned_path, card.id) is False

    assert scene.everything() == before


@pytest.mark.parametrize("task_id", ["t_missing", "", "t_" + "x" * 500])
def test_add_owned_path_returns_false_for_a_card_that_does_not_exist(scene, add_owned_path, task_id):
    scene.stopped()
    before = scene.everything()

    assert _call(scene, add_owned_path, task_id) is False

    assert scene.everything() == before


@pytest.mark.parametrize(
    "path",
    [
        pytest.param("", id="empty"),
        pytest.param("   ", id="blank"),
        pytest.param(None, id="missing"),
        pytest.param(5, id="a number"),
        pytest.param(b"tests/test_x.py", id="bytes"),
        pytest.param("tests/a\x00b.py", id="a NUL"),
        pytest.param("/tests/test_x.py", id="absolute"),
        pytest.param("../test_x.py", id="leaving the repository"),
        pytest.param("tests//test_x.py", id="an empty segment"),
        pytest.param(".", id="the whole repository"),
        pytest.param(f" {_TEST} ", id="padded"),
        pytest.param("tests/" + "x" * 600 + ".py", id="longer than a path can be"),
    ],
)
def test_add_owned_path_refuses_a_path_that_is_not_one_canonical_path(scene, add_owned_path, path):
    card = scene.stopped()
    before = scene.everything()

    assert _call(scene, add_owned_path, card.id, path) is False

    assert scene.everything() == before


def test_add_owned_path_adds_one_path_to_a_card_for_its_whole_life(scene, add_owned_path):
    """The kernel reads one event per card, naming the last entry of the list; a second path would break that."""
    card = scene.stopped()
    assert _call(scene, add_owned_path, card.id, _TEST) is True
    settled = scene.everything()

    assert _call(scene, add_owned_path, card.id, _MENU) is False
    assert _call(scene, add_owned_path, card.id, _TEST) is False

    assert scene.everything() == settled
    assert _row(scene, card.id)["owned_paths"] == json.dumps([_CODE, _TEST])
    assert grant.granted_files(scene.conn, card.id) == frozenset({_TEST})


def test_add_owned_path_refuses_a_list_that_would_not_end_with_the_path(scene, add_owned_path, monkeypatch):
    """The kernel reads an owner-added path only as the last entry of the stored list."""
    card = scene.stopped()
    monkeypatch.setattr(kb, "normalize_owned_paths", lambda paths: [paths[-1], *paths[:-1]])
    before = scene.everything()

    assert _call(scene, add_owned_path, card.id) is False

    assert scene.everything() == before


def test_add_owned_path_opens_no_transaction_of_its_own(scene, add_owned_path):
    card = scene.stopped()
    before = scene.everything()

    with pytest.raises(RuntimeError, match="the caller's transaction fails"):
        with kb.write_txn(scene.conn):
            assert add_owned_path(scene.conn, card.id, _TEST, **_GIVEN) is True
            raise RuntimeError("the caller's transaction fails")

    assert scene.everything() == before


def test_add_owned_path_writes_nothing_when_the_guarded_update_changes_no_row(scene, add_owned_path):
    card = scene.stopped()
    scene.conn.execute(
        "CREATE TRIGGER another_writer BEFORE UPDATE OF owned_paths ON tasks BEGIN SELECT RAISE(IGNORE); END"
    )
    before = scene.everything()

    assert _call(scene, add_owned_path, card.id) is False

    assert scene.everything() == before


@pytest.mark.parametrize(
    ("column", "value"),
    [
        pytest.param("owned_paths", json.dumps([_CODE, _PAGE]), id="another writer changed the list"),
        pytest.param("status", "ready", id="another writer resumed the card"),
    ],
)
def test_add_owned_path_keeps_what_another_writer_changed_between_its_read_and_its_update(
    scene, add_owned_path, monkeypatch, column, value,
):
    card = scene.stopped()
    normalize, fired = kb.normalize_owned_paths, []

    def normalizing_while_another_writer_works(paths):
        result = normalize(paths)
        if _is_the_new_list(paths) and not fired:
            fired.append(True)
            scene.conn.execute(f"UPDATE tasks SET {column} = ? WHERE id = ?", (value, card.id))
        return result

    monkeypatch.setattr(kb, "normalize_owned_paths", normalizing_while_another_writer_works)
    before, events = _row(scene, card.id), scene.state(card)["events"]

    assert _call(scene, add_owned_path, card.id) is False

    after = _row(scene, card.id)
    assert fired == [True]
    assert {key for key in before if before[key] != after[key]} == {column}
    assert after[column] == value
    assert scene.state(card)["events"] == events


def test_add_owned_path_lets_a_failing_write_end_the_transaction_of_its_caller(scene, add_owned_path):
    card = scene.stopped()
    scene.conn.execute(
        "CREATE TRIGGER disk_fault BEFORE INSERT ON task_events WHEN NEW.kind = 'owned_path_added' "
        "BEGIN SELECT RAISE(ABORT, 'disk fault'); END"
    )
    before = scene.everything()

    with pytest.raises(sqlite3.IntegrityError, match="disk fault"):
        _call(scene, add_owned_path, card.id)

    assert scene.everything() == before
    assert not scene.conn.in_transaction


def test_add_owned_path_lets_a_read_that_raises_end_the_transaction_of_its_caller(scene, add_owned_path):
    card = scene.stopped()
    before = scene.everything()

    scene.conn.set_authorizer(_deny_reading_owned_paths)
    try:
        with pytest.raises(sqlite3.DatabaseError):
            _call(scene, add_owned_path, card.id)
    finally:
        scene.conn.set_authorizer(None)

    assert scene.everything() == before
    assert not scene.conn.in_transaction


def test_add_owned_path_keeps_multibyte_names_in_the_list_and_in_the_event(scene, add_owned_path):
    card = scene.stopped(path=_CAFE)
    scene.write("UPDATE tasks SET owned_paths = ? WHERE id = ?", json.dumps([_CODE, "docs/日本語.md"]), card.id)

    assert _call(scene, add_owned_path, card.id, _CAFE) is True

    assert _row(scene, card.id)["owned_paths"] == json.dumps([_CODE, "docs/日本語.md", _CAFE])
    assert scene.state(card)["events"][-1] == ("owned_path_added", {"path": _CAFE, **_GIVEN})


_CHECK = "def test_form():\n    assert True\n"


def _commit(workspace: Path, path: str, text: str, message: str) -> None:
    (workspace / path).parent.mkdir(parents=True, exist_ok=True)
    (workspace / path).write_text(text, encoding="utf-8")
    _git(workspace, "add", "--", path)
    _git(workspace, "commit", "-q", "-m", message)


def test_a_card_with_the_added_path_completes_with_its_earlier_work_and_that_one_file(scene):
    """Point 10.8: the kernel takes the widened list as the card's scope."""
    card = scene.stopped()
    assert scene.answer(card) == "resumed"
    run = kb.claim_task(scene.conn, card.id, claimer=f"{_WORKER}:2")
    _commit(card.workspace, _TEST, _CHECK, "the check")

    done = kb.complete_task(scene.conn, card.id, summary="Done, with the check.", expected_run_id=run.current_run_id)

    assert done is True
    assert kb.get_task(scene.conn, card.id).status == "done"


@pytest.mark.parametrize(
    "other",
    [
        pytest.param(_MENU, id="another test file"),
        pytest.param(_PAGE, id="a page of the documentation"),
        pytest.param("README.md", id="the readme"),
    ],
)
def test_a_card_with_the_added_path_still_refuses_any_other_path_outside_its_list(scene, other):
    card = scene.stopped()
    assert scene.answer(card) == "resumed"
    run = kb.claim_task(scene.conn, card.id, claimer=f"{_WORKER}:2")
    _commit(card.workspace, _TEST, _CHECK, "the check")
    _commit(card.workspace, other, "changed\n", "something else")

    with pytest.raises(kb.WorktreeScopeError) as refused:
        kb.complete_task(scene.conn, card.id, summary="Done.", expected_run_id=run.current_run_id)

    assert other in str(refused.value)
    assert _TEST not in str(refused.value)
    assert kb.get_task(scene.conn, card.id).status == "running"


def _a_folder_where_the_added_file_was(workspace: Path) -> None:
    _git(workspace, "rm", "-q", "--", _TEST)
    _commit(workspace, f"{_TEST}/child.py", "child = 1\n", "a folder where the check was")


def _the_added_file_and_a_longer_name(workspace: Path) -> None:
    _commit(workspace, _TEST, _CHECK, "the check")
    _commit(workspace, f"{_TEST}.bak", "def test_form():\n    pass\n", "a longer name")


@pytest.mark.parametrize(
    ("change", "outside"),
    [
        pytest.param(_a_folder_where_the_added_file_was, f"{_TEST}/child.py", id="a path below the name of the file"),
        pytest.param(_the_added_file_and_a_longer_name, f"{_TEST}.bak", id="a longer name that starts with the file"),
    ],
)
def test_a_card_with_the_added_path_admits_that_one_file_only_not_what_lies_below_or_beyond_its_name(
    scene, change, outside,
):
    """The added file is no folder and no prefix: the kernel names the other path as outside the list."""
    card = scene.stopped()
    assert scene.answer(card) == "resumed"
    run = kb.claim_task(scene.conn, card.id, claimer=f"{_WORKER}:2")
    change(card.workspace)

    with pytest.raises(kb.WorktreeScopeError) as refused:
        kb.complete_task(scene.conn, card.id, summary="Done.", expected_run_id=run.current_run_id)

    assert outside in str(refused.value)
    assert _TEST not in str(refused.value).replace(outside, "")
    assert kb.get_task(scene.conn, card.id).status == "running"


def test_a_request_for_changes_keeps_the_added_path_in_the_list_the_work_comes_back_with(scene, monkeypatch):
    monkeypatch.setattr(model_policy, "reviewer_profile_ids", lambda: (_REVIEWER,))
    card = scene.stopped(review=True)
    assert scene.answer(card) == "resumed"
    run = kb.claim_task(scene.conn, card.id, claimer=f"{_WORKER}:2")
    _commit(card.workspace, _TEST, _CHECK, "the check")
    kb.request_review(
        scene.conn, card.id, summary="Ready, with the check.", reviewer=_REVIEWER, expected_run_id=run.current_run_id,
    )
    review = kb.claim_review_task(scene.conn, card.id, claimer=f"{_REVIEWER}:1")

    changed, implementer = kb.request_changes(
        scene.conn, card.id, reason="Please rename the check.", expected_run_id=review.current_run_id,
    )

    assert changed is True
    assert implementer == _WORKER
    assert kb.get_task(scene.conn, card.id).owned_paths == [_CODE, _TEST]
    assert grant.granted_files(scene.conn, card.id) == frozenset({_TEST})
    assert [kind for kind, _ in scene.state(card)["events"]].count("owned_path_added") == 1


_LONG_AGO = 40 * 24 * 3600
_PREFIX = "Owner added one owned path: "
_BLOB = "cd" * 20


def _ended_pruned_and_reopened(scene: Scene, card: Card, *, prune: bool = True, handover=None) -> None:
    """The card ends, the cleanup of the kernel prunes its old events, the dashboard reopens it, a worker claims it."""
    assert kb.complete_task(scene.conn, card.id, summary="Done.", expected_run_id=card.run) is True
    if prune:
        scene.write("UPDATE task_events SET created_at = created_at - ? WHERE task_id = ?", _LONG_AGO, card.id)
    if handover is not None:
        _hand_over(scene, card, handover)
    if prune:
        assert kb.gc_events(scene.conn) > 0
    scene.write(
        "UPDATE tasks SET status = 'ready', claim_lock = NULL, claim_expires = NULL, worker_pid = NULL "
        "WHERE id = ? AND task_kind = 'work'", card.id,
    )
    claimed = kb.claim_task(scene.conn, card.id, claimer=f"{_WORKER}:3")
    card.run = claimed.current_run_id
    # The kernel removed the worktree when the card ended; the worker's start puts it back, on the branch that kept the work.
    card.workspace, branch = kb._resolve_worktree_workspace(claimed)
    kb.set_workspace_path(scene.conn, card.id, card.workspace)
    kb.set_branch_name(scene.conn, card.id, branch)


@pytest.mark.parametrize(
    "reassigned",
    [pytest.param(True, id="then reassigned to the read-only reviewer"), pytest.param(False, id="and left as it is")],
)
def test_a_reopened_card_whose_history_the_cleanup_pruned_is_not_waiting_and_the_stop_stays_unanswered(
    scene, monkeypatch, reassigned,
):
    """Finding A with the real kernel: ended, pruned by gc_events, reopened as the dashboard does, claimed, asking."""
    card = scene.build()
    _ended_pruned_and_reopened(scene, card)
    assert {kind for kind, _ in scene.state(card)["events"]} & {"created", "review_requested"} == set()
    assert scene.state(card)["owned"] == json.dumps([_CODE])
    scene.ask(card)
    if reassigned:
        assert kb.assign_task(scene.conn, card.id, _REVIEWER) is True
        assert (scene.state(card)["status"], scene.state(card)["owned"]) == ("blocked", "[]")
    asked, check = [], atf.check_added_test_file
    monkeypatch.setattr(atf, "check_added_test_file", lambda *args, **kwargs: asked.append(args) or check(*args, **kwargs))
    before = scene.everything()

    for choice, words in ((1, None), (1, "Please add it."), (None, None), (None, "Words only."), (2, None)):
        assert scene.answer(card, choice, words) == "not_waiting"

    assert scene.everything() == before
    assert asked == []
    _still_waiting(scene, card)
    assert scene.state(card)["owned"] == ("[]" if reassigned else json.dumps([_CODE]))


@pytest.mark.parametrize(
    ("stop", "choice"),
    [pytest.param("question", 2, id="a question of the builder"), pytest.param("review_limit", 1, id="the limit of the reviews")],
)
def test_a_card_with_no_recorded_scope_still_takes_the_answer_to_every_other_stop(scene, stop, choice):
    """Decision A binds the stop test_file only: the same card answers any other stop as before."""
    card = scene.build(owned_later=True)
    oq.declare_owner_question(
        scene.conn, card.id, stop, _ORDINARY_QUESTION, copy.deepcopy(_ORDINARY_CHOICES), "optional",
        board=scene.project["board"], expected_run_id=card.run,
    )
    card.stop_ref = _stop_ref(scene.owner, card.id, _newest_blocked(scene.conn, card.id))

    assert scene.answer(card, choice, "The long one, please.") == "resumed"

    assert scene.state(card)["owned"] == json.dumps([_CODE])


def _comment(scene: Scene, task_id: str, body, author: str = oq.ANSWER_AUTHOR) -> None:
    """One comment row as given: the text need not be UTF-8, and no event is written for it."""
    scene.write(
        "INSERT INTO task_comments (task_id, author, body, created_at) VALUES (?, ?, CAST(? AS TEXT), ?)",
        task_id, author, body, int(time.time()),
    )


def _owner_comment(body):
    return lambda scene, card: _comment(scene, card.id, body)


_EARLIER_ADDITION_SHOWS = {
    "an owned_path_added event of the card": _earlier_addition,
    "a comment of the owner that ends with the added line": _owner_comment(_body(_added_line(_MENU, _BLOB))),
    "the same comment with the words of the owner above the line": _owner_comment(
        _body(_added_line(_MENU, _BLOB), "Yes, please add it.\nIt is the one check.")
    ),
    "a comment of the owner that holds the added line alone": _owner_comment(_added_line(_MENU, _BLOB)),
    "a last line that starts with the prefix and goes on in its own way": _owner_comment(
        f"The owner answered.\n{_PREFIX}whatever follows"
    ),
    "the added line of a path with multibyte letters": _owner_comment(_body(_added_line(_CAFE, _BLOB))),
    "the added line after many other comments of the owner": lambda scene, card: [
        _comment(scene, card.id, "Café 日本語 \x00 and a NUL"),
        _comment(scene, card.id, _body("Last line.")),
        _comment(scene, card.id, _body(_added_line(_MENU, _BLOB))),
    ],
    "a comment of the owner that is no UTF-8 text": _owner_comment(b"The owner wrote \xff\xfe."),
    "a comment of the owner that holds the added line and then no UTF-8 text": _owner_comment(
        _added_line(_MENU, _BLOB).encode("utf-8") + b"\xff"
    ),
    "a comment of the owner that stops inside a multibyte letter": _owner_comment("Café".encode("utf-8")[:-1]),
}
_NO_EARLIER_ADDITION_SHOWS = {
    "no comment and no event": lambda scene, card: None,
    "an answer of the owner to an ordinary question": _owner_comment(_body("Choice 1 is the long one.")),
    "the added line in the words of the owner and a refusal sentence last": _owner_comment(
        _body(atf.SENTENCES["not_at_base"], _added_line(_MENU, _BLOB))
    ),
    "the added line followed by a last line of other words": _owner_comment(f"{_added_line(_MENU, _BLOB)}\nThanks."),
    "the prefix in the middle of the last line": _owner_comment(f"I read that {_PREFIX}{_MENU} was added."),
    "an empty comment of the owner": _owner_comment(""),
    "multibyte letters and NUL text in the comments of the owner": lambda scene, card: [
        _comment(scene, card.id, "Café 日本語 🙂"),
        _comment(scene, card.id, "words with a NUL \x00 inside\nLast line \x00"),
        _comment(scene, card.id, f"\x00{_PREFIX}{_MENU}"),
    ],
    "the added line in a comment of another author": lambda scene, card: _comment(
        scene, card.id, _body(_added_line(_MENU, _BLOB)), _WORKER,
    ),
    "no UTF-8 text in a comment of another author": lambda scene, card: _comment(scene, card.id, b"\xff\xfe", _WORKER),
    "the added line in a comment of the owner on another card": lambda scene, card: _comment(
        scene, scene.other(["docs/other_page.md"]), _body(_added_line(_MENU, _BLOB)),
    ),
    "no UTF-8 text in a comment of the owner on another card": lambda scene, card: _comment(
        scene, scene.other(["docs/other_page.md"]), b"\xff\xfe",
    ),
}


@pytest.mark.parametrize("name", list(_EARLIER_ADDITION_SHOWS))
def test_add_owned_path_refuses_when_an_earlier_addition_cannot_be_ruled_out_and_writes_nothing(
    scene, add_owned_path, name,
):
    """Finding B: the comment of the owner outlives the events the cleanup prunes, and a body nobody can read proves nothing."""
    card = scene.stopped()
    _EARLIER_ADDITION_SHOWS[name](scene, card)
    before = scene.everything()

    assert _call(scene, add_owned_path, card.id, _TEST) is False

    assert scene.everything() == before
    assert not scene.conn.in_transaction


@pytest.mark.parametrize("name", list(_NO_EARLIER_ADDITION_SHOWS))
def test_add_owned_path_takes_the_first_path_when_nothing_shows_an_earlier_addition(scene, add_owned_path, name):
    """Only a comment of the owner whose last line is the added line, and a body nobody can read, count as proof."""
    card = scene.stopped()
    _NO_EARLIER_ADDITION_SHOWS[name](scene, card)
    before = scene.everything()

    assert _call(scene, add_owned_path, card.id, _TEST) is True

    after = scene.everything()
    assert {table for table in before if before[table] != after[table]} == {"tasks", "task_events"}
    assert _row(scene, card.id)["owned_paths"] == json.dumps([_CODE, _TEST])
    kind, payload = scene.conn.execute(
        "SELECT kind, payload FROM task_events WHERE task_id = ? ORDER BY id DESC LIMIT 1", (card.id,),
    ).fetchone()
    assert (kind, json.loads(payload)) == ("owned_path_added", {"path": _TEST, **_GIVEN})


def _deny_reading_comment_bodies(action, table, column, database, source):
    """A read of the one column fails, as a store that cannot be read does."""
    denied = (action, table, column) == (sqlite3.SQLITE_READ, "task_comments", "body")
    return sqlite3.SQLITE_DENY if denied else sqlite3.SQLITE_OK


def test_add_owned_path_lets_a_read_of_the_comments_that_raises_end_the_transaction_of_its_caller(
    scene, add_owned_path,
):
    card = scene.stopped()
    before = scene.everything()

    scene.conn.set_authorizer(_deny_reading_comment_bodies)
    try:
        with pytest.raises(sqlite3.DatabaseError):
            _call(scene, add_owned_path, card.id)
    finally:
        scene.conn.set_authorizer(None)

    assert scene.everything() == before
    assert not scene.conn.in_transaction
    assert _call(scene, add_owned_path, card.id) is True


def test_a_read_of_the_comments_that_raises_ends_the_answer_with_nothing_written(scene, monkeypatch):
    """The error of the evidence reaches the caller: no answer is recorded, the stop waits, the retry works."""
    card = scene.stopped()
    guard = addition.add_owned_path

    def failing(*args, **kwargs):
        scene.conn.set_authorizer(_deny_reading_comment_bodies)
        try:
            return guard(*args, **kwargs)
        finally:
            scene.conn.set_authorizer(None)

    monkeypatch.setattr(addition, "add_owned_path", failing)
    before = scene.everything()

    with pytest.raises(sqlite3.DatabaseError):
        scene.answer(card)

    assert scene.everything() == before
    assert not scene.conn.in_transaction
    _still_waiting(scene, card)
    monkeypatch.setattr(addition, "add_owned_path", guard)
    assert scene.answer(card) == "resumed"


def _added_once_ended_and_reopened(scene: Scene, *, pruned: bool) -> Card:
    """The first addition through the real answer, then the end of the card, the cleanup if asked, and the reopen."""
    card = scene.stopped()
    assert scene.answer(card) == "resumed"
    card.run = kb.claim_task(scene.conn, card.id, claimer=f"{_WORKER}:2").current_run_id
    _commit(card.workspace, _TEST, _CHECK, "the check")
    _ended_pruned_and_reopened(scene, card, prune=pruned, handover=[_CODE, _TEST] if pruned else None)
    assert scene.state(card)["owned"] == json.dumps([_CODE, _TEST])
    return card


def test_a_second_test_file_is_not_waiting_after_the_cleanup_pruned_the_event_of_the_first(scene):
    """Finding B end to end: the event is gone, the scope record is still there, the comment alone stops the grant."""
    card = _added_once_ended_and_reopened(scene, pruned=True)
    kinds = [kind for kind, _ in scene.state(card)["events"]]
    assert "owned_path_added" not in kinds and "created" not in kinds
    scene.ask(card, _MENU)
    before = scene.everything()

    for choice, words in ((1, None), (1, "Yes, this one too.")):
        assert scene.answer(card, choice, words) == "not_waiting"

    assert scene.everything() == before
    _still_waiting(scene, card)
    state = scene.state(card)
    assert state["owned"] == json.dumps([_CODE, _TEST])
    assert [kind for kind, _ in state["events"] if kind == "owned_path_added"] == []
    assert [author for author, _ in state["comments"]].count(oq.ANSWER_AUTHOR) == 1


def test_a_second_test_file_is_refused_at_its_declaration_when_the_events_are_all_there(scene):
    """The same flow with no cleanup: the check of the kernel refuses the declaration, as it did."""
    card = _added_once_ended_and_reopened(scene, pruned=False)
    assert [kind for kind, _ in scene.state(card)["events"]].count("owned_path_added") == 1
    before = scene.everything()

    with pytest.raises(ValueError) as refused:
        scene.ask(card, _MENU)

    assert str(refused.value) == f"second_addition: {atf.SENTENCES['second_addition']}"
    assert scene.everything() == before


def test_the_comment_of_a_real_addition_alone_makes_the_guard_refuse_a_second_path(scene, add_owned_path):
    """Relationship: the last line the answer writes is the line the guard reads, with only the event row deleted."""
    card = scene.stopped()
    assert scene.answer(card) == "resumed"
    scene.write("DELETE FROM task_events WHERE task_id = ? AND kind = ?", card.id, atf.OWNED_PATH_ADDED_EVENT_KIND)
    scene.write("UPDATE tasks SET status = 'blocked' WHERE id = ?", card.id)
    assert [kind for kind, _ in scene.state(card)["events"]].count("owned_path_added") == 0
    before = scene.everything()

    assert _call(scene, add_owned_path, card.id, _MENU) is False

    assert scene.everything() == before
    scene.write("DELETE FROM task_comments WHERE task_id = ? AND author = ?", card.id, oq.ANSWER_AUTHOR)
    assert _call(scene, add_owned_path, card.id, _MENU) is True
    assert json.loads(_row(scene, card.id)["owned_paths"]) == [_CODE, _TEST, _MENU]


def test_the_added_line_has_one_source_and_is_the_sentence_the_previous_version_wrote():
    assert addition.ADDED_LINE_PREFIX == _PREFIX
    for path, blob in ((_TEST, _BLOB), (_CAFE, _BLOB), ("tests/a\x00b.py", "")):
        assert addition.added_line(path, blob) == _added_line(path, blob)
        assert addition.added_line(path, blob).startswith(addition.ADDED_LINE_PREFIX)
    assert [code for code, sentence in atf.SENTENCES.items() if sentence.startswith(addition.ADDED_LINE_PREFIX)] == []


def test_the_answer_builds_its_last_line_with_the_function_of_the_module(scene, monkeypatch):
    card = scene.stopped()
    blob = _git(scene.repo, "rev-parse", f"{card.base}:{_TEST}")
    monkeypatch.setattr(addition, "added_line", lambda path, blob: f"MARK {path} {blob}")

    assert scene.answer(card) == "resumed"

    assert scene.state(card)["comments"][-1] == (oq.ANSWER_AUTHOR, _body(f"MARK {_TEST} {blob}"))
