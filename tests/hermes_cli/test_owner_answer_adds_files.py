"""The owner's one answer adds the one or two files a sent-back card needs to that card (card C).

A builder whose card a delivery sent back declares the stop ``files`` with the exact files in
``paths``. The owner sees one ordinary question with two fixed choices and no path. Yes re-checks
the files in the transaction of the answer and adds them; No adds nothing and resumes the card;
a check that refuses records the answer with the sentence of its code and leaves the card
waiting. The scene builds a real board in a temporary home and a real git repository with one
worktree for each card; the store is never replaced by a double. The records the kernel keeps of
a delivery that was sent back are written here as ``kanban_delivery._continuation`` writes them;
the last test makes them through the real delivery.
"""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import hashlib
import json
import os
import sqlite3
import subprocess
from pathlib import Path

import pytest

from hermes_cli import kanban_added_files as caf
from hermes_cli import kanban_added_test_file as atf
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_owned_file_grant as grant
from hermes_cli import kanban_owned_path_addition as addition
from hermes_cli import owner_questions as oq
from hermes_cli import owner_workspace as ow
from hermes_cli.owner_text import check_owner_text
from tests.hermes_cli.test_kanban_delivery import _git as _delivery_git, board  # noqa: F401  (board is a fixture)
from tests.hermes_cli.test_kanban_delivery_auto_merge import armed  # noqa: F401  (armed is a fixture)
from tests.hermes_cli.test_kanban_delivery_exact_base_arm import exact  # noqa: F401  (exact is a fixture)
from tests.hermes_cli.test_kanban_delivery_github import REPO
from tests.hermes_cli.test_kanban_delivery_publish_step import _events, _tick
from tests.hermes_cli.test_kanban_delivery_review_cards import _state, world  # noqa: F401  (world is a fixture)
from tests.hermes_cli.test_kanban_delivery_update import _approve_card, _closes, _continued, _task
from tests.tools.test_kanban_ask_owner import (  # noqa: F401  (worker is a fixture)
    CHOICES, TOOL, _board_state, _dispatch, _every_row, _read, worker,
)

_WORKER = "raphael-worker"
_CODE = "hermes_cli/sign_up_form.py"
_OTHER = "hermes_cli/sign_up_mail.py"
_TEST = "tests/hermes_cli/test_sign_up_mail.py"
_PAGE = "docs/unrelated_page.md"
_CAFE = "hermes_cli/café_日本語.py"
_WORKFLOW = ".github/workflows/ci.yml"
_FREEZE = "tests/fork_freeze/pin.py"
_POLICY = "hermes_cli/kanban_delivery_policy.json"
_SCRIPT = "scripts/run.sh"
_LINK = "hermes_cli/link_to_form.py"
_QUESTION = (
    "The fix the review asked for needs more files of the platform that this work may not "
    "change. May it change them?"
)
_BASE_FILES = {
    "README.md": "base\n",
    _CODE: "value = 1\n",
    _OTHER: "mail = 1\n",
    _TEST: "def test_mail():\n    pass\n",
    _PAGE: "page\n",
    _CAFE: "cafe = 1\n",
    _WORKFLOW: "name: ci\n",
    _FREEZE: "pin = 1\n",
    _POLICY: "{}\n",
    _SCRIPT: "echo run\n",
}
_FULL = [f"docs/page_{number}.md" for number in range(kb._MAX_OWNED_PATHS)]
_ADDED_KEYS = ["path", "blob", "stop_ref", "actor", "added_at"]


def _comment(last: str, words: str | None = None, *, choice: int = 1) -> str:
    """The comment of an answer as the platform writes it, with *last* as its last line."""
    lines = [f"The owner answered: {_QUESTION}", f"Choice {choice}: {oq.FILES_CHOICES[choice - 1]}"]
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


@pytest.fixture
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
def repo(tmp_path, _hermetic_git) -> Path:
    path = tmp_path / "repo"
    path.mkdir()
    _git(path, "init", "-q", "-b", "main")
    for name, text in _BASE_FILES.items():
        (path / name).parent.mkdir(parents=True, exist_ok=True)
        (path / name).write_text(text, encoding="utf-8")
    (path / _SCRIPT).chmod(0o755)
    os.symlink("sign_up_form.py", path / _LINK)
    _git(path, "add", "-A")
    _git(path, "commit", "-q", "-m", "base")
    return path


@dataclasses.dataclass
class Card:
    id: str
    run: int
    workspace: Path
    base: str
    source: str | None
    stop_ref: str = ""


class Scene:
    """One real board with one Project, one real git repository, and the owner who answers."""

    def __init__(self, owner: ow.OwnerContext, project: dict, conn, repo: Path):
        self.owner, self.project, self.conn, self.repo = owner, project, conn, repo
        self.count = 0

    def write(self, sql: str, *params) -> None:
        with kb.write_txn(self.conn):
            self.conn.execute(sql, params)

    def event(self, task_id: str, kind: str, payload: dict) -> None:
        with kb.write_txn(self.conn):
            kb._append_event(self.conn, task_id, kind, payload)

    def build(self, title: str = "Builder", *, owned=(_CODE,), kind: str | None = "continuation") -> Card:
        """A running card in its own git worktree, with its earlier work committed.

        *kind* says how the kernel recorded the card: the continuation of a delivered head ("continuation"), an
        update card ("update"), or one of the records that do not make a return card: a plain card (None), a child
        with no record ("linked_only"), a continuation record of a head that was never delivered ("wrong_identity"),
        and an update record that names another card ("other_update").
        """
        self.count += 1
        pid = self.project["project_id"]
        # A card with no scope holds the whole repository, and the check would find the file held.
        self.write("UPDATE tasks SET owned_paths = ? WHERE project_id = ? AND owned_paths IS NULL", json.dumps([_PAGE]), pid)
        source = None
        if kind is not None:
            source = kb.create_task(
                self.conn, title="Delivered work", assignee=_WORKER, project_id=pid, owned_paths=list(owned),
                workspace_kind="worktree", workspace_path=str(self.repo), branch_name=f"feature/delivered-{self.count}",
            )
            self.write("UPDATE tasks SET status = 'done' WHERE id = ?", source)
        card = kb.create_task(
            self.conn, title=title, assignee=_WORKER, project_id=pid, owned_paths=list(owned),
            workspace_kind="worktree", workspace_path=str(self.repo), branch_name=f"feature/sign-up-{self.count}",
            parents=[source] if source else [],
        )
        run = kb.claim_task(self.conn, card, claimer=f"{_WORKER}:1")
        workspace, branch = kb._resolve_worktree_workspace(run)
        kb.set_workspace_path(self.conn, card, workspace)
        kb.set_branch_name(self.conn, card, branch)
        base = kb.record_worktree_base(self.conn, card, workspace)
        (workspace / _CODE).write_text("value = 2\n")
        _git(workspace, "add", _CODE)
        _git(workspace, "commit", "-q", "-m", "earlier work")
        if kind in ("continuation", "wrong_identity"):
            self.write(
                "INSERT INTO kanban_deliveries (source_task_id, source_head, created_at, pull_request_head)"
                " VALUES (?, ?, 0, ?)", source, base, base,
            )
            delivered = base if kind == "continuation" else "0" * 40
            self.event(source, "review_followup_recorded", {
                "followup_task_id": card, "implementer": _WORKER,
                "identity": kb._review_followup_identity_key(reviewed_task_id=source, candidate=f"{delivered} continuation"),
            })
        elif kind in ("update", "other_update"):
            self.event(source, "delivery_updated", {"update_task_id": card if kind == "update" else "t_other"})
        return Card(card, run.current_run_id, workspace, base, source)

    def ask(self, card: Card, paths=(_OTHER, _TEST), question: str = _QUESTION) -> Card:
        """The card asks for *paths* through the real declaration, which runs the check against real git.

        A tuple here is only a short way to write the list a worker sends; any other form goes through as given.
        """
        oq.declare_owner_question(
            self.conn, card.id, "files", question, None, None,
            paths=list(paths) if isinstance(paths, tuple) else copy.copy(paths),
            board=self.project["board"], expected_run_id=card.run,
        )
        card.stop_ref = _stop_ref(self.owner, card.id, _newest_blocked(self.conn, card.id))
        return card

    def stopped(self, title: str = "Builder", *, paths=(_OTHER, _TEST), **kwargs) -> Card:
        return self.ask(self.build(title, **kwargs), paths)

    def claim_again(self, card: Card) -> None:
        card.run = kb.claim_task(self.conn, card.id, claimer=f"{_WORKER}:2").current_run_id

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

    def declared(self, card: Card) -> tuple[int, dict]:
        event_id, raw = self.conn.execute(
            "SELECT id, payload FROM task_events WHERE task_id = ? AND kind = ? ORDER BY id DESC LIMIT 1",
            (card.id, oq.DECLARED_EVENT),
        ).fetchone()
        return event_id, json.loads(raw)


@pytest.fixture
def scene(owner, repo):
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(ow, "_confirm", lambda *_args, **_kwargs: {"approved": True})
        project = ow.bootstrap(owner, idempotency_key="setup-sign-up", name="Sign up")
    assert project["ok"] is True
    kb.write_board_dispatch_state(project["board"], dispatch_enabled=True)
    with contextlib.closing(kb.connect(board=project["board"])) as conn:
        yield Scene(owner, project, conn, repo)


def _blobs(scene: Scene, card: Card, paths) -> list[str]:
    return [_git(scene.repo, "rev-parse", f"{card.base}:{path}") for path in paths]


def _refused(scene: Scene, card: Card, code: str, paths=(_OTHER, _TEST)) -> None:
    """The declaration is refused with the code and its sentence, and nothing is written."""
    before = scene.everything()
    with pytest.raises(ValueError) as refused:
        scene.ask(card, paths)
    assert str(refused.value) == f"{code}: {caf.SENTENCES[code]}"
    assert scene.everything() == before


# ---------------------------------------------------------------------------
# Pinning tests: the owner's one answer
# ---------------------------------------------------------------------------


def test_owner_yes_adds_two_files_to_the_return_card_and_resumes_it(scene):
    """Case 2a, the 587 shape: one code file and its test are added in order, as one answer."""
    card = scene.stopped(paths=(_OTHER, _TEST))
    blobs = _blobs(scene, card, (_OTHER, _TEST))
    before = scene.state(card)
    assert (before["status"], before["block_kind"], before["owned"]) == ("blocked", "needs_input", json.dumps([_CODE]))

    assert scene.answer(card) == "resumed"

    after = scene.state(card)
    assert (after["status"], after["owned"]) == ("ready", json.dumps([_CODE, _OTHER, _TEST]))
    new = after["events"][len(before["events"]):]
    assert sorted(kind for kind, _ in new) == sorted(
        ["owned_path_added", "owned_path_added", oq.ANSWERED_EVENT, "commented", "unblocked"]
    )
    answer = next(payload for kind, payload in new if kind == oq.ANSWERED_EVENT)
    added = [payload for kind, payload in new if kind == "owned_path_added"]
    assert {key: value for key, value in answer.items() if key != "answered_at"} == {
        "stop_ref": card.stop_ref, "choice": 1, "words_length": 0, "actor": scene.owner.actor,
    }
    assert [list(event) for event in added] == [_ADDED_KEYS + ["addition_size"]] * 2
    assert [(event["path"], event["blob"], event["addition_size"]) for event in added] == [
        (_OTHER, blobs[0], 2), (_TEST, blobs[1], 2),
    ]
    assert {(event["stop_ref"], event["actor"], event["added_at"]) for event in added} == {
        (card.stop_ref, scene.owner.actor, answer["answered_at"]),
    }
    assert after["comments"][len(before["comments"]):] == [(oq.ANSWER_AUTHOR, _comment(caf.added_line([_OTHER, _TEST], blobs)))]
    assert grant.granted_files(scene.conn, card.id) == frozenset({_OTHER, _TEST})


def test_owner_yes_adds_one_code_file_to_the_return_card(scene):
    """Case 2b, the 594 shape: exactly the one file the builder named, and nothing else, is added."""
    card = scene.stopped(paths=(_OTHER,))
    blob = _blobs(scene, card, (_OTHER,))[0]
    before = scene.state(card)

    assert scene.answer(card) == "resumed"

    after = scene.state(card)
    assert (after["status"], after["owned"]) == ("ready", json.dumps([_CODE, _OTHER]))
    added = [payload for kind, payload in after["events"][len(before["events"]):] if kind == "owned_path_added"]
    assert [list(event) for event in added] == [_ADDED_KEYS]
    assert (added[0]["path"], added[0]["blob"]) == (_OTHER, blob)
    assert after["comments"][-1] == (oq.ANSWER_AUTHOR, _comment(caf.added_line([_OTHER], [blob])))
    assert grant.granted_files(scene.conn, card.id) == frozenset({_OTHER})


def test_owner_no_adds_nothing_and_resumes_with_the_sentence(scene):
    card = scene.stopped()
    before = scene.state(card)

    assert scene.answer(card, 2) == "resumed"

    after = scene.state(card)
    assert (after["status"], after["owned"]) == ("ready", before["owned"])
    new = after["events"][len(before["events"]):]
    assert sorted(kind for kind, _ in new) == sorted([oq.ANSWERED_EVENT, "commented", "unblocked"])
    assert next(payload["choice"] for kind, payload in new if kind == oq.ANSWERED_EVENT) == 2
    assert after["comments"][len(before["comments"]):] == [
        (oq.ANSWER_AUTHOR, _comment(oq.FILES_NOT_ALLOWED_LINE, choice=2)),
    ]
    assert oq.FILES_NOT_ALLOWED_LINE == "The owner did not allow more files."
    assert grant.granted_files(scene.conn, card.id) == frozenset()


def test_second_files_stop_after_no_is_refused(scene):
    card = scene.stopped()
    assert scene.answer(card, 2) == "resumed"
    scene.claim_again(card)

    _refused(scene, card, "earlier_no", (_OTHER,))

    # The card may still ask the owner an ordinary question, as the owner is told.
    oq.declare_owner_question(
        scene.conn, card.id, "question", "Which page should Raphael build first?",
        [{"n": 1, "sentence": "The short one."}], "optional", board=scene.project["board"], expected_run_id=card.run,
    )
    assert scene.state(card)["status"] == "blocked"


@pytest.mark.parametrize("kind", [None, "linked_only", "wrong_identity", "other_update"])
def test_files_stop_on_a_card_not_made_by_a_delivery_return_is_refused(scene, kind):
    card = scene.build(kind=kind)
    _refused(scene, card, "not_a_return_card")
    assert scene.state(card)["status"] == "running"


@pytest.mark.parametrize("kind", ["continuation", "update"])
def test_both_kinds_of_return_card_may_ask(scene, kind):
    card = scene.stopped(kind=kind, paths=(_OTHER,))
    assert scene.state(card)["status"] == "blocked"
    assert scene.answer(card) == "resumed"
    assert json.loads(scene.state(card)["owned"]) == [_CODE, _OTHER]


@pytest.mark.parametrize(
    "path",
    [
        _WORKFLOW, ".github/CODEOWNERS", ".github", _FREEZE, "tests/fork_freeze/deep/er/pin.py",
        "tests/fork_freeze", _POLICY,
    ],
)
def test_denied_paths_are_refused(scene, path):
    card = scene.build()
    _refused(scene, card, "denied_path", (path,))
    _refused(scene, card, "denied_path", (_OTHER, path))
    _refused(scene, card, "denied_path", (path, _OTHER))


def test_a_path_beside_a_denied_folder_is_not_denied(scene):
    """A folder is denied as a folder: a name that only starts with it is checked like any other."""
    card = scene.build()
    for path in (".github_notes.md", "tests/fork_freeze_notes.py", "hermes_cli/kanban_delivery_policy.json.bak"):
        _refused(scene, card, "not_at_base", (path,))


def test_three_paths_are_refused(scene):
    card = scene.build()
    before = scene.everything()
    with pytest.raises(ValueError) as refused:
        scene.ask(card, (_OTHER, _TEST, _CAFE))
    assert str(refused.value) == oq.FILES_PATHS_REFUSAL
    assert scene.everything() == before


def test_a_card_that_holds_too_many_files_cannot_take_two_more(scene):
    card = scene.build(owned=[_CODE] + _FULL[:62])
    _refused(scene, card, "too_many_owned_paths", (_OTHER, _TEST))


@pytest.mark.parametrize(
    "path",
    ["hermes_cli/missing.py", _SCRIPT, _LINK, "hermes_cli", "hermes_cli/new_after_the_base.py"],
    ids=["absent", "executable", "symlink", "directory", "added after the base"],
)
def test_path_not_a_plain_file_at_base_is_refused(scene, path):
    card = scene.build()
    (card.workspace / "hermes_cli" / "new_after_the_base.py").write_text("new = 1\n")
    _git(card.workspace, "add", "-A")
    _git(card.workspace, "commit", "-q", "-m", "after the base")
    _refused(scene, card, "not_at_base", (path,))
    _refused(scene, card, "not_at_base", (_OTHER, path))


def test_question_and_choices_carry_no_path(scene):
    card = scene.stopped(paths=(_OTHER, _TEST))
    blobs = _blobs(scene, card, (_OTHER, _TEST))
    stored = scene.declared(card)[1]
    # The declaration keeps the files as data: the paths, one blob for each and the base.
    assert (stored["stop"], stored["paths"], stored["blobs"], stored["base"]) == ("files", [_OTHER, _TEST], blobs, card.base)

    served = scene.item(card, owner_answer=True)["question"]

    assert (served["stop"], served["text"], served["words"]) == ("question", _QUESTION, "optional")
    assert [(choice["n"], choice["sentence"]) for choice in served["choices"]] == [
        (1, oq.FILES_CHOICES[0]), (2, oq.FILES_CHOICES[1]),
    ]
    shown = json.dumps(served, ensure_ascii=False)
    for hidden in (_OTHER, _TEST, "sign_up_mail", ".py", card.id, str(scene.repo), scene.repo.name, "hermes-agent", *blobs, card.base):
        assert hidden not in shown
    for sentence in caf.SENTENCES.values():
        assert check_owner_text(sentence, "planner_prose") == sentence


@pytest.mark.parametrize("question", [f"May it change {_OTHER}?", f"May it change {_TEST}?", "May it change sign_up_mail.py?"])
def test_a_question_that_names_a_file_is_refused(scene, question):
    card = scene.build()
    before = scene.everything()
    with pytest.raises(ValueError):
        scene.ask(card, (_OTHER,), question)
    assert scene.everything() == before


_FORMS = {
    "none": None,
    "a string": _OTHER,
    "empty list": [],
    "a number": [1],
    "a null": [None],
    "a negative number": [-1],
    "zero": [0],
    "the same file twice": [_OTHER, _OTHER],
    "a dict": {"path": _OTHER},
    "a list in a list": [[_OTHER]],
    "three files": [_OTHER, _TEST, _CAFE],
    "bytes": [_OTHER.encode()],
    "a number for the list": 7,
    "true": True,
}

# One entry that is a string but not one canonical relative file of the project: refused with the code not_canonical.
_NOT_CANONICAL = {
    "a directory": "hermes_cli/",
    "a pattern": "hermes_cli/*.py",
    "a path leaving the repository": "../outside.py",
    "an absolute path": "/etc/passwd",
    "a path with a NUL": "a\x00b.py",
    "a path with a lone surrogate": "\udcff.py",
    "a path with a dot segment": "./" + _OTHER,
    "a path with a double slash": "hermes_cli//sign_up_mail.py",
    "an empty name": "",
}


@pytest.mark.parametrize("name", list(_FORMS) + list(_NOT_CANONICAL))
def test_unlisted_paths_form_is_refused_at_declaration(scene, monkeypatch, name):
    """Every form that is not one or two different canonical files in a list is refused, nothing is written, git is not read."""
    card = scene.build()
    reads = []
    monkeypatch.setattr(atf, "_git_read_base_entry", lambda *args: reads.append(args))
    before = scene.everything()
    if name in _FORMS:
        given, message = _FORMS[name], oq.FILES_PATHS_REFUSAL
    else:
        given, message = [_NOT_CANONICAL[name]], f"not_canonical: {caf.SENTENCES['not_canonical']}"
    with pytest.raises(ValueError) as refused:
        scene.ask(card, given)
    assert str(refused.value) == message
    assert scene.everything() == before
    assert reads == []


def test_the_paths_belong_to_the_stop_files_only(scene):
    card = scene.build()
    before = scene.everything()
    for stop, extra, message in (
        ("question", {"paths": [_OTHER]}, "the paths are only for the stop files"),
        ("review_limit", {"paths": [_OTHER]}, "the paths are only for the stop files"),
        ("test_file", {"paths": [_OTHER], "path": _TEST}, "the paths are only for the stop files"),
        ("files", {"path": _TEST, "paths": [_OTHER]}, "the path is only for the stop test_file"),
    ):
        with pytest.raises(ValueError) as refused:
            oq.declare_owner_question(
                scene.conn, card.id, stop, _QUESTION, [{"n": 1, "sentence": "Yes."}], "optional",
                board=scene.project["board"], expected_run_id=card.run, **extra,
            )
        assert str(refused.value) == message
        assert scene.everything() == before


def test_a_files_stop_in_a_review_run_is_refused(scene):
    card = scene.build()
    kb.request_review(scene.conn, card.id, summary="ready", expected_run_id=card.run)
    card.run = kb.claim_review_task(scene.conn, card.id).current_run_id
    assert kb.run_claimed_from_review(scene.conn, card.id, card.run) is True
    _refused(scene, card, "review_run")


# ---------------------------------------------------------------------------
# The four orderings, each with its interleaving test
# ---------------------------------------------------------------------------


def test_one_stop_takes_one_answer(scene):
    card = scene.stopped()
    owner = scene.owner
    event_id = _newest_blocked(scene.conn, card.id)
    stranger = dataclasses.replace(owner, profile=owner.profile + "-other")
    stale = ["stop_" + "0" * 32, "", _stop_ref(stranger, card.id, event_id), _stop_ref(owner, card.id, event_id + 1)]
    before = scene.everything()
    for ref in stale:
        for choice, words in ((1, None), (2, None), (1, "Please add them.")):
            assert scene.answer(card, choice, words, ref=ref) == "not_waiting"
    assert scene.everything() == before

    assert scene.answer(card) == "resumed"
    settled = scene.everything()
    for choice, words in ((1, None), (1, "Again."), (2, None), (None, None)):
        assert scene.answer(card, choice, words) == "not_waiting"
    assert scene.everything() == settled
    kinds = [kind for kind, _ in scene.state(card)["events"]]
    assert (kinds.count(oq.ANSWERED_EVENT), kinds.count("owned_path_added")) == (1, 2)


def test_path_taken_by_another_card_before_the_answer_adds_nothing(scene):
    card = scene.stopped(paths=(_OTHER, _TEST))
    taker = scene.other([_TEST])
    before = scene.state(card)

    assert scene.answer(card) == "recorded"

    after = scene.state(card)
    assert (after["status"], after["owned"]) == ("blocked", before["owned"])
    new = after["events"][len(before["events"]):]
    assert sorted(kind for kind, _ in new) == sorted([oq.ANSWERED_EVENT, "commented"])
    assert after["comments"][len(before["comments"]):] == [
        (oq.ANSWER_AUTHOR, _comment(caf.SENTENCES["held_by_open_card"])),
    ]
    assert grant.granted_files(scene.conn, card.id) == frozenset()
    assert json.loads(scene.conn.execute("SELECT owned_paths FROM tasks WHERE id = ?", (taker,)).fetchone()[0]) == [_TEST]
    # The answer is used up, and the card waits on its ordinary item again.
    assert "question" not in (scene.item(card, owner_answer=True) or {})
    assert scene.answer(card) == "not_waiting"


_SCOPES = {
    "a file added": [_CODE, _PAGE],
    "a granted file already owned": [_CODE, _OTHER],
    "no scope": None,
    "read only": [],
    "the whole project": ["."],
    "a different file": [_PAGE],
}


@pytest.mark.parametrize("name", list(_SCOPES))
def test_scope_changed_after_declaration_is_not_waiting(scene, name):
    card = scene.stopped()
    scene.write(
        "UPDATE tasks SET owned_paths = ? WHERE id = ?", None if _SCOPES[name] is None else json.dumps(_SCOPES[name]), card.id,
    )
    before = scene.everything()
    for choice, words in ((1, None), (2, None), (1, "Please.")):
        assert scene.answer(card, choice, words) == "not_waiting"
    assert scene.everything() == before


@pytest.mark.parametrize("change", ["resumed", "archived", "done", "claimed again"])
def test_card_no_longer_blocked_adds_nothing(scene, change):
    card = scene.stopped()
    if change == "resumed":
        assert kb.unblock_task(scene.conn, card.id) is True
    elif change == "archived":
        assert kb.archive_task(scene.conn, card.id) is True
    elif change == "done":
        scene.write("UPDATE tasks SET status = 'done' WHERE id = ?", card.id)
    else:
        assert kb.unblock_task(scene.conn, card.id) is True
        scene.claim_again(card)
    before = scene.everything()
    owned = scene.state(card)["owned"]

    for choice in (1, 2):
        assert scene.answer(card, choice) == "not_waiting"

    assert scene.everything() == before
    assert scene.state(card)["owned"] == owned == json.dumps([_CODE])
    assert grant.granted_files(scene.conn, card.id) == frozenset()


# ---------------------------------------------------------------------------
# The closed failure list, 1 to 9 (1, 2 and 3 above and below at declaration; 4 to 9 at the answer)
# ---------------------------------------------------------------------------


def test_failure_1_a_card_that_is_not_a_return_card_holds_nothing(scene):
    card = scene.build(kind=None)
    _refused(scene, card, "not_a_return_card")
    assert (scene.state(card)["status"], kb.get_task(scene.conn, card.id).current_run_id) == ("running", card.run)


@pytest.mark.parametrize(
    ("code", "paths"),
    [
        ("denied_path", (_WORKFLOW,)),
        ("not_canonical", ("./" + _OTHER,)),
        ("already_owned", (_CODE,)),
        ("not_at_base", ("hermes_cli/missing.py",)),
        ("held_by_open_card", (_OTHER,)),
    ],
)
def test_failure_2_a_file_the_check_refuses_comes_back_with_its_code(scene, code, paths):
    card = scene.build()
    if code == "held_by_open_card":
        scene.other([_OTHER])
    _refused(scene, card, code, paths)


def test_failure_3_an_earlier_addition_is_refused_at_declaration(scene):
    card = scene.stopped(paths=(_OTHER,))
    assert scene.answer(card) == "resumed"
    scene.claim_again(card)
    _refused(scene, card, "earlier_addition", (_CAFE,))
    _refused(scene, card, "already_owned", (_OTHER,))


@pytest.mark.parametrize("code", ["held_by_open_card", "not_a_return_card", "earlier_addition", "earlier_no", "not_at_base"])
def test_failure_4_a_check_that_fails_again_is_recorded_with_its_sentence_and_adds_nothing(scene, code):
    card = scene.stopped(paths=(_OTHER, _TEST))
    if code == "held_by_open_card":
        scene.other([_OTHER])
    elif code == "not_a_return_card":
        scene.write("DELETE FROM task_events WHERE task_id = ? AND kind = 'review_followup_recorded'", card.source)
    elif code == "earlier_addition":
        scene.event(card.id, "owned_path_added", {
            "path": _PAGE, "blob": "a" * 40, "stop_ref": "stop_" + "1" * 32, "actor": "owner", "added_at": "2026-01-01T00:00:00Z",
        })
    elif code == "earlier_no":
        scene.event(card.id, oq.DECLARED_EVENT, {**scene.declared(card)[1]})
        scene.event(card.id, oq.ANSWERED_EVENT, {"stop_ref": "stop_" + "2" * 32, "choice": 2, "words_length": 0, "actor": "owner", "answered_at": "2026-01-01T00:00:00Z"})
        scene.write("DELETE FROM task_events WHERE id = (SELECT MAX(id) FROM task_events WHERE task_id = ? AND kind = ?)", card.id, oq.DECLARED_EVENT)
        scene.event(card.id, oq.DECLARED_EVENT, scene.declared(card)[1])
    else:
        scene.write("UPDATE tasks SET base_commit = ? WHERE id = ?", scene.other_commit(), card.id)
    before = scene.state(card)

    assert scene.answer(card) == "recorded"

    after = scene.state(card)
    assert (after["status"], after["owned"]) == ("blocked", before["owned"])
    new = after["events"][len(before["events"]):]
    assert sorted(kind for kind, _ in new) == sorted([oq.ANSWERED_EVENT, "commented"])
    assert after["comments"][len(before["comments"]):] == [(oq.ANSWER_AUTHOR, _comment(caf.SENTENCES[code]))]
    assert scene.answer(card) == "not_waiting"


def test_failure_5_a_writer_that_refuses_rolls_the_answer_back_and_it_is_not_waiting(scene):
    """63 files and one more is 64, which the check allows, but the writer of two paths takes at most 62 before."""
    card = scene.stopped(owned=[_CODE] + _FULL[:62], paths=(_OTHER,))
    assert len(json.loads(scene.state(card)["owned"])) == kb._MAX_OWNED_PATHS - 1
    before = scene.everything()

    assert scene.answer(card) == "not_waiting"

    assert scene.everything() == before
    assert scene.state(card)["status"] == "blocked"


def test_a_card_that_ends_at_the_limit_is_added(scene):
    card = scene.stopped(owned=[_CODE] + _FULL[:61], paths=(_OTHER, _TEST))
    assert scene.answer(card) == "resumed"
    assert len(json.loads(scene.state(card)["owned"])) == kb._MAX_OWNED_PATHS


@pytest.mark.parametrize(("choice", "words"), [(3, None), (0, None), (-1, None), (99, "words"), (1000000, None)])
def test_failure_6_a_choice_that_is_not_offered_is_not_waiting_and_nothing_is_written(scene, choice, words):
    card = scene.stopped()
    before = scene.everything()
    assert scene.answer(card, choice, words) == "not_waiting"
    assert scene.everything() == before


def test_no_choice_is_not_allowed(scene):
    card = scene.stopped()
    before = scene.everything()
    for words in (None, "", "Please add them."):
        assert scene.answer(card, None, words) == "not_allowed"
    assert scene.everything() == before


def test_failure_7_a_scope_record_that_is_missing_is_not_waiting(scene):
    card = scene.stopped()
    scene.write("DELETE FROM task_events WHERE task_id = ? AND kind = 'created'", card.id)
    before = scene.everything()
    for choice in (1, 2):
        assert scene.answer(card, choice) == "not_waiting"
    assert scene.everything() == before


def test_failure_8_after_no_nothing_is_added_and_a_later_files_stop_is_refused(scene):
    card = scene.stopped()
    assert scene.answer(card, 2) == "resumed"
    assert grant.granted_files(scene.conn, card.id) == frozenset()
    assert json.loads(scene.state(card)["owned"]) == [_CODE]
    scene.claim_again(card)
    for paths in ((_OTHER,), (_TEST,), (_OTHER, _TEST), (_CAFE,)):
        _refused(scene, card, "earlier_no", paths)


@pytest.mark.parametrize("failing", ["the comment", "the resume", "the answer event"])
def test_failure_9_a_store_that_raises_leaves_the_card_as_it_was(scene, failing):
    """A write that fails after the transaction opened, and after the files were written, leaves nothing."""
    card = scene.stopped()
    before = scene.everything()
    target = {"the comment": "add_comment", "the resume": "_unblock_task_within_txn", "the answer event": "_append_event"}[failing]
    real = getattr(kb, target)

    def failing_write(*args, **kwargs):
        if target == "_append_event" and args[2] != oq.ANSWERED_EVENT:
            return real(*args, **kwargs)
        raise sqlite3.OperationalError("disk I/O error")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(kb, target, failing_write)
        with pytest.raises(sqlite3.OperationalError):
            scene.answer(card)
    assert scene.everything() == before

    assert scene.answer(card) == "resumed"
    assert json.loads(scene.state(card)["owned"]) == [_CODE, _OTHER, _TEST]


def test_a_declaration_whose_write_fails_holds_nothing(scene, monkeypatch):
    card = scene.build()
    before = scene.everything()

    def failing_block(*args, **kwargs):
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(kb, "_block_task_within_txn", failing_block)
    with pytest.raises(sqlite3.OperationalError):
        scene.ask(card)
    assert scene.everything() == before


def test_a_read_of_git_that_raises_holds_nothing(scene, monkeypatch):
    card = scene.build()
    before = scene.everything()

    def broken(*_args):
        raise OSError("git cannot run")

    monkeypatch.setattr(atf, "_git_read_base_entry", broken)
    with pytest.raises(OSError):
        scene.ask(card)
    assert scene.everything() == before


# ---------------------------------------------------------------------------
# Defects a to g: the words of the answer, the stored records, and the check itself
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "words",
    [
        "Please also add hermes_cli/sign_up_form.py, .github/workflows/ci.yml and README.md.",
        "はい。café も追加してください。",
        "a\x00b",
        "x" * oq.WORDS_LIMIT,
    ],
    ids=["names other files", "multibyte", "NUL", "at the limit"],
)
def test_the_words_of_the_answer_cannot_change_the_files_that_are_added(scene, words):
    card = scene.stopped(paths=(_OTHER,))
    blob = _blobs(scene, card, (_OTHER,))[0]
    before = scene.state(card)

    assert scene.answer(card, 1, words) == "resumed"

    after = scene.state(card)
    assert after["owned"] == json.dumps([_CODE, _OTHER])
    assert grant.granted_files(scene.conn, card.id) == frozenset({_OTHER})
    assert after["comments"][len(before["comments"]):] == [
        (oq.ANSWER_AUTHOR, _comment(caf.added_line([_OTHER], [blob]), words)),
    ]


def test_a_path_with_multibyte_letters_is_added_as_written(scene):
    card = scene.stopped(paths=(_CAFE,))
    blob = _blobs(scene, card, (_CAFE,))[0]
    assert scene.declared(card)[1]["paths"] == [_CAFE]

    assert scene.answer(card) == "resumed"

    assert json.loads(scene.state(card)["owned"]) == [_CODE, _CAFE]
    assert scene.state(card)["comments"][-1] == (oq.ANSWER_AUTHOR, _comment(caf.added_line([_CAFE], [blob])))
    assert grant.granted_files(scene.conn, card.id) == frozenset({_CAFE})


def test_two_cards_that_ask_for_the_same_file_get_it_once(scene):
    first, second = scene.stopped("First"), scene.stopped("Second")
    assert scene.answer(first) == "resumed"
    before = scene.state(second)

    assert scene.answer(second) == "recorded"

    after = scene.state(second)
    assert after["owned"] == before["owned"]
    assert after["comments"][-1] == (oq.ANSWER_AUTHOR, _comment(caf.SENTENCES["held_by_open_card"]))


def _forge_declaration(scene: Scene, card: Card, payload) -> None:
    event_id, _ = scene.declared(card)
    scene.write("UPDATE task_events SET payload = ? WHERE id = ?", json.dumps(payload, ensure_ascii=False), event_id)


_FORGED = {
    "paths missing, as a record of the previous version": lambda p: {k: v for k, v in p.items() if k != "paths"},
    "blobs missing": lambda p: {k: v for k, v in p.items() if k != "blobs"},
    "base missing": lambda p: {k: v for k, v in p.items() if k != "base"},
    "a blob that is not hexadecimal": lambda p: {**p, "blobs": ["z" * 40, p["blobs"][1]]},
    "one blob for two paths": lambda p: {**p, "blobs": p["blobs"][:1]},
    "three paths": lambda p: {**p, "paths": p["paths"] + [_CAFE], "blobs": p["blobs"] + [p["blobs"][0]]},
    "paths as a string": lambda p: {**p, "paths": _OTHER},
    "the same path twice": lambda p: {**p, "paths": [_OTHER, _OTHER]},
    "a path that is not canonical": lambda p: {**p, "paths": ["./" + _OTHER, _TEST]},
    "the choices of an ordinary question": lambda p: {**p, "choices": [{"n": 1, "sentence": "Yes."}]},
    "keys out of order": lambda p: dict(reversed(list(p.items()))),
    "a schema version of true": lambda p: {**p, "schema_version": True},
    "a choice number of 1.0": lambda p: {**p, "choices": [{"n": 1.0, "sentence": oq.FILES_CHOICES[0]}, p["choices"][1]]},
    "an unknown key": lambda p: {**p, "extra": 1},
    "empty paths": lambda p: {**p, "paths": [], "blobs": []},
}


@pytest.mark.parametrize("name", list(_FORGED))
def test_a_declaration_the_reader_does_not_pass_again_is_not_waiting_and_writes_nothing(scene, name):
    card = scene.stopped()
    _forge_declaration(scene, card, _FORGED[name](scene.declared(card)[1]))
    before = scene.everything()
    assert scene.answer(card) == "not_waiting"
    assert scene.everything() == before
    assert "question" not in (scene.item(card, owner_answer=True) or {})


def test_the_declaration_as_declared_passes_the_reader_again(scene):
    card = scene.stopped()
    payload = scene.declared(card)[1]
    assert oq._served_declaration(payload) == payload
    assert list(payload) == [
        "object", "schema_version", "stop", "question", "choices", "words", "paths", "blobs", "base",
    ]


def test_a_files_declaration_is_not_served_as_a_test_file_one(scene):
    stored = scene.declared(scene.stopped())[1]
    assert (stored["stop"], "path" in stored, "blob" in stored) == ("files", False, False)


# ---------------------------------------------------------------------------
# The checker, each of its sentences, and the last line of the comment
# ---------------------------------------------------------------------------


def _case(scene: Scene, code: str):
    if code == "unknown_card":
        return "t_missing", [_OTHER]
    if code == "not_one_or_two_files":
        return scene.build().id, []
    if code == "no_write_scope":
        card = scene.build()
        scene.write("UPDATE tasks SET owned_paths = '[]' WHERE id = ?", card.id)
        return card.id, [_OTHER]
    if code == "whole_repository":
        card = scene.build()
        scene.write("UPDATE tasks SET owned_paths = NULL WHERE id = ?", card.id)
        return card.id, [_OTHER]
    if code == "not_a_return_card":
        return scene.build(kind=None).id, [_OTHER]
    if code == "not_canonical":
        return scene.build().id, ["./" + _OTHER]
    if code == "denied_path":
        return scene.build().id, [_WORKFLOW]
    if code == "already_owned":
        return scene.build().id, [_CODE]
    if code == "earlier_addition":
        card = scene.build()
        scene.event(card.id, "owned_path_added", {
            "path": _PAGE, "blob": "a" * 40, "stop_ref": "stop_" + "1" * 32, "actor": "owner", "added_at": "2026-01-01T00:00:00Z",
        })
        return card.id, [_OTHER]
    if code == "earlier_no":
        card = scene.stopped()
        assert scene.answer(card, 2) == "resumed"
        return card.id, [_TEST]
    if code == "too_many_owned_paths":
        return scene.build(owned=[_CODE] + _FULL[:63]).id, [_OTHER, _TEST]
    if code == "held_by_open_card":
        card = scene.build()
        scene.other([_OTHER])
        return card.id, [_OTHER]
    assert code == "not_at_base"
    return scene.build().id, ["hermes_cli/missing.py"]


_CHECKED = [code for code in caf.SENTENCES if code not in ("review_run", "ok")]


@pytest.mark.parametrize("code", _CHECKED)
def test_each_refusal_code_has_its_sentence_and_git_is_asked_only_by_the_last_check(scene, code):
    card_id, paths = _case(scene, code)
    reads = []

    def read(worktree, base_commit, path):
        reads.append(path)
        return None

    checked = caf.check_added_files(scene.conn, card_id, paths, read)

    assert (checked.ok, checked.code, checked.blobs) == (False, code, ())
    assert reads == (paths if code == "not_at_base" else [])
    sentence = caf.SENTENCES[code]
    assert sentence.endswith(".") and "/" not in sentence and ".py" not in sentence and "t_" not in sentence


def test_a_check_that_holds_gives_the_blob_of_each_path_in_order(scene):
    card = scene.build()
    for paths in ((_OTHER,), (_OTHER, _TEST), (_TEST, _OTHER)):
        checked = caf.check_added_files(scene.conn, card.id, list(paths))
        assert (checked.ok, checked.code) == (True, "ok")
        assert list(checked.blobs) == _blobs(scene, card, paths)


@pytest.mark.parametrize("entry", [None, ("100755", "a" * 40), ("120000", "a" * 40), ("040000", "a" * 40), ("160000", "a" * 40)])
def test_only_a_plain_file_at_the_base_passes(scene, entry):
    card = scene.build()
    checked = caf.check_added_files(scene.conn, card.id, [_OTHER], lambda *_args: entry)
    assert (checked.ok, checked.code) == (False, "not_at_base")


def test_a_read_that_raises_is_not_hidden_by_the_check(scene):
    card = scene.build()

    def broken(*_args):
        raise OSError("git cannot run")

    with pytest.raises(OSError):
        caf.check_added_files(scene.conn, card.id, [_OTHER], broken)


def test_the_check_reads_the_base_the_card_recorded(scene):
    card = scene.build()
    seen = []

    def read(worktree, base_commit, path):
        seen.append((worktree, base_commit, path))
        return ("100644", "b" * 40)

    caf.check_added_files(scene.conn, card.id, [_OTHER, _TEST], read)
    assert seen == [(str(card.workspace), card.base, _OTHER), (str(card.workspace), card.base, _TEST)]


def test_a_card_with_no_checkout_or_base_is_not_at_base(scene):
    card = scene.build()
    for column in ("base_commit", "workspace_path"):
        scene.write(f"UPDATE tasks SET {column} = NULL WHERE id = ?", card.id)
        checked = caf.check_added_files(scene.conn, card.id, [_OTHER], lambda *_args: ("100644", "a" * 40))
        assert (checked.ok, checked.code) == (False, "not_at_base")


def test_an_earlier_no_is_read_only_from_answers_to_a_files_stop(scene):
    """A No to an ordinary question does not close the files stop; an old record with no choice does not either."""
    card = scene.build()
    oq.declare_owner_question(
        scene.conn, card.id, "question", "Which page should Raphael build first?",
        [{"n": 1, "sentence": "The short one."}, {"n": 2, "sentence": "The long one."}], "optional",
        board=scene.project["board"], expected_run_id=card.run,
    )
    ref = _stop_ref(scene.owner, card.id, _newest_blocked(scene.conn, card.id))
    assert oq.accept_answer(scene.conn, card.id, ref, 2, None, owner=scene.owner) == "resumed"
    scene.event(card.id, oq.ANSWERED_EVENT, {"stop_ref": "stop_" + "3" * 32, "actor": "owner"})
    assert caf.check_added_files(scene.conn, card.id, [_OTHER]).ok is True


def test_the_last_line_names_each_file_with_its_blob():
    first, second = "ab" * 20, "cd" * 20
    assert caf.added_line([_OTHER], [first]) == (
        f"Owner added these owned paths: {_OTHER}, at blob {first} of the card's base. "
        "Change only those files beyond your earlier work."
    )
    assert caf.added_line([_OTHER, _TEST], [first, second]) == (
        f"Owner added these owned paths: {_OTHER}, at blob {first} of the card's base; "
        f"{_TEST}, at blob {second} of the card's base. Change only those files beyond your earlier work."
    )
    assert caf.ADDED_LINE_PREFIX == "Owner added these owned paths: "


def test_the_writer_of_the_pair_and_the_reader_of_the_grant_agree_on_the_files(scene):
    card = scene.stopped(paths=(_OTHER, _TEST))
    assert scene.answer(card) == "resumed"
    stored = json.loads(scene.state(card)["owned"])
    assert grant.outside_paths([_OTHER, _TEST, _PAGE], stored[:1], grant.granted_files(scene.conn, card.id)) == [_PAGE]
    assert addition.add_owned_paths(scene.conn, card.id, [_CAFE], blobs=["a" * 40], stop_ref="s", actor="owner", added_at="x") is False


# ---------------------------------------------------------------------------
# The tool: its schema, and the dispatcher's own worker environment
# ---------------------------------------------------------------------------

_BASE = "c0ffee" + "0" * 34
_AT_BASE = ("100644", "ab" * 20)
_WORKSPACE = "/work/tree"
_FILE_KEYS = ["object", "schema_version", "stop", "question", "choices", "words", "paths", "blobs", "base"]


def test_the_schema_offers_paths_as_a_list_of_strings():
    from tools.kanban_tools_schemas import KANBAN_ASK_OWNER_SCHEMA

    properties = KANBAN_ASK_OWNER_SCHEMA["parameters"]["properties"]
    assert properties["stop"]["enum"] == list(oq.STOPS) == ["question", "review_limit", "test_file", "files"]
    assert (properties["paths"]["type"], properties["paths"]["items"]) == ("array", {"type": "string"})
    assert "only with the stop files" in properties["paths"]["description"].lower()
    assert KANBAN_ASK_OWNER_SCHEMA["parameters"]["required"] == ["question", "choices", "words"]


def test_under_the_dispatchers_env_the_tool_declares_the_files_stop_on_the_pinned_boards_own_card(worker, monkeypatch):
    """The exact env of a dispatcher's worker: its own board pinned, its card named, its profile home under the root."""
    assert os.environ["HERMES_KANBAN_DB"] == str(worker.stores["own-board"])
    assert os.environ["HERMES_KANBAN_BOARD"] == "own-board"
    assert os.environ["HERMES_KANBAN_TASK"] == worker.mine.id
    assert os.environ["HERMES_HOME"] == str(worker.profile_home)
    assert worker.profile_home.parent == worker.root / "profiles"
    # The pin is live: the resolver hands back the worker's own store for every slug, so a call that
    # looked at another board by its slug would read the own board.
    assert kb.kanban_db_path(board="other-board") == worker.stores["own-board"]
    conn = kb.connect(board="own-board")
    try:
        source = kb.create_task(conn, title="delivered work", assignee="builder", board="own-board")
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET status = 'done' WHERE id = ?", (source,))
            conn.execute("INSERT INTO task_links (parent_id, child_id) VALUES (?, ?)", (source, worker.mine.id))
            conn.execute(
                "INSERT INTO kanban_deliveries (source_task_id, source_head, created_at, pull_request_head)"
                " VALUES (?, ?, 0, ?)", (source, _BASE, _BASE),
            )
            conn.execute(
                "UPDATE tasks SET owned_paths = ?, base_commit = ?, workspace_path = ? WHERE id = ?",
                (json.dumps([_CODE]), _BASE, _WORKSPACE, worker.mine.id),
            )
            kb._append_event(conn, source, "review_followup_recorded", {
                "followup_task_id": worker.mine.id, "implementer": "builder",
                "identity": kb._review_followup_identity_key(reviewed_task_id=source, candidate=f"{_BASE} continuation"),
            })
    finally:
        conn.close()
    reads = []

    def read_base_entry(worktree, base_commit, path):
        reads.append((worktree, base_commit, path))
        return None if path == "hermes_cli/missing.py" else _AT_BASE

    monkeypatch.setattr(atf, "_git_read_base_entry", read_base_entry)
    ask = {"stop": "files", "question": _QUESTION, "choices": CHOICES, "words": "required", "paths": [_OTHER, _TEST]}
    before = _every_row(worker.stores)
    registry_before = sorted(str(path.relative_to(worker.root)) for path in worker.root.rglob("*") if path.name != "kanban.db-wal")

    # What the closed list refuses comes back as its code and its sentence, and nothing is written.
    for paths, error in (
        ([_OTHER, _TEST, _CAFE], oq.FILES_PATHS_REFUSAL),
        ("hermes_cli/sign_up_mail.py", oq.FILES_PATHS_REFUSAL),
        ([_WORKFLOW], f"denied_path: {caf.SENTENCES['denied_path']}"),
        (["hermes_cli/missing.py"], f"not_at_base: {caf.SENTENCES['not_at_base']}"),
        ([_CODE], f"already_owned: {caf.SENTENCES['already_owned']}"),
    ):
        assert _dispatch(TOOL, {**ask, "paths": paths}) == {"error": f"{TOOL}: {error}"}
        assert _every_row(worker.stores) == before
    assert reads == [(_WORKSPACE, _BASE, "hermes_cli/missing.py")]

    out = _dispatch(TOOL, ask)

    assert out == {"ok": True, "task_id": worker.mine.id, "status": "blocked", "block_kind": "needs_input"}
    assert reads[1:] == [(_WORKSPACE, _BASE, _OTHER), (_WORKSPACE, _BASE, _TEST)]
    after = _every_row(worker.stores)
    # Every other board and the root registry are reached and left as they were.
    assert {slug: after[slug] for slug in ("default", "other-board")} == {slug: before[slug] for slug in ("default", "other-board")}
    assert sorted(str(path.relative_to(worker.root)) for path in worker.root.rglob("*") if path.name != "kanban.db-wal") == registry_before
    assert sorted(board["slug"] for board in kb.list_boards()) == sorted(["default", "own-board", "other-board"])
    # The proof is read again by separate connections, against an independent count.
    own = worker.stores["own-board"]
    assert _read(own, "SELECT COUNT(*) FROM task_events WHERE kind = ?", oq.DECLARED_EVENT) == [(1,)]
    assert _read(own, "SELECT COUNT(*) FROM task_events WHERE kind = 'owned_path_added'") == [(0,)]
    cards, declarations = _board_state(worker.stores)["own-board"]
    assert (worker.mine.id, "blocked", "needs_input") in cards
    assert [(worker.sibling.id, "running", None)] == [card for card in cards if card[0] == worker.sibling.id]
    ((declared_on, stored),) = declarations
    payload = json.loads(stored)
    assert (declared_on, list(payload)) == (worker.mine.id, _FILE_KEYS)
    # The worker's own choices and words are ignored; the paths, the blobs and the base are data.
    assert payload == {
        "object": "hermes.owner_workspace.owner_question", "schema_version": 1, "stop": "files", "question": _QUESTION,
        "choices": [{"n": 1, "sentence": oq.FILES_CHOICES[0]}, {"n": 2, "sentence": oq.FILES_CHOICES[1]}],
        "words": "optional", "paths": [_OTHER, _TEST], "blobs": [_AT_BASE[1], _AT_BASE[1]], "base": _BASE,
    }
    assert not (worker.profile_home / "kanban").exists()


# ---------------------------------------------------------------------------
# End to end, through the real delivery (last: it is the slowest)
# ---------------------------------------------------------------------------


def test_widened_return_card_delivery_closes_the_old_pull_request(exact):
    """Yes: the sent-back card changes the granted file as well, its review approves it, its own pull request is
    published, and the delivery closes the old pull request of the delivered head; the card's own delivery stays open."""
    kb_, root, repo, gh = exact
    granted = "README.md"
    owner = ow.resolve_owner_context()
    seen = {}

    def widened_fix(workspace):
        card = workspace.name
        seen["owned"] = json.loads(_task(kb_, card)["owned_paths"])
        seen["blob"] = _delivery_git(repo, "rev-parse", f"{_task(kb_, card)['base_commit']}:{granted}")
        conn = kb_.connect()
        try:
            oq.declare_owner_question(
                conn, card, "files", _QUESTION, None, None, paths=[granted], board=kb_.get_current_board(),
                expected_run_id=kb_.get_task(conn, card).current_run_id,
            )
            ref = _stop_ref(owner, card, _newest_blocked(conn, card))
            assert oq.accept_answer(conn, card, ref, 1, None, owner=owner) == "resumed"
        finally:
            conn.close()
        _tick(kb_)  # the dispatcher takes the resumed card again
        assert _task(kb_, card)["status"] == "running"
        (workspace / granted).write_text("changed = True\n", encoding="utf-8")
        _delivery_git(workspace, "add", granted)
        _delivery_git(workspace, "commit", "-q", "-m", f"fix: {granted}")
        seen["card"] = card

    tid, head, base, card, fixed = _continued(exact, build=widened_fix)

    assert seen["card"] == card
    assert json.loads(_task(kb_, card)["owned_paths"]) == seen["owned"] + [granted]
    conn = kb_.connect()
    try:
        added = [json.loads(raw) for (raw,) in conn.execute(
            "SELECT payload FROM task_events WHERE task_id = ? AND kind = 'owned_path_added' ORDER BY id", (card,),
        )]
        assert grant.granted_files(conn, card) == frozenset({granted})
    finally:
        conn.close()
    assert [(payload["path"], payload["blob"]) for payload in added] == [(granted, seen["blob"])]
    assert _delivery_git(repo, "diff", "--name-only", head, fixed).split() == [granted]
    assert _closes(gh) == [("PATCH", f"/repos/{REPO}/pulls/41", {"state": "closed"})]
    assert _state(kb_, head) == "replaced"
    assert _state(kb_, fixed) != "replaced"
    replaced = [payload for kind, payload in _events(kb_, tid) if kind == "delivery_replaced"]
    assert [(payload["replaced_by"], payload["closed"]) for payload in replaced] == [(card, True)]
    _tick(kb_)
    assert len(_closes(gh)) == 1
