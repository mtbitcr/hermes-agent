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
import unicodedata
from pathlib import Path

import pytest

from hermes_cli import kanban_added_files as caf
from hermes_cli import kanban_added_test_file as atf
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_delivery as kd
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
_MAKEFILE = "Makefile"
_DOTFILE = ".gitignore"
_JAPANESE = "docs/日本語"
_STRASSE = "docs/Straße"
_LETTER = "a"
_REMOTE = "https://github.com/acme-org/widget-shop.git"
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
    _MAKEFILE: "all:\n",
    _DOTFILE: "*.pyc\n",
    _JAPANESE: "nihongo = 1\n",
    _STRASSE: "street = 1\n",
    _LETTER: "one letter\n",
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
    # A card of a delivery has a verified origin: the question is checked against the repository it names.
    _git(path, "remote", "add", "origin", _REMOTE)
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


def test_a_tuple_of_one_allowed_path_is_refused_with_the_plain_refusal_of_the_stop(scene):
    """Fix 4: the paths are a JSON list, so a tuple is refused for its form even when it holds one allowed file."""
    card = scene.build()
    reads = []
    before = scene.everything()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(atf, "_git_read_base_entry", lambda *args: reads.append(args))
        with pytest.raises(ValueError) as refused:
            oq.declare_owner_question(
                scene.conn, card.id, "files", _QUESTION, None, None, paths=(_OTHER,),
                board=scene.project["board"], expected_run_id=card.run,
            )
    assert str(refused.value) == oq.FILES_PATHS_REFUSAL
    assert scene.everything() == before
    assert reads == []
    # The refusal is the form's alone: the same file in a list is declared.
    scene.ask(card, [_OTHER])
    assert scene.state(card)["status"] == "blocked"


def test_a_card_that_holds_too_many_files_cannot_take_two_more(scene):
    card = scene.build(owned=[_CODE] + _FULL[:62])
    _refused(scene, card, "too_many_owned_paths", (_OTHER, _TEST))


def test_a_card_that_holds_64_files_cannot_take_one_more(scene):
    card = scene.build(owned=[_CODE] + _FULL[:63])
    assert len(json.loads(scene.state(card)["owned"])) == kb._MAX_OWNED_PATHS
    _refused(scene, card, "too_many_owned_paths", (_OTHER,))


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


# ---------------------------------------------------------------------------
# The question of a files stop names no requested path, no file name and no repository
# ---------------------------------------------------------------------------

_CAFE_NAME = _CAFE.rsplit("/", 1)[-1]


def _full_width(text: str) -> str:
    return "".join(chr(ord(char) + 0xFEE0) if "!" <= char <= "~" else char for char in text)


def _names_something(scene: Scene, card: Card, paths, question) -> None:
    """The declaration is refused for naming a file or the repository, and nothing is written."""
    before = scene.everything()
    with pytest.raises(ValueError) as refused:
        scene.ask(card, paths, question)
    assert str(refused.value) == oq.FILES_QUESTION_REFUSAL
    assert scene.everything() == before
    assert scene.state(card)["status"] == "running"


def _the_tool(scene: Scene, card: Card, paths, question=_QUESTION) -> dict:
    """What the real worker tool answers when the worker of *card* asks on the board of the scene."""
    import tools.kanban_ask_owner  # noqa: F401  (registers the tool)

    with pytest.MonkeyPatch.context() as patch:
        patch.delenv("HERMES_KANBAN_DB", raising=False)
        patch.setenv("HERMES_KANBAN_BOARD", scene.project["board"])
        patch.setenv("HERMES_KANBAN_TASK", card.id)
        patch.setenv("HERMES_KANBAN_RUN_ID", str(card.run))
        return _dispatch(TOOL, {
            "stop": "files", "question": question, "choices": CHOICES, "words": "optional", "paths": list(paths),
        })


def _with_origin(scene: Scene, url: str = _REMOTE) -> None:
    _git(scene.repo, "remote", "set-url", "origin", url)


def _the_dispatched_tool(scene: Scene, card: Card, paths, question=_QUESTION) -> dict:
    """What the real worker tool answers under the exact env a dispatcher's spawn gives the worker of *card*.

    The database and the board name are pinned to the board of the scene, the card and its run are named, and the
    profile home lies under the root of the boards; the owner's own env is back in place when the call returns.
    """
    import tools.kanban_ask_owner  # noqa: F401  (registers the tool)

    root = Path(os.environ["HERMES_HOME"])
    home = root / "profiles" / "builder"
    home.mkdir(parents=True, exist_ok=True)
    board = scene.project["board"]
    store = scene.conn.execute("PRAGMA database_list").fetchone()[2]
    (lock,) = scene.conn.execute("SELECT claim_lock FROM tasks WHERE id = ?", (card.id,)).fetchone()
    with pytest.MonkeyPatch.context() as patch:
        for name, value in {
            "HERMES_HOME": str(home),
            "HERMES_KANBAN_TASK": card.id,
            "HERMES_KANBAN_WORKSPACE": str(card.workspace),
            "HERMES_SESSION_SOURCE": "kanban",
            "HERMES_KANBAN_RUN_ID": str(card.run),
            "HERMES_KANBAN_CLAIM_LOCK": lock,
            "HERMES_KANBAN_DB": store,
            "HERMES_KANBAN_WORKSPACES_ROOT": str(kb.workspaces_root(board=board)),
            "HERMES_KANBAN_BOARD": board,
            "HERMES_PROFILE": "builder",
        }.items():
            patch.setenv(name, value)
        # Positive controls: the profile home resolves to the owner's root, and the pin is live for every slug.
        assert kb.kanban_home() == root
        assert kb.kanban_db_path(board="another-board") == Path(store)
        return _dispatch(TOOL, {
            "stop": "files", "question": question, "choices": CHOICES, "words": "optional", "paths": list(paths),
        })


def _the_origin_read(patch: pytest.MonkeyPatch, answer) -> tuple[list, list]:
    """Every git call goes through to real git except the read of remote.origin.url, which *answer* gives.

    Returns the reads *answer* was given and the other git calls that went through.
    """
    real, faulted, through = subprocess.run, [], []

    def run(args, *rest, **kwargs):
        if isinstance(args, list) and args[-3:] == ["config", "--get", "remote.origin.url"]:
            faulted.append(args)
            return answer(args)
        through.append(args)
        return real(args, *rest, **kwargs)

    patch.setattr(subprocess, "run", run)
    return faulted, through


def _times_out(args):
    raise subprocess.TimeoutExpired(args, 30)


def _cannot_start(args):
    raise FileNotFoundError("git")


def _gives(returncode: int, stdout: bytes = b""):
    return lambda args: subprocess.CompletedProcess(args, returncode, stdout, b"")


def _cannot_be_verified(scene: Scene, card: Card, paths, question) -> None:
    """The declaration is refused because the repository of the card cannot be verified, and nothing is written."""
    before = scene.everything()
    with pytest.raises(ValueError) as refused:
        scene.ask(card, paths, question)
    assert str(refused.value) == oq.FILES_REPOSITORY_REFUSAL
    assert scene.everything() == before
    assert scene.state(card)["status"] == "running"


_NAMING = {
    "an extensionless file": ((_MAKEFILE,), "May it change Makefile?"),
    "the same file in other letter case": ((_MAKEFILE,), "May it change the MAKEFILE?"),
    "the same file in full-width letters": ((_MAKEFILE,), f"May it change {_full_width(_MAKEFILE)} now?"),
    "the same file with a ligature": ((_MAKEFILE,), "May it change Makeﬁle now?"),
    "a file name that case folding spells another way": ((_STRASSE,), "May it change STRASSE?"),
    "a file name that starts with a dot": ((_DOTFILE,), "May it change .gitignore too?"),
    "a file name with an extension": ((_OTHER,), "May it change sign_up_mail.py?"),
    "the whole path": ((_OTHER,), f"May it change {_OTHER}?"),
    "the name of the second of two files": ((_OTHER, _TEST), "May it change test_sign_up_mail.py?"),
    "the path of the first of two files": ((_OTHER, _TEST), f"May it change {_OTHER}?"),
    "a multibyte file name": ((_JAPANESE,), "May it change 日本語 as well?"),
    "a multibyte file name with an extension": ((_CAFE,), f"May it change {_CAFE_NAME}?"),
    "the same multibyte name in decomposed form": ((_CAFE,), f"May it change {unicodedata.normalize('NFD', _CAFE_NAME)}?"),
    "a one-letter file name on its own": ((_LETTER,), "May it change a?"),
}
_NOT_NAMING = {
    "the letter of a one-letter file inside other words": ((_LETTER,), _QUESTION),
    "a longer word that holds the file name": ((_MAKEFILE,), "May it change the Makefiles?"),
    "a longer word that begins with the file name": ((_MAKEFILE,), "May it change Makefile2?"),
    "a word that ends with the file name": ((_MAKEFILE,), "May it change themakefile?"),
    "a longer word that begins with a name that case folding spells another way": ((_STRASSE,), "May it change STRASSENBAHN?"),
}
_REPOSITORY_NAMING = {
    "the name": "May it change widget-shop?",
    "the name in other letter case": "May it change WIDGET-SHOP?",
    "the name in full-width letters": f"May it change {_full_width('widget-shop')}?",
    "the owner and the name": "May it change acme-org/widget-shop?",
    "the name in a sentence": "The widget-shop repository needs more files of the platform. May it change them?",
}
_REPOSITORY_NOT_NAMING = {
    "a longer word that begins with the name": "May it change widget-shopping?",
    "the first word of the name": "May it change the widget?",
}


def test_the_multibyte_name_of_the_tests_has_a_decomposed_form_that_differs_in_bytes():
    assert unicodedata.normalize("NFC", _CAFE_NAME) == _CAFE_NAME != unicodedata.normalize("NFD", _CAFE_NAME)


@pytest.mark.parametrize(("paths", "question"), list(_NAMING.values()), ids=list(_NAMING))
def test_a_question_that_names_a_requested_path_or_file_name_is_refused_and_nothing_is_written(scene, paths, question):
    card = scene.build()
    _names_something(scene, card, paths, question)
    scene.ask(card, paths)
    assert scene.state(card)["status"] == "blocked"


@pytest.mark.parametrize(("paths", "question"), list(_NOT_NAMING.values()), ids=list(_NOT_NAMING))
def test_a_word_that_only_holds_a_file_name_does_not_name_it(scene, paths, question):
    card = scene.ask(scene.build(), paths, question)
    assert scene.state(card)["status"] == "blocked"
    assert scene.declared(card)[1]["question"] == question


@pytest.mark.parametrize("question", list(_REPOSITORY_NAMING.values()), ids=list(_REPOSITORY_NAMING))
def test_a_question_that_names_the_repository_is_refused_and_nothing_is_written(scene, question):
    _with_origin(scene)
    card = scene.build()
    _names_something(scene, card, (_OTHER, _TEST), question)
    scene.ask(card, (_OTHER, _TEST))
    assert scene.state(card)["status"] == "blocked"


@pytest.mark.parametrize("question", list(_REPOSITORY_NOT_NAMING.values()), ids=list(_REPOSITORY_NOT_NAMING))
def test_a_word_that_only_holds_the_repository_name_does_not_name_it(scene, question):
    _with_origin(scene)
    card = scene.ask(scene.build(), (_OTHER,), question)
    assert scene.declared(card)[1]["question"] == question


# ---------------------------------------------------------------------------
# A name written with no spaces beside the words of another script is still a name (round 3, finding 1)
# ---------------------------------------------------------------------------

# A letter of each script that is written without spaces between words or glues its particles to the word.
_UNSPACED_LETTERS = {
    "Han": "日",
    "Hiragana": "を",
    "Katakana": "ヲ",
    "Hangul": "을",
    "Thai": "ก",
    "Lao": "ກ",
    "Khmer": "ក",
    "Myanmar": "က",
}
_SIDES = {
    "before": lambda letter: f"{letter}makefile",
    "after": lambda letter: f"makefile{letter}",
    "on both sides": lambda letter: f"{letter}makefile{letter}",
}


@pytest.mark.parametrize("side", list(_SIDES))
@pytest.mark.parametrize("letter", list(_UNSPACED_LETTERS.values()), ids=list(_UNSPACED_LETTERS))
def test_a_latin_name_beside_a_letter_of_an_unspaced_script_is_a_whole_word(letter, side):
    assert oq._is_named(_SIDES[side](letter), "makefile") is True


@pytest.mark.parametrize(
    "text",
    ["makefiles", "makefile2", "themakefile", "_makefile", "makefile_", "makefileд", "αmakefile", "makefile٣", "makefileé"],
)
def test_a_latin_name_beside_a_word_character_of_a_script_written_with_spaces_is_not_a_whole_word(text):
    assert oq._is_named(text, "makefile") is False


@pytest.mark.parametrize(
    "text",
    [
        "makefile", " makefile ", "(makefile)", "makefile?", "?makefile", "a/makefile/b", "x.makefile.y", "x-makefile-y",
        "「makefile」", "makefile。", "makefile？", "makefile, please", "\x00makefile\x00", "a\x00makefile\x00b",
    ],
)
def test_a_latin_name_with_no_word_character_beside_it_or_no_character_at_all_is_a_whole_word(text):
    assert oq._is_named(text, "makefile") is True


@pytest.mark.parametrize("letter", list(_UNSPACED_LETTERS.values()), ids=list(_UNSPACED_LETTERS))
def test_a_name_in_an_unspaced_script_counts_wherever_it_stands(letter):
    name = letter * 2
    for text in (name, f"x{name}", f"{name}x", f"x{name}x", f"{letter}{name}{letter}", f"1{name}2", f"_{name}_"):
        assert oq._is_named(text, name) is True
    assert oq._is_named(f"x{letter}x", name) is False


def test_each_side_of_a_name_is_decided_by_the_edge_character_of_the_name_on_that_side():
    name = "makefile日"
    assert oq._is_named("xmakefile日y", name) is False
    assert oq._is_named("のmakefile日y", name) is True
    assert oq._is_named("makefile日makefile", name) is True


def test_every_occurrence_of_a_name_is_tried_overlapping_ones_too():
    # The first occurrence ends before the letter w, so it is part of a longer word; the one that overlaps it stands alone.
    assert oq._is_named("qw.qw.q", "qw.q") is True
    assert oq._is_named("qw.qw", "qw.q") is False
    assert oq._is_named("aaa b", "aa") is False


@pytest.mark.parametrize("text", ["makefile", "", "日本語"])
def test_a_name_that_folds_to_nothing_is_skipped(text):
    assert oq._is_named(text, "") is False


_GLUED_NAMING = {
    "a file name and a Japanese particle": ((_MAKEFILE,), "Makefileを変更してもよいですか？"),
    "a file name after a Japanese word": ((_MAKEFILE,), "このMakefileは"),
    "a file name between a Japanese word and a particle": ((_MAKEFILE,), "このMakefileを"),
    "a file name and a Chinese particle": ((_MAKEFILE,), "可以修改Makefile吗？"),
    "a file name and a Korean particle": ((_MAKEFILE,), "Makefile을 바꿔도 될까요?"),
    "the same file in other letter case": ((_MAKEFILE,), "このMAKEFILEを変更してもよいですか？"),
    "the same file in full-width letters": ((_MAKEFILE,), f"この{_full_width(_MAKEFILE)}を変更してもよいですか？"),
    "the whole path and a Japanese particle": ((_OTHER,), f"{_OTHER}を変更してもよいですか？"),
    "the whole path after a Chinese word": ((_OTHER,), f"可以修改{_OTHER}吗？"),
    "the file name of a path and a Japanese particle": ((_OTHER,), "sign_up_mail.pyを変更してもよいですか？"),
    "the file name of the second of two paths and a Korean particle": ((_OTHER, _TEST), "test_sign_up_mail.py를 바꿔도 될까요?"),
    "a file name that starts with a dot and a Korean particle": ((_DOTFILE,), ".gitignore를 바꿔도 될까요?"),
    "a file name that case folding spells another way": ((_STRASSE,), "STRASSEを変更してもよいですか？"),
    "a one-letter file name between two Japanese words": ((_LETTER,), "このaを変更してもよいですか？"),
    "a file name between NUL characters": ((_MAKEFILE,), "このMakefile\x00を変更してもよいですか？"),
    "a file name written in Han and a particle": ((_JAPANESE,), "日本語を変更してもよいですか？"),
    "a file name written in Han between two words": ((_JAPANESE,), "このファイル日本語は"),
    "a file name written in Han inside a Chinese sentence": ((_JAPANESE,), "可以修改这个日本语文件日本語吗？"),
}
_GLUED_NOT_NAMING = {
    "a longer Latin word that holds the name, then a particle": ((_MAKEFILE,), "Makefilesを変更してもよいですか？"),
    "a longer Latin word that begins with the name, then a particle": ((_MAKEFILE,), "Makefile2を変更してもよいですか？"),
    "a Latin word that ends with the name, after a Japanese word": ((_MAKEFILE,), "このthemakefileを変更してもよいですか？"),
    "a longer word that begins with a name that case folding spells another way": ((_STRASSE,), "STRASSENBAHNを変更してもよいですか？"),
    "the letter of a one-letter file inside Latin words glued to Japanese": (
        (_LETTER,), "これはsmallなfixで、platformのfileが必要です。変更してもよいですか？",
    ),
}
_GLUED_REPOSITORY_NAMING = {
    "the name and a Japanese particle": "widget-shopのファイルを変更してもよいですか？",
    "the name and a Japanese noun": "widget-shopリポジトリのファイルを変更してもよいですか？",
    "the name after a Japanese word": "このwidget-shopは",
    "the name and a Chinese noun": "可以修改widget-shop仓库的文件吗？",
    "the name and a Korean particle": "widget-shop의 파일을 바꿔도 될까요?",
    "the name in full-width letters and a Japanese particle": f"{_full_width('widget-shop')}のファイルを変更してもよいですか？",
    "the owner and the name and a Japanese particle": "acme-org/widget-shopのファイルを変更してもよいですか？",
}
_GLUED_REPOSITORY_NOT_NAMING = {
    "a longer Latin word that begins with the name, then a particle": "widget-shoppingのファイルを変更してもよいですか？",
    "the first word of the name, then a particle": "widgetのファイルを変更してもよいですか？",
}
_LOCALIZED_CONTROLS = {
    "Japanese": "レビューで求められた修正には、このプロジェクトの他のファイルが必要です。変更してもよいですか？",
    "Chinese": "审查要求的修复还需要该项目的其他文件。可以修改它们吗？",
    "Korean": "검토에서 요청한 수정에는 이 프로젝트의 다른 파일이 필요합니다. 바꿔도 될까요?",
}


@pytest.mark.parametrize(("paths", "question"), list(_GLUED_NAMING.values()), ids=list(_GLUED_NAMING))
def test_a_file_name_glued_to_the_words_of_another_script_is_found_and_nothing_is_written(scene, paths, question):
    card = scene.build()
    _names_something(scene, card, paths, question)
    scene.ask(card, paths)
    assert scene.state(card)["status"] == "blocked"


@pytest.mark.parametrize(("paths", "question"), list(_GLUED_NOT_NAMING.values()), ids=list(_GLUED_NOT_NAMING))
def test_a_word_that_only_holds_a_file_name_does_not_name_it_beside_the_words_of_another_script(scene, paths, question):
    card = scene.ask(scene.build(), paths, question)
    assert scene.state(card)["status"] == "blocked"
    assert scene.declared(card)[1]["question"] == question


@pytest.mark.parametrize("question", list(_GLUED_REPOSITORY_NAMING.values()), ids=list(_GLUED_REPOSITORY_NAMING))
def test_a_repository_name_glued_to_the_words_of_another_script_is_found_and_nothing_is_written(scene, question):
    card = scene.build()
    _names_something(scene, card, (_OTHER, _TEST), question)
    scene.ask(card, (_OTHER, _TEST))
    assert scene.state(card)["status"] == "blocked"


@pytest.mark.parametrize(
    "question", list(_GLUED_REPOSITORY_NOT_NAMING.values()), ids=list(_GLUED_REPOSITORY_NOT_NAMING),
)
def test_a_word_that_only_holds_the_repository_name_does_not_name_it_beside_the_words_of_another_script(scene, question):
    card = scene.ask(scene.build(), (_OTHER,), question)
    assert scene.declared(card)[1]["question"] == question


@pytest.mark.parametrize("question", list(_LOCALIZED_CONTROLS.values()), ids=list(_LOCALIZED_CONTROLS))
def test_a_localized_question_that_names_nothing_is_declared(scene, question):
    card = scene.ask(scene.build(), (_OTHER, _TEST), question)
    assert scene.state(card)["status"] == "blocked"
    assert scene.declared(card)[1]["question"] == question


# ---------------------------------------------------------------------------
# A repository that cannot be verified refuses the declaration (round 3, finding 2)
# ---------------------------------------------------------------------------

_NO_REPOSITORY_NAME = {
    "no remote": None,
    "a remote that is no GitHub repository": "https://example.org/acme-org/widget-shop.git",
    "a remote that names no repository": "https://github.com/acme-org",
}


@pytest.mark.parametrize("remote", list(_NO_REPOSITORY_NAME.values()), ids=list(_NO_REPOSITORY_NAME))
def test_with_no_repository_name_the_declaration_is_refused_and_nothing_is_written(scene, remote):
    if remote is None:
        _git(scene.repo, "remote", "remove", "origin")
    else:
        _with_origin(scene, remote)
    assert kd._origin_repository(scene.repo) is None
    card = scene.build()
    # A question that names a path is refused for it, with no git read; any other question for the repository.
    _names_something(scene, card, (_MAKEFILE,), "May it change Makefile?")
    _cannot_be_verified(scene, card, (_OTHER,), "May it change widget-shop?")
    _cannot_be_verified(scene, card, (_OTHER,), _QUESTION)
    _cannot_be_verified(scene, card, (_OTHER,), _LOCALIZED_CONTROLS["Japanese"])
    # The card kept running: once the repository is verified the same declaration is accepted.
    if remote is None:
        _git(scene.repo, "remote", "add", "origin", _REMOTE)
    else:
        _with_origin(scene)
    scene.ask(card, (_OTHER,))
    assert scene.state(card)["status"] == "blocked"


_ORIGIN_READS = {
    "a read with no output": _gives(0),
    "a read with a non-zero exit": _gives(1),
    "a read with a non-zero exit that still printed the url": _gives(1, _REMOTE.encode() + b"\n"),
    "a read with output that names no GitHub repository": _gives(0, b"https://example.org/acme-org/widget-shop.git\n"),
    "a read with output that is no text": _gives(0, b"\xff\xfe\x00"),
    "a read that times out": _times_out,
    "a read that cannot start": _cannot_start,
}


@pytest.mark.parametrize("answer", list(_ORIGIN_READS.values()), ids=list(_ORIGIN_READS))
def test_a_read_of_the_origin_that_gives_no_name_refuses_the_declaration_and_writes_nothing(scene, answer):
    card = scene.build()
    with pytest.MonkeyPatch.context() as patch:
        reads, others = _the_origin_read(patch, answer)
        _cannot_be_verified(scene, card, (_OTHER,), _QUESTION)
        assert len(reads) == 1
        assert others  # the reads of the base entries of the files went through to real git
    # Nothing was written and the card kept running: the same declaration is accepted once git answers.
    scene.ask(card, (_OTHER,))
    assert scene.state(card)["status"] == "blocked"


def test_a_question_that_names_a_path_is_refused_for_it_before_the_repository_is_read(scene):
    card = scene.build()
    with pytest.MonkeyPatch.context() as patch:
        reads, _others = _the_origin_read(patch, _times_out)
        _names_something(scene, card, (_MAKEFILE,), "May it change Makefile?")
        _names_something(scene, card, (_OTHER, _TEST), "May it change test_sign_up_mail.py?")
    assert reads == []


def test_a_question_that_names_the_repository_of_a_verified_origin_is_refused_for_it(scene):
    card = scene.build()
    with pytest.MonkeyPatch.context() as patch:
        reads, _others = _the_origin_read(patch, _gives(0, _REMOTE.encode() + b"\n"))
        _names_something(scene, card, (_OTHER,), "May it change widget-shop?")
    assert len(reads) == 1


@pytest.mark.parametrize("question", [None, 5, [_MAKEFILE]], ids=["none", "a number", "a list"])
def test_a_question_that_is_no_text_is_not_held_to_a_repository_that_cannot_be_verified(scene, question):
    _git(scene.repo, "remote", "remove", "origin")
    card = scene.build()
    before = scene.everything()
    with pytest.raises(ValueError) as refused:
        scene.ask(card, (_OTHER,), question)
    assert str(refused.value) not in (oq.FILES_QUESTION_REFUSAL, oq.FILES_REPOSITORY_REFUSAL)
    assert scene.everything() == before


def test_a_card_whose_checkout_is_gone_has_no_repository_to_verify(scene, monkeypatch, tmp_path):
    card = scene.build()
    with kb.write_txn(scene.conn):
        scene.conn.execute("UPDATE tasks SET workspace_path = ? WHERE id = ?", (str(tmp_path / "gone"), card.id))
    monkeypatch.setattr(atf, "_git_read_base_entry", lambda *args: _AT_BASE)
    assert kd._repository(tmp_path / "gone") is None
    _cannot_be_verified(scene, card, (_OTHER,), _QUESTION)


def test_the_refusal_of_a_repository_that_cannot_be_verified_says_so_in_plain_words_and_names_nothing():
    sentence = oq.FILES_REPOSITORY_REFUSAL
    assert isinstance(sentence, str) and sentence != oq.FILES_QUESTION_REFUSAL
    assert "repository" in sentence and "could not be verified" in sentence
    assert "question" in sentence and "cannot be checked" in sentence
    assert "declare" in sentence and "again" in sentence
    assert sentence == sentence.strip() and "\n" not in sentence and sentence.isascii()
    for name in (_REMOTE, "widget-shop", "acme-org", "github", "/", ".py", _MAKEFILE, _OTHER, _TEST):
        assert name.casefold() not in sentence.casefold()


def test_a_read_of_the_repository_name_that_raises_refuses_the_declaration_and_writes_nothing(scene):
    card = scene.build()
    before = scene.everything()

    def broken(*_args):
        raise OSError("git cannot run")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(kd, "_origin_repository", broken)
        with pytest.raises(OSError):
            scene.ask(card)
        assert scene.everything() == before
        assert _the_tool(scene, card, (_OTHER,)) == {"error": f"{TOOL}: git cannot run"}
        assert scene.everything() == before
    scene.ask(card)
    assert scene.state(card)["status"] == "blocked"


def test_the_repository_is_read_once_from_the_cards_workspace_and_outside_the_transaction(scene):
    card = scene.build()
    calls = []
    read = kd._origin_repository

    def watching(workdir):
        calls.append((workdir, scene.conn.in_transaction))
        return read(workdir)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(kd, "_origin_repository", watching)
        scene.ask(card)
    assert calls == [(card.workspace, False)]


@pytest.mark.parametrize(
    "question", [None, 5, [_MAKEFILE], "", "   ", "May it change\x00them?"],
    ids=["none", "a number", "a list", "empty", "blank", "a NUL"],
)
def test_a_question_that_is_no_plain_text_is_left_to_the_generic_guard(scene, question):
    card = scene.build()
    before = scene.everything()
    with pytest.raises(ValueError) as refused:
        scene.ask(card, (_MAKEFILE,), question)
    assert str(refused.value) != oq.FILES_QUESTION_REFUSAL
    assert scene.everything() == before


def test_the_check_of_the_question_is_for_the_stop_files_only(scene):
    card = scene.build()
    oq.declare_owner_question(
        scene.conn, card.id, "question", "May the Makefile change?", [], "required",
        board=scene.project["board"], expected_run_id=card.run,
    )
    assert scene.state(card)["status"] == "blocked"


def test_the_decisions_feed_shows_no_name_of_an_extensionless_file_the_tool_refused_to_ask_about(scene):
    card = scene.build()
    before = scene.everything()
    for question in (
        "May it change Makefile?", "May it change the MAKEFILE?", f"May it change {_full_width(_MAKEFILE)} now?",
    ):
        assert _the_tool(scene, card, (_MAKEFILE,), question) == {"error": f"{TOOL}: {oq.FILES_QUESTION_REFUSAL}"}
        assert scene.everything() == before
    assert scene.state(card)["status"] == "running"
    assert scene.item(card, owner_answer=True) is None
    assert "makefile" not in json.dumps(scene.decisions(owner_answer=True), ensure_ascii=False).casefold()

    assert _the_tool(scene, card, (_MAKEFILE,)) == {
        "ok": True, "task_id": card.id, "status": "blocked", "block_kind": "needs_input",
    }
    assert scene.item(card, owner_answer=True)["question"]["text"] == _QUESTION
    assert "makefile" not in json.dumps(scene.decisions(owner_answer=True), ensure_ascii=False).casefold()


def test_a_clean_question_reaches_the_feed_with_no_path_no_file_name_and_no_repository_name(scene):
    _with_origin(scene)
    card = scene.build()
    blobs = _blobs(scene, card, (_OTHER, _TEST))

    assert _the_tool(scene, card, (_OTHER, _TEST)) == {
        "ok": True, "task_id": card.id, "status": "blocked", "block_kind": "needs_input",
    }

    served = scene.item(card, owner_answer=True)["question"]
    assert served["text"] == _QUESTION
    shown = json.dumps(scene.decisions(owner_answer=True), ensure_ascii=False).casefold()
    for hidden in (
        _OTHER, _TEST, "sign_up_mail", "widget-shop", "acme-org", "github.com", str(scene.repo), *blobs, card.base,
    ):
        assert hidden.casefold() not in shown
    assert card.id not in json.dumps(served)


def test_under_the_dispatchers_env_a_japanese_question_naming_the_extensionless_file_never_reaches_the_decisions(scene):
    card = scene.build()
    before = scene.everything()

    for question in ("Makefileを変更してもよいですか？", "このMakefileは", "可以修改Makefile吗？", "Makefile을 바꿔도 될까요?"):
        assert _the_dispatched_tool(scene, card, (_MAKEFILE,), question) == {"error": f"{TOOL}: {oq.FILES_QUESTION_REFUSAL}"}
        assert scene.everything() == before

    assert scene.state(card)["status"] == "running"
    assert scene.item(card, owner_answer=True) is None
    assert "makefile" not in json.dumps(scene.decisions(owner_answer=True), ensure_ascii=False).casefold()


def test_under_the_dispatchers_env_a_japanese_question_naming_the_repository_never_reaches_the_decisions(scene):
    card = scene.build()
    before = scene.everything()

    for question in (
        "widget-shopのファイルを変更してもよいですか？", "widget-shopリポジトリのファイルを変更してもよいですか？",
        "widget-shop의 파일을 바꿔도 될까요?",
    ):
        assert _the_dispatched_tool(scene, card, (_OTHER, _TEST), question) == {
            "error": f"{TOOL}: {oq.FILES_QUESTION_REFUSAL}",
        }
        assert scene.everything() == before

    assert scene.state(card)["status"] == "running"
    assert scene.item(card, owner_answer=True) is None
    shown = json.dumps(scene.decisions(owner_answer=True), ensure_ascii=False).casefold()
    assert "widget-shop" not in shown and "acme-org" not in shown


def test_under_the_dispatchers_env_a_japanese_question_naming_nothing_reaches_the_decisions_with_the_two_fixed_choices_only(scene):
    card = scene.build()
    blobs = _blobs(scene, card, (_OTHER, _TEST))
    question = _LOCALIZED_CONTROLS["Japanese"]

    assert _the_dispatched_tool(scene, card, (_OTHER, _TEST), question) == {
        "ok": True, "task_id": card.id, "status": "blocked", "block_kind": "needs_input",
    }

    served = scene.item(card, owner_answer=True)["question"]
    assert served["text"] == question
    assert [(entry["n"], entry["sentence"]) for entry in served["choices"]] == [
        (1, oq.FILES_CHOICES[0]), (2, oq.FILES_CHOICES[1]),
    ]
    shown = json.dumps(scene.decisions(owner_answer=True), ensure_ascii=False).casefold()
    for hidden in (
        _OTHER, _TEST, "sign_up_mail", "makefile", "widget-shop", "acme-org", "github.com", str(scene.repo), *blobs, card.base,
    ):
        assert hidden.casefold() not in shown
    assert card.id not in json.dumps(served)


def test_under_the_dispatchers_env_a_timeout_of_the_read_of_the_origin_refuses_the_declaration_and_nothing_is_shown(scene):
    """Only the read of remote.origin.url times out; the reads of the base entries of the files go through to real git."""
    card = scene.build()
    before = scene.everything()

    with pytest.MonkeyPatch.context() as patch:
        reads, others = _the_origin_read(patch, _times_out)
        assert _the_dispatched_tool(scene, card, (_OTHER, _TEST)) == {"error": f"{TOOL}: {oq.FILES_REPOSITORY_REFUSAL}"}
    assert len(reads) == 1 and others

    assert scene.everything() == before
    assert scene.state(card)["status"] == "running"
    assert scene.item(card, owner_answer=True) is None
    shown = json.dumps(scene.decisions(owner_answer=True), ensure_ascii=False).casefold()
    assert "widget-shop" not in shown and "acme-org" not in shown and _QUESTION.casefold() not in shown

    # Once git answers, the same call is accepted.
    assert _the_dispatched_tool(scene, card, (_OTHER, _TEST)) == {
        "ok": True, "task_id": card.id, "status": "blocked", "block_kind": "needs_input",
    }
    assert scene.item(card, owner_answer=True)["question"]["text"] == _QUESTION


@pytest.mark.parametrize("choice", [1, 2])
@pytest.mark.parametrize(
    "question", [_QUESTION, "May it change Makefile?"], ids=["a clean question", "a question that names an extensionless file"],
)
def test_a_files_stop_recorded_by_the_parked_version_is_still_served_and_answered_as_before(scene, question, choice):
    card = scene.stopped(paths=(_MAKEFILE,))
    blob = _blobs(scene, card, (_MAKEFILE,))[0]
    # The parked version let any plain question be declared: the check of this round is made at the declaration only.
    _forge_declaration(scene, card, {**scene.declared(card)[1], "question": question})
    before = scene.state(card)

    served = scene.item(card, owner_answer=True)["question"]
    assert [(entry["n"], entry["sentence"]) for entry in served["choices"]] == [
        (1, oq.FILES_CHOICES[0]), (2, oq.FILES_CHOICES[1]),
    ]
    assert served["words"] == "optional"

    assert scene.answer(card, choice) == "resumed"

    after = scene.state(card)
    last = caf.added_line([_MAKEFILE], [blob]) if choice == 1 else oq.FILES_NOT_ALLOWED_LINE
    assert after["comments"][len(before["comments"]):] == [
        (oq.ANSWER_AUTHOR, _comment(last, choice=choice).replace(_QUESTION, question, 1)),
    ]
    assert after["owned"] == (json.dumps([_CODE, _MAKEFILE]) if choice == 1 else before["owned"])
    assert grant.granted_files(scene.conn, card.id) == (frozenset({_MAKEFILE}) if choice == 1 else frozenset())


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


_ROUTES = {
    "one file": ((_OTHER,), "add_owned_path"),
    "two files": ((_OTHER, _TEST), "add_owned_paths"),
}


@pytest.mark.parametrize("writes_first", [False, True], ids=["refuses", "refuses after it wrote"])
@pytest.mark.parametrize(("paths", "writer"), list(_ROUTES.values()), ids=list(_ROUTES))
def test_failure_5_a_writer_that_refuses_rolls_the_answer_back_and_it_is_not_waiting(scene, paths, writer, writes_first):
    """The one writer of the route returns False: nothing stays written, not even what it wrote itself, and the stop stands."""
    card = scene.stopped(paths=paths)
    before = scene.everything()
    called = []

    def refusing(name):
        real = getattr(addition, name)

        def returns_false(*args, **kwargs):
            called.append(name)
            if writes_first:
                assert real(*args, **kwargs) is True
            return False

        return returns_false

    with pytest.MonkeyPatch.context() as patch:
        for name in ("add_owned_path", "add_owned_paths"):
            patch.setattr(addition, name, refusing(name))
        assert scene.answer(card) == "not_waiting"

    assert called == [writer]
    assert scene.everything() == before
    assert scene.state(card)["status"] == "blocked"
    # The answer was not used up: with the writer back, the same Yes is taken.
    assert scene.answer(card) == "resumed"
    assert json.loads(scene.state(card)["owned"]) == [_CODE, *paths]


def test_a_card_that_ends_at_the_limit_is_added(scene):
    card = scene.stopped(owned=[_CODE] + _FULL[:61], paths=(_OTHER, _TEST))
    assert scene.answer(card) == "resumed"
    assert len(json.loads(scene.state(card)["owned"])) == kb._MAX_OWNED_PATHS


def test_one_file_is_added_to_a_card_that_holds_63_owned_paths(scene):
    """The check lets a card end at 64 paths, so a card of 63 takes one file; the writer of one file adds it."""
    card = scene.stopped(owned=[_CODE] + _FULL[:62], paths=(_OTHER,))
    blob = _blobs(scene, card, (_OTHER,))[0]
    before = scene.state(card)
    assert len(json.loads(before["owned"])) == kb._MAX_OWNED_PATHS - 1

    assert scene.answer(card) == "resumed"

    after = scene.state(card)
    owned = json.loads(after["owned"])
    assert (after["status"], len(owned), owned[-1]) == ("ready", kb._MAX_OWNED_PATHS, _OTHER)
    assert owned[:-1] == json.loads(before["owned"])
    new = after["events"][len(before["events"]):]
    assert sorted(kind for kind, _ in new) == sorted(["owned_path_added", oq.ANSWERED_EVENT, "commented", "unblocked"])
    answer = next(payload for kind, payload in new if kind == oq.ANSWERED_EVENT)
    added = [payload for kind, payload in new if kind == "owned_path_added"]
    assert [list(event) for event in added] == [_ADDED_KEYS]
    assert "addition_size" not in added[0]
    assert added == [{
        "path": _OTHER, "blob": blob, "stop_ref": card.stop_ref, "actor": scene.owner.actor, "added_at": answer["answered_at"],
    }]
    assert after["comments"][len(before["comments"]):] == [(oq.ANSWER_AUTHOR, _comment(caf.added_line([_OTHER], [blob])))]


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
        assert scene.answer(card, None, words) == "not_waiting"
    assert scene.everything() == before


@pytest.mark.parametrize(
    "words", ["Ajoutez-les, s'il vous plaît.", "日本語で答えます。", "a\x00b", "x" * 5000], ids=["accented", "multibyte", "NUL", "long"],
)
def test_a_words_only_answer_to_a_files_stop_is_not_waiting_whatever_the_words_hold(scene, words):
    card = scene.stopped()
    before = scene.everything()
    assert scene.answer(card, None, words) == "not_waiting"
    assert scene.everything() == before
    assert scene.item(card, owner_answer=True)["question"]["text"] == _QUESTION
    assert scene.answer(card, 1) == "resumed"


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
@pytest.mark.parametrize("paths", [paths for paths, _ in _ROUTES.values()], ids=list(_ROUTES))
def test_failure_9_a_store_that_raises_leaves_the_card_as_it_was(scene, paths, failing):
    """A write that fails after the transaction opened, and after the files were written, leaves nothing."""
    card = scene.stopped(paths=paths)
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
    assert json.loads(scene.state(card)["owned"]) == [_CODE, *paths]


@pytest.mark.parametrize(
    ("paths", "failing_event"),
    [((_OTHER,), 1), ((_OTHER, _TEST), 1), ((_OTHER, _TEST), 2)],
    ids=["one file", "two files, the first event", "two files, the second event"],
)
def test_a_store_that_raises_inside_the_writer_leaves_the_card_as_it_was(scene, paths, failing_event):
    """The list is widened and the events before the failing one are written: the rollback takes all of it back."""
    card = scene.stopped(paths=paths)
    before = scene.everything()
    real = kb._append_event
    written: list[str] = []

    def failing_append(conn, task_id, kind, *args, **kwargs):
        if kind == atf.OWNED_PATH_ADDED_EVENT_KIND:
            written.append(kind)
            if len(written) == failing_event:
                raise sqlite3.OperationalError("disk I/O error")
        return real(conn, task_id, kind, *args, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(kb, "_append_event", failing_append)
        with pytest.raises(sqlite3.OperationalError):
            scene.answer(card)
    assert len(written) == failing_event
    assert scene.everything() == before

    assert scene.answer(card) == "resumed"
    assert json.loads(scene.state(card)["owned"]) == [_CODE, *paths]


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
# A card that its own review returned may ask as well
# ---------------------------------------------------------------------------


def _return_by_its_own_review(scene: Scene, card: Card) -> None:
    """The kernel's own round trip: the card asks for its review, the reviewer returns it, its worker takes it again."""
    assert kb.request_review(
        scene.conn, card.id, summary="ready", reviewer="raphael-reviewer", expected_run_id=card.run,
    ) is True
    card.run = kb.claim_review_task(scene.conn, card.id).current_run_id
    assert kb.request_changes(
        scene.conn, card.id, reason="The mail needs the same fix.", expected_run_id=card.run,
    ) == (True, _WORKER)
    scene.claim_again(card)


@pytest.mark.parametrize("paths", [(_OTHER,), (_OTHER, _TEST)], ids=["one file", "two files"])
def test_review_returned_card_owns_the_files_after_the_owners_yes(scene, paths):
    """The real return also records an open item: a child of the card with no scope of its own. It holds no file back."""
    card = scene.build(kind=None)
    _return_by_its_own_review(scene, card)
    returned = dict(scene.state(card)["events"])
    assert "changes_requested" in returned
    item = kb.get_task(scene.conn, returned["review_followup_recorded"]["followup_task_id"])
    assert kb.child_ids(scene.conn, card.id) == [item.id]
    assert (item.status, item.project_id, item.owned_paths) == ("triage", scene.project["project_id"], None)

    scene.ask(card, paths)
    assert json.loads(scene.state(card)["owned"]) == [_CODE]
    assert scene.answer(card) == "resumed"

    after = scene.state(card)
    assert (after["status"], json.loads(after["owned"])) == ("ready", [_CODE, *paths])
    assert grant.granted_files(scene.conn, card.id) == frozenset(paths)
    assert kb.get_task(scene.conn, item.id) == item


def test_card_with_no_review_return_is_refused_as_before(scene):
    card = scene.build(kind=None)
    assert "changes_requested" not in dict(scene.state(card)["events"])
    _refused(scene, card, "not_a_return_card")
    assert caf.SENTENCES["not_a_return_card"] == (
        "This card was not made to carry on a delivery that was sent back, so no files can be added to it."
    )


@pytest.mark.parametrize(
    "kind", ["linked_only", "wrong_identity", "other_update", None],
    ids=["a parent", "the source of a continuation", "the source of an update", "a child"],
)
def test_review_return_of_another_card_does_not_count(scene, kind):
    card = scene.build(kind=kind)
    other = card.source
    if other is None:
        other = scene.other([_PAGE])
        kb.link_tasks(scene.conn, card.id, other)
        assert kb.child_ids(scene.conn, card.id) == [other]
    else:
        assert kb.parent_ids(scene.conn, card.id) == [other]
    scene.event(other, "changes_requested", {
        "reason": "The mail needs the same fix.", "implementer": _WORKER, "reviewer": "raphael-reviewer", "status": "ready",
    })
    _refused(scene, card, "not_a_return_card")


@pytest.mark.parametrize(
    ("code", "paths"),
    [
        ("not_canonical", ("./" + _OTHER,)),
        ("not_canonical", ("hermes_cli/*.py",)),
        ("not_at_base", ("hermes_cli/missing.py",)),
        ("denied_path", (_WORKFLOW,)),
        ("denied_path", (_OTHER, _FREEZE)),
        ("denied_path", (_POLICY,)),
        ("earlier_addition", (_CAFE,)),
        ("earlier_no", (_CAFE,)),
        ("held_by_open_card", (_OTHER,)),
    ],
)
def test_review_returned_card_keeps_every_other_limit(scene, code, paths):
    """A second return by the review gives the card no second addition, and no second question after a no."""
    card = scene.build(kind=None)
    _return_by_its_own_review(scene, card)
    if code in ("earlier_addition", "earlier_no"):
        scene.ask(card, (_OTHER,))
        assert scene.answer(card, 1 if code == "earlier_addition" else 2) == "resumed"
        scene.claim_again(card)
        _return_by_its_own_review(scene, card)
    elif code == "held_by_open_card":
        scene.other([_OTHER])
    _refused(scene, card, code, paths)


def test_review_returned_card_owns_nothing_more_before_the_owners_answer(scene):
    card = scene.build(kind=None)
    _return_by_its_own_review(scene, card)
    scene.ask(card)
    waiting = scene.everything()
    # Neither an answer to another stop nor words with no choice is the owner's yes to this one.
    assert scene.answer(card, ref="stop_" + "0" * 32) == "not_waiting"
    assert scene.answer(card, None, "Please add them.") == "not_waiting"
    assert scene.everything() == waiting
    state = scene.state(card)
    assert (state["status"], json.loads(state["owned"])) == ("blocked", [_CODE])
    assert "owned_path_added" not in dict(state["events"])
    assert grant.granted_files(scene.conn, card.id) == frozenset()


@pytest.mark.parametrize(
    "payload",
    [
        None, "", "{}", "{broken", b"\xff", '{"reason": "メールも直してください\x00"}',
        json.dumps({"reason": "rework", "implementer": _WORKER, "reviewer": "raphael-reviewer", "status": "ready"}),
    ],
    ids=["missing", "empty", "an empty record", "broken", "no UTF-8", "multibyte and NUL text", "an older record"],
)
def test_review_return_counts_whatever_its_record_holds(scene, payload):
    """The kind of the event alone says that the review returned the card. An older kernel stored it with no follow-up item."""
    card = scene.build(kind=None)
    scene.write(
        "INSERT INTO task_events (task_id, kind, payload, created_at) VALUES (?, 'changes_requested', CAST(? AS TEXT), 0)",
        card.id, payload,
    )
    checked = caf.check_added_files(scene.conn, card.id, [_OTHER])
    assert (checked.ok, checked.code, list(checked.blobs)) == (True, "ok", _blobs(scene, card, (_OTHER,)))


@pytest.mark.parametrize("kind", ["changes_requested\x00", "changes_requested é", "Changes_Requested", "review_requested"])
def test_event_that_only_resembles_a_review_return_does_not_count(scene, kind):
    card = scene.build(kind=None)
    scene.event(card.id, kind, {"reason": "changes_requested"})
    _refused(scene, card, "not_a_return_card")


class _BrokenReturnRead:
    """The board's connection, on which the read of a review return fails as it does on a broken disk."""

    def __init__(self, conn):
        self._conn = conn

    def __getattr__(self, name):
        return getattr(self._conn, name)

    def execute(self, sql, params=()):
        if "changes_requested" in sql or "changes_requested" in params:
            raise sqlite3.OperationalError("disk I/O error")
        return self._conn.execute(sql, params)


@pytest.mark.parametrize("step", ["the declaration", "the answer"])
def test_read_of_the_review_return_that_raises_holds_nothing(scene, step):
    card = scene.build(kind=None)
    _return_by_its_own_review(scene, card)
    act = scene.ask
    if step == "the answer":
        scene.ask(card)
        act = scene.answer
    before = scene.everything()
    real = caf.check_added_files

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(caf, "check_added_files", lambda conn, *args, **kwargs: real(_BrokenReturnRead(conn), *args, **kwargs))
        with pytest.raises(sqlite3.OperationalError):
            act(card)
    assert scene.everything() == before

    act(card)
    assert scene.state(card)["status"] == ("blocked" if step == "the declaration" else "ready")


# ---------------------------------------------------------------------------
# A file another open card holds is refused in the declaration's own transaction
# ---------------------------------------------------------------------------

_HELD = f"held_by_open_card: {caf.SENTENCES['held_by_open_card']}"


def _while_git_is_read(scene: Scene, patch, act, statements: list | None = None) -> dict:
    """Hook the Git reader: on its first read *act* commits on a separate connection, as another card's flow would.

    With *statements*, each read of git leaves the marker ``GIT READ`` in it, among the statements a traced connection ran.
    """
    real = atf._git_read_base_entry
    seen = {"reads": 0, "in_transaction": []}

    def read(worktree, base_commit, path):
        seen["in_transaction"].append(scene.conn.in_transaction)
        seen["reads"] += 1
        if statements is not None:
            statements.append("GIT READ")
        entry = real(worktree, base_commit, path)
        if seen["reads"] == 1:
            with contextlib.closing(kb.connect(board=scene.project["board"])) as other:
                act(other)
            seen["after"] = scene.everything()
        return entry

    patch.setattr(atf, "_git_read_base_entry", read)
    return seen


def test_a_file_approved_for_another_card_while_git_is_read_is_refused_and_the_card_keeps_running(scene):
    """Two ordinary card flows in one Project: the owner's approval for the other card commits during the Git read."""
    taker = scene.stopped("Taker", paths=(_OTHER,))
    card = scene.build("Asker")
    before = scene.state(card)
    with pytest.MonkeyPatch.context() as patch:
        seen = _while_git_is_read(
            scene, patch, lambda other: oq.accept_answer(other, taker.id, taker.stop_ref, 1, None, owner=scene.owner),
        )
        with pytest.raises(ValueError) as refused:
            scene.ask(card, (_OTHER,))

    assert str(refused.value) == _HELD
    assert (seen["reads"], seen["in_transaction"]) == (1, [False])
    # The approval committed first, on its own connection ...
    assert json.loads(scene.state(taker)["owned"]) == [_CODE, _OTHER]
    # ... and the declaration then recorded and changed nothing: the card runs on with its run.
    assert scene.everything() == seen["after"]
    assert scene.state(card) == before
    assert (before["status"], kb.get_task(scene.conn, card.id).current_run_id) == ("running", card.run)
    kinds = [kind for kind, _ in scene.state(card)["events"]]
    assert oq.DECLARED_EVENT not in kinds and "blocked" not in kinds


def test_the_second_file_of_two_approved_for_another_card_while_git_is_read_is_refused_too(scene):
    taker = scene.stopped("Taker", paths=(_TEST,))
    card = scene.build("Asker")
    before = scene.state(card)
    with pytest.MonkeyPatch.context() as patch:
        seen = _while_git_is_read(
            scene, patch, lambda other: oq.accept_answer(other, taker.id, taker.stop_ref, 1, None, owner=scene.owner),
        )
        with pytest.raises(ValueError) as refused:
            scene.ask(card, (_OTHER, _TEST))
    assert str(refused.value) == _HELD
    assert seen["reads"] == 2  # the early check had found neither file held, so git was asked for both
    assert scene.everything() == seen["after"]
    assert scene.state(card) == before


# What another open card of the Project holds: its scope as stored, whether that holds the requested file, and the file.
_HOLDERS = {
    "the same file": ([_OTHER], True, _OTHER),
    "the same file in other letter case": ([_OTHER.upper()], True, _OTHER),
    "the same multibyte file in decomposed form": ([unicodedata.normalize("NFD", _CAFE)], True, _CAFE),
    "a folder above the file": (["hermes_cli"], True, _OTHER),
    "the whole project": (["."], True, _OTHER),
    "no scope, which is the whole project": (None, True, _OTHER),
    "text that is not a list, which fails closed": ("not a list", True, _OTHER),
    "a file beside it": ([_CODE], False, _OTHER),
    "a folder with the same start": (["hermes_cli_extra"], False, _OTHER),
    "another folder": (["docs"], False, _OTHER),
    "read only": ([], False, _OTHER),
}


def _holding(scope) -> str | None:
    return scope if scope is None or isinstance(scope, str) else json.dumps(scope)


@pytest.mark.parametrize("when", ["at the start", "while git is read"])
@pytest.mark.parametrize("name", list(_HOLDERS))
def test_the_file_is_refused_when_another_open_card_holds_it_whenever_it_came_to_hold_it(scene, name, when):
    scope, held, requested = _HOLDERS[name]
    holder = scene.other([_PAGE])
    card = scene.build()
    before = scene.state(card)

    def hold(conn) -> None:
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET owned_paths = ? WHERE id = ?", (_holding(scope), holder))

    reads = []
    with pytest.MonkeyPatch.context() as patch:
        if when == "at the start":
            hold(scene.conn)
            real = atf._git_read_base_entry
            patch.setattr(atf, "_git_read_base_entry", lambda *args: (reads.append(args), real(*args))[1])
        else:
            seen = _while_git_is_read(scene, patch, hold)
        if held:
            with pytest.raises(ValueError) as refused:
                scene.ask(card, (requested,))
            assert str(refused.value) == _HELD
        else:
            scene.ask(card, (requested,))

    if held:
        assert scene.state(card) == before
        if when == "at the start":
            assert reads == []  # the early check refuses before git is asked
        else:
            assert seen["reads"] == 1  # only the recheck, which comes after git, could refuse
    else:
        assert scene.state(card)["status"] == "blocked"


_OWNERSHIP_READ = "SELECT owned_paths FROM tasks WHERE project_id"


def _traced(scene: Scene, run) -> list[str]:
    """Every statement the declaring connection runs during *run*, in order."""
    statements: list[str] = []
    scene.conn.set_trace_callback(statements.append)
    try:
        run(statements)
    finally:
        scene.conn.set_trace_callback(None)
    return statements


def _writes(statements: list[str]) -> list[str]:
    return [each for each in statements if each.split(None, 1)[0].upper() in ("INSERT", "UPDATE", "DELETE", "REPLACE")]


def test_the_recheck_comes_after_git_inside_the_transaction_and_before_the_event_and_the_block(scene):
    """The order, pinned by the statements the declaring connection runs: for a hit, and for a file that is free."""
    taker = scene.stopped("Taker", paths=(_OTHER,))
    asker = scene.build("Asker")

    def approve(other) -> None:
        assert oq.accept_answer(other, taker.id, taker.stop_ref, 1, None, owner=scene.owner) == "resumed"

    def hit(statements) -> None:
        with pytest.MonkeyPatch.context() as patch:
            _while_git_is_read(scene, patch, approve, statements)
            with pytest.raises(ValueError):
                scene.ask(asker, (_OTHER,))

    refused = _traced(scene, hit)
    begin, end = refused.index("BEGIN IMMEDIATE"), refused.index("ROLLBACK")
    recheck = next(at for at, each in enumerate(refused) if at > begin and _OWNERSHIP_READ in each)
    assert refused.index("GIT READ") < begin < recheck < end
    # Between the open of the transaction and the rollback nothing was written: no event, no block.
    assert _writes(refused[begin:end]) == []
    assert not any(each.startswith("COMMIT") for each in refused[begin:])

    def free(statements) -> None:
        with pytest.MonkeyPatch.context() as patch:
            _while_git_is_read(scene, patch, lambda other: None, statements)
            scene.ask(asker, (_TEST,))  # the refused card still runs, and may ask for a file that is free

    accepted = _traced(scene, free)
    begin, commit = accepted.index("BEGIN IMMEDIATE"), accepted.index("COMMIT")
    recheck = next(at for at, each in enumerate(accepted) if at > begin and _OWNERSHIP_READ in each)
    event = next(at for at, each in enumerate(accepted) if at > begin and "INSERT INTO task_events" in each)
    block = next(
        at for at, each in enumerate(accepted)
        if at > begin and " ".join(each.split()).startswith("UPDATE tasks SET status = 'blocked'")
    )
    assert accepted.index("GIT READ") < begin < recheck < event < block < commit
    assert oq.DECLARED_EVENT in accepted[event]
    assert _writes(accepted[begin:recheck]) == []


def test_a_read_that_fails_in_the_recheck_holds_nothing(scene):
    card = scene.build()
    before = scene.everything()
    real = atf._held_by_open_card
    calls = []

    def failing_in_the_transaction(conn, *args):
        calls.append(conn.in_transaction)
        if conn.in_transaction:
            raise sqlite3.OperationalError("disk I/O error")
        return real(conn, *args)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(atf, "_held_by_open_card", failing_in_the_transaction)
        with pytest.raises(sqlite3.OperationalError):
            scene.ask(card)
    # The early check read outside the transaction; the recheck read inside it, and that read failed.
    assert calls[-1] is True and set(calls[:-1]) == {False} and len(calls) >= 2
    assert scene.everything() == before
    assert scene.state(card)["status"] == "running"

    scene.ask(card)
    assert scene.state(card)["status"] == "blocked"


@pytest.mark.parametrize("failing", ["the event", "the block"])
def test_a_write_that_fails_after_the_recheck_passed_holds_nothing(scene, failing):
    card = scene.build()
    before = scene.everything()
    target = {"the event": "_append_event", "the block": "_block_task_within_txn"}[failing]
    real = getattr(kb, target)

    def failing_write(*args, **kwargs):
        if target == "_append_event" and args[2] != oq.DECLARED_EVENT:
            return real(*args, **kwargs)
        raise sqlite3.OperationalError("disk I/O error")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(kb, target, failing_write)
        with pytest.raises(sqlite3.OperationalError):
            scene.ask(card)
    assert scene.everything() == before

    scene.ask(card)
    assert scene.state(card)["status"] == "blocked"


def test_a_card_with_no_project_has_no_other_card_to_compare_with_in_either_check(scene):
    """Missing project id: the ownership read is by project, so a card with none reads nothing and nothing is refused for it."""
    card = scene.build()
    scene.write("UPDATE tasks SET project_id = NULL WHERE id = ?", card.id)
    scene.other([_OTHER])
    reads = []
    real = atf._held_by_open_card

    def counting(*args):
        reads.append(args)
        return real(*args)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(atf, "_held_by_open_card", counting)
        scene.ask(card, (_OTHER,))
    assert reads == []
    assert scene.state(card)["status"] == "blocked"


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


def test_the_writer_of_one_file_and_the_reader_of_the_grant_agree_on_the_file(scene):
    """The one event of one file grants that file alone: on the card the one-file writer fills to 64 paths, and on a
    card whose event the batch writer of the previous version stored for one file."""
    card = scene.stopped(owned=[_CODE] + _FULL[:62], paths=(_OTHER,))
    previous = scene.stopped("Builder of the previous version", paths=(_OTHER,))
    assert scene.answer(card) == "resumed"

    stored = json.loads(scene.state(card)["owned"])
    granted = grant.granted_files(scene.conn, card.id)
    assert (len(stored), stored[-1], granted) == (kb._MAX_OWNED_PATHS, _OTHER, frozenset({_OTHER}))
    assert grant.outside_paths([_OTHER, _TEST, _PAGE], stored[:-1], granted) == [_TEST, _PAGE]
    assert grant.outside_paths([_OTHER, _TEST, _PAGE], stored[:-1], frozenset()) == [_OTHER, _TEST, _PAGE]
    written = [payload for kind, payload in scene.state(card)["events"] if kind == "owned_path_added"]
    assert [list(event) for event in written] == [_ADDED_KEYS]

    blob = _blobs(scene, previous, (_OTHER,))[0]
    with kb.write_txn(scene.conn):
        assert addition.add_owned_paths(
            scene.conn, previous.id, [_OTHER], blobs=[blob], stop_ref=previous.stop_ref,
            actor=scene.owner.actor, added_at=written[0]["added_at"],
        ) is True
    earlier = [payload for kind, payload in scene.state(previous)["events"] if kind == "owned_path_added"]
    assert earlier == [{**written[0], "blob": blob, "stop_ref": previous.stop_ref}]
    assert [list(event) for event in earlier] == [list(written[0])]
    kept = json.loads(scene.state(previous)["owned"])
    assert grant.granted_files(scene.conn, previous.id) == granted
    assert grant.outside_paths([_OTHER, _TEST, _PAGE], kept[:-1], granted) == [_TEST, _PAGE]


@pytest.mark.parametrize("name", [*_NOT_CANONICAL, "multibyte letters"])
def test_the_two_writers_take_or_refuse_one_name_alike(scene, name):
    """The writer of one file and the writer of paths differ in the length of the list they take and in nothing else:
    with one path, each takes, refuses or fails on a name as the other does, and a card it did not take is left as it was."""
    path = _CAFE if name == "multibyte letters" else _NOT_CANONICAL[name]
    given = {"stop_ref": "stop_" + "1" * 32, "actor": scene.owner.actor, "added_at": "2026-01-01 00:00:00"}
    writers = (
        lambda card: addition.add_owned_path(scene.conn, card.id, path, blob="a" * 40, **given),
        lambda card: addition.add_owned_paths(scene.conn, card.id, [path], blobs=["a" * 40], **given),
    )
    cards = [scene.stopped("Builder 0"), scene.stopped("Builder 1")]
    results = []
    for card, write in zip(cards, writers):
        try:
            with kb.write_txn(scene.conn):
                taken = write(card)
        except UnicodeEncodeError:
            taken = UnicodeEncodeError
        state = scene.state(card)
        results.append((taken, json.loads(state["owned"]), [event for kind, event in state["events"] if kind == "owned_path_added"]))
    assert results[0] == results[1]
    taken, owned, events = results[0]
    if name == "multibyte letters":
        assert (taken, owned, [event["path"] for event in events]) == (True, [_CODE, _CAFE], [_CAFE])
    else:
        assert taken is not True
        assert (owned, events) == ([_CODE], [])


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
    assert properties["stop"]["enum"] == [*oq.STOPS, "review_finding"]
    assert list(oq.STOPS) == ["question", "review_limit", "test_file", "files"]
    assert (properties["paths"]["type"], properties["paths"]["items"]) == ("array", {"type": "string"})
    assert "only with the stop files" in properties["paths"]["description"].lower()
    assert KANBAN_ASK_OWNER_SCHEMA["parameters"]["required"] == ["question", "choices", "words"]


@pytest.fixture
def tree(tmp_path, _hermetic_git) -> Path:
    """A checkout whose origin names a GitHub repository, as the workspace of the card of a delivery has."""
    path = tmp_path / "tree"
    path.mkdir()
    _git(path, "init", "-q", "-b", "main")
    _git(path, "remote", "add", "origin", _REMOTE)
    return path


def test_under_the_dispatchers_env_the_tool_declares_the_files_stop_on_the_pinned_boards_own_card(worker, monkeypatch, tree):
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
                (json.dumps([_CODE]), _BASE, str(tree), worker.mine.id),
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
    assert reads == [(str(tree), _BASE, "hermes_cli/missing.py")]

    out = _dispatch(TOOL, ask)

    assert out == {"ok": True, "task_id": worker.mine.id, "status": "blocked", "block_kind": "needs_input"}
    assert reads[1:] == [(str(tree), _BASE, _OTHER), (str(tree), _BASE, _TEST)]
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


def _the_workers_return_card(worker, *, workspace: str = _WORKSPACE, rival_owns=(_PAGE,)) -> str:
    """The worker's own card as the return card of a delivery in one project, and a second open card of the project."""
    project = "prj_sign_up"
    conn = kb.connect(board="own-board")
    try:
        source = kb.create_task(conn, title="delivered work", assignee="builder", board="own-board")
        rival = kb.create_task(conn, title="rival work", assignee="builder", board="own-board")
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET status = 'done', project_id = ? WHERE id = ?", (project, source))
            conn.execute("INSERT INTO task_links (parent_id, child_id) VALUES (?, ?)", (source, worker.mine.id))
            conn.execute(
                "INSERT INTO kanban_deliveries (source_task_id, source_head, created_at, pull_request_head)"
                " VALUES (?, ?, 0, ?)", (source, _BASE, _BASE),
            )
            conn.execute(
                "UPDATE tasks SET owned_paths = ?, base_commit = ?, workspace_path = ?, project_id = ? WHERE id = ?",
                (json.dumps([_CODE]), _BASE, workspace, project, worker.mine.id),
            )
            conn.execute(
                "UPDATE tasks SET owned_paths = ?, project_id = ? WHERE id = ?",
                (json.dumps(list(rival_owns)), project, rival),
            )
            kb._append_event(conn, source, "review_followup_recorded", {
                "followup_task_id": worker.mine.id, "implementer": "builder",
                "identity": kb._review_followup_identity_key(reviewed_task_id=source, candidate=f"{_BASE} continuation"),
            })
    finally:
        conn.close()
    return rival


def _the_registry(worker) -> list[str]:
    return sorted(str(path.relative_to(worker.root)) for path in worker.root.rglob("*") if path.name != "kanban.db-wal")


def _what_changed(before: dict, after: dict, slug: str = "own-board") -> list[str]:
    """The tables of one board whose rows differ."""
    return sorted(table for table, rows in after[slug].items() if rows != before[slug][table])


_ASK = {"stop": "files", "question": _QUESTION, "choices": CHOICES, "words": "required", "paths": [_OTHER]}
_ASKED = {"ok": True, "status": "blocked", "block_kind": "needs_input"}


def test_under_the_dispatchers_env_a_file_another_card_came_to_hold_while_git_is_read_is_refused(worker, monkeypatch, tree):
    """The owner's approval of the same file for the other card commits on a separate connection while git is read."""
    rival = _the_workers_return_card(worker, workspace=str(tree))
    reads = []

    def read_base_entry(worktree, base_commit, path):
        reads.append(path)
        if len(reads) == 1:
            conn = kb.connect(board="own-board")
            try:
                with kb.write_txn(conn):
                    conn.execute("UPDATE tasks SET owned_paths = ? WHERE id = ?", (json.dumps([_PAGE, _OTHER]), rival))
            finally:
                conn.close()
        return _AT_BASE

    monkeypatch.setattr(atf, "_git_read_base_entry", read_base_entry)
    own = worker.stores["own-board"]
    registry = _the_registry(worker)
    before = _every_row(worker.stores)

    assert _dispatch(TOOL, _ASK) == {"error": f"{TOOL}: {_HELD}"}

    assert reads == [_OTHER]
    after = _every_row(worker.stores)
    # Only the other card's own scope changed; every other board and the root registry are reached and left as they were.
    assert _what_changed(before, after) == ["tasks"]
    assert {slug: after[slug] for slug in ("default", "other-board")} == {slug: before[slug] for slug in ("default", "other-board")}
    assert _the_registry(worker) == registry
    # The proof is read again by separate connections, against an independent count.
    assert _read(own, "SELECT COUNT(*) FROM task_events WHERE kind = ?", oq.DECLARED_EVENT) == [(0,)]
    assert _read(own, "SELECT COUNT(*) FROM task_events WHERE kind = 'blocked'") == [(0,)]
    assert _read(own, "SELECT status, block_kind, current_run_id FROM tasks WHERE id = ?", worker.mine.id) == [
        ("running", None, worker.mine.current_run_id),
    ]
    assert [json.loads(raw) for (raw,) in _read(own, "SELECT owned_paths FROM tasks WHERE id = ?", rival)] == [[_PAGE, _OTHER]]
    # The refusal left the card running with its own run: a file that nobody holds is declared next.
    assert _dispatch(TOOL, {**_ASK, "paths": [_TEST]}) == {**_ASKED, "task_id": worker.mine.id}
    assert reads == [_OTHER, _TEST]
    assert _read(own, "SELECT COUNT(*) FROM task_events WHERE kind = ?", oq.DECLARED_EVENT) == [(1,)]
    assert _read(own, "SELECT COUNT(*) FROM task_events WHERE kind = 'blocked'") == [(1,)]
    assert _read(own, "SELECT status, block_kind FROM tasks WHERE id = ?", worker.mine.id) == [("blocked", "needs_input")]


def test_under_the_dispatchers_env_a_file_another_card_already_holds_is_refused_before_git_is_read(worker, monkeypatch):
    _the_workers_return_card(worker, rival_owns=(_PAGE, _OTHER))
    reads = []
    monkeypatch.setattr(atf, "_git_read_base_entry", lambda *args: reads.append(args))
    before = _every_row(worker.stores)

    assert _dispatch(TOOL, _ASK) == {"error": f"{TOOL}: {_HELD}"}

    assert reads == []
    assert _every_row(worker.stores) == before
    assert _read(worker.stores["own-board"], "SELECT COUNT(*) FROM task_events WHERE kind = ?", oq.DECLARED_EVENT) == [(0,)]


def test_under_the_dispatchers_env_the_tool_refuses_a_question_that_names_a_file_or_the_repository(
    worker, monkeypatch, tmp_path, _hermetic_git,
):
    """The repository is the one the card's own workspace names as its origin."""
    tree = tmp_path / "tree"
    tree.mkdir()
    _git(tree, "init", "-q", "-b", "main")
    _git(tree, "remote", "add", "origin", _REMOTE)
    _the_workers_return_card(worker, workspace=str(tree))
    monkeypatch.setattr(atf, "_git_read_base_entry", lambda *args: _AT_BASE)
    own = worker.stores["own-board"]
    registry = _the_registry(worker)
    before = _every_row(worker.stores)
    ask = {**_ASK, "paths": [_MAKEFILE]}

    for question in (
        "May it change Makefile?", "May it change the MAKEFILE?", "May it change widget-shop?",
        "May it change acme-org/widget-shop?",
    ):
        assert _dispatch(TOOL, {**ask, "question": question}) == {"error": f"{TOOL}: {oq.FILES_QUESTION_REFUSAL}"}
        assert _every_row(worker.stores) == before
    assert _read(own, "SELECT COUNT(*) FROM task_events WHERE kind = ?", oq.DECLARED_EVENT) == [(0,)]

    assert _dispatch(TOOL, ask) == {**_ASKED, "task_id": worker.mine.id}

    after = _every_row(worker.stores)
    assert {slug: after[slug] for slug in ("default", "other-board")} == {slug: before[slug] for slug in ("default", "other-board")}
    assert _the_registry(worker) == registry
    assert _read(own, "SELECT COUNT(*) FROM task_events WHERE kind = ?", oq.DECLARED_EVENT) == [(1,)]
    ((declared_on, stored),) = _board_state(worker.stores)["own-board"][1]
    assert (declared_on, json.loads(stored)["question"], json.loads(stored)["paths"]) == (worker.mine.id, _QUESTION, [_MAKEFILE])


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
