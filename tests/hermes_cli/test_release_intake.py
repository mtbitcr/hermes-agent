"""Card 10: the delivery step reads the pull request of each armed or unknown arm, and when GitHub shows it merged
into main adds the merge once to the waiting release decision, with the base, head and tree review approved and
the card's recorded tier, title and board. Real boards, git and release store; GitHub is the real transport with
only its exchange and App token replaced by a table."""

from __future__ import annotations

import json
import sqlite3
from urllib.parse import urlsplit

import pytest

from hermes_cli import kanban_delivery_owner_policy, release_intake, release_ledger
from tests.hermes_cli.test_kanban_delivery import (  # noqa: F401  (board is a fixture)
    IMPLEMENTER, _become, _git, _spawned_worker_env, _write_config, board,
)
from tests.hermes_cli.test_kanban_delivery_auto_merge import (  # noqa: F401  (armed is a fixture)
    ELSEWHERE, _continues, _done, _lenses, _published_as, _reviews, armed,
)
from tests.hermes_cli.test_kanban_delivery_github import REPO
from tests.hermes_cli.test_kanban_delivery_publish_step import _approved, _events, _tick
from tests.hermes_cli.test_kanban_delivery_review_cards import (  # noqa: F401  (world is a fixture)
    _published, _raw, _ready, _state, world,
)

WEBSITE = "mtbitcr/raphael-first-project"


@pytest.fixture
def merged(armed, monkeypatch):
    """The auto-merge world, where GitHub reads each pull request in gh["merges"] closed and merged into main
    as the merge commit given there."""
    kb, root, repo, gh = armed
    from hermes_cli import kanban_delivery_github as transport

    exchange, gh["merges"] = transport._exchange, {}

    def merging(method, target, authorization, payload=None):
        answer = exchange(method, target, authorization, payload)
        parts = urlsplit(target).path.split("/")
        if method == "GET" and len(parts) == 6 and parts[4] == "pulls" and int(parts[5]) in gh["merges"]:
            return 200, dict(answer[1], state="closed", merged=True, base={"ref": "main"},
                             merge_commit_sha=gh["merges"][int(parts[5])])
        return answer

    monkeypatch.setattr(transport, "_exchange", merging)
    return armed


def _merge(repo, head):
    """GitHub's merge commit of H into main, made after another change landed on main, so neither its first
    parent nor its tree is what review approved."""
    (repo / f"{head[:12]}.txt").write_text("a later change\n", encoding="utf-8")
    _git(repo, "add", f"{head[:12]}.txt")
    _git(repo, "commit", "-m", "a later change on main")
    _git(repo, "merge", "--no-ff", "-m", "Merge pull request", head)
    return _git(repo, "rev-parse", "main")


def _merged_head(world, tier=2):
    """H of a card of ``tier``, published as pull request 41 on the bound base, armed once its review cards
    approve it, then merged by GitHub. Returns the card, H, the bound base and the merge commit."""
    kb, root, repo, gh = world
    tid, head = _ready(world, tier=tier)
    base = _git(repo, "rev-parse", "main")
    _tick(kb)
    _done(kb.kanban_db_path())
    _reviews(gh, *_lenses(kb, head))
    _tick(kb)
    assert _state(kb, head) == "auto_merge_armed"
    gh["merges"][41] = merge = _merge(repo, head)
    return tid, head, base, merge


def _store(root, statement="SELECT m.*, b.state FROM release_members AS m JOIN release_batches AS b "
                           "ON b.id = m.batch_id ORDER BY m.rowid"):
    """The release store read straight from its one file at the root: the independent count."""
    path = root / "kanban" / "release_ledger.db"
    if not path.is_file():
        return []
    raw = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)
    raw.row_factory = sqlite3.Row
    try:
        return [dict(row) for row in raw.execute(statement)]
    finally:
        raw.close()


def _dispatch(kb, db, board_name):
    """One dispatcher pass on the board whose file is ``db``."""
    ticked = kb.connect(db_path=db)
    try:
        kb.dispatch_once(ticked, board=board_name, spawn_fn=lambda *a, **k: 1)
    finally:
        ticked.close()


@pytest.mark.parametrize("tier, stored", [(1, (1, 1, None)), (None, (2, 0, "tier not recorded"))])
def test_merged_build_joins_the_waiting_decision_with_its_card_tier(merged, tier, stored):
    kb, root, repo, gh = merged
    tid, head, base, merge = _merged_head(merged, tier)
    tree = _git(repo, "rev-parse", f"{head}^{{tree}}")
    assert (_git(repo, "rev-parse", f"{merge}^1"), _git(repo, "rev-parse", f"{merge}^{{tree}}")) != (base, tree)

    _tick(kb)

    assert [(m["merge_commit"], m["pr_url"], m["reviewed_base"], m["reviewed_head"], m["reviewed_tree"], m["tier"],
             m["tier_recorded"], m["card_id"], m["title"], m["board"], m["state"]) for m in _store(root)] == [
        (merge, f"https://github.com/{REPO}/pull/41", base, head, tree, *stored[:2], tid, "build feature",
         "default", "open")]
    conn = release_ledger.connect()
    try:
        assert [m["tier_note"] for batch in release_ledger.list_batches(conn) for m in batch["members"]] == [stored[2]]
    finally:
        conn.close()
    assert _state(kb, head) == "merged"


def test_the_same_merge_seen_twice_is_one_member(merged):
    """The row's merged state lost after its merge was recorded: the next pass sees the same merge again and the
    release record keeps one member. A merged row is final: it is not read again."""
    kb, root, repo, gh = merged
    tid, head, base, merge = _merged_head(merged)
    _tick(kb)
    _raw(kb.kanban_db_path(), "UPDATE kanban_deliveries SET pull_request_state = 'auto_merge_armed' "
         "WHERE source_head = ?", head)

    _tick(kb)
    calls = len(gh["calls"])
    _tick(kb)

    assert [m["merge_commit"] for m in _store(root)] == [merge]
    assert _store(root, "SELECT version FROM release_batches") == [{"version": 1}]
    assert [(p["merge_commit"], p["recorded"]) for kind, p in _events(kb, tid) if kind == "delivery_merged"] == [
        (merge, True), (merge, False)]
    assert (_state(kb, head), len(gh["calls"])) == ("merged", calls)


def test_a_merge_seen_while_a_release_runs_joins_the_next_decision(merged):
    kb, root, repo, gh = merged
    earlier = "1" * 40
    conn = release_ledger.connect()
    try:
        batch = release_ledger.record_merge(
            conn, merge_commit=earlier, pr_url=f"https://github.com/{REPO}/pull/40", reviewed_base="2" * 40,
            reviewed_head="3" * 40, reviewed_tree="4" * 40, tier=0, card_id="t_earlier", on_main=True)["batch"]
        release_ledger.decide_release(conn, batch["batch_id"], decision="accepted", shown_digest=batch["digest"],
                                      expected_version=batch["version"], decision_ref="decisions-page:release")
        release_ledger.begin_release(conn, batch["batch_id"], prev="5" * 40, new=earlier)
    finally:
        conn.close()
    tid, head, base, merge = _merged_head(merged)

    _tick(kb)

    assert [(m["batch_id"], m["state"], m["merge_commit"]) for m in _store(root)] == [
        (1, "releasing", earlier), (2, "open", merge)]
    assert _state(kb, head) == "merged"


def test_record_failure_never_breaks_delivery_and_is_retried(merged):
    """The root store cannot be opened (its path is a directory): the merge is not recorded and its row stays
    armed, while the same passes still arm another head. The next pass with the store back records it once."""
    kb, root, repo, gh = merged
    db, store = kb.kanban_db_path(), root / "kanban" / "release_ledger.db"
    store.mkdir(parents=True)
    tid, head, base, merge = _merged_head(merged)
    second, later = _approved(kb, repo, "second")
    _published_as(db, gh, second, later, 42)
    _tick(kb)
    _done(db)
    _reviews(gh, *_lenses(kb, later), number=42)

    _tick(kb)

    assert (_state(kb, head), _state(kb, later), store.is_dir()) == ("auto_merge_armed", "auto_merge_armed", True)
    assert [kind for kind, _ in _events(kb, tid) if kind == "delivery_merged"] == []
    store.rmdir()

    _tick(kb)

    assert [(m["merge_commit"], m["reviewed_head"]) for m in _store(root)] == [(merge, head)]
    assert (_state(kb, head), _state(kb, later)) == ("merged", "auto_merge_armed")


def test_intake_reaches_the_root_store_under_a_worker_env(merged, monkeypatch):
    """The dispatcher's worker environment for proj-a (HERMES_KANBAN_DB, HERMES_KANBAN_BOARD and
    HERMES_KANBAN_TASK pinned to proj-a, HERMES_HOME a profile home under the root) ticks the board other and
    the root board: each merge lands in the one release store at the root, counted straight from its file."""
    kb, root, repo, gh = merged
    kb.create_board("proj-a")
    kb.create_board("other")
    own_db = root / "kanban" / "boards" / "proj-a" / "kanban.db"
    other_db = root / "kanban" / "boards" / "other" / "kanban.db"
    root_db = root / "kanban.db"
    profile_home = root / "profiles" / IMPLEMENTER
    profile_home.mkdir(parents=True)
    _write_config(profile_home, enabled=True)
    tid, head = _approved(kb, repo, "beta", board="other")
    _published(kb, repo, gh, tid, head, board="other")
    _raw(other_db, "UPDATE tasks SET risk_tier = 1 WHERE id = ?", tid)
    home, home_head = _approved(kb, repo, "gamma")
    _published_as(root_db, gh, home, home_head, 44)
    _raw(root_db, "INSERT INTO task_events (task_id, kind, payload, created_at) VALUES (?, 'delivery_bound', ?, 0)",
         home, json.dumps({"source_task_id": home, "head": home_head, "base_commit": _git(repo, "rev-parse", "main")}))
    boards = ((other_db, "other"), (root_db, kb.DEFAULT_BOARD))
    for db, board_name in boards:
        _dispatch(kb, db, board_name)
        _done(db)
    _reviews(gh, *_lenses(kb, head, db=other_db))
    _reviews(gh, *_lenses(kb, home_head, db=root_db), number=44)
    for db, board_name in boards:
        _dispatch(kb, db, board_name)
    gh["merges"].update({41: _merge(repo, head), 44: _merge(repo, home_head)})
    conn = kb.connect(board="proj-a")
    try:
        claimed = kb.claim_task(conn, kb.create_task(conn, title="plain work", assignee=IMPLEMENTER))
        workspace = kb.resolve_workspace(claimed, board="proj-a")
        kb.set_workspace_path(conn, claimed.id, str(workspace))
        env = _spawned_worker_env(kb, claimed, workspace, "proj-a", monkeypatch)
    finally:
        conn.close()
    assert (env["HERMES_KANBAN_TASK"], env["HERMES_KANBAN_DB"], env["HERMES_KANBAN_BOARD"], env["HERMES_HOME"]) == (
        claimed.id, str(own_db), "proj-a", str(profile_home))

    _become(env, monkeypatch)
    for db, board_name in boards:
        _dispatch(kb, db, board_name)

    assert sorted((m["card_id"], m["board"], m["tier"], m["merge_commit"]) for m in _store(root)) == sorted([
        (tid, "other", 1, gh["merges"][41]), (home, kb.DEFAULT_BOARD, 2, gh["merges"][44])])
    assert [path for path in root.rglob("*") if "release" in path.name] == [root / "kanban" / "release_ledger.db"]
    assert (_state(kb, head, other_db), _state(kb, home_head, root_db)) == ("merged", "merged")


@pytest.mark.parametrize("given, kept", [
    ({}, {}),
    ({"tier": 0}, {}),
    ({"tier": -1}, {"tier": 2, "tier_recorded": 0}),
    ({"tier": None}, {"tier": 2, "tier_recorded": 0}),
    ({"tier": "1"}, {"tier": 2, "tier_recorded": 0}),
    ({"title": "", "board": ""}, {}),
    ({"title": "Gr\u00f6\u00dfe \u540d\u524d \U0001f680"}, {}),
    ({"title": "build\x00app"}, {}),
], ids=["as_given", "zero_tier", "negative_tier", "missing_tier", "text_tier", "empty_title_and_board",
        "multibyte_title", "nul_title"])
@pytest.mark.parametrize("waiting", [False, True], ids=["no_batch", "waiting_batch"])
def test_an_owner_app_merge_joins_the_one_waiting_decision_and_a_repeat_writes_nothing(
        board, monkeypatch, waiting, given, kept):
    """An owner app merge joins the one waiting release decision, the batch a platform change recorded by the
    previous version waits in or else a new one, as the owner app part's change, with its tier, title and board,
    read straight from the store's file. It makes the release_ledger.record_merge call of a platform merge of the
    same values, on the root store, with the same arguments but the merge commit and the pull request address:
    each value is kept as given, as the platform's is (the record stores a tier other than exactly 0, 1 or 2 as
    2, not recorded). A repeat of the same merge answers not recorded with the same member and batch, and the
    store's file stays as it was."""
    kb, root, repo = board
    if waiting:
        conn = release_ledger.connect()
        try:
            release_ledger.record_merge(
                conn, merge_commit="1" * 40, pr_url=f"https://github.com/{REPO}/pull/40", reviewed_base="2" * 40,
                reviewed_head="3" * 40, reviewed_tree="4" * 40, tier=0, card_id="t_earlier", on_main=True)
        finally:
            conn.close()
    calls, record_merge = [], release_ledger.record_merge

    def recording(conn, **arguments):
        answer = record_merge(conn, **arguments)
        calls.append((conn, conn.execute("PRAGMA database_list").fetchone()[2], arguments, answer))
        return answer

    monkeypatch.setattr(release_ledger, "record_merge", recording)
    reviewed = {"reviewed_base": "6" * 40, "reviewed_head": "7" * 40, "reviewed_tree": "8" * 40, "tier": 1,
                "card_id": "t_app", "title": "build app", "board": "default", **given}

    def merge(repository, merge_commit):
        return release_intake.record_merged_change(
            repository=repository, number=7, merge_commit=merge_commit, **reviewed)

    answer = merge(ELSEWHERE, "5" * 40)

    stored = {**reviewed, "tier_recorded": 1, **kept}
    columns = ("batch_id", "position", "merge_commit", "pr_url", *stored, "state")
    assert [{column: m[column] for column in columns} for m in _store(root)] == [
        {"batch_id": 1, "position": 1, "merge_commit": "1" * 40, "pr_url": f"https://github.com/{REPO}/pull/40",
         "reviewed_base": "2" * 40, "reviewed_head": "3" * 40, "reviewed_tree": "4" * 40, "tier": 0,
         "tier_recorded": 1, "card_id": "t_earlier", "title": "", "board": "", "state": "open"}] * waiting + [
        dict(stored, batch_id=1, position=1 + waiting, merge_commit="5" * 40,
             pr_url=f"https://github.com/{ELSEWHERE}/pull/7", state="open")]
    assert _store(root, "SELECT id, state, version, tier FROM release_batches") == [
        {"id": 1, "state": "open", "version": 1 + waiting, "tier": stored["tier"]}]
    assert answer["recorded"] is True
    assert [[m["merge_commit"] for m in part] for part in release_ledger._parts(answer["batch"]["members"])] == [
        ["1" * 40] * waiting, ["5" * 40]]
    path = root / "kanban" / "release_ledger.db"
    written = path.read_bytes()

    assert merge(ELSEWHERE, "5" * 40) == dict(answer, recorded=False)
    assert path.read_bytes() == written

    platform = merge(REPO, "a" * 40)

    assert [(store, arguments) for _, store, arguments, _ in calls] == [
        (str(path), dict(reviewed, merge_commit=commit, pr_url=f"https://github.com/{repository}/pull/7",
                         on_main=True))
        for repository, commit in ((ELSEWHERE, "5" * 40), (ELSEWHERE, "5" * 40), (REPO, "a" * 40))]
    assert (answer is calls[0][3], platform is calls[2][3], platform["recorded"]) == (True, True, True)
    assert [{column: m[column] for column in stored} for m in _store(root)[-2:]] == [stored, stored]
    for conn, *_ in calls:
        with pytest.raises(sqlite3.ProgrammingError):
            conn.execute("SELECT 1")


@pytest.mark.parametrize("fails, waiting", [("read", False), ("write", False), ("write", True)], ids=[
    "read_raises", "write_fails_after_open-no_batch", "write_fails_after_open-waiting_batch"])
def test_an_owner_app_merge_the_store_cannot_take_raises_and_writes_nothing(board, monkeypatch, fails, waiting):
    """An owner app merge the root store cannot take raises and writes nothing, so the delivery step tries it again
    on a later pass: the store's file reads as no database, or the store opens and the write of the member fails,
    after the new batch's row when no batch waits. No file under the root changes or appears, the batch a platform
    change waits in included, and the store's connection is closed."""
    kb, root, repo = board
    store = root / "kanban" / "release_ledger.db"
    if fails == "read":
        store.parent.mkdir(parents=True, exist_ok=True)
        store.write_bytes(b"not a release store\n")
    else:
        conn = release_ledger.connect()
        try:
            if waiting:
                release_ledger.record_merge(
                    conn, merge_commit="1" * 40, pr_url=f"https://github.com/{REPO}/pull/40", reviewed_base="2" * 40,
                    reviewed_head="3" * 40, reviewed_tree="4" * 40, tier=0, card_id="t_earlier", on_main=True)
            conn.execute("CREATE TRIGGER fails BEFORE INSERT ON release_members "
                         "BEGIN SELECT RAISE(ABORT, 'the write failed'); END")
        finally:
            conn.close()
    files = {path: path.read_bytes() for path in root.rglob("*") if path.is_file()}
    opened, connect = [], release_ledger.connect

    def connecting():
        opened.append(connect())
        return opened[-1]

    monkeypatch.setattr(release_ledger, "connect", connecting)

    failure = "file is not a database" if fails == "read" else "the write failed"
    with pytest.raises(sqlite3.DatabaseError, match=failure):
        release_intake.record_merged_change(
            repository=ELSEWHERE, number=7, merge_commit="5" * 40, reviewed_base="6" * 40, reviewed_head="7" * 40,
            reviewed_tree="8" * 40, tier=1, card_id="t_app", title="build app", board="default")

    assert {path: path.read_bytes() for path in root.rglob("*") if path.is_file()} == files
    assert len(opened) == int(fails == "write")
    for conn in opened:
        with pytest.raises(sqlite3.ProgrammingError):
            conn.execute("SELECT 1")


@pytest.mark.parametrize("repository", [
    "", "mtbitcr/Raphael-workspace", " " + ELSEWHERE, ELSEWHERE + " ", ELSEWHERE + "\n", ELSEWHERE + ".git",
    ELSEWHERE + "\x00", "mtbitcr/r\u0430phael-workspace", "other/raphael-workspace", "mtbitcr/raphael-mobile",
    ELSEWHERE.encode(), None, WEBSITE,
], ids=["empty", "letter_case", "leading_space", "trailing_space", "trailing_newline", "dot_git", "trailing_nul",
        "cyrillic_a", "other_owner", "other_repository", "bytes", "none", "website"])
@pytest.mark.parametrize("waiting", [False, True], ids=["no_batch", "waiting_batch"])
def test_a_merge_of_another_repository_still_writes_nothing(board, waiting, repository):
    """A merge of any repository but the platform and the owner app, the website's included, answers not recorded,
    with no member and no batch, and writes nothing: no file under the root changes or appears, the batch a platform
    change waits in included. The owner app's name is compared byte for byte, so its near misses (empty, another
    letter case, white space around it, a .git suffix, a trailing NUL, a look-alike letter, its bytes, None) are
    other repositories too."""
    kb, root, repo = board
    if waiting:
        conn = release_ledger.connect()
        try:
            release_ledger.record_merge(
                conn, merge_commit="1" * 40, pr_url=f"https://github.com/{REPO}/pull/40", reviewed_base="2" * 40,
                reviewed_head="3" * 40, reviewed_tree="4" * 40, tier=0, card_id="t_earlier", on_main=True)
        finally:
            conn.close()
    files = {path: path.read_bytes() for path in root.rglob("*") if path.is_file()}

    answer = release_intake.record_merged_change(
        repository=repository, number=7, merge_commit="5" * 40, reviewed_base="6" * 40, reviewed_head="7" * 40,
        reviewed_tree="8" * 40, tier=1, card_id="t_app", title="build app", board="default")

    assert answer == {"recorded": False, "member": None, "batch": None}
    assert {path: path.read_bytes() for path in root.rglob("*") if path.is_file()} == files
    assert len(_store(root)) == int(waiting)


def test_a_platform_merge_is_recorded_as_before_beside_an_owner_app_merge_under_a_worker_env(merged, monkeypatch):
    """The dispatcher's worker environment for proj-a (HERMES_KANBAN_DB, HERMES_KANBAN_BOARD and
    HERMES_KANBAN_TASK pinned to proj-a, HERMES_HOME a profile home under the root) ticks the board other, where
    pull request 41 of the platform merged, then the root board, where pull request 44 of the owner app merged
    after it. Both merges reach the root store and answer recorded, in the one waiting decision: the platform merge
    is recorded as before and, as the batch's one platform change, it is the NEW a release run takes; the owner
    app merge follows it as the owner app part's change. Both rows end merged. The release store is counted
    straight from its one file at the root."""
    kb, root, repo, gh = merged
    kb.create_board("proj-a")
    kb.create_board("other")
    own_db = root / "kanban" / "boards" / "proj-a" / "kanban.db"
    other_db = root / "kanban" / "boards" / "other" / "kanban.db"
    root_db = root / "kanban.db"
    profile_home = root / "profiles" / IMPLEMENTER
    profile_home.mkdir(parents=True)
    _write_config(profile_home, enabled=True)
    base = _git(repo, "rev-parse", "main")
    tid, head = _approved(kb, repo, "beta", board="other")
    _published(kb, repo, gh, tid, head, board="other")
    _raw(other_db, "UPDATE tasks SET risk_tier = 1 WHERE id = ?", tid)
    app, app_head = _approved(kb, repo, "app")
    _published_as(root_db, gh, app, app_head, 44, ELSEWHERE)
    _raw(root_db, "INSERT INTO task_events (task_id, kind, payload, created_at) VALUES (?, 'delivery_bound', ?, 0)",
         app, json.dumps({"source_task_id": app, "head": app_head, "base_commit": base}))
    _raw(root_db, "UPDATE kanban_deliveries SET pull_request_state = 'auto_merge_armed' WHERE source_head = ?",
         app_head)  # armed directly: this world's checks table names only the platform's required check
    _dispatch(kb, other_db, "other")
    _done(other_db)
    _reviews(gh, *_lenses(kb, head, db=other_db))
    _dispatch(kb, other_db, "other")
    gh["merges"].update({41: _merge(repo, head), 44: _merge(repo, app_head)})
    conn = kb.connect(board="proj-a")
    try:
        claimed = kb.claim_task(conn, kb.create_task(conn, title="plain work", assignee=IMPLEMENTER))
        workspace = kb.resolve_workspace(claimed, board="proj-a")
        kb.set_workspace_path(conn, claimed.id, str(workspace))
        env = _spawned_worker_env(kb, claimed, workspace, "proj-a", monkeypatch)
    finally:
        conn.close()
    assert (env["HERMES_KANBAN_TASK"], env["HERMES_KANBAN_DB"], env["HERMES_KANBAN_BOARD"], env["HERMES_HOME"]) == (
        claimed.id, str(own_db), "proj-a", str(profile_home))
    assert (_state(kb, head, other_db), _state(kb, app_head, root_db)) == ("auto_merge_armed", "auto_merge_armed")

    _become(env, monkeypatch)
    for db, board_name in ((other_db, "other"), (root_db, kb.DEFAULT_BOARD)):
        _dispatch(kb, db, board_name)

    tree = _git(repo, "rev-parse", f"{head}^{{tree}}")
    app_tree = _git(repo, "rev-parse", f"{app_head}^{{tree}}")
    assert [(m["merge_commit"], m["pr_url"], m["reviewed_base"], m["reviewed_head"], m["reviewed_tree"], m["tier"],
             m["tier_recorded"], m["card_id"], m["title"], m["board"], m["state"]) for m in _store(root)] == [
        (gh["merges"][41], f"https://github.com/{REPO}/pull/41", base, head, tree, 1, 1, tid, "build beta", "other",
         "open"),
        (gh["merges"][44], f"https://github.com/{ELSEWHERE}/pull/44", base, app_head, app_tree, 2, 0, app,
         "build app", kb.DEFAULT_BOARD, "open")]
    assert _store(root, "SELECT version FROM release_batches") == [{"version": 2}]
    assert [[m["merge_commit"] for m in part] for part in release_ledger._parts(_store(root))] == [
        [gh["merges"][41]], [gh["merges"][44]]]
    assert [(p["repository"], p["merge_commit"], p["recorded"]) for db, card in ((other_db, tid), (root_db, app))
            for kind, p in _events(kb, card, db) if kind == "delivery_merged"] == [
        (REPO, gh["merges"][41], True), (ELSEWHERE, gh["merges"][44], True)]
    assert [path for path in root.rglob("*") if "release" in path.name] == [root / "kanban" / "release_ledger.db"]
    assert (_state(kb, head, other_db), _state(kb, app_head, root_db)) == ("merged", "merged")


def test_a_website_merge_ends_merged_and_an_old_website_record_stays_as_it_is(merged):
    """The website is in the owner's delivery list, and the website record of the previous version, with the one
    merge it kept, is on disk. A merged website change ends merged with one delivery_merged event that says not
    recorded, and the same merge seen again, its row's merged state lost, says so too. The old file stays the same
    byte for byte, and the release record beside it opens and takes the next platform merge as its only member."""
    kb, root, repo, gh = merged
    db, old = kb.kanban_db_path(), root / "kanban" / "release_website_ledger.db"
    old.parent.mkdir(parents=True, exist_ok=True)
    raw = sqlite3.connect(old)
    raw.executescript("""
        CREATE TABLE website_merges (
            merge_commit TEXT NOT NULL PRIMARY KEY CHECK (length(merge_commit) = 40),
            position INTEGER NOT NULL UNIQUE CHECK (position > 0),
            state TEXT NOT NULL CHECK (state IN ('waiting', 'superseded')),
            pull_request INTEGER NOT NULL CHECK (pull_request BETWEEN 1 AND 1000000000),
            reviewed_base TEXT NOT NULL CHECK (length(reviewed_base) = 40),
            reviewed_head TEXT NOT NULL CHECK (length(reviewed_head) = 40),
            reviewed_tree TEXT NOT NULL CHECK (length(reviewed_tree) = 40),
            delivery_approval_ref TEXT, review_ref TEXT,
            base_branch TEXT NOT NULL CHECK (base_branch = 'main'));
        CREATE UNIQUE INDEX website_one_waiting ON website_merges (state) WHERE state = 'waiting';
        CREATE TABLE website_log (
            position INTEGER PRIMARY KEY, merge_commit TEXT NOT NULL UNIQUE REFERENCES website_merges (merge_commit),
            operation TEXT NOT NULL UNIQUE, state TEXT NOT NULL CHECK (state IN ('recorded', 'verified')),
            entry TEXT NOT NULL);
        CREATE UNIQUE INDEX website_one_open ON website_log (state) WHERE state = 'recorded';
    """)  # as the previous version created them
    raw.execute("INSERT INTO website_merges VALUES (?, 1, 'waiting', 43, ?, ?, ?, NULL, NULL, 'main')",
                ("9" * 40, "a" * 40, "b" * 40, "c" * 40))
    raw.commit()
    raw.close()
    written = old.read_bytes()
    listed = kanban_delivery_owner_policy.record_confirmed_entry(
        WEBSITE, ["quality"], kanban_delivery_owner_policy.entry_digest(WEBSITE, ["quality"]))
    assert listed.allowed, listed
    base = _git(repo, "rev-parse", "main")
    site, head = _approved(kb, repo, "site")
    _published_as(db, gh, site, head, 44, WEBSITE)
    gh["head"] = head  # the table's own pull request 41, which this test does not use
    _raw(db, "INSERT INTO task_events (task_id, kind, payload, created_at) VALUES (?, 'delivery_bound', ?, 0)",
         site, json.dumps({"source_task_id": site, "head": head, "base_commit": base}))
    arm = "UPDATE kanban_deliveries SET pull_request_state = 'auto_merge_armed' WHERE source_head = ?"
    _raw(db, arm, head)
    gh["merges"][44] = merge = _merge(repo, head)

    _tick(kb)
    _tick(kb)

    assert _state(kb, head) == "merged"
    assert [(p["repository"], p["merge_commit"], p["recorded"]) for kind, p in _events(kb, site)
            if kind == "delivery_merged"] == [(WEBSITE, merge, False)]
    _raw(db, arm, head)

    _tick(kb)

    assert _state(kb, head) == "merged"
    assert [p["recorded"] for kind, p in _events(kb, site) if kind == "delivery_merged"] == [False, False]
    assert _store(root) == []
    answer = release_intake.record_merged_change(
        repository=REPO, number=7, merge_commit="5" * 40, reviewed_base="6" * 40, reviewed_head="7" * 40,
        reviewed_tree="8" * 40, tier=1, card_id="t_next", title="build next", board="default")
    assert (answer["recorded"], [m["merge_commit"] for m in _store(root)]) == (True, ["5" * 40])
    assert old.read_bytes() == written


_READ = ("GET", f"/repos/{REPO}/pulls/41")  # one read of pull request 41


def _replacing(merged, state, during):
    """The reviewer's reproduction through the dispatcher: pull request 41 of H left ``state`` (armed or unknown)
    and its linked continuation published as 42, so the next pass closes 41. GitHub merges H while that close is
    outstanding and ``during(merge)`` returns the close's answer; None cuts the pass off inside the close."""
    kb, root, repo, gh = merged
    db = kb.kanban_db_path()
    tid, head = _ready(merged)
    base = _git(repo, "rev-parse", "main")
    _tick(kb)
    _done(db)
    _reviews(gh, *_lenses(kb, head))
    gh["arm"] = "timeout" if state == "auto_merge_unknown" else gh["arm"]
    _tick(kb)
    assert _state(kb, head) == state
    rework, continued = _approved(kb, repo, "rework")
    _continues(db, rework, head, tid)
    _published_as(db, gh, rework, continued, 42)
    merge = _merge(repo, head)

    def outstanding():
        gh["merges"][41] = merge
        gh["close"] = during(merge)
        if gh["close"] is None:
            raise RuntimeError("the pass is cut off inside the close")

    gh["hooks"]["PATCH"] = outstanding
    return tid, head, base, merge


def _held(kb):
    """Pull request 41's row, read from its file: its state and whether an action claims it."""
    return [(row["pull_request_state"], row["claimed"]) for row in _raw(
        kb.kanban_db_path(), "SELECT pull_request_state, publish_lease IS NOT NULL AS claimed FROM kanban_deliveries "
        "WHERE pull_request_number = 41")]


@pytest.mark.parametrize("close, after", [((200, {"number": 41, "state": "closed"}), "replaced"),
                                          ((403, None), "merged"), (None, None)],
                         ids=["closed", "refused_403", "interrupted"])
@pytest.mark.parametrize("state", ["auto_merge_armed", "auto_merge_unknown"])
def test_a_merge_seen_while_the_close_is_in_flight_is_read_on_a_later_pass(merged, state, close, after):
    """Owner rule 1: a pass run while the close of 41 is in flight neither reads 41 nor records its merge; a later
    pass reads it once the close leaves it armed or unknown."""
    kb, root, repo, gh = merged
    seen = []

    def during(merge):
        calls = len(gh["calls"])
        _tick(kb)
        seen.append((_store(root), gh["calls"][calls:].count(_READ), _held(kb)))
        return close

    tid, head, base, merge = _replacing(merged, state, during)
    _tick(kb)
    calls = len(gh["calls"])
    _tick(kb)

    assert seen == [([], 0, [(state, 1)])]
    assert (_held(kb), [m["merge_commit"] for m in _store(root)], gh["calls"][calls:].count(_READ)) == (
        [(after or state, int(after is None))], [merge] * (after == "merged"), int(after == "merged"))


@pytest.mark.parametrize("close, outcomes, after", [
    ((200, {"number": 41, "state": "closed"}), ["close_pending", "replaced"], "replaced"),
    ((403, None), ["close_pending", "close_refused", "merged"], "merged"),
    (None, ["close_pending"], None),
    ("not_sent", ["merged"], "merged")], ids=["closed", "refused_403", "interrupted", "merged_before_the_close"])
@pytest.mark.parametrize("state", ["auto_merge_armed", "auto_merge_unknown"])
def test_merged_is_final_never_overwritten_closed_or_read_again(merged, state, close, outcomes, after):
    """Owner rule 2: merged is final. No close answer overwrites it; a merged row holds no claim, is never closed
    as replaced and is not read again."""
    kb, root, repo, gh = merged

    def during(merge):
        _tick(kb)
        return close

    tid, head, base, merge = _replacing(merged, state, during)
    if close == "not_sent":
        gh["merges"][41] = merge  # merged before the pass that owes its close
    _tick(kb)
    _tick(kb)
    calls = len(gh["calls"])
    _tick(kb)

    assert [call for call in gh["calls"][calls:] if call[1].startswith(f"/repos/{REPO}/pulls/41")] == []
    assert [kind[9:] for kind, _ in _events(kb, tid) if kind[9:] in (
        "close_pending", "replaced", "close_refused", "merged")] == outcomes
    assert (_held(kb), [m["merge_commit"] for m in _store(root)]) == (
        [(after or state, int(after is None))], [merge] * (after == "merged"))


@pytest.mark.parametrize("fails", [False, True], ids=["recorded", "intake_fails_once"])
@pytest.mark.parametrize("state", ["auto_merge_armed", "auto_merge_unknown"])
def test_a_close_answered_with_the_merge_records_it_and_ends_merged(merged, state, fails):
    """Owner rule 3: a close answered with 41 merged into main records the merge with the merge pass's values and
    ends merged, not replaced; an intake failure leaves 41 to the next merge pass, which records it once."""
    kb, root, repo, gh = merged
    store = root / "kanban" / "release_ledger.db"
    tid, head, base, merge = _replacing(merged, state, lambda merge: (200, {
        "number": 41, "state": "closed", "merged": True, "base": {"ref": "main"}, "merge_commit_sha": merge}))
    if fails:
        store.mkdir(parents=True)
    _tick(kb)

    assert (_held(kb), len(_store(root))) == (([(state, 0)], 0) if fails else ([("merged", 0)], 1))
    if fails:
        store.rmdir()
        _tick(kb)
    calls = len(gh["calls"])
    _tick(kb)

    tree = _git(repo, "rev-parse", f"{head}^{{tree}}")
    assert [(m["merge_commit"], m["pr_url"], m["reviewed_base"], m["reviewed_head"], m["reviewed_tree"], m["tier"],
             m["card_id"], m["title"], m["board"]) for m in _store(root)] == [
        (merge, f"https://github.com/{REPO}/pull/41", base, head, tree, 2, tid, "build feature", "default")]
    assert [kind for kind, _ in _events(kb, tid) if kind in ("delivery_replaced", "delivery_merged")] == [
        "delivery_merged"]
    assert (_held(kb), gh["calls"][calls:].count(_READ)) == ([("merged", 0)], 0)
