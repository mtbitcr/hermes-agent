"""Card "Take the batch members in the order of the merge chain", within the owner decision of
2026-12-09: a release takes the changes of a batch's platform part in the order of main's
first-parent chain from PREV (member-order facts, point 5), and refuses, before anything is
written, a release with a platform change whose merge is not on the chain from PREV to NEW, naming
its pull request (point 6), or whose platform change last on that chain is not the change recorded
last, naming both: release_ledger.begin_release, which stays as it is (point 7), begins a release
only from the change recorded last. The owner app part stays as it is: it reads no chain, and
APP_NEW is the merge of its change recorded last. Two strict xfail tests record that limit.

Each test runs the registered ``hermes release run`` or ``prepare`` under a temporary root home, on
the release record of that home, as test_release_owner_app_run does. The platform host answers the
first-parent chain from a history of its own, as ``git rev-list --first-parent NEW ^PREV`` does:
newest first, and a merge reached only through a second parent is not on it. No test runs git,
docker or a command on a server."""

from __future__ import annotations

import contextlib
import hashlib
from dataclasses import dataclass, field

import pytest

from hermes_cli import release_cmd
from hermes_cli import release_ledger as ledger
from hermes_cli.release_guards import GUARDS
from tests.hermes_cli.test_release_owner_app_run import (  # noqa: F401  (fixtures of the run)
    APP_FEATURE, APP_MOVES, APP_NEW, APP_PR, APP_PREV, APP_STEPS, APP_TREE, NOTHING_WRITTEN, PLATFORM_PR,
    App, PlatformHost, _batch, _default_sigint, _versions, delivered, journeys, root, sent, waits,
)
from tests.hermes_cli.test_release_run import FEATURE, NEW, PREV, TREE, _run, _sentinel


def _commit(label: str) -> str:
    return hashlib.sha1(label.encode()).hexdigest()


# OTHER merged on PREV first and NEW on top of it, as 636 and then 633 did (member-order facts,
# point 1); MIDDLE, where a history names it, merged between them. STRAY reaches main only as the
# second parent of NEW. APP_EARLY merged before APP_NEW in the owner app's repository.
OTHER, MIDDLE = _commit("platform merged first"), _commit("platform merged second of three")
STRAY, APP_EARLY = _commit("platform reached by a second parent only"), _commit("owner app merged first")
NAMES = {
    PREV: "PREV", NEW: "NEW", OTHER: "OTHER", MIDDLE: "MIDDLE", STRAY: "STRAY",
    APP_PREV: "APP_PREV", APP_NEW: "APP_NEW", APP_EARLY: "APP_EARLY",
}
# Each history maps a merge to its parents, the first parent first.
ONE = {NEW: (PREV, FEATURE)}
CHAIN = {OTHER: (PREV, FEATURE), NEW: (OTHER, FEATURE)}
THREE = {OTHER: (PREV, FEATURE), MIDDLE: (OTHER, FEATURE), NEW: (MIDDLE, FEATURE)}
SECOND_PARENT = {STRAY: (PREV, FEATURE), NEW: (PREV, STRAY)}
BOTH = {OTHER: (PREV, FEATURE), STRAY: (PREV, FEATURE), NEW: (OTHER, STRAY)}
APP_ONE = {APP_NEW: (APP_PREV, APP_FEATURE)}
APP_CHAIN = {APP_EARLY: (APP_PREV, APP_FEATURE), APP_NEW: (APP_EARLY, APP_FEATURE)}
OFF = "Refused: {} (merge {}) is not on the first-parent chain from PREV {} to NEW {}."
NOT_LAST = (
    "Refused: {} (merge {}) is last on the first-parent chain from PREV {}, but {} (merge {}) was"
    " recorded last; a release can begin only from the change recorded last, so the batch waits for"
    " a repair by hand."
)
UNREAD = "a change whose pull request cannot be read"
G3_PASSED = "G3 passed: " + next(rule for guard, rule, _check in GUARDS if guard == "G3")
# The limit the owner decision of 2026-12-09 sets on member-order facts, points 5 and 10 a and b:
# the strict xfail tests hold the release of the chain's NEW and APP_NEW, which it does not make.
LIMIT = (
    "owner decision of 2026-12-09: a release begins only from the change recorded last, and the"
    " owner app part keeps its recorded order"
)


def _name(commit: str) -> str:
    return NAMES.get(commit, commit)


def _chain(history: dict, prev: str, new: str) -> list[str]:
    """``git rev-list --first-parent NEW ^PREV`` over ``history``, whose root is PREV."""
    chain = []
    while new != prev and new in history:
        chain.append(new)
        new = history[new][0]
    return chain


def _reaches(history: dict, ancestor: str, descendant: str) -> bool:
    """``git merge-base --is-ancestor`` over ``history``: through any parent, a commit its own."""
    return ancestor == descendant or any(_reaches(history, ancestor, up) for up in history.get(descendant, ()))


@dataclass
class ChainHost(PlatformHost):
    """PlatformHost whose ``history`` answers the first-parent chain, each read noted, and the
    ancestry. ``chain`` replaces the chain's answer, and an exception there is raised. ``rows``
    keeps the release record as it was before the command, and ``scripts`` each job script asked."""

    history: dict = field(default_factory=lambda: dict(ONE))
    chain: object = None
    rows: dict = field(default_factory=dict)
    scripts: list = field(default_factory=list)

    def first_parent_chain(self, prev, new):
        self.note(f"chain {_name(prev)}..{_name(new)}")
        if isinstance(self.chain, BaseException):
            raise self.chain
        return _chain(self.history, prev, new) if self.chain is None else self.chain

    def is_ancestor(self, ancestor, descendant):
        return _reaches(self.history, ancestor, descendant)


@dataclass(eq=False)
class ChainApp(App):
    """App whose owner app reader would answer the first-parent chain from ``history``, each read
    noted as a "chain" call; ``chain`` replaces the answer, and an exception there is raised. The
    owner app part reads none (owner decision of 2026-12-09)."""

    history: dict = field(default_factory=lambda: dict(APP_ONE))
    chain: object = None

    def first_parent_chain(self, prev, new):
        self._called(f"chain {_name(prev)}..{_name(new)}")
        if isinstance(self.chain, BaseException):
            raise self.chain
        return _chain(self.history, prev, new) if self.chain is None else self.chain


def _accepted(*changes: tuple[str, str]) -> int:
    """Record each change, (merge commit, pull request URL), in this order, an owner app change
    against the owner app's review and a platform change against the platform's, and accept the
    batch they joined."""
    with contextlib.closing(ledger.connect()) as conn:
        for commit, pr_url in changes:
            if pr_url.startswith(APP_PR.format("")):
                base, head, tree = APP_PREV, APP_FEATURE, APP_TREE
            else:
                base, head, tree = PREV, FEATURE, TREE
            batch = ledger.record_merge(
                conn, merge_commit=commit, pr_url=pr_url, reviewed_base=base, reviewed_head=head,
                reviewed_tree=tree, tier=1, card_id=f"t_{commit[:8]}", on_main=True,
            )["batch"]
        return ledger.decide_release(
            conn, batch["batch_id"], decision="accepted", shown_digest=batch["digest"],
            expected_version=batch["version"], decision_ref="decisions-page:release",
        )["batch_id"]


def _rows() -> dict:
    """Every row of every table of the release record."""
    with contextlib.closing(ledger.connect()) as conn:
        tables = [row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")]
        return {table: [tuple(row) for row in conn.execute(f'SELECT * FROM "{table}"')] for table in tables}


def _runner_inputs(monkeypatch: pytest.MonkeyPatch) -> list[tuple]:
    """The pins and merges each call of the platform runner is given, as (NEW, [merge commits])."""
    given, real = [], release_cmd.run_release

    def runner(host, pins, tier, merges, **moved):
        given.append((pins.new, [merge.commit for merge in merges]))
        return real(host, pins, tier, merges, **moved)

    monkeypatch.setattr(release_cmd, "run_release", runner)
    return given


def _release(monkeypatch, root, *changes, host=None, command="run", **app):
    """Accept a batch of ``changes`` and run ``hermes release run``, or ``prepare``, on it, the owner
    app stubbed by ChainApp: the batch, the exit code, the host, the owner app stub and the platform
    runner's inputs. The host keeps the record's rows before the command and each job script."""
    batch_id = _accepted(*changes)
    host = host or ChainHost()
    stub = ChainApp(root.parent, host.note, **app).install(monkeypatch)
    given, real = _runner_inputs(monkeypatch), release_cmd._job_script

    def job_script(*args):
        host.scripts.append(args)
        return real(*args)

    monkeypatch.setattr(release_cmd, "_job_script", job_script)
    host.rows = _rows()
    if command == "run":
        return batch_id, _run(monkeypatch, host), host, stub, given
    for adapter in ("LiveHostReader", "ReleaseHostActions"):
        monkeypatch.setattr(release_cmd, adapter, lambda **settings: host)
    return batch_id, release_cmd.prepare(), host, stub, given


def _app_runner_inputs(app: App) -> tuple:
    """The owner app pins and merge commits the owner app runner was given, and its reader."""
    (_part, reader, pins, merges), _kwargs = app.calls["runner"][0]
    return pins, [merge.commit for merge in merges], reader


def _nothing_moved(batch_id: int, host: ChainHost, app: App) -> None:
    """The record is as it was, the batch still accepted and unbegun, and nothing was read or taken
    but the platform chain: no fetch, pin, job script, stop or pause, and no owner app step."""
    assert _rows() == host.rows
    batch = _batch(batch_id)
    assert (batch["state"], batch.get("prev"), batch.get("new")) == ("accepted", None, None)
    assert (batch.get("app_prev"), batch.get("app_new")) == (None, None)
    assert [entry for entry in host.journal if not entry.startswith("chain ")] == []
    assert (app.readers, app.calls) == ([], {})
    assert (host.fetched, host.scripts, host.stops, _sentinel()) == ([], [], 0, None)


def _stored(monkeypatch: pytest.MonkeyPatch, commit: str, name: str, value: object) -> None:
    """The record as release_cmd reads it, ``name`` of the change merged as ``commit`` set to
    ``value``, or missing for None: a value the ledger would not take, or a change dict stored
    before card 9 without a pull request."""
    real = release_cmd._record

    def record():
        batches, live, finished = real()
        for batch in batches:
            for member in batch["members"]:
                if member["merge_commit"] == commit:
                    if value is None:
                        del member[name]
                    else:
                        member[name] = value
        return batches, live, finished

    monkeypatch.setattr(release_cmd, "_record", record)


# --- member-order facts, point 10 a, within the owner decision of 2026-12-09 ----------------------


@pytest.mark.parametrize("command", ["prepare", "run"])
@pytest.mark.parametrize("mixed", [False, True], ids=["platform-only", "mixed"])
def test_a_two_platform_changes_recorded_against_their_merge_order_refuse_before_the_begin(
    root, monkeypatch, capsys, sent, delivered, journeys, command, mixed
):
    """NEW merged on top of OTHER but was recorded first, as 633 was before 636 (member-order facts,
    point 1). The release could begin only from OTHER, recorded last: it refuses, naming both, and
    the batch waits for a repair by hand (owner decision of 2026-12-09)."""
    changes = [(NEW, PLATFORM_PR.format(633)), (OTHER, PLATFORM_PR.format(636))]
    if mixed:
        changes.insert(1, (APP_NEW, APP_PR.format(52)))
    versions = _versions(monkeypatch)
    batch_id, code, host, app, given = _release(
        monkeypatch, root, *changes, host=ChainHost(history=dict(CHAIN)), command=command,
    )

    assert code == 1
    assert capsys.readouterr().out.splitlines() == [
        NOT_LAST.format("pull request 633", NEW, PREV, "pull request 636", OTHER), NOTHING_WRITTEN,
    ]
    assert host.journal == ["chain PREV..OTHER", "chain PREV..NEW"]
    assert versions == [] and given == []  # begin_release is never asked
    _nothing_moved(batch_id, host, app)
    assert sent == [] and delivered == [] and journeys == []


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=LIMIT)
def test_a_the_run_releases_new_the_later_merge_on_the_chain(root, monkeypatch):
    versions = _versions(monkeypatch)
    batch_id, code, host, _app, given = _release(
        monkeypatch, root, (NEW, PLATFORM_PR.format(633)), (OTHER, PLATFORM_PR.format(636)),
        host=ChainHost(history=dict(CHAIN)),
    )

    assert versions == [{"prev": PREV, "new": NEW}]
    assert code == 0
    assert host.fetched == [NEW] and given == [(NEW, [OTHER, NEW])]
    assert [(result.guard, result.ok) for result in host.results[0].guards] == [(g, True) for g, _r, _c in GUARDS]
    assert (_batch(batch_id)["state"], _batch(batch_id)["new"]) == ("released", NEW)


@pytest.mark.parametrize("command", ["prepare", "run"])
def test_a2_a_batch_recorded_b_a_c_releases_new_c_with_its_changes_in_chain_order(
    root, monkeypatch, capsys, command
):
    """Recorded B, A, C on the chain A, B, C: C is last on the chain and in the record, so the
    release takes NEW = C and the changes in the order A, B, C, and G3 passes."""
    versions = _versions(monkeypatch)
    batch_id, code, host, _app, given = _release(
        monkeypatch, root, (MIDDLE, PLATFORM_PR.format(2)), (OTHER, PLATFORM_PR.format(1)),
        (NEW, PLATFORM_PR.format(3)), host=ChainHost(history=dict(THREE)), command=command,
    )

    assert code == 0
    assert host.journal[0] == "chain PREV..NEW"  # the order's one read, before anything else
    if command == "prepare":
        out = capsys.readouterr().out
        assert f"Batch {batch_id}: PREV {PREV}, NEW {NEW}" in out
        assert G3_PASSED in out and f"All {len(GUARDS)} release guards passed." in out
        assert versions == [] and _batch(batch_id)["state"] == "accepted"
    else:
        assert versions == [{"prev": PREV, "new": NEW}]
        assert host.fetched == [NEW] and given == [(NEW, [OTHER, MIDDLE, NEW])]
        assert [(result.guard, result.ok) for result in host.results[0].guards] == [(g, True) for g, _r, _c in GUARDS]
        assert (_batch(batch_id)["state"], _batch(batch_id)["new"]) == ("released", NEW)


# --- member-order facts, point 10 b: the owner app part as it is (owner decision of 2026-12-09) ---


@pytest.mark.parametrize("platform", [False, True], ids=["owner-app-only", "mixed"])
def test_b_an_owner_app_part_of_two_changes_reads_no_chain_and_its_app_new_is_the_change_recorded_last(
    root, monkeypatch, platform
):
    """Before its begin the owner app part reads no chain, here a read that would raise, so its
    APP_NEW can only be the merge of its change recorded last, its changes in recorded order."""
    changes = [(APP_EARLY, APP_PR.format(636)), (APP_NEW, APP_PR.format(633))]
    if platform:
        changes.insert(1, (NEW, PLATFORM_PR.format(637)))
    versions = _versions(monkeypatch)
    batch_id, code, host, app, _given = _release(
        monkeypatch, root, *changes, history=dict(APP_CHAIN), chain=RuntimeError("an owner app chain read"),
    )

    assert code == 0
    assert not [name for name in app.calls if name.startswith("chain ")]
    assert not [entry for entry in host.journal if entry.startswith("app chain ")]
    assert versions == [{"prev": PREV, "new": NEW if platform else PREV, "app_prev": APP_PREV, "app_new": APP_NEW}]
    pins, merges, _reader = _app_runner_inputs(app)
    assert (pins.prev, pins.new, merges) == (APP_PREV, APP_NEW, [APP_EARLY, APP_NEW])
    assert (_batch(batch_id)["state"], _batch(batch_id)["app_new"]) == ("released", APP_NEW)


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=LIMIT)
@pytest.mark.parametrize("platform", [False, True], ids=["owner-app-only", "mixed"])
def test_b_the_run_releases_app_new_the_later_merge_on_the_chain(root, monkeypatch, platform):
    # APP_NEW merged on top of APP_EARLY but was recorded first; with a platform change between.
    changes = [(APP_NEW, APP_PR.format(633)), (APP_EARLY, APP_PR.format(636))]
    if platform:
        changes.insert(1, (NEW, PLATFORM_PR.format(637)))
    versions = _versions(monkeypatch)
    batch_id, code, host, app, _given = _release(monkeypatch, root, *changes, history=dict(APP_CHAIN))

    assert versions == [{"prev": PREV, "new": NEW if platform else PREV, "app_prev": APP_PREV, "app_new": APP_NEW}]
    assert code == 0
    assert [args for args, _kwargs in app.calls["fetch"]] == [(APP_NEW,)]
    pins, merges, _reader = _app_runner_inputs(app)
    assert (pins.prev, pins.new, merges) == (APP_PREV, APP_NEW, [APP_EARLY, APP_NEW])
    assert (_batch(batch_id)["state"], _batch(batch_id)["app_new"]) == ("released", APP_NEW)


# --- member-order facts, point 10 c ---------------------------------------------------------------

OFF_CHAIN = {
    # The platform change of 41 reaches main only as NEW's second parent.
    "second parent": (
        [(STRAY, PLATFORM_PR.format(41)), (NEW, PLATFORM_PR.format(42))], SECOND_PARENT,
        [OFF.format("pull request 41", STRAY, PREV, NEW)],
    ),
    # A mixed batch: nothing moves for its owner app part either.
    "mixed": (
        [(STRAY, PLATFORM_PR.format(41)), (APP_NEW, APP_PR.format(52)), (NEW, PLATFORM_PR.format(42))],
        SECOND_PARENT, [OFF.format("pull request 41", STRAY, PREV, NEW)],
    ),
    # 41 is off the chain, and 633, last on it, was recorded before 636: the off-chain refusal
    # comes first (owner decision of 2026-12-09).
    "both refusals": (
        [(STRAY, PLATFORM_PR.format(41)), (NEW, PLATFORM_PR.format(633)), (OTHER, PLATFORM_PR.format(636))],
        BOTH, [
            OFF.format("pull request 41", STRAY, PREV, NEW),
            NOT_LAST.format("pull request 633", NEW, PREV, "pull request 636", OTHER),
        ],
    ),
}


@pytest.mark.parametrize("command", ["prepare", "run"])
@pytest.mark.parametrize("case", list(OFF_CHAIN))
def test_c_a_change_off_the_chain_refuses_the_release_naming_its_pull_request_and_nothing_moves(
    root, monkeypatch, capsys, sent, delivered, journeys, case, command
):
    changes, history, lines = OFF_CHAIN[case]
    versions = _versions(monkeypatch)
    batch_id, code, host, app, given = _release(
        monkeypatch, root, *changes, host=ChainHost(history=dict(history)), command=command,
    )

    assert code == 1
    assert capsys.readouterr().out.splitlines() == [*lines, NOTHING_WRITTEN]
    assert versions == [] and given == []
    _nothing_moved(batch_id, host, app)
    assert sent == [] and delivered == [] and journeys == []


# --- member-order facts, point 10 d ---------------------------------------------------------------


@pytest.mark.parametrize("kind", ["platform", "owner app"])
def test_d_a_batch_recorded_in_chain_order_keeps_todays_new_guard_results_and_readbacks(root, monkeypatch, kind):
    versions = _versions(monkeypatch)
    if kind == "platform":
        batch_id, code, host, _app, given = _release(
            monkeypatch, root, (OTHER, PLATFORM_PR.format(636)), (NEW, PLATFORM_PR.format(633)),
            host=ChainHost(history=dict(CHAIN)),
        )
        # The order is read before anything is written: the one chain G3 reads, from PREV to NEW.
        assert host.journal[:3] == ["chain PREV..NEW", "G12", "begin"]
        assert versions == [{"prev": PREV, "new": NEW}] and given == [(NEW, [OTHER, NEW])]
        result = host.results[0]
        assert result.outcome == "released"
        assert [(guard.guard, guard.ok) for guard in result.guards] == [(g, True) for g, _r, _c in GUARDS]
        assert [(readback.expected, readback.ok) for readback in result.readbacks] == [(NEW, True), (NEW, True)]
    else:
        batch_id, code, host, app, _given = _release(
            monkeypatch, root, (APP_EARLY, APP_PR.format(636)), (APP_NEW, APP_PR.format(633)),
            history=dict(APP_CHAIN),
        )
        # Today's steps of an owner app part, no chain read among them.
        assert host.journal == [
            "app label", "begin", *APP_STEPS[:4], *APP_MOVES, "app cleanup", "outcome released",
        ]
        assert versions == [{"prev": PREV, "new": PREV, "app_prev": APP_PREV, "app_new": APP_NEW}]
        pins, merges, _reader = _app_runner_inputs(app)
        assert (pins.prev, pins.new, merges) == (APP_PREV, APP_NEW, [APP_EARLY, APP_NEW])
    assert code == 0
    assert _batch(batch_id)["state"] == "released"


# --- the new read: the platform part's first-parent chain ----------------------------------------


def test_a_part_of_one_change_reads_no_chain_before_its_release_begins(root, monkeypatch):
    """A part's only merge is its NEW, the head of its chain: no read is needed, and the stand-in
    hosts of the job script and unit tests, which answer no chain, run as before."""
    versions = _versions(monkeypatch)
    _batch_id, code, host, app, _given = _release(
        monkeypatch, root, (NEW, PLATFORM_PR.format(1)), (APP_NEW, APP_PR.format(2)),
    )

    assert code == 0
    assert not [entry for entry in host.journal[: host.journal.index("begin")] if "chain" in entry]
    assert not [name for name in app.calls if name.startswith("chain ")]
    assert versions == [{"prev": PREV, "new": NEW, "app_prev": APP_PREV, "app_new": APP_NEW}]


@pytest.mark.parametrize("error", [
    RuntimeError("git -C /srv/hermes/checkout rev-list failed"), ValueError("no commit: /root/.ssh/key"),
])
def test_a_chain_read_that_raises_refuses_by_its_type_only_before_anything_is_written(
    root, monkeypatch, capsys, error
):
    batch_id, code, host, app, _given = _release(
        monkeypatch, root, (NEW, PLATFORM_PR.format(633)), (OTHER, PLATFORM_PR.format(636)),
        host=ChainHost(history=dict(CHAIN), chain=error),
    )

    assert code == 1
    out = capsys.readouterr().out
    assert out.splitlines() == [
        f"Refused: the first-parent chain from PREV {PREV} to {OTHER} could not be read ({type(error).__name__}).",
        NOTHING_WRITTEN,
    ]
    assert "/srv/" not in out and "/root/" not in out
    _nothing_moved(batch_id, host, app)


@pytest.mark.parametrize(
    "answer", [[], (), ["\x00" + NEW[1:], "é" * 40], True, None.__class__],
    ids=["empty list", "empty tuple", "NUL and multibyte", "no list", "a type"],
)
def test_an_empty_or_unusable_chain_refuses_before_anything_is_written(root, monkeypatch, capsys, answer):
    batch_id, code, host, app, _given = _release(
        monkeypatch, root, (NEW, PLATFORM_PR.format(633)), (OTHER, PLATFORM_PR.format(636)),
        host=ChainHost(history=dict(CHAIN), chain=answer),
    )

    assert code == 1
    lines = capsys.readouterr().out.splitlines()
    assert lines[-1] == NOTHING_WRITTEN and all(line.startswith("Refused: ") for line in lines[:-1])
    assert not [line for line in lines if "\x00" in line or "é" in line]  # the chain's text is never shown
    if isinstance(answer, (list, tuple)):  # a chain of no change of the batch: each change is named
        assert {line.partition(" (merge")[0] for line in lines[:-1]} == {
            "Refused: pull request 633", "Refused: pull request 636",
        }
    else:
        assert lines[:-1] == [
            f"Refused: the first-parent chain from PREV {PREV} to {OTHER} could not be read (TypeError)."
        ]
    _nothing_moved(batch_id, host, app)


# --- the new input: each change's recorded merge commit and pull request ---------------------------

# The changes, their history, the change whose recorded field a test replaces, and the refusal
# lines given how that change is shown.
REPLACED = {
    "off the chain": (
        [(STRAY, PLATFORM_PR.format(41)), (NEW, PLATFORM_PR.format(42))], SECOND_PARENT, STRAY,
        lambda pr, merge: [OFF.format(pr or "pull request 41", merge or STRAY, PREV, NEW)],
    ),
    "last on the chain": (
        [(NEW, PLATFORM_PR.format(633)), (OTHER, PLATFORM_PR.format(636))], CHAIN, NEW,
        lambda pr, merge: [NOT_LAST.format(pr, NEW, PREV, "pull request 636", OTHER)],
    ),
    "recorded last": (
        [(NEW, PLATFORM_PR.format(633)), (OTHER, PLATFORM_PR.format(636))], CHAIN, OTHER,
        lambda pr, merge: [
            *([OFF.format("pull request 636", merge, PREV, NEW)] if merge else []),
            NOT_LAST.format("pull request 633", NEW, PREV, pr or "pull request 636", merge or OTHER),
        ],
    ),
}


@pytest.mark.parametrize("kind", list(REPLACED))
@pytest.mark.parametrize("pr_url", [
    "https://github.com/mtbitcr/hermes-agent/pull/0", "https://github.com/mtbitcr/hermes-agent/pull/-41",
    "https://github.com/mtbitcr/hermes-agent/pull/４１", "https://github.com/mtbitcr/hermes-agent/pull/41\x00",
    "", None,
], ids=["zero", "negative", "multibyte", "NUL", "empty", "missing"])
def test_a_refused_change_whose_pull_request_cannot_be_read_is_named_by_its_merge(
    root, monkeypatch, capsys, pr_url, kind
):
    """A record the ledger would not take, or a change dict of before card 9 without a pull request:
    the change is named by its merge commit, and no unreadable text is printed."""
    changes, history, replaced, refusals = REPLACED[kind]
    _stored(monkeypatch, replaced, "pr_url", pr_url)
    batch_id, code, host, app, _given = _release(
        monkeypatch, root, *changes, host=ChainHost(history=dict(history)),
    )

    assert code == 1
    out = capsys.readouterr().out
    assert out.splitlines() == [*refusals(UNREAD, None), NOTHING_WRITTEN]
    assert "\x00" not in out and "４" not in out
    _nothing_moved(batch_id, host, app)


@pytest.mark.parametrize("kind", ["off the chain", "recorded last"])
@pytest.mark.parametrize("text", ["NUL", "multibyte"])
def test_a_merge_commit_that_is_no_commit_is_off_the_chain_and_shown_escaped(root, monkeypatch, capsys, text, kind):
    changes, history, replaced, refusals = REPLACED[kind]
    merge = "\x00" + replaced[1:] if text == "NUL" else "é" * 40
    _stored(monkeypatch, replaced, "merge_commit", merge)
    batch_id, code, host, app, _given = _release(
        monkeypatch, root, *changes, host=ChainHost(history=dict(history)),
    )

    assert code == 1
    out = capsys.readouterr().out
    assert out.splitlines() == [*refusals(None, repr(merge)), NOTHING_WRITTEN]
    assert "\x00" not in out
    _nothing_moved(batch_id, host, app)
