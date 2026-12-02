"""M1 row 23: a release installs one reviewed job script, and its recovery restores the prior state.

Every case runs in a disposable Linux home, with synthetic Git blobs in a disposable repository,
through the release's own entry points: the plan read and the binding the release command makes
before its pause, and the runner's release and recovery. No real script is installed or run.
"""

from __future__ import annotations

import errno
import hashlib
import json
import os
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import pytest

import yaml

from hermes_cli import release_cmd, release_job_script as jobs, release_runner, release_unit
from hermes_cli.release_guards import Pins
from hermes_cli.release_host import LiveHostReader
from tests.hermes_cli import test_release_recover as recovered

pytestmark = pytest.mark.linux_only

OLD = b"#!/bin/sh\necho prior\n"
REVIEWED = b"#!/bin/sh\necho reviewed\n"
OTHER = b"#!/bin/sh\necho somebody else\n"


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _git(repo: Path, *argv: str) -> str:
    done = subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.invalid", *argv],
        capture_output=True, text=True, check=True,
    )
    return done.stdout.strip()


def _commit(repo: Path, files: dict[str, bytes | None]) -> str:
    """Commit ``files`` (None removes one) and return the commit."""
    for name, data in files.items():
        path = repo / name
        if data is None:
            path.unlink(missing_ok=True)
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    _git(repo, "add", "-A")
    _git(repo, "commit", "--allow-empty", "-q", "-m", "synthetic")
    return _git(repo, "rev-parse", "HEAD")


def _install(digest: str) -> bytes:
    return json.dumps({"install_sha256": digest}).encode()


def _undo(digest: str) -> bytes:
    return json.dumps({"undo_sha256": digest}).encode()


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    repo = tmp_path / "checkout"
    repo.mkdir()
    _git(repo, "init", "-q")
    _commit(repo, {"README": b"synthetic\n"})
    return repo


@pytest.fixture
def root(tmp_path: Path) -> Path:
    """The root home, with the destination folder and synthetic schedules, settings and backups."""
    root = tmp_path / ".hermes"
    (root / "profiles" / "raphael-planner" / "scripts").mkdir(parents=True)
    (root / "cron").mkdir()
    (root / "cron" / "jobs.json").write_text('{"jobs": [{"id": "monthly"}]}')
    (root / "profiles" / "raphael-planner" / "config.yaml").write_text("model: synthetic\n")
    (root / "backups").mkdir()
    (root / "backups" / "nightly.tar").write_bytes(b"synthetic backup")
    (root / "profiles" / "raphael-planner" / "scripts" / "other.sh").write_bytes(b"keep me")
    return root


def _destination(root: Path) -> Path:
    return root / "profiles" / "raphael-planner" / "scripts" / "model-steward-monthly.sh"


def _evidence(root: Path) -> Path:
    return root / "release-snapshots" / "job-scripts" / "model-steward-monthly"


def _protected(root: Path) -> dict[str, bytes]:
    """Every file outside the destination and the rollback evidence, by its bytes."""
    skip = (_destination(root), _evidence(root))
    return {
        str(path.relative_to(root)): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file() and not any(path == s or s in path.parents for s in skip)
    }


def _state(root: Path):
    path = _destination(root)
    if not os.path.lexists(path):
        return None
    found = path.lstat()
    if path.is_symlink():
        return "link", os.readlink(path)
    return path.read_bytes(), found.st_mode & 0o7777, found.st_uid, found.st_gid


def _authorize(root: Path, new: str, digest: str, prior: bytes | None) -> None:
    evidence = _evidence(root)
    evidence.mkdir(parents=True, exist_ok=True, mode=0o700)
    for folder in (evidence, evidence.parent):
        folder.chmod(0o700)
    path = evidence / "authorization.json"
    path.write_text(json.dumps({
        "script": "model-steward-monthly", "new": new, "install_sha256": digest,
        "prior_sha256": None if prior is None else _sha(prior),
    }))
    path.chmod(0o600)


def _prior_file(root: Path, data: bytes = OLD, mode: int = 0o640) -> None:
    _destination(root).write_bytes(data)
    _destination(root).chmod(mode)


def _versions(repo: Path, prev_files: dict, new_files: dict) -> Pins:
    prev = _commit(repo, prev_files)
    new = _commit(repo, new_files)
    _git(repo, "checkout", "-q", prev)  # the release runs from a clean checkout at PREV
    return Pins(new=new, prev=prev)


def _changed(repo: Path, prev: str, new: str) -> set[str]:
    return set(_git(repo, "diff-tree", "-r", "--name-only", "--no-renames", prev, new).split())


def _reader(repo: Path) -> LiveHostReader:
    """The release's live reader of the disposable checkout: its git answers the pinned reads."""
    return LiveHostReader(checkout=repo, root_home=repo, units={}, snapshot_root=repo, snapshot_name="")


def _plan(repo: Path, pins: Pins) -> jobs.JobScriptPlan:
    """What the two pinned trees ask, read as the release and its recovery read it."""
    return release_cmd._job_script_plan(_reader(repo), pins)


def _recovery(root: Path, repo: Path, pins: Pins):
    """The move a recovery of ``pins`` takes over: the trees decide first, then its record."""
    return jobs.recovery(root, pins.new, _plan(repo, pins), root / "release-snapshots")


def _bind(root: Path, repo: Path, pins: Pins, snapshot_root: Path | None = None):
    """The release's own binding before the pause, through release_cmd._job_script."""
    settings = {"snapshot_dir": "" if snapshot_root is None else str(snapshot_root)}
    return release_cmd._job_script(root, settings, _reader(repo), pins)


class Host:
    """The release host's units, checkout and configuration in memory; every guard passes. The
    job script's state is noted at every start of the units, and ``hooks`` runs a step's hook."""

    def __init__(self, root: Path, pins: Pins, head: str | None = None) -> None:
        self.root, self.pins, self.head = root, pins, head or pins.prev
        self.unhealthy: set[str] = set()
        self.starts: list[tuple[str, object]] = []
        self.hooks: dict = {}

    def __getattr__(self, name):
        return lambda *args: True

    def _hook(self, name):
        hook = self.hooks.pop(name, None)
        if hook is not None:
            hook()

    def checkout(self, commit):
        self.head = commit

    def checkout_head(self):
        return self.head

    fleet_version = checkout_head

    def checkout_root(self):
        return "/checkout"

    venv_import_root = checkout_root

    def health_ok(self):
        return self.head not in self.unhealthy

    def snapshots(self):
        return []

    def environment_differences(self):
        return ()

    def live_config(self):
        return {}

    named_config_snapshot = live_config

    def expected_config(self, version, snapshot):
        return dict(snapshot)

    def restore_config(self):
        self._hook("restore_config")

    def write_route_entries(self):
        self._hook("write_route_entries")

    def start_units(self, units):
        self.starts.append((self.head, _state(self.root)))
        self._hook(f"start {len(self.starts)}")


@pytest.fixture(autouse=True)
def _quick(monkeypatch):
    monkeypatch.setattr(release_runner, "_wait", lambda seconds: None)
    monkeypatch.setattr(release_runner, "prepare", lambda host, pins, merges: ())


def _release(root: Path, pins: Pins, move, tier: int = 1, host: Host | None = None):
    host = host or Host(root, pins)
    result = release_runner.run_release(host, pins, tier, (), **({} if move is None else {"job_script": move}))
    return result, host


# No work.


@pytest.mark.parametrize("case", ["absent", "unchanged"])
def test_no_descriptor_and_an_unchanged_descriptor_leave_the_script_and_rollback_data_alone(
    root, repo, case
):
    files = {} if case == "absent" else {jobs.DESCRIPTOR: _install(_sha(REVIEWED)), jobs.SOURCE: REVIEWED}
    pins = _versions(repo, files, {"other.txt": b"change"})
    _prior_file(root)
    before, protected = _state(root), _protected(root)

    move = _bind(root, repo, pins)
    result, host = _release(root, pins, move)

    assert move is None and result.outcome == "released"
    assert all("job script" not in readback.checks for readback in result.readbacks)
    assert (_state(root), _protected(root), _evidence(root).exists()) == (before, protected, False)


def test_an_unchanged_install_descriptor_whose_script_no_longer_matches_refuses(root, repo):
    pins = _versions(
        repo, {jobs.DESCRIPTOR: _install(_sha(REVIEWED)), jobs.SOURCE: REVIEWED}, {jobs.SOURCE: OTHER}
    )
    with pytest.raises(jobs.JobScriptRefused, match="does not match"):
        _bind(root, repo, pins)


# Refusals before anything changes.


@pytest.mark.parametrize(
    ("descriptor", "reason"),
    [
        (b'{"install_sha256": "%s", "install_sha256": "%s"}', "repeats a field"),
        (b'{"install_sha256": "%s", "undo_sha256": "%s"}', "exactly one field"),
        (b'{"install_sha256": "%s"}', "does not match"),  # the digest of another script
        (b'{"install_sha256": "ABC"}', "64 lowercase"),
        (b"not json", "not valid JSON"),
    ],
    ids=["duplicate", "two-fields", "wrong-digest", "not-a-digest", "not-json"],
)
def test_an_invalid_or_mismatched_descriptor_refuses_before_the_target_changes(
    root, repo, descriptor, reason
):
    digest = _sha(OTHER).encode()
    text = descriptor.replace(b"%s", digest)
    pins = _versions(repo, {}, {jobs.DESCRIPTOR: text, jobs.SOURCE: REVIEWED})
    _prior_file(root)
    before, protected = _state(root), _protected(root)

    with pytest.raises(jobs.JobScriptRefused, match=reason):
        _bind(root, repo, pins)

    assert (_state(root), _protected(root), _evidence(root).exists()) == (before, protected, False)


def test_a_descriptor_that_is_a_link_in_the_tree_and_an_implicit_deletion_refuse(root, repo):
    os.symlink("elsewhere", repo / "link")
    (repo / "scripts" / "release-jobs").mkdir(parents=True)
    os.symlink("../../link", repo / jobs.DESCRIPTOR)
    pins = Pins(new=_commit(repo, {}), prev=_commit(repo, {"README": b"x"}))
    pins = Pins(new=pins.new, prev=pins.prev)
    with pytest.raises(jobs.JobScriptRefused, match="not a plain file"):
        _plan(repo, pins)

    (repo / jobs.DESCRIPTOR).unlink()
    prev = _commit(repo, {jobs.DESCRIPTOR: _install(_sha(REVIEWED)), jobs.SOURCE: REVIEWED})
    new = _commit(repo, {jobs.DESCRIPTOR: None})
    with pytest.raises(jobs.JobScriptRefused, match="deletes"):
        _plan(repo, Pins(new=new, prev=prev))


@pytest.mark.parametrize(
    "fault", ["no-authority", "other-new", "drift", "link", "hard-link", "setuid", "xattr", "custom-root"]
)
def test_missing_authority_drift_unsafe_shape_and_a_custom_root_refuse_the_move(root, repo, tmp_path, fault):
    pins = _versions(repo, {}, {jobs.DESCRIPTOR: _install(_sha(REVIEWED)), jobs.SOURCE: REVIEWED})
    _prior_file(root)
    if fault != "no-authority":
        _authorize(root, pins.prev if fault == "other-new" else pins.new, _sha(REVIEWED), OLD)
    if fault == "drift":
        _prior_file(root, OTHER)
    if fault == "link":
        _destination(root).unlink()
        os.symlink(tmp_path / "target", _destination(root))
    if fault == "hard-link":
        os.link(_destination(root), root / "profiles" / "twin.sh")
    if fault == "setuid":
        _destination(root).chmod(0o4750)
    if fault == "xattr":
        try:
            os.setxattr(_destination(root), "user.synthetic", b"1")
        except OSError:
            pytest.skip("this filesystem keeps no user extended attributes")
    before, protected = _state(root), _protected(root)
    evidence = sorted(p.name for p in _evidence(root).rglob("*")) if _evidence(root).exists() else None

    with pytest.raises(jobs.JobScriptRefused):
        _bind(root, repo, pins, tmp_path / "custom" if fault == "custom-root" else None)

    assert (_state(root), _protected(root)) == (before, protected)
    after = sorted(p.name for p in _evidence(root).rglob("*")) if _evidence(root).exists() else None
    assert after == evidence  # no rollback data was written


# The forward release, its failure rule and tier 2.


@pytest.mark.parametrize("prior", [OLD, None], ids=["over-a-file", "over-an-absence"])
def test_a_release_publishes_one_complete_file_with_the_approved_identity_and_mode(root, repo, prior):
    pins = _versions(repo, {}, {jobs.DESCRIPTOR: _install(_sha(REVIEWED)), jobs.SOURCE: REVIEWED})
    if prior is not None:
        _prior_file(root, prior)
    _authorize(root, pins.new, _sha(REVIEWED), prior)
    protected = _protected(root)

    result, host = _release(root, pins, _bind(root, repo, pins))

    assert result.outcome == "released"
    assert _state(root) == (REVIEWED, 0o700, os.geteuid(), os.getegid())
    assert host.starts[0] == (pins.new, _state(root))  # written before the first start on NEW
    assert all(readback.checks["job script"] for readback in result.readbacks)
    assert _protected(root) == protected
    assert [p.name for p in _destination(root).parent.iterdir() if p.name.startswith(".")] == []


def test_a_valid_identical_pre_existing_file_is_already_present_without_a_write(root, repo):
    pins = _versions(repo, {}, {jobs.DESCRIPTOR: _install(_sha(REVIEWED)), jobs.SOURCE: REVIEWED})
    _prior_file(root, REVIEWED, 0o700)
    _authorize(root, pins.new, _sha(REVIEWED), REVIEWED)
    before = _destination(root).stat()

    result, _host = _release(root, pins, _bind(root, repo, pins), tier=2)

    after = _destination(root).stat()
    assert result.outcome == "released"
    assert (after.st_ino, after.st_mtime_ns, after.st_ctime_ns) == (before.st_ino, before.st_mtime_ns, before.st_ctime_ns)


def test_a_recovery_with_no_record_asks_no_folder_of_the_home(root, repo, tmp_path):
    """Without a record of NEW's move, recovery reads nothing more: a release without a job
    script is recovered as before, whatever the home's folders are."""
    root.chmod(0o777)
    try:
        assert jobs.recovery(root, "0" * 40, jobs.NO_MOVE, tmp_path / "custom") is None
    finally:
        root.chmod(0o755)


def test_tier_2_observes_new_old_then_new_under_one_saved_baseline(root, repo):
    pins = _versions(repo, {}, {jobs.DESCRIPTOR: _install(_sha(REVIEWED)), jobs.SOURCE: REVIEWED})
    _prior_file(root)
    _authorize(root, pins.new, _sha(REVIEWED), OLD)
    prior = _state(root)

    result, host = _release(root, pins, _bind(root, repo, pins), tier=2)

    published = (REVIEWED, 0o700, os.geteuid(), os.getegid())
    assert result.outcome == "released"
    assert host.starts == [(pins.new, published), (pins.prev, prior), (pins.new, published), (pins.new, published)]
    record = json.loads((_evidence(root) / f"{pins.new}.json").read_text())
    assert record["baseline"]["sha256"] == _sha(OLD) and record["baseline"]["mode"] == 0o640


@pytest.mark.parametrize("prior", [OLD, None], ids=["prior-file", "prior-absence"])
def test_a_failed_release_restores_the_prior_bytes_and_metadata_or_the_absence(root, repo, prior):
    pins = _versions(repo, {}, {jobs.DESCRIPTOR: _install(_sha(REVIEWED)), jobs.SOURCE: REVIEWED})
    if prior is not None:
        _prior_file(root, prior)
    _authorize(root, pins.new, _sha(REVIEWED), prior)
    before, protected = _state(root), _protected(root)
    host = Host(root, pins)
    host.unhealthy = {pins.new}

    result, host = _release(root, pins, _bind(root, repo, pins), host=host)

    assert result.outcome == "restored"
    assert (_state(root), _protected(root)) == (before, protected)
    assert host.starts[-1] == (pins.prev, before)


@pytest.mark.parametrize("prior", [OLD, None], ids=["original", "authorized-absence"])
def test_a_failed_publication_leaves_the_original_or_the_authorized_absence(root, repo, monkeypatch, prior):
    pins = _versions(repo, {}, {jobs.DESCRIPTOR: _install(_sha(REVIEWED)), jobs.SOURCE: REVIEWED})
    if prior is not None:
        _prior_file(root)
    _authorize(root, pins.new, _sha(REVIEWED), prior)
    before = _state(root)
    move = _bind(root, repo, pins)
    monkeypatch.setattr(jobs.os, "fsync", _fail_on_staging_fsync(jobs.os.fsync))

    result, _host = _release(root, pins, move)

    assert result.outcome == "restored" and "OSError" in result.error
    assert _state(root) == before
    assert [p.name for p in _destination(root).parent.iterdir() if p.name.startswith(".")] == []
    assert list(_evidence(root).glob(".*.partial")) == []


def _fail_on_staging_fsync(real):
    calls = []

    def fsync(fd):
        name = os.readlink(f"/proc/self/fd/{fd}")
        if name.endswith(".partial") and os.stat(f"/proc/self/fd/{fd}").st_mode & 0o777 == 0o700:
            calls.append(name)
            raise OSError(5, "synthetic write failure")
        return real(fd)

    return fsync


def test_a_failed_restore_cannot_report_restored_and_keeps_a_different_file(root, repo):
    pins = _versions(repo, {}, {jobs.DESCRIPTOR: _install(_sha(REVIEWED)), jobs.SOURCE: REVIEWED})
    _prior_file(root)
    _authorize(root, pins.new, _sha(REVIEWED), OLD)
    host = Host(root, pins)
    host.unhealthy = {pins.new}
    host.hooks["restore_config"] = lambda: _destination(root).write_bytes(OTHER)

    result, _host = _release(root, pins, _bind(root, repo, pins), host=host)

    assert result.outcome == "failed"
    assert any("JobScriptRefused" in error for error in result.restore_errors)
    assert _destination(root).read_bytes() == OTHER


# Recovery reads the same transaction record and never moves forward.


def _published(root: Path, repo: Path, pins: Pins, prior: bytes | None = OLD):
    if prior is not None:
        _prior_file(root, prior)
    _authorize(root, pins.new, _sha(REVIEWED), prior)
    move = _bind(root, repo, pins)
    before = _state(root)
    move.install()
    return before


@pytest.mark.parametrize("head", ["new", "prev"])
def test_a_restart_after_publication_uses_the_same_evidence(root, repo, head):
    pins = _versions(repo, {}, {jobs.DESCRIPTOR: _install(_sha(REVIEWED)), jobs.SOURCE: REVIEWED})
    before = _published(root, repo, pins)
    host = Host(root, pins, head=pins.new if head == "new" else pins.prev)

    result = release_runner.recover(host, pins, job_script=_recovery(root, repo, pins))

    if head == "new":
        assert result.outcome == "released" and _state(root)[0] == REVIEWED
    else:  # PREV with NEW's file: the restore puts the prior file back
        assert result.outcome == "restored" and _state(root) == before


def test_a_restart_before_publication_restores_and_never_moves_forward(root, repo, monkeypatch):
    pins = _versions(repo, {}, {jobs.DESCRIPTOR: _install(_sha(REVIEWED)), jobs.SOURCE: REVIEWED})
    _prior_file(root)
    _authorize(root, pins.new, _sha(REVIEWED), OLD)
    move = _bind(root, repo, pins)
    before = _state(root)
    monkeypatch.setattr(jobs, "_publish", lambda *args, **kwargs: (_ for _ in ()).throw(KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        move.install()  # the record is flushed, the process ends before the publication
    monkeypatch.undo()
    monkeypatch.setattr(release_runner, "_wait", lambda seconds: None)

    result = release_runner.recover(Host(root, pins, head=pins.new), pins, job_script=_recovery(root, repo, pins))

    assert result.outcome == "restored" and _state(root) == before


def test_a_restart_after_the_restore_uses_the_same_evidence(root, repo):
    pins = _versions(repo, {}, {jobs.DESCRIPTOR: _install(_sha(REVIEWED)), jobs.SOURCE: REVIEWED})
    before = _published(root, repo, pins)
    _recovery(root, repo, pins).restore()  # the process ends after the restore, before its start

    result = release_runner.recover(Host(root, pins, head=pins.prev), pins, job_script=_recovery(root, repo, pins))

    assert result.outcome == "restored" and _state(root) == before
    assert not (_evidence(root) / "receipt.json").exists()  # the first install never took effect


def test_a_restart_does_not_replace_a_different_live_file(root, repo):
    pins = _versions(repo, {}, {jobs.DESCRIPTOR: _install(_sha(REVIEWED)), jobs.SOURCE: REVIEWED})
    _published(root, repo, pins)
    _destination(root).write_bytes(OTHER)

    result = release_runner.recover(Host(root, pins, head=pins.prev), pins, job_script=_recovery(root, repo, pins))

    assert result.outcome == "failed" and _destination(root).read_bytes() == OTHER


def test_a_restore_whose_prior_bytes_do_not_match_keeps_the_published_file(root, repo):
    pins = _versions(repo, {}, {jobs.DESCRIPTOR: _install(_sha(REVIEWED)), jobs.SOURCE: REVIEWED})
    _published(root, repo, pins)
    prior = _evidence(root) / f"{pins.new}.prior"
    prior.write_bytes(OTHER)

    with pytest.raises(jobs.JobScriptRefused, match="prior bytes"):
        _recovery(root, repo, pins).restore()

    assert _destination(root).read_bytes() == REVIEWED


def test_a_recovery_whose_record_cannot_be_read_is_refused(root, repo):
    pins = _versions(repo, {}, {jobs.DESCRIPTOR: _install(_sha(REVIEWED)), jobs.SOURCE: REVIEWED})
    _published(root, repo, pins)
    (_evidence(root) / f"{pins.new}.json").write_text("{}")

    with pytest.raises(jobs.JobScriptRefused, match="record cannot be read"):
        _recovery(root, repo, pins)


# An approved undo.


@pytest.mark.parametrize("prior", [OLD, None], ids=["prior-file", "prior-absence"])
def test_an_approved_undo_restores_the_exact_prior_bytes_and_metadata_or_absence(root, repo, prior):
    first = _versions(repo, {}, {jobs.DESCRIPTOR: _install(_sha(REVIEWED)), jobs.SOURCE: REVIEWED})
    before = _published(root, repo, first, prior)
    second = Pins(new=_commit(repo, {jobs.DESCRIPTOR: _undo(_sha(REVIEWED))}), prev=first.new)
    _git(repo, "checkout", "-q", first.new)

    result, _host = _release(root, second, _bind(root, repo, second), tier=2)

    assert result.outcome == "released" and _state(root) == before


def test_an_undo_restore_goes_back_to_the_installed_version(root, repo):
    first = _versions(repo, {}, {jobs.DESCRIPTOR: _install(_sha(REVIEWED)), jobs.SOURCE: REVIEWED})
    _published(root, repo, first)
    installed = _state(root)
    second = Pins(new=_commit(repo, {jobs.DESCRIPTOR: _undo(_sha(REVIEWED))}), prev=first.new)
    _git(repo, "checkout", "-q", first.new)
    host = Host(root, second)
    host.unhealthy = {second.new}

    result, _host = _release(root, second, _bind(root, repo, second), host=host)

    assert result.outcome == "restored" and _state(root) == installed


@pytest.mark.parametrize("fault", ["other-install", "drift", "never-installed"])
def test_an_undo_cannot_undo_a_different_install(root, repo, fault):
    first = _versions(repo, {}, {jobs.DESCRIPTOR: _install(_sha(REVIEWED)), jobs.SOURCE: REVIEWED})
    if fault != "never-installed":
        _published(root, repo, first)
    if fault == "drift":
        _destination(root).write_bytes(OTHER)
    digest = _sha(OTHER) if fault == "other-install" else _sha(REVIEWED)
    second = Pins(new=_commit(repo, {jobs.DESCRIPTOR: _undo(digest)}), prev=first.new)
    _git(repo, "checkout", "-q", first.new)
    before = _state(root)

    with pytest.raises(jobs.JobScriptRefused):
        _bind(root, repo, second)

    assert _state(root) == before


# The registered recovery command reads the same record through the existing recovery path.


@pytest.fixture
def command_home(root: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """``root`` as the root home of the registered release command, with its release settings."""
    monkeypatch.setattr(Path, "home", lambda: root.parent)
    monkeypatch.setenv("HERMES_HOME", str(root))
    (root / "config.yaml").write_text(yaml.safe_dump({"release": recovered.SETTINGS}))
    monkeypatch.setattr(release_cmd, "_tell_owner", lambda line: None)
    monkeypatch.setattr(release_cmd, "_deliver_skills", lambda batch_id, actions: None)
    return root


def _installed_for_recovery(root: Path, prior: bytes | None = OLD) -> tuple:
    """The release of recovered.NEW published the reviewed file over the prior one, or over its
    absence, then stopped."""
    if prior is not None:
        _prior_file(root, prior)
    before = _state(root)
    _authorize(root, recovered.NEW, _sha(REVIEWED), prior)
    plan = jobs.JobScriptPlan("install", _sha(REVIEWED), REVIEWED)
    move = jobs.bind(root, recovered.NEW, plan, root / "release-snapshots")
    move.install()
    return before


def test_the_recovery_command_restores_the_prior_file_from_the_release_record(command_home, repo, monkeypatch):
    batch_id = recovered._stopped_midway()
    recovered._snapshots(command_home, f"config/{recovered.NEW}")
    before = _installed_for_recovery(command_home)
    host = _tree_host(_batch_trees(repo, {}, INSTALL), recovered.NEW)  # NEW does not read back

    code = recovered._command(monkeypatch, host, "recover", str(batch_id))

    assert code == release_unit.RESTORED_EXIT_STATUS
    assert host.calls == recovered.RESTORE and _state(command_home) == before
    assert recovered._batch(batch_id)["outcome"] == "restored"


def test_the_recovery_command_with_an_unreadable_record_keeps_the_file_and_asks_no_host_step(
    command_home, repo, monkeypatch, capsys
):
    batch_id = recovered._stopped_midway()
    recovered._snapshots(command_home, f"config/{recovered.NEW}")
    _installed_for_recovery(command_home)
    (_evidence(command_home) / f"{recovered.NEW}.json").write_text("{}")
    host = _tree_host(_batch_trees(repo, {}, INSTALL), recovered.NEW)

    code = recovered._command(monkeypatch, host, "recover", str(batch_id))

    assert code == 1 and host.calls == []
    assert _state(command_home)[0] == REVIEWED  # neither file is replaced
    assert recovered._batch(batch_id)["outcome"] == "failed"
    out = capsys.readouterr().out
    assert "The job script record could not be read (JobScriptRefused:" in out
    assert _sha(REVIEWED) not in out and _sha(OLD) not in out


# Review round 1: the evidence a recovery needs, the gated rollback, the published entry's
# identity, the staging place, the staged metadata, unreadable attributes and the pinned trees.


def _holds(move, version: str) -> bool:
    """The readback's answer: a read that refuses does not hold."""
    try:
        return move.holds(version)
    except jobs.JobScriptRefused:
        return False


def _host_files(root: Path) -> dict[str, bytes]:
    """The protected files, without the release record and snapshots a refused run writes."""
    return {
        name: data for name, data in _protected(root).items()
        if not name.startswith(("kanban/", "release-snapshots/", ".release"))
    }


def _begun(root: Path, repo: Path, pins: Pins):
    """A release of ``pins`` that published the reviewed file over OLD, then stopped."""
    return _published(root, repo, pins)


@pytest.mark.parametrize("lost", ["record", "marker", "prior", "receipt", "all"])
def test_a_recovery_with_lost_evidence_keeps_the_file_and_fails(root, repo, lost):
    pins = _versions(repo, {}, {jobs.DESCRIPTOR: _install(_sha(REVIEWED)), jobs.SOURCE: REVIEWED})
    _begun(root, repo, pins)
    names = {
        "record": [f"{pins.new}.json"], "marker": [f"{pins.new}.attempt"], "prior": [f"{pins.new}.prior"],
        "receipt": ["receipt.json"],
        "all": [f"{pins.new}.json", f"{pins.new}.attempt", f"{pins.new}.prior", f"{pins.new}.published"],
    }[lost]
    for name in names:
        (_evidence(root) / name).unlink()

    if lost in ("record", "marker", "all"):  # the transaction cannot be identified: no host step
        with pytest.raises(jobs.JobScriptRefused, match="incomplete|cannot be read"):
            _recovery(root, repo, pins)
        assert _state(root)[0] == REVIEWED
        return
    move = _recovery(root, repo, pins)
    assert move is not None and _holds(move, pins.new) is False  # NEW is never accepted
    result = release_runner.recover(Host(root, pins, head=pins.new), pins, job_script=move)
    if lost == "prior":  # the prior file cannot be proven: the published file is kept
        assert result.outcome == "failed" and _state(root)[0] == REVIEWED
    else:  # the record and prior bytes still prove the prior state, and its receipt
        assert result.outcome == "restored" and _state(root)[0] == OLD
        assert not (_evidence(root) / "receipt.json").exists()


def test_a_lost_transaction_with_its_receipt_is_not_a_proven_no_move(root, repo):
    pins = _versions(repo, {}, {jobs.DESCRIPTOR: _install(_sha(REVIEWED)), jobs.SOURCE: REVIEWED})
    _begun(root, repo, pins)
    for suffix in (".json", ".attempt", ".prior", ".published"):
        (_evidence(root) / f"{pins.new}{suffix}").unlink()

    with pytest.raises(jobs.JobScriptRefused, match="incomplete"):
        _recovery(root, repo, pins)


def test_prev_never_starts_with_news_script_when_its_restore_fails(root, repo):
    pins = _versions(repo, {}, {jobs.DESCRIPTOR: _install(_sha(REVIEWED)), jobs.SOURCE: REVIEWED})
    _prior_file(root)
    _authorize(root, pins.new, _sha(REVIEWED), OLD)
    host = Host(root, pins)
    host.unhealthy = {pins.new}
    host.hooks["restore_config"] = lambda: (_evidence(root) / f"{pins.new}.prior").unlink()

    result, host = _release(root, pins, _bind(root, repo, pins), host=host)

    assert result.outcome == "failed"
    assert all(start != (pins.prev, _state(root)) or _state(root)[0] != REVIEWED for start in host.starts)
    assert [head for head, _state_ in host.starts] == [pins.new]  # PREV never started
    assert any("not started on PREV" in error for error in result.restore_errors)


def test_a_receipt_write_failure_in_the_restore_is_never_restored(root, repo, monkeypatch):
    pins = _versions(repo, {}, {jobs.DESCRIPTOR: _install(_sha(REVIEWED)), jobs.SOURCE: REVIEWED})
    _prior_file(root)
    _authorize(root, pins.new, _sha(REVIEWED), OLD)
    host = Host(root, pins)
    host.unhealthy = {pins.new}
    real = jobs._set_receipt

    def receipt(evidence, transaction, *, only_from=None):
        if only_from is not None:
            raise OSError(5, "synthetic receipt failure")
        return real(evidence, transaction, only_from=only_from)

    monkeypatch.setattr(jobs, "_set_receipt", receipt)
    result, host = _release(root, pins, _bind(root, repo, pins), host=host)

    assert result.outcome == "failed"
    assert [head for head, _state_ in host.starts] == [pins.new]


def test_a_prev_readback_with_the_receipt_still_on_the_failed_install_does_not_hold(root, repo):
    pins = _versions(repo, {}, {jobs.DESCRIPTOR: _install(_sha(REVIEWED)), jobs.SOURCE: REVIEWED})
    before = _begun(root, repo, pins)
    move = _recovery(root, repo, pins)
    _destination(root).unlink()
    _prior_file(root)  # the prior file is back, but the receipt still names the failed install
    assert _state(root) == before

    assert move.holds(pins.prev) is False  # PREV's readback needs the receipt PREV had
    result = release_runner.recover(Host(root, pins, head=pins.prev), pins, job_script=move)
    assert result.outcome == "restored" and not (_evidence(root) / "receipt.json").exists()
    assert [readback.checks["job script"] for readback in result.readbacks] == [False, True]


def test_a_late_identical_entry_after_an_authorized_absence_survives(root, repo, monkeypatch):
    pins = _versions(repo, {}, {jobs.DESCRIPTOR: _install(_sha(REVIEWED)), jobs.SOURCE: REVIEWED})
    _authorize(root, pins.new, _sha(REVIEWED), None)
    move = _bind(root, repo, pins)
    real = jobs._rename_noreplace

    def late(source_dir, source, target_dir, target):  # an identical file appears just before
        fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o700, dir_fd=target_dir)
        os.write(fd, REVIEWED)
        os.fchmod(fd, 0o700)
        os.close(fd)
        return real(source_dir, source, target_dir, target)

    monkeypatch.setattr(jobs, "_rename_noreplace", late)
    late_entry = None
    with pytest.raises(jobs.JobScriptRefused):
        move.install()
    late_entry = _destination(root).stat().st_ino
    monkeypatch.undo()
    monkeypatch.setattr(release_runner, "_wait", lambda seconds: None)

    with pytest.raises(jobs.JobScriptRefused, match="kept"):
        move.restore()
    assert _destination(root).stat().st_ino == late_entry and _state(root)[0] == REVIEWED
    assert move.holds(pins.new) is False


def test_an_interrupted_restore_leaves_no_rollback_bytes_in_the_backup_inputs(root, repo, monkeypatch):
    from hermes_cli import backup

    pins = _versions(repo, {}, {jobs.DESCRIPTOR: _install(_sha(REVIEWED)), jobs.SOURCE: REVIEWED})
    _begun(root, repo, pins)
    real = jobs._stage
    monkeypatch.setattr(jobs, "_stage", real)

    def interrupted(*args, **kwargs):
        real(*args, **kwargs)  # the staging file is flushed, then the process ends
        raise KeyboardInterrupt

    monkeypatch.setattr(jobs, "_stage", interrupted)
    monkeypatch.setattr(jobs, "_unlink", lambda folder, name: None)  # nothing cleans up after it
    with pytest.raises(KeyboardInterrupt):
        _recovery(root, repo, pins).restore()

    inputs = [rel for _abs, rel in backup._iter_backup_files(root, root.parent / "out.zip")]
    leftovers = [path for path in root.rglob("*.partial")]
    assert leftovers and all(_evidence(root) in path.parents for path in leftovers)
    assert not any(str(rel).endswith(".partial") for rel in inputs)
    assert not any(path.read_bytes() == OLD for path in (root / rel for rel in inputs) if path.is_file())


def test_staging_takes_the_approved_group_even_in_a_setgid_folder(root, repo):
    groups = [gid for gid in os.getgroups() if gid != os.getegid()]
    if os.geteuid() != 0 and not groups:
        pytest.skip("the release identity has no second group to inherit")
    other = groups[0] if groups else os.getegid() + 1
    pins = _versions(repo, {}, {jobs.DESCRIPTOR: _install(_sha(REVIEWED)), jobs.SOURCE: REVIEWED})
    _authorize(root, pins.new, _sha(REVIEWED), None)
    for folder in (_evidence(root), _evidence(root).parent, _destination(root).parent):
        os.chown(folder, os.geteuid(), other)  # a valid release-owned folder, setgid to another group
        folder.chmod(0o2700)

    result, _host = _release(root, pins, _bind(root, repo, pins))

    assert result.outcome == "released"
    assert _state(root) == (REVIEWED, 0o700, os.geteuid(), os.getegid())


@pytest.mark.parametrize("error", [errno.EIO, errno.EACCES])
def test_unreadable_extended_attributes_refuse_before_anything_changes(root, repo, monkeypatch, error):
    pins = _versions(repo, {}, {jobs.DESCRIPTOR: _install(_sha(REVIEWED)), jobs.SOURCE: REVIEWED})
    _prior_file(root)
    _authorize(root, pins.new, _sha(REVIEWED), OLD)
    before, protected = _state(root), _protected(root)

    def listxattr(fd):
        raise OSError(error, os.strerror(error))

    monkeypatch.setattr(jobs.os, "listxattr", listxattr)
    with pytest.raises(jobs.JobScriptRefused, match="extended attributes cannot be read"):
        _bind(root, repo, pins)

    assert (_state(root), _protected(root)) == (before, protected)


def test_a_filesystem_without_extended_attributes_holds_none(root, repo, monkeypatch):
    pins = _versions(repo, {}, {jobs.DESCRIPTOR: _install(_sha(REVIEWED)), jobs.SOURCE: REVIEWED})
    _prior_file(root)
    _authorize(root, pins.new, _sha(REVIEWED), OLD)

    def listxattr(fd):
        raise OSError(errno.ENOTSUP, os.strerror(errno.ENOTSUP))

    monkeypatch.setattr(jobs.os, "listxattr", listxattr)
    result, _host = _release(root, pins, _bind(root, repo, pins))

    assert result.outcome == "released" and _state(root)[0] == REVIEWED


@pytest.mark.parametrize("where", ["new", "prev"])
def test_a_folder_at_the_descriptor_name_refuses(root, repo, where):
    folder = {f"{jobs.DESCRIPTOR}/inner": b"x"}
    prev_files, new_files = (folder, {"other.txt": b"y"}) if where == "prev" else ({}, folder)
    pins = _versions(repo, prev_files, new_files)
    _prior_file(root)
    before = _state(root)

    with pytest.raises(jobs.JobScriptRefused, match="not a plain file"):
        _bind(root, repo, pins)

    assert _state(root) == before and not _evidence(root).exists()


# The registered release command: the accepted batch, its lock, its pause and its outcome.


def _run_command(monkeypatch, root: Path, repo: Path, pins: Pins, host, tier: int = 1) -> int:
    """``hermes release run`` for an accepted batch of one change, NEW, of ``tier``, through the
    registered parser, with the host's adapters faked and the checkout the disposable repository."""
    import argparse
    import contextlib

    from agent import estop
    from hermes_cli import release_ledger as ledger
    from hermes_cli.subcommands.release import build_release_parser

    with contextlib.closing(ledger.connect()) as conn:
        batch = ledger.record_merge(
            conn, merge_commit=pins.new, pr_url="https://github.com/mtbitcr/hermes-agent/pull/1",
            reviewed_base=pins.prev, reviewed_head=pins.new, reviewed_tree="0" * 40, tier=tier,
            card_id="t_synthetic", on_main=True,
        )["batch"]
        ledger.decide_release(
            conn, batch["batch_id"], decision="accepted", shown_digest=batch["digest"],
            expected_version=batch["version"], decision_ref="decisions-page:release",
        )
    parser = argparse.ArgumentParser(prog="hermes")
    build_release_parser(parser.add_subparsers())
    args = parser.parse_args(["release", "run"])
    for adapter in ("LiveHostReader", "ReleaseHostActions"):
        monkeypatch.setattr(release_cmd, adapter, lambda **settings: host)
    monkeypatch.setattr(release_cmd, "get_project_root", lambda: repo)
    passing = (("G10", "no run is open", lambda *reads: True), ("G12", "as locked", lambda *reads: True))
    monkeypatch.setattr(release_cmd, "GUARDS", passing)
    monkeypatch.setattr(release_cmd.release_guards, "GUARDS", passing)
    monkeypatch.setattr(release_cmd, "_start_journeys", lambda: None)
    host.paused_at_stop = []
    host.estop = estop
    return args.func(args)


def _batches() -> list[dict]:
    import contextlib

    from hermes_cli import release_ledger as ledger

    with contextlib.closing(ledger.connect()) as conn:
        return ledger.list_batches(conn)


class CommandHost(Host):
    """Host, as the registered command's live reader and actions: every guard passes, the
    disposable repository answers the diffs, and each unit stop notes whether the platform
    was paused."""

    def __init__(self, root: Path, repo: Path, pins: Pins) -> None:
        super().__init__(root, pins)
        self.repo, self.stops = repo, 0

    def _git(self, *argv, accept=(0,)):  # the live reader's git, in the disposable checkout
        return _reader(self.repo)._git(*argv, accept=accept)

    def changed_paths(self, prev, new):
        return _changed(self.repo, prev, new)

    def checkout_is_clean(self):
        return True

    def route_plan(self, prev, new, *, from_snapshot=False):
        from hermes_cli.release_routes import RoutePlan

        return RoutePlan((), ())

    def environment_lock_differences(self):
        return ()

    def open_native_runs(self):
        return []

    def save_config_snapshot(self, name):
        saved = self.root / "release-snapshots" / "config" / name
        saved.mkdir(parents=True, exist_ok=True)
        (saved / "config.yaml").write_text("release: {}\n", encoding="utf-8")

    def stop_units(self, units):
        self.stops += 1
        self.paused_at_stop.append(self.estop.is_engaged())


@pytest.fixture
def run_home(command_home: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(release_runner, "prepare", lambda host, pins, merges: ())
    return command_home


def test_the_registered_release_installs_the_reviewed_script(run_home, repo, monkeypatch):
    pins = _versions(repo, {}, {jobs.DESCRIPTOR: _install(_sha(REVIEWED)), jobs.SOURCE: REVIEWED})
    _prior_file(run_home)
    _authorize(run_home, pins.new, _sha(REVIEWED), OLD)
    host = CommandHost(run_home, repo, pins)

    code = _run_command(monkeypatch, run_home, repo, pins, host)

    assert code == 0 and _batches()[0]["state"] == "released"
    assert _state(run_home) == (REVIEWED, 0o700, os.geteuid(), os.getegid())
    assert host.starts[0] == (pins.new, _state(run_home)) and host.paused_at_stop[0] is True


@pytest.mark.parametrize("fault", ["wrong-digest", "no-authority"])
def test_the_registered_release_refuses_an_invalid_move_before_the_pause(run_home, repo, monkeypatch, capsys, fault):
    from agent import estop

    digest = _sha(OTHER) if fault == "wrong-digest" else _sha(REVIEWED)
    pins = _versions(repo, {}, {jobs.DESCRIPTOR: _install(digest), jobs.SOURCE: REVIEWED})
    _prior_file(run_home)
    if fault == "wrong-digest":
        _authorize(run_home, pins.new, digest, OLD)
    before, protected = _state(run_home), _host_files(run_home)
    host = CommandHost(run_home, repo, pins)

    code = _run_command(monkeypatch, run_home, repo, pins, host)

    assert code == 1 and host.stops == 0 and not estop.is_engaged()
    assert "Refused: a step before the cutover failed (JobScriptRefused:" in capsys.readouterr().out
    assert _batches()[0]["state"] != "released"
    assert (_state(run_home), _host_files(run_home)) == (before, protected)
    written = sorted(p.name for p in _evidence(run_home).iterdir()) if _evidence(run_home).exists() else []
    assert written == (["authorization.json"] if fault == "wrong-digest" else [])  # no rollback data


def test_the_registered_release_without_a_script_move_keeps_its_behavior(run_home, repo, monkeypatch):
    pins = _versions(repo, {}, {"other.txt": b"change"})
    _prior_file(run_home)
    before = _state(run_home)
    host = CommandHost(run_home, repo, pins)

    code = _run_command(monkeypatch, run_home, repo, pins, host)

    assert code == 0 and _state(run_home) == before and not _evidence(run_home).exists()


def test_the_registered_release_whose_restore_fails_stays_paused_and_failed(run_home, repo, monkeypatch):
    from agent import estop

    pins = _versions(repo, {}, {jobs.DESCRIPTOR: _install(_sha(REVIEWED)), jobs.SOURCE: REVIEWED})
    _prior_file(run_home)
    _authorize(run_home, pins.new, _sha(REVIEWED), OLD)
    host = CommandHost(run_home, repo, pins)
    host.unhealthy = {pins.new}
    host.hooks["restore_config"] = lambda: (_evidence(run_home) / f"{pins.new}.prior").unlink()

    code = _run_command(monkeypatch, run_home, repo, pins, host)

    assert code == 1 and estop.is_engaged()
    assert _batches()[0]["state"] == "failed"
    assert [head for head, _state_ in host.starts] == [pins.new]


# The replacement facts: the two accepted trees decide, for every release and every recovery,
# whether the batch moves the job script (review round 2: f7f440ba, 72d0d043, 64793601), and the
# rollback keeps its saved prior state and its flushes (d4e11dac, 03c59a59).

INSTALL = {jobs.DESCRIPTOR: _install(_sha(REVIEWED)), jobs.SOURCE: REVIEWED}
OLDER = hashlib.sha1(b"an older batch").hexdigest()


@dataclass
class TreeHost(recovered.FakeHost):
    """recovered.FakeHost whose batch trees are real: each pinned read of the batch's PREV or NEW
    is answered by git in ``repo``, where ``commits`` names the commit that each one is."""

    repo: Path | None = None
    commits: dict = field(default_factory=dict)

    def _git(self, *argv, accept=(0,)):
        return _reader(self.repo)._git(*(self.commits.get(arg, arg) for arg in argv), accept=accept)


def _batch_trees(repo: Path, prev_files: dict, new_files: dict) -> tuple[Path, dict]:
    pins = _versions(repo, prev_files, new_files)
    return repo, {recovered.PREV: pins.prev, recovered.NEW: pins.new}


def _tree_host(
    trees: tuple[Path, dict], *unhealthy: str, head: str = recovered.NEW, kind: type = TreeHost
) -> TreeHost:
    """A host the release left midway, as recovered._midway, whose batch trees are ``trees``."""
    repo, commits = trees
    return kind(
        head=head, running=None, active={release_runner.SANDBOX_TUNNEL_UNIT}, unhealthy=set(unhealthy),
        environment_snapshot=recovered.NEW, repo=repo, commits=commits,
    )


def test_the_move_is_decided_by_the_two_pinned_reads_alone(root, repo):
    """Point 8: no changed-file list, no working tree, no host state; the two pinned reads."""
    pins = _versions(repo, {}, {"other.txt": b"change"})
    reads = []

    class Recorded(LiveHostReader):
        def _git(self, *argv, accept=(0,)):
            reads.append(argv)
            return super()._git(*argv, accept=accept)

        def changed_paths(self, prev, new):
            raise AssertionError("a changed-file list was read")

    reader = Recorded(checkout=repo, root_home=repo, units={}, snapshot_root=repo, snapshot_name="")
    assert release_cmd._job_script_plan(reader, pins) == jobs.NO_MOVE
    listing = ("ls-tree", "-z", "--full-tree", "--end-of-options")
    assert reads == [(*listing, pins.prev, jobs.DESCRIPTOR), (*listing, pins.new, jobs.DESCRIPTOR)]


def _empty_folder_commit(repo: Path, parent: str) -> str:
    """A synthetic commit on ``parent`` whose tree holds an empty folder at the descriptor's name."""
    def mktree(lines: str) -> str:
        done = subprocess.run(["git", "-C", str(repo), "mktree"], input=lines, capture_output=True, text=True, check=True)
        return done.stdout.strip()

    folder = mktree("")
    jobs_tree = mktree(f"040000 tree {folder}\t{Path(jobs.DESCRIPTOR).name}\n")
    scripts = mktree(f"040000 tree {jobs_tree}\trelease-jobs\n")
    top = _git(repo, "ls-tree", parent).splitlines()
    tree = mktree("".join(f"{line}\n" for line in top) + f"040000 tree {scripts}\tscripts\n")
    return _git(repo, "commit-tree", tree, "-p", parent, "-m", "synthetic")


@pytest.mark.parametrize("shape", ["sparse-checkout", "empty-folder-in-new", "empty-folder-in-prev"])
def test_the_registered_release_reads_the_descriptor_from_both_pinned_trees(
    run_home, repo, monkeypatch, capsys, shape
):
    from agent import estop

    if shape == "sparse-checkout":  # an unchanged install descriptor whose pinned script differs,
        pins = _versions(repo, {jobs.DESCRIPTOR: _install(_sha(REVIEWED)), jobs.SOURCE: OTHER}, {"other.txt": b"x"})
        _git(repo, "sparse-checkout", "set", "--no-cone", "/README")  # absent from the clean checkout
        reason = "does not match its install descriptor"
    elif shape == "empty-folder-in-new":
        prev = _commit(repo, {"other.txt": b"x"})
        pins = Pins(new=_empty_folder_commit(repo, prev), prev=prev)
        reason = "not a plain file"
    else:
        prev = _empty_folder_commit(repo, _git(repo, "rev-parse", "HEAD"))
        _git(repo, "checkout", "-q", prev)
        pins = Pins(new=_commit(repo, {"other.txt": b"x"}), prev=prev)
        reason = "not a plain file"
    _git(repo, "checkout", "-q", pins.prev)
    _prior_file(run_home)
    before, protected = _state(run_home), _host_files(run_home)
    host = CommandHost(run_home, repo, pins)

    code = _run_command(monkeypatch, run_home, repo, pins, host)

    out = capsys.readouterr().out
    assert code == 1 and host.stops == 0 and not estop.is_engaged()
    assert "Refused: a step before the cutover failed (JobScriptRefused:" in out and reason in out
    assert (_state(run_home), _host_files(run_home), _evidence(run_home).exists()) == (before, protected, False)


@pytest.mark.parametrize("head", ["new", "prev"])
def test_a_recovery_that_lost_the_whole_evidence_folder_keeps_the_file_and_the_pause(
    command_home, repo, monkeypatch, capsys, head
):
    from agent import estop

    batch_id = recovered._stopped_midway()
    recovered._snapshots(command_home, f"config/{recovered.NEW}")
    _installed_for_recovery(command_home)
    shutil.rmtree(_evidence(command_home))  # its marker, record, prior bytes and receipt, all lost
    host = _tree_host(_batch_trees(repo, {}, INSTALL), head=recovered.NEW if head == "new" else recovered.PREV)

    code = recovered._command(monkeypatch, host, "recover", str(batch_id))

    assert code == 1 and host.calls == [] and estop.is_engaged()
    assert _state(command_home)[0] == REVIEWED  # the published file is kept for a person
    assert recovered._batch(batch_id)["outcome"] == "failed"
    assert "The job script record could not be read (JobScriptRefused:" in capsys.readouterr().out


def test_a_recovery_of_a_batch_without_a_move_reads_no_older_receipt(command_home, repo, monkeypatch):
    batch_id = recovered._stopped_midway()
    recovered._snapshots(command_home, f"config/{recovered.NEW}")
    _prior_file(command_home)  # an older batch installed the reviewed file; its receipt is damaged since
    _authorize(command_home, OLDER, _sha(REVIEWED), OLD)
    plan = jobs.JobScriptPlan("install", _sha(REVIEWED), REVIEWED)
    jobs.bind(command_home, OLDER, plan, command_home / "release-snapshots").install()
    (_evidence(command_home) / "receipt.json").write_bytes(b"damaged")
    # This batch keeps the valid install descriptor unchanged: its trees ask for no move.
    host = _tree_host(_batch_trees(repo, INSTALL, {"other.txt": b"x"}), recovered.NEW)

    code = recovered._command(monkeypatch, host, "recover", str(batch_id))

    assert code == release_unit.RESTORED_EXIT_STATUS and host.calls == recovered.RESTORE
    assert recovered._batch(batch_id)["outcome"] == "restored" and _state(command_home)[0] == REVIEWED


def test_the_second_forward_move_of_tier_2_refuses_without_its_saved_prior_file(root, repo):
    pins = _versions(repo, {}, INSTALL)
    _prior_file(root)
    _authorize(root, pins.new, _sha(REVIEWED), OLD)
    prior, host = _state(root), Host(root, pins)
    # The saved prior bytes are lost once PREV started on the back move.
    host.hooks["start 2"] = lambda: (_evidence(root) / f"{pins.new}.prior").unlink()

    result, host = _release(root, pins, _bind(root, repo, pins), tier=2, host=host)

    published = (REVIEWED, 0o700, os.geteuid(), os.getegid())
    assert result.outcome == "restored" and _state(root) == prior
    assert host.starts == [(pins.new, published), (pins.prev, prior), (pins.prev, prior)]  # no NEW again


@pytest.mark.parametrize("prior", [OLD, None], ids=["prior-file", "prior-absence"])
def test_a_restore_whose_folder_flush_keeps_failing_stays_failed_on_every_attempt(
    command_home, repo, monkeypatch, prior
):
    from agent import estop

    batch_id = recovered._stopped_midway()
    recovered._snapshots(command_home, f"config/{recovered.NEW}")
    before = _installed_for_recovery(command_home, prior)
    folder, real = os.stat(_destination(command_home).parent), os.fsync

    def fsync(fd):
        found = os.fstat(fd)
        if (found.st_dev, found.st_ino) == (folder.st_dev, folder.st_ino):
            raise OSError(errno.EIO, "synthetic flush failure of the job script's folder")
        return real(fd)

    monkeypatch.setattr(os, "fsync", fsync)
    trees = _batch_trees(repo, {}, INSTALL)
    for attempt, head in enumerate((recovered.NEW, recovered.PREV), start=1):
        host = _tree_host(trees, recovered.NEW, head=head)

        code = recovered._command(monkeypatch, host, "recover", str(batch_id))

        assert code == 1 and host.calls == recovered.RESTORE[:-1], attempt  # PREV never starts
        assert recovered._batch(batch_id)["outcome"] == "failed" and estop.is_engaged()
        assert _state(command_home) == before  # the prior state is visible, but not proved durable


# Review round 3: evidence lost after the move began, in the running release (f9b06aab) and before
# the second forward move of tier 2 (9ee5d4ac); the pinned files read byte for byte (6a4c2e55);
# the release identity looked up in one place, behind a capability check (fdb0cad1).


def _listing(root: Path) -> list[str] | None:
    """The names in the evidence folder, or None when the folder is gone."""
    folder = _evidence(root)
    return sorted(path.name for path in folder.iterdir()) if folder.exists() else None


def _lose(root: Path, new: str, what: str) -> list[str] | None:
    """Lose evidence of the move of ``new``: its record, every file of its attempt, or the whole
    evidence folder. Returns what the folder holds right after."""
    if what == "whole-folder":
        shutil.rmtree(_evidence(root))
    else:
        suffixes = (".json",) if what == "record" else (".attempt", ".json", ".prior", ".published")
        for suffix in suffixes:
            (_evidence(root) / f"{new}{suffix}").unlink(missing_ok=True)
    return _listing(root)


@pytest.mark.parametrize("lost", ["record", "attempt-files", "whole-folder"])
def test_the_registered_release_whose_evidence_is_lost_after_publication_never_starts_prev(
    run_home, repo, monkeypatch, capsys, lost
):
    from agent import estop

    pins = _versions(repo, {}, INSTALL)
    _prior_file(run_home)
    _authorize(run_home, pins.new, _sha(REVIEWED), OLD)
    host = CommandHost(run_home, repo, pins)
    host.unhealthy = {pins.new}  # NEW does not read back once the script is published
    host.hooks["restore_config"] = lambda: _lose(run_home, pins.new, lost)  # during the rollback

    code = _run_command(monkeypatch, run_home, repo, pins, host)

    published = (REVIEWED, 0o700, os.geteuid(), os.getegid())
    out = capsys.readouterr().out
    assert code == 1 and estop.is_engaged() and _batches()[0]["state"] == "failed"
    assert host.starts == [(pins.new, published)]  # PREV never starts with NEW's script
    assert _state(run_home) == published  # the live file is kept for a person
    assert "the units were not started on PREV: the job script was not restored" in out
    assert _sha(REVIEWED) not in out and _sha(OLD) not in out


class StopHookHost(CommandHost):
    """CommandHost whose unit stops run the hook of their number too."""

    def stop_units(self, units):
        super().stop_units(units)
        self._hook(f"stop {self.stops}")


@pytest.mark.parametrize("lost", ["record", "attempt-files", "whole-folder"])
@pytest.mark.parametrize("when", ["after-the-back-move", "before-the-second-forward-move"])
def test_the_registered_tier_2_release_never_begins_its_lost_transaction_again(
    run_home, repo, monkeypatch, when, lost
):
    from agent import estop

    pins = _versions(repo, {}, INSTALL)
    _prior_file(run_home)
    _authorize(run_home, pins.new, _sha(REVIEWED), OLD)
    prior, host, left = _state(run_home), StopHookHost(run_home, repo, pins), []
    # The evidence is lost once PREV started on the back move, or as the second forward move stops
    # the units; the original authorization and the visible baseline stay.
    hook = "start 2" if when == "after-the-back-move" else "stop 4"
    host.hooks[hook] = lambda: left.append(_lose(run_home, pins.new, lost))

    code = _run_command(monkeypatch, run_home, repo, pins, host, tier=2)

    published = (REVIEWED, 0o700, os.geteuid(), os.getegid())
    assert code == 1 and estop.is_engaged() and _batches()[0]["state"] == "failed"
    assert host.starts == [(pins.new, published), (pins.prev, prior)]  # NEW never starts again
    assert _state(run_home) == prior
    assert len(left) == 1 and _listing(run_home) == left[0]  # nothing begun, written or created again


def _stored(repo: Path, commit: str, path: str) -> bytes:
    done = subprocess.run(
        ["git", "-C", str(repo), "cat-file", "blob", f"{commit}:{path}"], capture_output=True, check=True
    )
    return done.stdout


def _carriage(repo: Path, carriage: str) -> tuple[bytes, dict]:
    """A reviewed script and NEW's files for it, holding a carriage return the accepted tree keeps
    under the repository's line-ending rules: the descriptor's last byte, or one in a comment of
    the script."""
    (repo / ".gitattributes").write_text("*.sh text eol=lf\n*.json text eol=lf\n")
    script = b"#!/bin/sh\n# reviewed\r in one comment\necho reviewed\n" if carriage == "script" else REVIEWED
    descriptor = _install(_sha(script)) + (b"\r" if carriage == "descriptor" else b"")
    return script, {jobs.DESCRIPTOR: descriptor, jobs.SOURCE: script}


@pytest.mark.parametrize("carriage", ["descriptor", "script"])
def test_the_registered_release_reads_the_pinned_files_byte_for_byte(run_home, repo, monkeypatch, carriage):
    script, files = _carriage(repo, carriage)
    pins = _versions(repo, {}, files)
    assert [_stored(repo, pins.new, name) for name in files] == list(files.values())  # kept as stored
    _prior_file(run_home)
    _authorize(run_home, pins.new, _sha(script), OLD)
    host = CommandHost(run_home, repo, pins)

    code = _run_command(monkeypatch, run_home, repo, pins, host)

    assert code == 0 and _batches()[0]["state"] == "released"
    assert _state(run_home) == (script, 0o700, os.geteuid(), os.getegid())


@pytest.mark.parametrize("carriage", ["descriptor", "script"])
def test_the_recovery_command_reads_the_pinned_files_byte_for_byte(command_home, repo, monkeypatch, carriage):
    script, files = _carriage(repo, carriage)
    batch_id = recovered._stopped_midway()
    recovered._snapshots(command_home, f"config/{recovered.NEW}")
    _prior_file(command_home)
    before = _state(command_home)
    _authorize(command_home, recovered.NEW, _sha(script), OLD)
    plan = jobs.JobScriptPlan("install", _sha(script), script)
    jobs.bind(command_home, recovered.NEW, plan, command_home / "release-snapshots").install()
    host = _tree_host(_batch_trees(repo, {}, files), recovered.NEW)  # NEW does not read back

    code = recovered._command(monkeypatch, host, "recover", str(batch_id))

    assert code == release_unit.RESTORED_EXIT_STATUS
    assert host.calls == recovered.RESTORE and _state(command_home) == before
    assert recovered._batch(batch_id)["outcome"] == "restored"


def test_the_release_identity_is_looked_up_behind_one_capability_check():
    """The effective user and group come from one lookup, which takes the system as data and
    refuses on a system without them."""

    class WithoutIdentity:  # an os module with no effective user or group, as on Windows
        pass

    class WithIdentity:
        geteuid = staticmethod(lambda: 1000)
        getegid = staticmethod(lambda: 100)

    with pytest.raises(jobs.JobScriptRefused, match="no effective user and group"):
        jobs._release_identity(WithoutIdentity)
    assert jobs._release_identity(WithIdentity) == (1000, 100)
    assert jobs._release_identity() == (os.geteuid(), os.getegid())


# Review round 4: the checkout of PREV proved before its script and its start (bb95183b), a move
# that never began proved against its binding before PREV starts (663a0f9f), and the default
# snapshot root required of every recovery of a move, as of its release (712243b0).


class CheckoutFailsHost(CommandHost):
    """CommandHost whose checkout of PREV fails with an I/O error, once ``failure`` broke the
    forward move after its checkout to NEW: the environment sync, or NEW's readback."""

    def __init__(self, root: Path, repo: Path, pins: Pins, failure: str) -> None:
        super().__init__(root, repo, pins)
        self.failure = failure
        if failure == "readback":
            self.unhealthy = {pins.new}

    def sync_environment(self):
        if self.failure == "sync":
            raise RuntimeError("synthetic environment sync failure")

    def checkout(self, commit):
        if commit == self.pins.prev:
            raise OSError(errno.EIO, "synthetic checkout failure")
        super().checkout(commit)


class CheckoutFailsTreeHost(TreeHost):
    """TreeHost whose checkout of PREV fails with an I/O error, noted like any checkout."""

    def checkout(self, commit):
        if commit == recovered.PREV:
            self.calls.append(f"checkout {commit}")
            raise OSError(errno.EIO, "synthetic checkout failure")
        super().checkout(commit)


class CheckoutStaysTreeHost(TreeHost):
    """TreeHost whose checkout of PREV goes through without moving: the checkout stays at NEW."""

    def checkout(self, commit):
        self.calls.append(f"checkout {commit}")
        if commit != recovered.PREV:
            self.head = commit


@pytest.mark.parametrize("failure", ["sync", "readback"])
def test_the_registered_release_never_starts_a_checkout_with_the_other_versions_script(
    run_home, repo, monkeypatch, capsys, failure
):
    from agent import estop

    pins = _versions(repo, {}, INSTALL)
    _prior_file(run_home)
    _authorize(run_home, pins.new, _sha(REVIEWED), OLD)
    host = CheckoutFailsHost(run_home, repo, pins, failure)

    code = _run_command(monkeypatch, run_home, repo, pins, host)

    published = (REVIEWED, 0o700, os.geteuid(), os.getegid())
    out = capsys.readouterr().out
    assert code == 1 and estop.is_engaged() and _batches()[0]["state"] == "failed"
    assert host.head == pins.new and _state(run_home) == published  # NEW's checkout keeps NEW's script
    assert host.starts == ([] if failure == "sync" else [(pins.new, published)])  # never PREV's script
    assert "the job script was not restored: the checkout of PREV failed" in out
    assert "the units were not started on PREV: the job script was not restored" in out
    assert _sha(REVIEWED) not in out and _sha(OLD) not in out


class StuckCheckoutHost(CommandHost):
    """CommandHost whose checkout to NEW goes through without moving: the checkout stays at PREV."""

    def checkout(self, commit):
        if commit != self.pins.new:
            super().checkout(commit)


def test_the_registered_release_starts_nothing_on_a_checkout_that_did_not_reach_new(run_home, repo, monkeypatch):
    pins = _versions(repo, {}, INSTALL)
    _prior_file(run_home)
    _authorize(run_home, pins.new, _sha(REVIEWED), OLD)
    prior, host = _state(run_home), StuckCheckoutHost(run_home, repo, pins)

    code = _run_command(monkeypatch, run_home, repo, pins, host)

    assert code == release_unit.RESTORED_EXIT_STATUS and _batches()[0]["outcome"] == "restored"
    assert host.starts == [(pins.prev, prior)]  # PREV's checkout never starts with NEW's script
    assert _state(run_home) == prior


def test_a_release_without_a_script_move_keeps_its_restore_after_a_failed_checkout(run_home, repo, monkeypatch):
    pins = _versions(repo, {}, {"other.txt": b"change"})
    _prior_file(run_home)
    prior = _state(run_home)
    host = CheckoutFailsHost(run_home, repo, pins, "sync")

    code = _run_command(monkeypatch, run_home, repo, pins, host)

    assert code == 1 and _batches()[0]["state"] == "failed"
    assert host.starts == [(pins.new, prior)]  # as before: the restore takes every step


@pytest.mark.parametrize("command", ["recover", "run"])
@pytest.mark.parametrize("checkout", ["fails", "stays-at-new"])
def test_a_recovery_whose_checkout_of_prev_is_not_proved_keeps_news_script_and_starts_nothing(
    command_home, repo, monkeypatch, capsys, checkout, command
):
    from agent import estop

    batch_id = recovered._stopped_midway()
    recovered._snapshots(command_home, f"config/{recovered.NEW}")
    _installed_for_recovery(command_home)
    published = _state(command_home)
    kind = CheckoutFailsTreeHost if checkout == "fails" else CheckoutStaysTreeHost
    host = _tree_host(_batch_trees(repo, {}, INSTALL), recovered.NEW, kind=kind)

    code = recovered._command(monkeypatch, host, command, str(batch_id))

    out = capsys.readouterr().out
    assert code == 1 and estop.is_engaged() and recovered._batch(batch_id)["outcome"] == "failed"
    assert host.calls == recovered.RESTORE[:-1]  # the units never start
    assert host.head == recovered.NEW and _state(command_home) == published  # NEW's script stays
    reason = {
        "fails": "the job script was not restored: the checkout of PREV failed",
        "stays-at-new": f"the checkout is at {recovered.NEW}, not {recovered.PREV}: no unit starts",
    }[checkout]
    assert reason in out and "the units were not started on PREV: the job script was not restored" in out


@pytest.mark.parametrize("fault", ["read-error", "drift", "receipt"])
def test_the_registered_release_proves_a_move_that_never_began_before_prev_starts(
    run_home, repo, monkeypatch, capsys, fault
):
    from agent import estop

    pins = _versions(repo, {}, INSTALL)
    _prior_file(run_home)
    _authorize(run_home, pins.new, _sha(REVIEWED), OLD)
    prior, host = _state(run_home), StopHookHost(run_home, repo, pins)
    real = jobs._read_all

    def unreadable(fd):  # the live job script can no longer be read; the evidence still can
        if os.readlink(f"/proc/self/fd/{fd}").endswith(f"/{jobs.FILE}"):
            raise OSError(errno.EIO, "synthetic read failure of the job script")
        return real(fd)

    def damaged_receipt():
        receipt = _evidence(run_home) / "receipt.json"
        receipt.write_bytes(b"damaged")
        receipt.chmod(0o600)

    faults = {
        "read-error": lambda: monkeypatch.setattr(jobs, "_read_all", unreadable),
        "drift": lambda: _destination(run_home).write_bytes(OTHER),
        "receipt": damaged_receipt,
    }
    host.hooks["stop 1"] = faults[fault]  # after the first unit stop, before the forward move

    code = _run_command(monkeypatch, run_home, repo, pins, host)

    out = capsys.readouterr().out
    assert code == 1 and estop.is_engaged() and _batches()[0]["state"] == "failed"
    assert host.starts == []  # PREV never starts on a script state that nothing proves
    assert _listing(run_home) == ["authorization.json", *(["receipt.json"] if fault == "receipt" else [])]
    assert _state(run_home)[0] == (OTHER if fault == "drift" else OLD) and _state(run_home)[1:] == prior[1:]
    assert "the units were not started on PREV: the job script was not restored" in out
    assert _sha(REVIEWED) not in out and _sha(OLD) not in out


@pytest.mark.parametrize("command", ["recover", "run"])
@pytest.mark.parametrize("batch", ["move", "no-move"])
def test_a_recovery_under_a_custom_snapshot_root_refuses_a_move_before_any_host_step(
    command_home, repo, monkeypatch, tmp_path, capsys, batch, command
):
    from agent import estop

    batch_id = recovered._stopped_midway()
    custom = tmp_path / "elsewhere"
    recovered._snapshots(custom, f"config/{recovered.NEW}")  # an otherwise valid configuration snapshot
    settings = {**recovered.SETTINGS, "snapshot_dir": str(custom / "release-snapshots")}
    (command_home / "config.yaml").write_text(yaml.safe_dump({"release": settings}))
    if batch == "move":  # the move's transaction, below the default snapshot root
        _installed_for_recovery(command_home)
    else:
        _prior_file(command_home)
    before = _state(command_home)
    new_files = INSTALL if batch == "move" else {"other.txt": b"x"}
    host = _tree_host(_batch_trees(repo, {}, new_files), recovered.NEW)

    code = recovered._command(monkeypatch, host, command, str(batch_id))

    out = capsys.readouterr().out
    assert _state(command_home) == before
    if batch == "no-move":  # the trees ask for nothing: the recovery is as before
        assert code == release_unit.RESTORED_EXIT_STATUS and host.calls == recovered.RESTORE
        assert recovered._batch(batch_id)["outcome"] == "restored"
        return
    assert code == 1 and host.calls == [] and estop.is_engaged()
    assert recovered._batch(batch_id)["outcome"] == "failed"
    assert "a job script move needs the default snapshot root" in out


# Review round 5: with a script move, every start of the units follows one shared proof, made after
# the last write: the checkout and that version's script state, with its receipt and NEW's rollback
# evidence (JobScriptMove.holds). A failed proof skips the start, and a restore whose proof failed
# stays failed whatever a later readback finds.

PUBLISHED = (REVIEWED, 0o700, os.geteuid(), os.getegid())


def _unreadable(monkeypatch, name: str, *, once: bool = False) -> None:
    """From now on, each read of the private or destination file ``name`` fails with an I/O error,
    or only the next one with ``once``; every other file still reads."""
    real, left = jobs._read_all, [1 if once else -1]

    def read_all(fd):
        if left[0] and os.readlink(f"/proc/self/fd/{fd}").endswith(f"/{name}"):
            left[0] -= 1
            raise OSError(errno.EIO, "synthetic read failure")
        return real(fd)

    monkeypatch.setattr(jobs, "_read_all", read_all)


def _after_the_restore(monkeypatch, *, once: bool = False) -> None:
    """Once the first restore of the script has written its receipt, its last write, the restored
    file becomes unreadable (``once``: for one read)."""
    real = jobs._set_receipt

    def receipt(evidence, transaction, *, only_from=None):
        real(evidence, transaction, only_from=only_from)
        if only_from is not None:  # the restore's receipt
            monkeypatch.setattr(jobs, "_set_receipt", real)
            _unreadable(monkeypatch, jobs.FILE, once=once)

    monkeypatch.setattr(jobs, "_set_receipt", receipt)


class RouteHookHost(StopHookHost):
    """StopHookHost whose route writes, the last write of each forward move, run the hook of their
    number too."""

    routes = 0

    def write_route_entries(self):
        self.routes += 1
        self._hook(f"routes {self.routes}")


def _noted(events: list, name: str, real):
    def noted(move, *args):
        events.append((name, *args))
        return real(move, *args)

    return noted


def test_the_registered_tier_2_release_proves_each_start_after_its_last_write(run_home, repo, monkeypatch):
    pins = _versions(repo, {}, INSTALL)
    _prior_file(run_home)
    _authorize(run_home, pins.new, _sha(REVIEWED), OLD)
    events: list[tuple] = []

    class Noted(CommandHost):
        def write_route_entries(self):
            events.append(("routes",))

        def start_units(self, units):
            events.append(("start", self.head))
            super().start_units(units)

    prior, host = _state(run_home), Noted(run_home, repo, pins)
    for name in ("install", "restore", "holds"):
        monkeypatch.setattr(jobs.JobScriptMove, name, _noted(events, name, getattr(jobs.JobScriptMove, name)))

    code = _run_command(monkeypatch, run_home, repo, pins, host, tier=2)

    assert code == 0 and _batches()[0]["state"] == "released"
    assert host.starts == [(pins.new, PUBLISHED), (pins.prev, prior), (pins.new, PUBLISHED), (pins.new, PUBLISHED)]
    # Each start right after its own version's proof, which follows the last write; each readback
    # reads the state once more.
    forward = [("install",), ("routes",), ("holds", pins.new), ("start", pins.new), ("holds", pins.new)]
    back = [("restore",), ("holds", pins.prev), ("start", pins.prev), ("holds", pins.prev)]
    closing = [("holds", pins.new), ("start", pins.new), ("holds", pins.new)]
    assert events == forward + back + forward + closing


@pytest.mark.parametrize("read", ["published-file", "rollback-copy"])
@pytest.mark.parametrize("when", ["first-forward", "second-forward", "closing-start"])
def test_the_registered_release_never_starts_new_on_a_script_state_it_cannot_prove(
    run_home, repo, monkeypatch, capsys, when, read
):
    from agent import estop

    pins = _versions(repo, {}, INSTALL)
    _prior_file(run_home)
    _authorize(run_home, pins.new, _sha(REVIEWED), OLD)
    prior, host = _state(run_home), RouteHookHost(run_home, repo, pins)
    name = jobs.FILE if read == "published-file" else f"{pins.new}.prior"
    if when == "closing-start":  # once the forward move read back, before the closing start
        real = release_runner._read_back

        def read_back(*args, **kwargs):
            readback = real(*args, **kwargs)
            monkeypatch.setattr(release_runner, "_read_back", real)
            _unreadable(monkeypatch, name)
            return readback

        monkeypatch.setattr(release_runner, "_read_back", read_back)
    else:  # once the route entries, the forward move's last write, are written
        number = 1 if when == "first-forward" else 2
        host.hooks[f"routes {number}"] = lambda: _unreadable(monkeypatch, name)

    code = _run_command(monkeypatch, run_home, repo, pins, host, tier=2 if when == "second-forward" else 1)

    out = capsys.readouterr().out
    assert code == 1 and estop.is_engaged() and _batches()[0]["state"] == "failed"
    assert host.starts == {  # no start of NEW after the fault, and PREV never starts on an unproved restore
        "first-forward": [],
        "second-forward": [(pins.new, PUBLISHED), (pins.prev, prior)],
        "closing-start": [(pins.new, PUBLISHED)],
    }[when]
    assert _state(run_home) == PUBLISHED  # the published file is kept for a person
    assert "the units were not started on PREV: the job script was not restored" in out
    assert _sha(REVIEWED) not in out and _sha(OLD) not in out


@pytest.mark.parametrize("path", ["tier-2-back", "automatic-rollback", "recover", "run-resumes-recovery"])
def test_prev_never_starts_once_its_restored_script_cannot_be_proved(run_home, repo, monkeypatch, capsys, path):
    from agent import estop

    if path in ("recover", "run-resumes-recovery"):
        batch_id = recovered._stopped_midway()
        recovered._snapshots(run_home, f"config/{recovered.NEW}")
        prior = _installed_for_recovery(run_home)
        host = _tree_host(_batch_trees(repo, {}, INSTALL), recovered.NEW)  # NEW does not read back
        _after_the_restore(monkeypatch)

        code = recovered._command(monkeypatch, host, "recover" if path == "recover" else "run", str(batch_id))

        assert host.calls == recovered.RESTORE[:-1]  # the units never start
        outcome = recovered._batch(batch_id)["outcome"]
    else:
        pins = _versions(repo, {}, INSTALL)
        _prior_file(run_home)
        _authorize(run_home, pins.new, _sha(REVIEWED), OLD)
        prior, host = _state(run_home), CommandHost(run_home, repo, pins)
        if path == "automatic-rollback":
            host.unhealthy = {pins.new}
        _after_the_restore(monkeypatch)

        code = _run_command(monkeypatch, run_home, repo, pins, host, tier=2 if path == "tier-2-back" else 1)

        assert host.starts == [(pins.new, PUBLISHED)]  # PREV never starts
        outcome = _batches()[0]["state"]
    out = capsys.readouterr().out
    assert code == 1 and estop.is_engaged() and outcome == "failed"
    assert _state(run_home) == prior  # the prior file is back in place, but nothing proves it
    assert "the units were not started on PREV" in out
    assert _sha(REVIEWED) not in out and _sha(OLD) not in out


def test_a_restore_whose_proof_failed_is_never_restored_by_a_later_readback(run_home, repo, monkeypatch, capsys):
    from agent import estop

    pins = _versions(repo, {}, INSTALL)
    _prior_file(run_home)
    _authorize(run_home, pins.new, _sha(REVIEWED), OLD)
    prior, host = _state(run_home), CommandHost(run_home, repo, pins)
    host.unhealthy = {pins.new}
    _after_the_restore(monkeypatch, once=True)  # only the proof's read fails; the readback's holds

    code = _run_command(monkeypatch, run_home, repo, pins, host)

    out = capsys.readouterr().out
    assert code == 1 and estop.is_engaged() and _batches()[0]["state"] == "failed"
    assert host.starts == [(pins.new, PUBLISHED)] and _state(run_home) == prior
    assert f"Readback 2 of 2, expecting {pins.prev}: held" in out
    assert "the units were not started on PREV: the job script's restore was not proved" in out
