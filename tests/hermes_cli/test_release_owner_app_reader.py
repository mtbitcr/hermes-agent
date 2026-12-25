"""Card 9a: the live owner app reader, read against a stand-in for docker and a real bare copy.

The stand-in is the only docker on PATH, so no test can reach a real container tool, and no test
makes a network call. The copy is a real bare repository made by git under tmp_path. The platform
reader is a stub. Every read of the class is asserted to be a read.
"""

from __future__ import annotations

import builtins
import inspect
import json
import shutil
import socket
import subprocess
import sys
import typing
from collections import namedtuple
from pathlib import Path

import pytest

from hermes_cli import (
    kanban_delivery_github,
    release_host,
    release_host_actions,
    release_owner_app_host,
    release_owner_app_source,
)
from hermes_cli import release_owner_app_reader as reader_module
from hermes_cli.release_guards import MIN_FREE_DISK_BYTES, Pins, RecordedMerge
from hermes_cli.release_host import LiveHostReader
from hermes_cli.release_host_actions import READBACK_TIMEOUT_SECONDS
from hermes_cli.release_owner_app_guards import IMAGE, OwnerAppReader, prepare
from hermes_cli.release_owner_app_reader import LiveOwnerAppReader
from tests.hermes_cli._kanban_fence_support import DEFAULT_GIT_IDENTITY, git, make_git_repo

CONTAINER = "stand-in-workspace"
LABEL = "org.opencontainers.image.revision"
RUNNING_LABEL, RUNNING_IMAGE = "1" * 40, f"{IMAGE}:{'1' * 40}"
GiB = 1024**3
INSPECT = ["inspect", "--type", "container", CONTAINER]
INFO = ["info", "--format", "{{.DockerRootDir}}"]
LOCK = "tools/page-check/package-lock.json"
# What a failed docker call writes to stderr: none of it may reach a message or a return value.
SECRET = "stand-in-docker-secret-text"

# The stand-in docker. It records each call as one JSON line, then answers as its plan says for the
# command: the exit code, stdout as hex, stderr, and a time to sleep first. A call that is neither of
# the two reads of the class is refused with exit 2, and so is seen in the record.
STAND_IN_DOCKER = r'''
import json
import os
import sys
import time

args = sys.argv[1:]
with open(os.environ["STAND_IN_DOCKER_CALLS"], "a", encoding="utf-8") as calls:
    calls.write(json.dumps(args) + "\n")
with open(os.environ["STAND_IN_DOCKER_PLAN"], encoding="utf-8") as plan_file:
    plan = json.load(plan_file)
reply = plan.get(args[0] if args else "")
if reply is None or args != reply["args"]:
    sys.stderr.write("stand-in docker refused: " + " ".join(args))
    sys.exit(2)
time.sleep(reply.get("sleep", 0))
sys.stdout.buffer.write(bytes.fromhex(reply.get("stdout_hex", "")))
sys.stderr.write(reply.get("stderr", ""))
sys.exit(reply.get("code", 0))
'''


class StandIn:
    """The stand-in docker's plan and the calls it saw, read from and written to its files."""

    def __init__(self, directory: Path) -> None:
        self.plan_file = directory / "docker-plan.json"
        self.calls_file = directory / "docker-calls.jsonl"
        self.plan: dict = {}

    def reply(self, command, args, stdout=b"", *, code=0, stderr="", sleep=0) -> None:
        self.plan[command] = {
            "args": args, "stdout_hex": stdout.hex(), "code": code, "stderr": stderr, "sleep": sleep,
        }
        self.plan_file.write_text(json.dumps(self.plan), encoding="utf-8")

    def container(self, record=None, **changes) -> None:
        """The container record docker inspect prints: one record, in a list."""
        record = running_record() if record is None else record
        self.reply("inspect", INSPECT, json.dumps([{**record, **changes}], ensure_ascii=False).encode())

    def root_dir(self, printed: str | bytes) -> None:
        data = printed if isinstance(printed, bytes) else printed.encode("utf-8")
        self.reply("info", INFO, data)

    def calls(self) -> list[list[str]]:
        if not self.calls_file.exists():
            return []
        return [json.loads(line) for line in self.calls_file.read_text(encoding="utf-8").splitlines()]


def running_record(*, label=RUNNING_LABEL, image=RUNNING_IMAGE) -> dict:
    return {
        "Id": "the-owner-app",
        "Config": {"Image": image, "Labels": {LABEL: label, "other": "x"}},
        "State": {"Running": True, "Status": "running"},
    }


@pytest.fixture(autouse=True)
def docker(tmp_path, monkeypatch) -> StandIn:
    """The stand-in docker is the only docker on PATH, holding the running owner app container."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "docker").write_text(f"#!{sys.executable}\n{STAND_IN_DOCKER}", encoding="utf-8")
    (bin_dir / "docker").chmod(0o755)
    (bin_dir / "git").symlink_to(shutil.which("git"))  # git alone beside it, for the copy's reads
    monkeypatch.setenv("PATH", str(bin_dir))
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", "/dev/null")
    monkeypatch.setenv("GIT_CONFIG_SYSTEM", "/dev/null")
    # Every repository made here starts with automatic maintenance off: its lock file can come or go between two looks.
    template = tmp_path / "git-template"
    template.mkdir()
    (template / "config").write_text("[maintenance]\n\tauto = false\n[receive]\n\tautogc = false\n", encoding="utf-8")
    monkeypatch.setenv("GIT_TEMPLATE_DIR", str(template))
    stand_in = StandIn(tmp_path)
    monkeypatch.setenv("STAND_IN_DOCKER_PLAN", str(stand_in.plan_file))
    monkeypatch.setenv("STAND_IN_DOCKER_CALLS", str(stand_in.calls_file))
    stand_in.container()
    (tmp_path / "docker-root").mkdir()
    stand_in.root_dir(f"{tmp_path / 'docker-root'}\n")
    return stand_in


class StubPlatform:
    """The platform's reader as the class asks it: the fields it copies, and the three reads."""

    def __init__(self, tmp_path: Path) -> None:
        self.root_home = tmp_path / "root"
        self.units = {"gateway": "hermes-gateway"}
        self.snapshot_root = tmp_path / "snapshots"
        self.snapshot_name = "new-snapshot"
        self.names: list[str] = ["old", "newest"]
        self.sizes = {"old": 5, "newest": 7 * GiB}
        self.environment: int | None = 2 * GiB
        self.asked: list[tuple] = []

    def snapshots(self):
        self.asked.append(("snapshots",))
        return self.names

    def snapshot_bytes(self, name):
        self.asked.append(("snapshot_bytes", name))
        return self.sizes[name]

    def environment_snapshot_bytes(self):
        self.asked.append(("environment_snapshot_bytes",))
        return self.environment


def _merge(work: Path, name: str, path: str | None = None) -> str:
    git(work, "checkout", "-b", name)
    target = work / (path or f"{name}.txt")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(f"{name}\n", encoding="utf-8")
    git(work, "add", str(target.relative_to(work)))
    git(work, "commit", "-m", name, author=DEFAULT_GIT_IDENTITY)
    git(work, "checkout", "main")
    git(work, "merge", "--no-ff", "-m", f"merge {name}", name, author=DEFAULT_GIT_IDENTITY)
    return git(work, "rev-parse", "HEAD")


class Copy:
    """A real bare copy of the owner app, as fetch_source leaves it: one ref, refs/heads/fetched."""

    def __init__(self, tmp_path: Path) -> None:
        self.path = tmp_path / "copy.git"
        work = tmp_path / "work"
        git(tmp_path, "init", "--bare", "--initial-branch=main", str(self.path))
        self.prev = make_git_repo(work)
        self.one = _merge(work, "one")
        self.two = _merge(work, "two")
        self.lock = _merge(work, "lock", LOCK)
        git(work, "push", str(self.path), "main:refs/heads/fetched")
        self.work = work

    def merges(self) -> tuple[RecordedMerge, ...]:
        def merge(commit: str) -> RecordedMerge:
            parents = git(self.path, "rev-list", "--parents", "--no-walk", commit).split()[1:]
            return RecordedMerge(commit, parents[0], parents[1], git(self.path, "rev-parse", f"{commit}^{{tree}}"))

        return merge(self.one), merge(self.two), merge(self.lock)


@pytest.fixture
def copy(tmp_path, monkeypatch) -> Copy:
    made = Copy(tmp_path)
    monkeypatch.setattr(reader_module, "copy_path", lambda: made.path)
    return made


@pytest.fixture
def platform(tmp_path) -> StubPlatform:
    return StubPlatform(tmp_path)


def make(platform, recorded=(), *, container=CONTAINER, label=LABEL) -> LiveOwnerAppReader:
    return LiveOwnerAppReader(container=container, label=label, platform=platform, recorded=recorded)


@pytest.fixture
def reader(copy, platform) -> LiveOwnerAppReader:
    return make(platform, [copy.one, copy.two])


def tree_bytes(root: Path) -> dict[str, bytes | None]:
    return {
        str(path.relative_to(root)): (path.read_bytes() if path.is_file() else None)
        for path in sorted(root.rglob("*"))
    }


def spy_subprocess(monkeypatch, *, raises: BaseException | None = None) -> list[tuple]:
    """Record each subprocess.run of the class as (argv, timeout), and run it as it is, or raise."""
    calls: list[tuple] = []
    real_run = subprocess.run

    def run(argv, **options):
        calls.append((list(argv), options.get("timeout")))
        if raises is not None:
            raise raises
        return real_run(argv, **options)

    monkeypatch.setattr(subprocess, "run", run)
    return calls


def free_space(monkeypatch, free: int = 50 * GiB) -> list[str]:
    """Replace shutil.disk_usage with a fixed answer, recording the paths asked."""
    paths: list[str] = []
    usage = namedtuple("usage", "total used free")

    def disk_usage(path):
        paths.append(path)
        return usage(free * 2, free, free)

    monkeypatch.setattr(shutil, "disk_usage", disk_usage)
    return paths


# Point 13: the rule of one class.


def test_the_loaded_module_defines_one_class_and_no_other_class_or_function():
    own = [
        name
        for name, value in vars(reader_module).items()
        if (inspect.isclass(value) or inspect.isroutine(value))
        and getattr(value, "__module__", None) == reader_module.__name__
    ]
    assert own == ["LiveOwnerAppReader"]


def test_the_class_has_the_signature_of_point_13():
    parameters = inspect.signature(LiveOwnerAppReader).parameters
    assert list(parameters) == ["container", "label", "platform", "recorded"]
    assert all(p.kind is inspect.Parameter.KEYWORD_ONLY for p in parameters.values())


def test_the_class_has_each_method_of_the_protocol_with_its_parameters():
    names = [name for name in vars(OwnerAppReader) if not name.startswith("_")]
    assert len(names) == 12
    for name in names:
        wanted, held = getattr(OwnerAppReader, name), getattr(LiveOwnerAppReader, name)
        assert inspect.isfunction(held), name
        wanted_signature, held_signature = inspect.signature(wanted), inspect.signature(held)
        assert [(p.name, p.kind, p.default) for p in held_signature.parameters.values()] == [
            (p.name, p.kind, p.default) for p in wanted_signature.parameters.values()
        ], name
        assert typing.get_type_hints(held)["return"] == typing.get_type_hints(wanted)["return"], name


def test_the_class_is_used_as_the_protocol_without_inheriting_it(reader):
    assert OwnerAppReader not in LiveOwnerAppReader.__mro__

    def asked(host: OwnerAppReader) -> tuple:
        return host.running_image(), host.on_main("f" * 40)

    assert asked(reader) == (RUNNING_IMAGE, False)


def test_construction_makes_a_copy_reader_with_the_platforms_fields(tmp_path, platform, monkeypatch):
    made: list[dict] = []

    class Recording:
        def __init__(self, **fields):
            made.append(fields)

    monkeypatch.setattr(reader_module, "copy_path", lambda: tmp_path / "the-copy.git")
    monkeypatch.setattr(reader_module, "LiveHostReader", Recording)
    make(platform, ["a"])
    assert made == [
        {
            "checkout": tmp_path / "the-copy.git",
            "root_home": platform.root_home,
            "units": platform.units,
            "snapshot_root": platform.snapshot_root,
            "snapshot_name": platform.snapshot_name,
        }
    ]


def test_the_copy_reader_is_a_live_host_reader_of_the_copy(copy, platform):
    held = [v for v in vars(make(platform)).values() if isinstance(v, LiveHostReader)]
    assert [(h.checkout, h.root_home, h.snapshot_root, h.snapshot_name) for h in held] == [
        (copy.path, platform.root_home, platform.snapshot_root, platform.snapshot_name)
    ]


def test_recorded_is_kept_as_a_frozenset_when_made(copy, platform):
    recorded = [copy.one]
    reader = make(platform, recorded)
    recorded.append(copy.two)
    recorded.remove(copy.one)
    assert reader.on_main(copy.one) is True
    assert reader.on_main(copy.two) is False
    assert make(platform, iter([copy.one])).on_main(copy.one) is True  # any iterable, read once


def test_the_class_keeps_no_state_between_two_reads(docker, reader):
    assert reader.running_revision_label() == RUNNING_LABEL
    docker.container(State={"Running": False, "Status": "exited"})
    assert reader.running_revision_label() is None
    docker.container(running_record(label="3" * 40))
    assert reader.running_revision_label() == "3" * 40


# Point 14 a and b: the running container's label and image.


def test_a_running_container_gives_its_label_and_its_image(docker, reader):
    assert reader.running_revision_label() == RUNNING_LABEL
    assert reader.running_image() == RUNNING_IMAGE
    assert docker.calls() == [INSPECT, INSPECT]


def test_the_reads_use_the_container_and_label_the_caller_names(docker, platform):
    other = ["inspect", "--type", "container", "other-container"]
    docker.reply("inspect", other, json.dumps([{**running_record(), "Config": {
        "Image": "i:t", "Labels": {"my.label": "v"}}}]).encode())
    named = make(platform, container="other-container", label="my.label")
    assert (named.running_revision_label(), named.running_image()) == ("v", "i:t")
    assert docker.calls() == [other, other]


def test_the_inspect_read_has_the_readback_time_limit(reader, monkeypatch):
    seen: list[dict] = []
    real = reader_module._docker

    def spy(*args, **options):
        seen.append({"args": list(args), **options})
        return real(*args, **options)

    monkeypatch.setattr(reader_module, "_docker", spy)
    monkeypatch.setattr(release_owner_app_host, "_docker", spy)  # where _inspect finds it
    reader.running_revision_label()
    reader.running_image()
    reader.docker_free_bytes()
    assert READBACK_TIMEOUT_SECONDS == 10
    assert seen == [
        {"args": INSPECT, "timeout": READBACK_TIMEOUT_SECONDS},
        {"args": INSPECT, "timeout": READBACK_TIMEOUT_SECONDS},
        {"args": INFO, "timeout": READBACK_TIMEOUT_SECONDS},
    ]


def test_no_container_with_the_name_gives_none(docker, reader):
    docker.reply("inspect", INSPECT, code=1, stderr=f"Error: No such container: {CONTAINER}")
    assert reader.running_revision_label() is None
    assert reader.running_image() is None
    docker.reply("inspect", INSPECT, code=1, stderr="Error: No such object: x")
    assert reader.running_revision_label() is None


@pytest.mark.parametrize(
    "state",
    [{"Running": False, "Status": "exited"}, {"Running": False}, {}, {"Status": "created"}],
)
def test_a_container_that_does_not_run_gives_none(docker, reader, state):
    docker.container(State=state)
    assert reader.running_revision_label() is None
    assert reader.running_image() is None


@pytest.mark.parametrize(
    "state",
    [
        {"Running": True},
        {"Running": False, "Status": "running"},
        {"Running": True, "Restarting": True, "Status": "restarting"},
    ],
)
def test_a_container_docker_reads_as_running_answers_also_while_it_restarts(docker, reader, state):
    docker.container(State=state)
    assert reader.running_revision_label() == RUNNING_LABEL
    assert reader.running_image() == RUNNING_IMAGE


@pytest.mark.parametrize("labels", [None, {}, {"other": "x"}])
def test_missing_labels_or_a_missing_label_gives_none_and_the_image_still_reads(docker, reader, labels):
    record = running_record()
    record["Config"]["Labels"] = labels
    docker.container(record)
    assert reader.running_revision_label() is None
    assert reader.running_image() == RUNNING_IMAGE


def test_a_config_without_labels_or_image_gives_none(docker, reader):
    docker.container(Config={})
    assert reader.running_revision_label() is None
    assert reader.running_image() is None


def test_an_empty_label_value_and_an_empty_image_are_answers_not_none(docker, reader):
    docker.container(running_record(label="", image=""))
    assert reader.running_revision_label() == ""
    assert reader.running_image() == ""


def test_multibyte_and_nul_text_in_the_label_and_image_come_back_as_they_are(docker, reader):
    docker.container(running_record(label="rév-日本-\x00-end", image="名前:タグ\x00"))
    assert reader.running_revision_label() == "rév-日本-\x00-end"
    assert reader.running_image() == "名前:タグ\x00"


@pytest.mark.parametrize("value", [5, None, True, ["a"], {"a": "b"}, 1.5])
def test_a_label_or_image_that_is_not_a_string_raises_value_error(docker, reader, value):
    docker.container(running_record(label=value, image=RUNNING_IMAGE))
    with pytest.raises(ValueError):
        reader.running_revision_label()
    assert reader.running_image() == RUNNING_IMAGE
    docker.container(running_record(label=RUNNING_LABEL, image=value))
    with pytest.raises(ValueError):
        reader.running_image()
    assert reader.running_revision_label() == RUNNING_LABEL


def test_labels_that_are_no_mapping_raise_value_error(docker, reader):
    record = running_record()
    record["Config"]["Labels"] = ["a", "b"]
    docker.container(record)
    with pytest.raises(ValueError):
        reader.running_revision_label()


@pytest.mark.parametrize(
    "printed",
    [b"", b"\n", b"[]", b"[{}, {}]", b"{}", b"not json", b'[{"Config": {}}]', b"\xff\xfe", b"[1]",
     b'[{"Config": [], "State": {}}]', b'[{"Config": {}, "State": []}]', b"null"],
)
def test_a_docker_print_that_is_not_one_container_record_raises(docker, reader, printed):
    docker.reply("inspect", INSPECT, printed)
    with pytest.raises(Exception):
        reader.running_revision_label()
    with pytest.raises(Exception):
        reader.running_image()


def test_two_container_records_raise(docker, reader):
    docker.reply("inspect", INSPECT, json.dumps([running_record(), running_record()]).encode())
    with pytest.raises(Exception):
        reader.running_image()


def test_docker_failing_for_another_cause_than_a_missing_container_raises_without_its_text(docker, reader):
    docker.reply("inspect", INSPECT, code=1, stderr=f"Cannot connect to the Docker daemon {SECRET}")
    for read in (reader.running_revision_label, reader.running_image):
        with pytest.raises(Exception) as caught:
            read()
        assert SECRET not in str(caught.value) and SECRET not in repr(caught.value)


def test_docker_that_does_not_launch_raises(docker, reader, tmp_path, monkeypatch):
    (tmp_path / "bin" / "docker").unlink()
    with pytest.raises(Exception):
        reader.running_revision_label()
    with pytest.raises(Exception):
        reader.docker_free_bytes()


def test_docker_past_its_time_limit_raises(docker, reader, monkeypatch):
    monkeypatch.setattr(reader_module, "READBACK_TIMEOUT_SECONDS", 0.3)
    docker.reply("inspect", INSPECT, json.dumps([running_record()]).encode(), sleep=10)
    docker.reply("info", INFO, b"/x\n", sleep=10)
    with pytest.raises(subprocess.TimeoutExpired):
        reader.running_revision_label()
    with pytest.raises(subprocess.TimeoutExpired):
        reader.running_image()
    with pytest.raises(subprocess.TimeoutExpired):
        reader.docker_free_bytes()


def test_an_error_text_of_docker_is_in_no_return_value(docker, reader):
    docker.container(State={"Running": False, "Status": "exited"})
    docker.reply("info", INFO, b"/x\n", code=1, stderr=SECRET)
    assert reader.running_revision_label() is None
    with pytest.raises(Exception) as caught:
        reader.docker_free_bytes()
    assert SECRET not in str(caught.value)


# Point 14 c: on_main.


def test_on_main_is_true_for_a_recorded_commit_only(copy, platform):
    reader = make(platform, [copy.one, copy.two])
    assert reader.on_main(copy.one) is True
    assert reader.on_main(copy.two) is True
    assert reader.on_main(copy.prev) is False  # on the copy's history, but not a recorded merge
    assert reader.on_main("f" * 40) is False


def test_on_main_is_false_for_the_upper_case_and_the_short_form_of_a_recorded_commit(platform):
    recorded = "abcdef0123456789abcdef0123456789abcdef01"
    reader = make(platform, [recorded, recorded.upper(), recorded[:12]])
    assert reader.on_main(recorded) is True
    assert reader.on_main(recorded.upper()) is False  # recorded in that form, but not a sha form
    assert reader.on_main(recorded[:12]) is False
    assert reader.on_main(recorded + "\n") is False
    assert reader.on_main(recorded[:-1] + "é") is False


@pytest.mark.parametrize("value", [None, 5, b"a" * 40, "", "\x00" * 40, "é" * 40, ["a" * 40]])
def test_on_main_is_false_for_a_value_that_is_no_commit_form(platform, value):
    assert make(platform, ["a" * 40, ""]).on_main(value) is False


def test_on_main_with_nothing_recorded_is_false_for_everything(platform):
    reader = make(platform, [])
    assert reader.on_main("a" * 40) is False
    assert reader.on_main("") is False


def test_on_main_makes_no_read_of_any_kind(docker, reader, copy, monkeypatch):
    calls = spy_subprocess(monkeypatch, raises=AssertionError("no process may start"))

    def no_network(*args, **options):
        raise AssertionError("no network")

    monkeypatch.setattr(socket, "socket", no_network)
    assert reader.on_main(copy.one) is True
    assert reader.on_main("0" * 40) is False
    assert calls == [] and docker.calls() == []


# Point 14 d: the five git reads of the copy.


def _platform_answers(copy: Copy, platform: StubPlatform) -> LiveHostReader:
    return LiveHostReader(
        checkout=copy.path,
        root_home=platform.root_home,
        units=platform.units,
        snapshot_root=platform.snapshot_root,
        snapshot_name=platform.snapshot_name,
    )


def test_the_five_git_reads_give_the_answers_of_the_platform_reader(copy, reader, platform):
    same = _platform_answers(copy, platform)
    chain = list(reader.first_parent_chain(copy.prev, copy.two))
    assert chain == list(same.first_parent_chain(copy.prev, copy.two)) == [copy.two, copy.one]
    assert reader.commit_parents(copy.two) == same.commit_parents(copy.two)
    assert len(reader.commit_parents(copy.two)) == 2
    assert reader.commit_tree(copy.two) == same.commit_tree(copy.two)
    assert reader.commit_tree(copy.two) == git(copy.path, "rev-parse", f"{copy.two}^{{tree}}")
    assert reader.is_ancestor(copy.prev, copy.two) is True
    assert reader.is_ancestor(copy.two, copy.prev) is False
    assert reader.is_ancestor(copy.two, copy.two) is True  # as in git, a commit is its own ancestor
    assert set(reader.changed_paths(copy.prev, copy.two)) == {"one.txt", "two.txt"}
    assert set(reader.changed_paths(copy.prev, copy.two)) == set(same.changed_paths(copy.prev, copy.two))
    assert LOCK in reader.changed_paths(copy.prev, copy.lock)
    assert LOCK not in reader.changed_paths(copy.prev, copy.two)
    assert list(reader.first_parent_chain(copy.two, copy.two)) == []  # zero commits between
    assert set(reader.changed_paths(copy.two, copy.two)) == set()
    assert reader.commit_parents(copy.prev) == ()  # the root commit has no parent


def test_a_commit_that_the_copy_does_not_hold_raises_and_is_ancestor_gives_false_only_for_exit_1(copy, reader):
    absent = "e" * 40
    with pytest.raises(subprocess.CalledProcessError):
        reader.first_parent_chain(copy.prev, absent)
    with pytest.raises(subprocess.CalledProcessError):
        reader.commit_parents(absent)
    with pytest.raises(subprocess.CalledProcessError):
        reader.commit_tree(absent)
    with pytest.raises(subprocess.CalledProcessError):
        reader.changed_paths(copy.prev, absent)
    with pytest.raises(subprocess.CalledProcessError):
        reader.is_ancestor(copy.prev, absent)  # git's exit 128, not exit 1
    with pytest.raises(subprocess.CalledProcessError):
        reader.is_ancestor(absent, copy.prev)
    assert reader.is_ancestor(copy.two, copy.prev) is False  # git's exit 1


def test_a_missing_copy_raises_for_each_git_read(tmp_path, platform, monkeypatch, copy):
    monkeypatch.setattr(reader_module, "copy_path", lambda: tmp_path / "no-such-copy.git")
    reader = make(platform)
    for read in (
        lambda: reader.first_parent_chain(copy.prev, copy.two),
        lambda: reader.commit_parents(copy.two),
        lambda: reader.commit_tree(copy.two),
        lambda: reader.is_ancestor(copy.prev, copy.two),
        lambda: reader.changed_paths(copy.prev, copy.two),
    ):
        with pytest.raises(Exception):
            read()


def test_a_copy_that_holds_no_commit_raises(tmp_path, platform, monkeypatch, copy):
    empty = tmp_path / "empty.git"
    git(tmp_path, "init", "--bare", "--initial-branch=main", str(empty))
    monkeypatch.setattr(reader_module, "copy_path", lambda: empty)
    reader = make(platform)
    with pytest.raises(subprocess.CalledProcessError):
        reader.commit_tree(copy.two)
    with pytest.raises(subprocess.CalledProcessError):
        reader.first_parent_chain(copy.prev, copy.two)


def test_a_folder_that_is_no_repository_raises(tmp_path, platform, monkeypatch, copy):
    (tmp_path / "plain").mkdir()
    monkeypatch.setattr(reader_module, "copy_path", lambda: tmp_path / "plain")
    with pytest.raises(subprocess.CalledProcessError):
        make(platform).commit_tree(copy.two)


def test_a_git_read_past_its_time_limit_raises_and_each_git_call_has_a_time_limit(copy, reader, monkeypatch):
    calls = spy_subprocess(monkeypatch)
    reader.first_parent_chain(copy.prev, copy.two)
    reader.commit_parents(copy.two)
    reader.commit_tree(copy.two)
    reader.is_ancestor(copy.prev, copy.two)
    reader.changed_paths(copy.prev, copy.two)
    assert len(calls) == 5 and all(timeout == 60 for _argv, timeout in calls)
    spy_subprocess(monkeypatch, raises=subprocess.TimeoutExpired("git", 60))
    for read in (
        lambda: reader.first_parent_chain(copy.prev, copy.two),
        lambda: reader.commit_parents(copy.two),
        lambda: reader.commit_tree(copy.two),
        lambda: reader.is_ancestor(copy.prev, copy.two),
        lambda: reader.changed_paths(copy.prev, copy.two),
    ):
        with pytest.raises(subprocess.TimeoutExpired):
            read()


BAD_COMMITS = [
    "", "abc", "a" * 39, "a" * 41, "A" * 40, "HEAD", "main", "-" + "a" * 39, "a" * 39 + "\n",
    "a" * 39 + "é", "a" * 39 + "\x00", "^" + "a" * 39, None, 5, b"a" * 40,
]
GOOD = "a" * 40
ARGUMENT_FORMS = [
    ("first_parent_chain", 2), ("commit_parents", 1), ("commit_tree", 1), ("is_ancestor", 2),
    ("changed_paths", 2),
]


@pytest.mark.parametrize("bad", BAD_COMMITS, ids=repr)
@pytest.mark.parametrize("method,count", ARGUMENT_FORMS)
def test_a_commit_argument_that_is_no_commit_form_raises_value_error_with_no_git_call(
    reader, monkeypatch, method, count, bad
):
    calls = spy_subprocess(monkeypatch, raises=AssertionError("no git call"))
    for position in range(count):
        arguments = [GOOD] * count
        arguments[position] = bad
        with pytest.raises(ValueError):
            getattr(reader, method)(*arguments)
    assert calls == []


def test_the_value_error_names_no_text_of_the_argument(reader):
    with pytest.raises(ValueError) as caught:
        reader.commit_tree("secret-value-é\x00")
    assert "secret-value" not in str(caught.value)


# Point 14 e: Docker's free space.


def test_docker_free_bytes_is_the_free_space_of_the_printed_folder(docker, reader, tmp_path, monkeypatch):
    paths = free_space(monkeypatch, 123 * GiB)
    assert reader.docker_free_bytes() == 123 * GiB
    assert paths == [str(tmp_path / "docker-root")]
    assert docker.calls() == [INFO]


def test_docker_free_bytes_reads_the_free_space_of_a_real_folder(reader, tmp_path):
    free = reader.docker_free_bytes()
    assert isinstance(free, int) and 0 <= free <= shutil.disk_usage(tmp_path).total


def test_a_print_without_the_final_line_feed_is_accepted(docker, reader, monkeypatch):
    paths = free_space(monkeypatch)
    docker.root_dir("/var/lib/docker")
    assert reader.docker_free_bytes() == 50 * GiB
    assert paths == ["/var/lib/docker"]


def test_a_folder_with_multibyte_characters_is_read_as_utf8(docker, reader, tmp_path):
    folder = tmp_path / "ドッカー-données-ö"
    folder.mkdir()
    docker.root_dir(f"{folder}\n")
    assert reader.docker_free_bytes() >= 0


def test_a_multibyte_path_reaches_disk_usage_as_the_same_text(docker, reader, monkeypatch):
    paths = free_space(monkeypatch)
    docker.root_dir("/var/lib/ドッカー/é日本\n")
    reader.docker_free_bytes()
    assert paths == ["/var/lib/ドッカー/é日本"]


def test_free_space_of_zero_is_a_number_not_an_error(docker, reader, monkeypatch):
    free_space(monkeypatch, 0)
    assert reader.docker_free_bytes() == 0


@pytest.mark.parametrize(
    "printed",
    [b"", b"\n", b"var/lib/docker\n", b"./docker\n", b"~/docker\n", b"/a\n/b\n", b"/a\n/b", b"/a\n\n",
     b"\n/a\n", b" /a\n", b"\xff/a\n", b"\xc3\x28\n"],
)
def test_a_print_that_is_not_one_absolute_path_raises_and_asks_no_filesystem(docker, reader, monkeypatch, printed):
    paths = free_space(monkeypatch)
    docker.root_dir(printed)
    with pytest.raises(ValueError):
        reader.docker_free_bytes()
    assert paths == []


@pytest.mark.parametrize(
    "printed",
    [b"\xff/a\n", b"\xc3\x28\n", b"/var/lib/\xe9docker\n", b"/a\xc0\xafb\n", b"\xed\xa0\x80\n", b"/a\xe3\x83\n"],
)
def test_a_print_that_is_not_utf8_raises_a_fixed_message_that_holds_no_byte_of_it(
    docker, reader, monkeypatch, printed
):
    paths = free_space(monkeypatch)
    docker.root_dir(printed)
    with pytest.raises(ValueError) as caught:
        reader.docker_free_bytes()
    error = caught.value
    assert type(error) is ValueError
    assert str(error) == "docker did not print one absolute path for its data folder"
    assert repr(error) == f"ValueError({str(error)!r})"
    assert error.__cause__ is None and error.__context__ is None
    assert paths == []
    assert docker.calls() == [INFO]


def test_a_folder_that_does_not_exist_raises(docker, reader, tmp_path):
    docker.root_dir(f"{tmp_path / 'absent'}\n")
    with pytest.raises(OSError):
        reader.docker_free_bytes()


def test_a_path_with_nul_raises(docker, reader):
    docker.root_dir(b"/tmp/a\x00b\n")
    with pytest.raises(ValueError):
        reader.docker_free_bytes()


def test_disk_usage_that_raises_makes_docker_free_bytes_raise(docker, reader, monkeypatch):
    def refused(path):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(shutil, "disk_usage", refused)
    with pytest.raises(PermissionError):
        reader.docker_free_bytes()


def test_docker_info_that_fails_raises_also_when_it_says_no_such_object(docker, reader):
    docker.reply("info", INFO, code=1, stderr=f"Cannot connect {SECRET}")
    with pytest.raises(Exception) as caught:
        reader.docker_free_bytes()
    assert SECRET not in str(caught.value)
    docker.reply("info", INFO, code=1, stderr="Error: No such object: x")
    with pytest.raises(Exception):
        reader.docker_free_bytes()


# Point 14 f: the platform's own reads, as they are.


def test_the_snapshot_reads_are_the_answers_of_the_platform_as_they_are(reader, platform):
    assert reader.snapshots() is platform.names
    assert reader.snapshot_bytes("newest") == 7 * GiB
    assert reader.environment_snapshot_bytes() == 2 * GiB
    assert platform.asked == [("snapshots",), ("snapshot_bytes", "newest"), ("environment_snapshot_bytes",)]


def test_a_platform_read_that_gives_none_zero_or_empty_gives_the_same_answer(reader, platform):
    platform.environment = None
    platform.names = []
    platform.sizes = {"zero": 0}
    assert reader.environment_snapshot_bytes() is None
    assert reader.snapshots() == []
    assert reader.snapshot_bytes("zero") == 0
    platform.environment = 0
    assert reader.environment_snapshot_bytes() == 0


def test_a_platform_read_that_raises_raises(reader, platform):
    with pytest.raises(KeyError):
        reader.snapshot_bytes("not-there")

    def broken():
        raise OSError("unreadable")

    platform.snapshots = broken
    platform.environment_snapshot_bytes = broken
    with pytest.raises(OSError):
        reader.snapshots()
    with pytest.raises(OSError):
        reader.environment_snapshot_bytes()


def test_a_real_platform_reader_answers_through_the_class(tmp_path, copy, platform):
    state = tmp_path / "snapshots" / "state"
    (state / "first").mkdir(parents=True)
    (state / "first" / "f.bin").write_bytes(b"x" * 10)
    real = _platform_answers(copy, platform)
    reader = LiveOwnerAppReader(container=CONTAINER, label=LABEL, platform=real, recorded=[])
    assert list(reader.snapshots()) == list(real.snapshots()) == ["first"]
    assert reader.snapshot_bytes("first") == real.snapshot_bytes("first") == 10
    assert reader.environment_snapshot_bytes() is None is real.environment_snapshot_bytes()


# Points 15 and 16: reads only, and every import at load.


def test_every_read_makes_only_the_two_docker_calls_and_the_five_git_reads(docker, copy, reader, monkeypatch):
    calls = spy_subprocess(monkeypatch)
    free_space(monkeypatch)
    reader.running_revision_label()
    reader.running_image()
    reader.on_main(copy.two)
    reader.first_parent_chain(copy.prev, copy.two)
    reader.commit_parents(copy.two)
    reader.commit_tree(copy.two)
    reader.is_ancestor(copy.prev, copy.two)
    reader.changed_paths(copy.prev, copy.two)
    reader.docker_free_bytes()
    reader.snapshots()
    reader.snapshot_bytes("old")
    reader.environment_snapshot_bytes()
    assert docker.calls() == [INSPECT, INSPECT, INFO]
    assert [argv[0] for argv, _ in calls] == ["docker"] * 2 + ["git"] * 5 + ["docker"]
    prefix = ["git", "-C", str(copy.path), "--no-optional-locks"]
    git_calls = [argv for argv, _ in calls if argv[0] == "git"]
    assert all(argv[:4] == prefix for argv in git_calls)
    assert [argv[4] for argv in git_calls] == ["rev-list", "rev-list", "rev-parse", "merge-base", "diff-tree"]
    assert [list(argv) for argv, _ in calls if argv[0] == "docker"] == [
        ["docker", *INSPECT], ["docker", *INSPECT], ["docker", *INFO]
    ]
    assert all(timeout is not None for _argv, timeout in calls)


def test_the_reads_change_nothing_in_the_copy_or_the_tree_and_make_no_network_call(
    tmp_path, copy, reader, monkeypatch
):
    free_space(monkeypatch)
    before = tree_bytes(copy.path)
    snapshots_before = tree_bytes(tmp_path / "snapshots") if (tmp_path / "snapshots").exists() else None
    work_before = tree_bytes(copy.work)

    def no_network(*args, **options):
        raise AssertionError("no network")

    monkeypatch.setattr(socket, "socket", no_network)
    monkeypatch.setattr(socket, "create_connection", no_network)
    reader.first_parent_chain(copy.prev, copy.two)
    reader.commit_parents(copy.two)
    reader.commit_tree(copy.two)
    reader.is_ancestor(copy.prev, copy.two)
    reader.changed_paths(copy.prev, copy.two)
    reader.docker_free_bytes()
    reader.running_image()
    assert tree_bytes(copy.path) == before
    assert git(copy.path, "for-each-ref") == f"{copy.lock} commit\trefs/heads/fetched"
    assert tree_bytes(copy.work) == work_before
    assert (tree_bytes(tmp_path / "snapshots") if (tmp_path / "snapshots").exists() else None) == snapshots_before


def test_the_class_writes_no_file_and_opens_none_for_writing(tmp_path, copy, reader, monkeypatch):
    free_space(monkeypatch)
    opened: list[tuple] = []
    real_open = open

    def watching(file, mode="r", *args, **options):
        opened.append((str(file), mode))
        return real_open(file, mode, *args, **options)

    monkeypatch.setattr("builtins.open", watching)
    reader.running_revision_label()
    reader.docker_free_bytes()
    reader.commit_tree(copy.two)
    assert not [entry for entry in opened if set(entry[1]) & set("wax+")]


def test_no_module_is_imported_while_a_method_runs(docker, copy, reader, monkeypatch):
    free_space(monkeypatch)
    before = set(sys.modules)
    imports: list[tuple[str, str]] = []
    real_import = builtins.__import__

    def watching(name, globals=None, *args, **options):
        imports.append(((globals or {}).get("__name__", ""), name))
        return real_import(name, globals, *args, **options)

    monkeypatch.setattr(builtins, "__import__", watching)
    reader.running_revision_label()
    reader.running_image()
    reader.on_main(copy.two)
    reader.first_parent_chain(copy.prev, copy.two)
    reader.commit_parents(copy.two)
    reader.commit_tree(copy.two)
    reader.is_ancestor(copy.prev, copy.two)
    reader.changed_paths(copy.prev, copy.two)
    reader.docker_free_bytes()
    reader.snapshots()
    reader.snapshot_bytes("old")
    reader.environment_snapshot_bytes()
    with pytest.raises(ValueError):
        reader.commit_tree("short")
    monkeypatch.setattr(builtins, "__import__", real_import)
    assert set(sys.modules) == before
    # No import statement of the module ran while its methods ran, and nothing they called
    # imported a GitHub, HTTP or other network client.
    assert [name for importer, name in imports if importer == reader_module.__name__] == []
    clients = ("github", "requests", "httpx", "http", "urllib", "aiohttp", "socket", "ssl")
    assert [name for _importer, name in imports if name.split(".")[0] in clients] == []


def test_the_module_uses_the_helpers_the_facts_name_and_holds_no_second_copy_of_them():
    assert reader_module._docker is release_owner_app_host._docker
    assert reader_module._inspect is release_owner_app_host._inspect
    assert reader_module._runs is release_owner_app_host._runs
    assert reader_module._Refused is release_owner_app_host._Refused
    assert reader_module._is_sha is kanban_delivery_github._is_sha
    assert reader_module.LiveHostReader is release_host.LiveHostReader
    assert reader_module.READBACK_TIMEOUT_SECONDS is release_host_actions.READBACK_TIMEOUT_SECONDS
    assert reader_module.copy_path is release_owner_app_source.copy_path
    # No docker or git call of its own, no JSON, no network client in the module's own namespace.
    held = {value.__name__ for value in vars(reader_module).values() if inspect.ismodule(value)}
    assert held == {"os", "shutil"}


# Point 17 f and the prepare of card 5: each failed read fails its guard.


def _pass(reader, copy, **pins):
    wanted = {"prev": copy.prev, "new": copy.two, **pins}
    return {
        result.guard: result.ok
        for result in prepare(reader, Pins(**wanted), copy.merges(), build_reserve_bytes=GiB)
    }


@pytest.fixture
def healthy(docker, copy, platform, monkeypatch):
    docker.container(running_record(label=copy.prev, image=f"{IMAGE}:{copy.prev}"))
    free_space(monkeypatch, 7 * GiB + 2 * GiB + MIN_FREE_DISK_BYTES + GiB)
    return make(platform, [copy.one, copy.two])


def _failed(results: dict[str, bool]) -> set[str]:
    return {guard for guard, passed in results.items() if not passed}


def test_prepare_passes_all_six_guards_for_a_healthy_host(healthy, copy):
    assert _pass(healthy, copy) == {"G1": True, "G2": True, "G3": True, "G4": True, "G5": True, "G8": True}
    assert list(_pass(healthy, copy)) == ["G1", "G2", "G3", "G4", "G5", "G8"]


def test_room_one_byte_short_fails_only_g8(healthy, copy, monkeypatch):
    free_space(monkeypatch, 7 * GiB + 2 * GiB + MIN_FREE_DISK_BYTES + GiB - 1)
    assert _failed(_pass(healthy, copy)) == {"G8"}


def _healthy_record(copy) -> dict:
    return running_record(label=copy.prev, image=f"{IMAGE}:{copy.prev}")


def _drop(mapping: dict, key: str) -> dict:
    return {name: value for name, value in mapping.items() if name != key}


def _spy_on_g1_reads(reader, monkeypatch) -> list:
    """Record what each G1 read of the reader gave, or the type of what it raised."""
    outcomes: list = []
    for name in ("running_revision_label", "running_image"):

        def spy(real=getattr(reader, name), name=name):
            try:
                value = real()
            except Exception as error:
                outcomes.append((name, type(error)))
                raise
            outcomes.append((name, value))
            return value

        monkeypatch.setattr(reader, name, spy)
    return outcomes


@pytest.mark.parametrize(
    ("change", "outcome"),
    [
        (dict(code=1, stderr="Cannot connect"), reader_module._Refused),
        (dict(code=1, stderr=f"Error: No such container: {CONTAINER}"), None),
        (dict(stdout=b""), RuntimeError),
        (dict(stdout=b"[{}, {}]"), RuntimeError),
    ],
    ids=["code", "missing", "print", "two"],
)
def test_a_failed_inspect_fails_g1_alone(healthy, docker, copy, monkeypatch, change, outcome):
    # The container itself is the healthy one for copy.prev: only the inspect call fails.
    arguments = {"stdout": json.dumps([_healthy_record(copy)]).encode(), **change}
    docker.reply("inspect", INSPECT, **arguments)
    outcomes = _spy_on_g1_reads(healthy, monkeypatch)
    assert _failed(_pass(healthy, copy)) == {"G1"}
    assert outcomes[0] == ("running_revision_label", outcome)


def test_an_inspect_past_its_time_limit_fails_g1_alone(healthy, copy, monkeypatch):
    # Only the inspect call times out, raised for it by the patch; docker info runs healthy with
    # the normal deadline, so the result does not depend on the load of the runner.
    real_run = subprocess.run
    limits: list = []

    def run(argv, **options):
        if list(argv[:2]) == ["docker", "inspect"]:
            limits.append(options.get("timeout"))
            raise subprocess.TimeoutExpired(argv, options.get("timeout"))
        return real_run(argv, **options)

    monkeypatch.setattr(subprocess, "run", run)
    assert _failed(_pass(healthy, copy)) == {"G1"}
    assert limits and set(limits) == {READBACK_TIMEOUT_SECONDS}


LABEL_READ, IMAGE_READ = "running_revision_label", "running_image"


# Each row starts from the healthy record for copy.prev and changes one thing. `reads` is what
# the G1 reads must give for it, so the row fails G1 for the reason it names and no other; the
# image rows have the right revision label, so G1 goes on to the image read.
@pytest.mark.parametrize(
    ("edit", "reads"),
    [
        (
            lambda r, prev: {**r, "State": {"Running": False, "Status": "exited"}},
            [(LABEL_READ, None)],
        ),
        (
            lambda r, prev: {**r, "Config": {**r["Config"], "Labels": None}},
            [(LABEL_READ, None)],
        ),
        (
            lambda r, prev: {**r, "Config": {**r["Config"], "Labels": _drop(r["Config"]["Labels"], LABEL)}},
            [(LABEL_READ, None)],
        ),
        (
            lambda r, prev: {**r, "Config": {**r["Config"], "Labels": {**r["Config"]["Labels"], LABEL: 5}}},
            [(LABEL_READ, ValueError)],
        ),
        (
            lambda r, prev: {**r, "Config": _drop(r["Config"], "Image")},
            [(LABEL_READ, "prev"), (IMAGE_READ, None)],
        ),
        (
            lambda r, prev: {**r, "Config": {**r["Config"], "Image": 5}},
            [(LABEL_READ, "prev"), (IMAGE_READ, ValueError)],
        ),
    ],
    ids=["not-running", "no-labels", "no-label", "label-not-string", "no-image", "image-not-string"],
)
def test_a_container_that_cannot_pass_g1_fails_g1_alone(healthy, docker, copy, monkeypatch, edit, reads):
    docker.container(edit(_healthy_record(copy), copy.prev))
    outcomes = _spy_on_g1_reads(healthy, monkeypatch)
    assert _failed(_pass(healthy, copy)) == {"G1"}
    expected = [(name, copy.prev if value == "prev" else value) for name, value in reads]
    assert outcomes[: len(expected)] == expected


def test_a_label_or_image_of_another_commit_fails_g1_alone(healthy, docker, copy):
    docker.container(running_record(label=copy.one, image=f"{IMAGE}:{copy.prev}"))
    assert _failed(_pass(healthy, copy)) == {"G1"}
    docker.container(running_record(label=copy.prev, image=f"{IMAGE}:{copy.one}"))
    assert _failed(_pass(healthy, copy)) == {"G1"}


def test_a_commit_that_is_not_recorded_fails_g2_alone(copy, platform, healthy):
    assert _failed(_pass(make(platform, [copy.one]), copy)) == {"G2"}
    assert _failed(_pass(make(platform, []), copy)) == {"G2"}
    assert _failed(_pass(make(platform, [copy.one, copy.two.upper()]), copy)) == {"G2"}


def test_a_missing_copy_fails_g3_g4_and_g5_only(healthy, copy, tmp_path, platform, monkeypatch):
    monkeypatch.setattr(reader_module, "copy_path", lambda: tmp_path / "gone.git")
    assert _failed(_pass(make(platform, [copy.one, copy.two]), copy)) == {"G3", "G4", "G5"}


def test_a_commit_the_copy_does_not_hold_fails_g3_g4_and_g5_only(copy, platform, healthy):
    absent = "9" * 40
    assert _failed(_pass(make(platform, [copy.one, absent]), copy, new=absent)) == {"G3", "G4", "G5"}


def test_a_commit_that_is_no_commit_form_fails_g3_g4_and_g5_and_asks_git_nothing(healthy, copy, monkeypatch):
    calls = spy_subprocess(monkeypatch)
    failed = _failed(_pass(healthy, copy, new="HEAD"))
    assert failed == {"G2", "G3", "G4", "G5"}
    # The test's own helper reads the merges with git; the class's git calls name --no-optional-locks.
    assert [argv for argv, _ in calls if "--no-optional-locks" in argv] == []
    assert _failed(_pass(healthy, copy, prev="main")) == {"G1", "G3", "G4", "G5"}


def test_a_changed_lock_fails_g5_alone(healthy, copy, platform):
    reader = make(platform, [copy.one, copy.two, copy.lock])
    assert _failed(_pass(reader, copy, new=copy.lock)) == {"G5"}


@pytest.mark.parametrize(
    "printed",
    [b"", b"relative/path\n", b"/a\n/b\n"],
    ids=["empty", "relative", "two-lines"],
)
def test_a_docker_print_that_is_no_folder_fails_g8_alone(healthy, docker, copy, printed):
    docker.root_dir(printed)
    assert _failed(_pass(healthy, copy)) == {"G8"}


def test_docker_info_failing_fails_g8_alone(healthy, docker, copy):
    docker.reply("info", INFO, code=1, stderr="daemon down")
    assert _failed(_pass(healthy, copy)) == {"G8"}


def test_a_disk_usage_that_raises_fails_g8_alone(healthy, copy, monkeypatch):
    def refused(path):
        raise OSError(5, "I/O error")

    monkeypatch.setattr(shutil, "disk_usage", refused)
    assert _failed(_pass(healthy, copy)) == {"G8"}


def test_a_platform_read_that_raises_or_gives_none_fails_g8_alone(healthy, platform, copy):
    platform.environment = None
    assert _failed(_pass(healthy, copy)) == {"G8"}
    platform.environment = 2 * GiB

    def broken(*args):
        raise OSError("unreadable")

    platform.snapshots = broken
    assert _failed(_pass(healthy, copy)) == {"G8"}


def test_the_guards_ask_only_reads_of_the_stand_ins(healthy, docker, copy, platform):
    _pass(healthy, copy)
    assert docker.calls() == [INSPECT, INSPECT, INFO]
