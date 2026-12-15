"""Card 11 of the owner app release plan: the owner app part is rehearsed on the Server 2 journeys
stack before production (owner facts m3-card-11, points 15 to 24 and 37).

Stack is a local fake of Server 1's docker and of Server 2 behind ``ssh``: it notes every command,
answers as stack_up.sh and docker answer, and moves the stack's app and gateway as converge does.
The journeys run lock is a real lock on the temporary root home. The release entry tests run the
registered command with test_release_owner_app_run's App, given the real rehearsal through its
``rehearsal`` seam. No test makes a network, ssh or docker call."""

from __future__ import annotations

import fcntl
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from hermes_cli import release_cmd, release_owner_app_rehearsal as rehearsal, release_unit
from hermes_cli.config_defaults import DEFAULT_CONFIG
from hermes_cli.release_guards import Pins
from tests.hermes_cli.test_release_owner_app_run import (  # noqa: F401  (fixtures of the run)
    APP_NEW, APP_PREV, APP_STEPS, CONTAINER, REFUSED, RELEASED, RESTORED, STOPPED, App, PlatformHost,
    _accepted_parts, _app_recovery, _batch, _commit, _default_sigint, delivered, journeys, root, sent, waits,
)
from tests.hermes_cli.test_release_recover import FakeHost as RecoverHost
from tests.hermes_cli.test_release_run import SETTINGS, _platform_environment, _run, _stop_signal
from tests.hermes_cli.test_release_take_back import Host, _run_parts

REAL_REHEARSE = rehearsal.rehearse
BASE_REV = _commit("journeys baseline")  # the stack's own app revision: not APP_PREV
assert BASE_REV != APP_PREV
CA = "0123456789ab"
OTHER_CA = "ba9876543210"
PROXY = "proxy-0a1b2c3d4e5f"
PLATFORM = _commit("journeys platform")
NEW_ID, BASE_ID, CAND_ID, GW_IMAGE, WRONG_ID = (f"sha256:{c * 64}" for c in "abcde")
SETTINGS_SHA = "7" * 64
RUNNER = "raphael-runner@server-2.example"
SCRIPTS = "/home/raphael-runner/raphael-journeys"
ROOT_DIR = "/home/raphael-runner/.local/share/docker"
ENOUGH = 20 * 1024 * 1024  # KiB: exactly 20 GiB passes
SENTINEL = "SENTINEL-token-9f8e7d"  # a secret value: never on a command line, never printed
APP_C, GW_C = "raphael-journeys-app", "raphael-journeys-gateway"
PASSED = rehearsal.PASSED_LINE


def _app_id(number: int) -> str:
    return f"{number:064x}"


class Stack:
    """Server 1's docker and Server 2 over ssh as the rehearsal asks them; every command noted.

    ``faults`` names one failure: versions, rootful, root, avail (KiB answer or "short"), local,
    present (an unreadable answer), producer, consumer, loaded_label, tag, build, ca, cand_label,
    converge_fail ({number: kind}), gateway_stale (converge numbers), wrong_image (converge numbers),
    unhealthy (revisions), baseline_mode, settings_drift (converge numbers), raise_at (command
    part). A held ``lock`` path is probed at every command."""

    def __init__(self, **faults):
        self.faults = faults
        self.calls: list[list[str]] = []
        self.streams: list[tuple[list[str], list[str]]] = []
        self.converges: list[str] = []
        self.lock: Path | None = None
        self.lock_free_during: list[bool] = []
        self.s2 = {BASE_ID: BASE_REV} | ({NEW_ID: APP_NEW} if "present_already" in faults else {})
        self.tags = {f"raphael-journeys-app:{BASE_REV}-{CA}": BASE_ID}
        self.app = {"id": _app_id(1), "image": BASE_ID, "ref": f"raphael-journeys-app:{BASE_REV}-{CA}"}
        self.gateway = {"image": GW_IMAGE, "mode": f"container:{_app_id(1)}", "running": "true", "sha": SETTINGS_SHA}
        if "baseline_mode" in faults:
            self.gateway["mode"] = "container:" + _app_id(99)
        self.raw = f"Error: {SENTINEL} in some raw answer\n".encode()  # raw output that must never be printed

    def install(self, monkeypatch: pytest.MonkeyPatch) -> Stack:
        monkeypatch.setattr(rehearsal, "_call", self.call)
        monkeypatch.setattr(rehearsal, "_pipe", self.pipe)
        return self

    @property
    def ssh(self) -> list[list[str]]:
        return [argv for argv in self.calls if argv[0] == "ssh"]

    def remote(self, part: str) -> list[str]:
        return [argv[2] for argv in self.ssh if part in argv[2]]

    def _probe(self) -> None:
        if self.lock is not None:
            self.lock_free_during.append(_lock_free(self.lock))

    def call(self, argv, timeout):
        self.calls.append(list(argv))
        self._probe()
        assert 0 < timeout <= 3600
        if (part := self.faults.get("raise_at")) and part in " ".join(argv):
            raise subprocess.TimeoutExpired(argv, timeout)
        if argv[0] == "docker":
            return self.local(argv)
        assert argv[0] == "ssh" and len(argv) == 3, argv
        return self.answer(argv[2])

    def pipe(self, producer, consumer, timeout):
        self.calls += [list(producer), list(consumer)]
        self.streams.append((list(producer), list(consumer)))
        self._probe()
        produced, received = self.faults.get("producer", 0), self.faults.get("consumer", 0)
        if received == 0:
            self.s2[NEW_ID] = APP_NEW
        return produced, received

    def local(self, argv):
        assert argv[:3] == ["docker", "image", "inspect"] and argv[-1] == f"raphael-workspace:{APP_NEW}"
        if "local" in self.faults:
            return self.faults["local"]
        return 0, f"{NEW_ID} {APP_NEW}\n".encode()

    def answer(self, command: str):
        faults = self.faults
        if "stack_up.sh versions" in command:
            assert command == f"cd '{SCRIPTS}' && ./stack_up.sh versions"
            if "versions" in faults:
                return faults["versions"]
            app_tag = self.app["ref"].rpartition(":")[2]
            return 0, (
                f"proxy {PROXY}\napp {app_tag}\ndashboard {PLATFORM}\ngateway {PLATFORM}\nbrowser {BASE_REV}-{CA}\n"
            ).encode()
        if "SecurityOptions" in command:
            return 0, b"name=seccomp,profile=builtin\n" + (b"" if "rootful" in faults else b"name=rootless\n")
        if "DockerRootDir" in command:
            return (1, self.raw) if "root" in faults else (0, f"{ROOT_DIR}\n".encode())
        if command.startswith("df -Pk"):
            assert command == f"df -Pk '{ROOT_DIR}'"
            avail = faults.get("avail", ENOUGH + 1)
            if avail == "short":
                return 0, b"Filesystem 1024-blocks Used Available Capacity Mounted on\n/dev/sdb1 9"
            return 0, f"Filesystem 1024-blocks Used Available Capacity Mounted on\n/dev/sdb1 99 9 {avail} 9% /home\n".encode()
        if command.startswith("docker image inspect"):
            name = re.search(r"'([^']+)' 2>&1$", command).group(1)
            if "present" in faults and name == NEW_ID:
                return 1, self.raw
            image = self.tags.get(name, name)
            if image not in self.s2:
                return 1, f"Error response from daemon: No such image: {name}\n".encode()
            label = self.s2[image]
            if image == NEW_ID and "loaded_label" in faults:
                label = APP_PREV
            if image == CAND_ID and "cand_label" in faults:
                label = BASE_REV
            return 0, f"{image} {label}\n".encode()
        if command.startswith("docker tag"):
            assert command == f"docker tag '{NEW_ID}' 'raphael-journeys-app-base:{APP_NEW}'"
            if "tag" in faults:
                return 1, self.raw
            self.tags[f"raphael-journeys-app-base:{APP_NEW}"] = NEW_ID
            return 0, b""
        if "stack_up.sh build app" in command:
            assert command == f"cd '{SCRIPTS}' && ./stack_up.sh build app '{APP_NEW}'"
            if "build" in faults or f"raphael-journeys-app-base:{APP_NEW}" not in self.tags:
                return 1, self.raw
            ca = OTHER_CA if "ca" in faults else CA
            self.tags[f"raphael-journeys-app:{APP_NEW}-{ca}"] = CAND_ID
            self.s2[CAND_ID] = APP_NEW
            return 0, f"stack_up: building\nstack_up: built app {APP_NEW}-{ca}\n".encode()
        if "stack_up.sh converge" in command:
            return self.converge(command)
        if command.startswith("docker exec"):
            assert command.startswith(f"docker exec {APP_C} node -e ")
            return (1, b"") if self.s2[self.app["image"]] in faults.get("unhealthy", ()) else (0, b"")
        if command.startswith("docker inspect --type container") and command.endswith(f" {APP_C}"):
            app = self.app
            label = self.s2.get(app["image"], "")
            return 0, f"{app['id']} {app['image']} {app['ref']} {label} running 0 healthy\n".encode()
        if GW_C in command and "sha256sum" in command:
            return 0, f"{self.gateway['sha']}  -\n".encode()
        if command.startswith("docker inspect --type container") and command.endswith(f" {GW_C}"):
            gate = self.gateway
            return 0, f"{gate['image']} {gate['mode']} {gate['running']}\n".encode()
        raise AssertionError(f"unexpected command {command!r}")

    def converge(self, command: str):
        found = re.fullmatch(
            rf"cd '{SCRIPTS}' && \./stack_up\.sh converge '{PROXY}' '([0-9a-f]{{40}})' '{PLATFORM}' '{BASE_REV}'",
            command,
        )
        assert found, command
        revision = found.group(1)
        self.converges.append(revision)
        number = len(self.converges)
        kind = self.faults.get("converge_fail", {}).get(number)
        if kind == "before":
            return 1, self.raw
        ref = f"raphael-journeys-app:{revision}-{CA}"
        image = WRONG_ID if number in self.faults.get("wrong_image", ()) else self.tags[ref]
        if image == WRONG_ID:
            self.s2[WRONG_ID] = revision
        if image != self.app["image"]:
            self.app = {"id": _app_id(number + 1), "image": image, "ref": ref}
        if number not in self.faults.get("gateway_stale", ()):
            self.gateway["mode"] = f"container:{self.app['id']}"
        if number in self.faults.get("settings_drift", ()):
            self.gateway["sha"] = "8" * 64
        if kind == "after":  # applied, then the answer failed
            return 1, self.raw
        return 0, b"stack_up: the stack answers\n"


def _lock_free(path: Path) -> bool:
    """Whether a journeys run could take the run lock now, as run_once.sh takes it: at once."""
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    finally:
        os.close(fd)
    return True


def _home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, settings: str | bytes | None = None) -> Path:
    """A root home at ``<tmp>/.hermes`` with journeys/settings holding ``settings`` (None: the
    runner's settings and a secret value; no file when given ``"absent"``)."""
    home = tmp_path / ".hermes"
    (home / "journeys").mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    if settings != "absent":
        if settings is None:
            settings = f"JOURNEY_RUNNER_SSH={RUNNER}\nJOURNEY_PROXY_TOKEN={SENTINEL}\n"
        data = settings if isinstance(settings, bytes) else settings.encode()
        (home / "journeys" / "settings").write_bytes(data)
    return home


def _rehearse(value: object = True, *, settings=None) -> str | None:
    """The rehearsal of the built APP_NEW, the release settings giving ``value``."""
    return REAL_REHEARSE(
        f"raphael-workspace:{APP_NEW}",
        Pins(new=APP_NEW, prev=APP_PREV),
        settings or (lambda: {"owner_app": {"rehearse_on_journeys": value}}),
        release_cmd._journey_settings,
    )


@pytest.fixture
def home(tmp_path, monkeypatch) -> Path:
    return _home(tmp_path, monkeypatch)


@pytest.fixture(autouse=True)
def no_wait(monkeypatch):
    from hermes_cli import release_runner

    monkeypatch.setattr(release_runner, "_wait", lambda seconds: None)


def _assert_no_secret(stack: Stack, out: str) -> None:
    assert SENTINEL not in out
    assert all(SENTINEL not in arg for argv in stack.calls for arg in argv)


# --- point 15, rule 1: the setting --------------------------------------------------------------


def test_rule_1_the_default_is_on_inside_the_release_defaults():
    assert DEFAULT_CONFIG["release"]["owner_app"] == {"rehearse_on_journeys": True}
    assert "rehearse_on_journeys" not in DEFAULT_CONFIG  # no dormant entry elsewhere


def test_rule_1_true_runs_and_passes_and_false_alone_skips(home, monkeypatch, capsys):
    stack = Stack().install(monkeypatch)
    assert _rehearse(True) is None
    assert stack.converges == [APP_NEW, BASE_REV, APP_NEW, APP_NEW, BASE_REV]
    assert PASSED in capsys.readouterr().out.splitlines()
    skipped = Stack().install(monkeypatch)
    assert _rehearse(False) is None
    assert skipped.calls == []
    assert capsys.readouterr().out.splitlines() == [rehearsal.SKIPPED_LINE]


@pytest.mark.parametrize(
    "value", ["false", "true", "", 0, 1, None, [], {}, "ja ✓", "fa\0lse", -1], ids=repr
)
def test_rule_1_a_malformed_value_refuses_before_any_call(home, monkeypatch, value):
    stack = Stack().install(monkeypatch)
    assert _rehearse(value) == rehearsal.NOT_VALID_SETTING
    assert stack.calls == [] and _lock_free(home / "journeys" / "run.lock")


@pytest.mark.parametrize("given", ["yes", None, 5], ids=["string", "null", "number"])
def test_rule_1_an_owner_app_section_that_is_not_a_mapping_refuses(home, monkeypatch, given):
    stack = Stack().install(monkeypatch)
    assert _rehearse(settings=lambda: {"owner_app": given}) == rehearsal.NOT_VALID_SETTING
    assert stack.calls == []


def test_rule_1_an_unreadable_configuration_refuses_before_any_call(home, monkeypatch):
    stack = Stack().install(monkeypatch)

    def unreadable():
        raise OSError(f"cannot read {SENTINEL}")

    assert _rehearse(settings=unreadable) == rehearsal.NOT_VALID_SETTING
    assert stack.calls == []


# --- point 15 and F1: the runner settings ----------------------------------------------------------


@pytest.mark.parametrize(
    "settings",
    [
        "absent", "", "\n", "JOURNEY_PROXY_TOKEN=x\n", "JOURNEY_RUNNER_SSH=\n",
        "JOURNEY_RUNNER_SSH=-oProxyCommand=sh\n", "JOURNEY_RUNNER_SSH=two words\n",
        "JOURNEY_RUNNER_SSH=rünner@host\n", "JOURNEY_RUNNER_SSH=a\0b\n", b"JOURNEY_RUNNER_SSH=\xff\n",
        "JOURNEY_RUNNER_SSH=a@b\nJOURNEY_RUNNER_SSH=c@d\n", "journey_runner_ssh=a@b\n",
        f"JOURNEY_RUNNER_SSH={RUNNER}\nJOURNEY_S2_SCRIPTS_DIR=relative/dir\n",
        f"JOURNEY_RUNNER_SSH={RUNNER}\nJOURNEY_S2_SCRIPTS_DIR=/dir/it's\n",
        f"JOURNEY_RUNNER_SSH={RUNNER}\nJOURNEY_S2_SCRIPTS_DIR=/dir/ü\n",
        "JOURNEY_" + "A" * 4000 + "=x\n",
    ],
    ids=[
        "missing", "empty", "empty-line", "no-runner", "empty-runner", "option-runner", "space-runner",
        "multibyte-runner", "nul", "not-utf8", "twice", "lowercase", "relative-dir", "quote-dir",
        "multibyte-dir", "too-large",
    ],
)
def test_f1_missing_or_invalid_runner_settings_refuse_before_any_call(tmp_path, monkeypatch, settings):
    home = _home(tmp_path, monkeypatch, settings)
    stack = Stack().install(monkeypatch)
    assert _rehearse() == rehearsal.NO_RUNNER_SETTINGS
    assert stack.calls == []
    assert not (home / "journeys" / "run.lock").exists()


def test_f1_a_settings_read_that_raises_refuses(home, monkeypatch):
    stack = Stack().install(monkeypatch)

    def raising(path):
        raise OSError(f"{SENTINEL}")

    refusal = REAL_REHEARSE(
        f"raphael-workspace:{APP_NEW}", Pins(new=APP_NEW, prev=APP_PREV),
        lambda: {"owner_app": {"rehearse_on_journeys": True}}, raising,
    )
    assert refusal == rehearsal.NO_RUNNER_SETTINGS and stack.calls == []


def test_f1_the_settings_file_as_a_link_or_a_folder_refuses(tmp_path, monkeypatch):
    home = _home(tmp_path, monkeypatch, "absent")
    real = tmp_path / "elsewhere"
    real.write_text(f"JOURNEY_RUNNER_SSH={RUNNER}\n")
    (home / "journeys" / "settings").symlink_to(real)
    stack = Stack().install(monkeypatch)
    assert _rehearse() == rehearsal.NO_RUNNER_SETTINGS
    (home / "journeys" / "settings").unlink()
    (home / "journeys" / "settings").mkdir()
    assert _rehearse() == rehearsal.NO_RUNNER_SETTINGS
    assert stack.calls == []


def test_f1_the_default_and_a_trailing_slash_scripts_folder(tmp_path, monkeypatch):
    _home(tmp_path, monkeypatch, f"JOURNEY_RUNNER_SSH={RUNNER}\nJOURNEY_S2_SCRIPTS_DIR={SCRIPTS}//\n")
    stack = Stack().install(monkeypatch)
    assert _rehearse() is None
    assert stack.remote("stack_up.sh versions") == [f"cd '{SCRIPTS}' && ./stack_up.sh versions"]


@pytest.mark.parametrize(
    "faults",
    [
        {"versions": (1, b"stack_up: the host name does not equal JOURNEY_STACK_HOST; nothing was changed\n")},
        {"versions": (1, b"stack_up: container raphael-journeys-app is not one this script made\n")},
        {"versions": (0, b"proxy p\napp none\ndashboard d\ngateway d\nbrowser none\n")},
        {"versions": (0, f"proxy {PROXY}\napp {BASE_REV}-{CA}\ndashboard {PLATFORM}\ngateway {APP_NEW}\nbrowser {BASE_REV}-{CA}\n".encode())},
        {"versions": (0, f"proxy {PROXY}\napp {BASE_REV}-{CA}\ndashboard {PLATFORM}\ngateway {PLATFORM}\nbrowser {BASE_REV}-{OTHER_CA}\n".encode())},
        {"versions": (0, f"proxy {PROXY}\napp {BASE_REV}-{CA}\n".encode())},
        {"versions": (0, "proxy ü\napp x\ndashboard \0\ngateway d\nbrowser b\n".encode())},
        {"baseline_mode": True},
        {"unhealthy": (BASE_REV,)},
    ],
    ids=["wrong-host", "foreign", "uninitialized", "mixed-platform", "other-ca", "short", "multibyte-nul",
         "gateway-namespace", "unusable-baseline"],
)
def test_f1_a_wrong_host_foreign_container_or_unproved_baseline_refuses_before_any_write(home, monkeypatch, faults):
    stack = Stack(**faults).install(monkeypatch)
    assert _rehearse() == rehearsal.NOT_PROVED
    assert stack.streams == [] and stack.converges == []
    assert stack.remote("docker tag") == [] and stack.remote("build app") == []


# --- points 18 and 28 (Q7), rule 2: the journeys runner identity and no other ---------------------------


def test_rule_2_every_ssh_call_uses_the_journeys_runner_identity_and_no_other(tmp_path, monkeypatch):
    other = "root@server-1.example"  # a production route: never a rehearsal target
    _home(tmp_path, monkeypatch, f"JOURNEY_STACK_HOST={other}\nJOURNEY_RUNNER_SSH={RUNNER}\n")
    monkeypatch.setenv("JOURNEY_RUNNER_SSH", other)  # the release's own environment does not pick the runner
    stack = Stack().install(monkeypatch)
    settings = {"owner_app": {"rehearse_on_journeys": True}, "host": other, "ssh": other}
    assert _rehearse(settings=lambda: settings) is None
    assert stack.ssh and all(len(argv) == 3 and argv[:2] == ["ssh", RUNNER] for argv in stack.ssh)
    assert all(other not in " ".join(argv) for argv in stack.calls)
    assert all("raphael-workspace" not in argv[2] for argv in stack.ssh)  # no production container or image name
    assert {argv[0] for argv in stack.calls} == {"ssh", "docker"}


# --- point 17, F2, rule 3: the journeys run lock ---------------------------------------------------


def test_f2_a_held_run_lock_refuses_without_an_ssh_call(home, monkeypatch):
    lock = home / "journeys" / "run.lock"
    holder = os.open(lock, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(holder, fcntl.LOCK_EX | fcntl.LOCK_NB)  # a journeys run, first
        stack = Stack().install(monkeypatch)
        assert _rehearse() == rehearsal.LOCK_HELD
        assert stack.ssh == [] and stack.streams == []
    finally:
        os.close(holder)
    assert lock.is_file()  # the lock file stays


def test_f2_a_journeys_run_after_the_start_cannot_take_the_lock_until_the_rehearsal_ends(home, monkeypatch):
    lock = home / "journeys" / "run.lock"
    stack = Stack()
    stack.lock = lock
    stack.install(monkeypatch)
    assert _rehearse() is None
    assert stack.lock_free_during and not any(stack.lock_free_during[1:])  # every ssh call under the lock
    assert _lock_free(lock) and lock.is_file()


@pytest.mark.parametrize(
    "faults",
    [{"converge_fail": {2: "before"}}, {"raise_at": "stack_up.sh converge"}, {"producer": 1}],
    ids=["failed-move", "raised", "failed-transfer"],
)
def test_rule_3_the_lock_is_released_on_every_failure(home, monkeypatch, faults):
    lock = home / "journeys" / "run.lock"
    stack = Stack(**faults)
    stack.lock = lock
    stack.install(monkeypatch)
    assert _rehearse() is not None
    assert not any(stack.lock_free_during[1:])
    assert _lock_free(lock)


def test_rule_3_the_lock_is_released_when_an_interrupt_escapes(home, monkeypatch):
    stack = Stack().install(monkeypatch)
    answer = stack.call

    def call(argv, timeout):
        if "SecurityOptions" in " ".join(argv):
            raise KeyboardInterrupt
        return answer(argv, timeout)

    monkeypatch.setattr(rehearsal, "_call", call)
    with pytest.raises(KeyboardInterrupt):
        _rehearse()
    assert _lock_free(home / "journeys" / "run.lock") and stack.converges == []


def test_f2_an_unusable_lock_refuses_without_an_ssh_call(home, monkeypatch, tmp_path):
    lock = home / "journeys" / "run.lock"
    lock.symlink_to(tmp_path / "target")
    stack = Stack().install(monkeypatch)
    assert _rehearse() == rehearsal.LOCK_UNUSABLE
    lock.unlink()
    lock.mkdir()
    assert _rehearse() == rehearsal.LOCK_UNUSABLE
    assert stack.ssh == []


def test_f2_a_lock_that_opens_but_cannot_be_taken_refuses(home, monkeypatch):
    stack = Stack().install(monkeypatch)

    def failing(fd, operation):
        raise OSError(5, "Input/output error")

    monkeypatch.setattr(rehearsal.fcntl, "flock", failing)
    assert _rehearse() == rehearsal.LOCK_UNUSABLE
    assert stack.ssh == []


# --- point 18, F3: rootless Docker and 20 GiB --------------------------------------------------------


@pytest.mark.parametrize(
    "faults",
    [{"rootful": True}, {"root": True}, {"avail": "short"}, {"avail": ENOUGH - 1}, {"avail": 0},
     {"avail": -5}, {"avail": "9x"}],
    ids=["rootful", "root-unreadable", "short-read", "below", "zero", "negative", "not-a-number"],
)
def test_f3_docker_not_rootless_or_too_little_space_refuses_before_load_or_build(home, monkeypatch, faults):
    stack = Stack(**faults).install(monkeypatch)
    assert _rehearse() == rehearsal.NO_ROOM
    assert stack.streams == [] and stack.remote("build app") == [] and stack.converges == []


def test_f3_exactly_20_gib_passes(home, monkeypatch):
    assert Stack(avail=ENOUGH).install(monkeypatch) and _rehearse() is None


# --- point 19, F4, rule 4: shipment and candidate --------------------------------------------------------


def test_rule_4_a_missing_app_new_is_shipped_with_docker_save_and_load(home, monkeypatch):
    stack = Stack().install(monkeypatch)
    assert _rehearse() is None
    assert stack.streams == [(["docker", "save", NEW_ID], ["ssh", RUNNER, "docker load"])]
    assert stack.remote("docker tag") == [f"docker tag '{NEW_ID}' 'raphael-journeys-app-base:{APP_NEW}'"]
    assert stack.remote("build app") == [f"cd '{SCRIPTS}' && ./stack_up.sh build app '{APP_NEW}'"]


def test_rule_4_an_app_new_already_there_is_not_shipped_again(home, monkeypatch):
    stack = Stack(present_already=True).install(monkeypatch)
    assert _rehearse() is None and stack.streams == []


@pytest.mark.parametrize(
    "faults",
    [{"local": (1, b"")}, {"local": (0, f"{NEW_ID} {APP_PREV}\n".encode())}, {"local": (0, "ü\0\n".encode())},
     {"present": True}, {"producer": 1}, {"consumer": 1}, {"producer": 1, "consumer": 1},
     {"loaded_label": True}, {"tag": True}, {"build": True}, {"ca": True}, {"cand_label": True}],
    ids=["local-unreadable", "local-label", "local-multibyte", "present-unreadable", "producer-after-receiver",
         "receiver", "both", "loaded-label", "publish", "build", "other-ca", "candidate-label"],
)
def test_f4_a_failed_identity_transfer_publish_or_build_refuses_before_an_app_move(home, monkeypatch, faults):
    stack = Stack(**faults).install(monkeypatch)
    assert _rehearse() == rehearsal.NOT_SHIPPED
    assert stack.converges == []
    if "producer" in faults or "consumer" in faults:
        assert stack.remote("docker tag") == []  # a failed stream is not published


# --- points 20 and 21, F5, F6, rules 5 and 6: moves and the final proof ----------------------------------------


def test_rules_5_and_6_the_card_6_moves_run_then_the_exact_prior_image_is_proved(home, monkeypatch, capsys):
    stack = Stack().install(monkeypatch)
    assert _rehearse() is None
    # forward, back, forward, forward-repeat, then the restore of the stack's own prior revision.
    assert stack.converges == [APP_NEW, BASE_REV, APP_NEW, APP_NEW, BASE_REV]
    assert stack.app["image"] == BASE_ID and stack.app["ref"] == f"raphael-journeys-app:{BASE_REV}-{CA}"
    assert stack.gateway == {"image": GW_IMAGE, "mode": f"container:{stack.app['id']}", "running": "true", "sha": SETTINGS_SHA}
    out = capsys.readouterr().out
    assert out.splitlines()[-1] == PASSED
    _assert_no_secret(stack, out)


@pytest.mark.parametrize(
    "faults",
    [{"converge_fail": {1: "before"}}, {"converge_fail": {2: "after"}}, {"unhealthy": (APP_NEW,)},
     {"gateway_stale": (3,)}, {"wrong_image": (1,)}, {"raise_at": "node -e"}],
    ids=["first-move", "lost-reply", "readback", "gateway-step", "wrong-candidate", "raised-readback"],
)
def test_f5_a_failed_move_or_readback_restores_and_proves_the_prior_image_and_refuses(home, monkeypatch, faults, capsys):
    stack = Stack(**faults)
    if "raise_at" in faults:  # the workspace read raises on APP_NEW only: the baseline and restore proofs hold
        stack.faults["raise_at"] = None
        real_converge = stack.converge

        def converge(command):
            answer = real_converge(command)
            stack.faults["raise_at"] = "node -e" if stack.converges[-1] == APP_NEW else None
            return answer

        stack.converge = converge
    stack.install(monkeypatch)
    refusal = _rehearse()
    assert refusal == rehearsal.RESTORED
    assert stack.converges[-1] == BASE_REV and BASE_REV in stack.converges
    assert stack.app["image"] == BASE_ID and stack.gateway["mode"] == f"container:{stack.app['id']}"
    out = capsys.readouterr().out
    assert PASSED not in out
    _assert_no_secret(stack, out)


@pytest.mark.parametrize(
    "faults",
    [{"converge_fail": {5: "before"}}, {"wrong_image": (5,)}, {"gateway_stale": (5,)}, {"settings_drift": (5,)},
     {"unhealthy": (BASE_REV,), "after_baseline": True}, {"converge_fail": {2: "before"}, "unhealthy": (APP_NEW,)}],
    ids=["final-restore", "healthy-wrong-image", "gateway-namespace", "gateway-settings", "unhealthy-prior",
         "restore-after-move"],
)
def test_f6_a_failed_final_restore_or_proof_refuses_as_unconfirmed(home, monkeypatch, faults, capsys):
    faults = dict(faults)
    after_baseline = faults.pop("after_baseline", False)
    stack = Stack(**faults)
    if after_baseline:  # the prior image fails only once the moves began
        stack.faults["unhealthy"] = ()
        real_converge = stack.converge

        def converge(command):
            answer = real_converge(command)
            stack.faults["unhealthy"] = (BASE_REV,) if len(stack.converges) == 5 else ()
            return answer

        stack.converge = converge
    stack.install(monkeypatch)
    assert _rehearse() == rehearsal.UNCONFIRMED
    assert PASSED not in capsys.readouterr().out


def test_f6_a_failed_final_restore_refuses_even_when_the_prior_image_reads_back(home, monkeypatch, capsys):
    stack = Stack(converge_fail={5: "after"}).install(monkeypatch)  # applied, then its answer failed
    assert _rehearse() == rehearsal.RESTORED
    assert stack.converges == [APP_NEW, BASE_REV, APP_NEW, APP_NEW, BASE_REV] and stack.app["image"] == BASE_ID
    assert PASSED not in capsys.readouterr().out


# --- point 18 and 23, rule 7: two ssh arguments, standard input, no secret ---------------------------------------


def test_rule_7_every_remote_step_is_one_ssh_command_with_two_arguments_and_no_secret(home, monkeypatch, capsys):
    stack = Stack(**{"build": True}).install(monkeypatch)
    assert _rehearse() == rehearsal.NOT_SHIPPED
    stack2 = Stack().install(monkeypatch)
    assert _rehearse() is None
    for each in (stack, stack2):
        assert each.ssh and all(len(argv) == 3 and argv[1] == RUNNER for argv in each.ssh)
        assert all(argv[0] in ("ssh", "docker") for argv in each.calls)
    _assert_no_secret(stack, capsys.readouterr().out)
    _assert_no_secret(stack2, "")


def test_rule_7_the_real_pipe_sends_the_archive_on_standard_input_and_reads_both_statuses(tmp_path):
    out = tmp_path / "received"
    produced, received = rehearsal._pipe(
        [sys.executable, "-c", "import sys; sys.stdout.write('archive bytes'); sys.exit(3)"],
        [sys.executable, "-c", f"import sys; open({str(out)!r}, 'w').write(sys.stdin.read())"],
        30,
    )
    assert (produced, received) == (3, 0) and out.read_text() == "archive bytes"
    produced, received = rehearsal._pipe(
        [sys.executable, "-c", "print('x' * 100000)"], [sys.executable, "-c", "import sys; sys.exit(4)"], 30
    )
    assert received == 4


def test_rule_7_the_real_call_has_a_deadline_and_gives_no_input(tmp_path):
    assert rehearsal._call([sys.executable, "-c", "import sys; print(sys.stdin.read() == '')"], 30) == (0, b"True\n")
    with pytest.raises(subprocess.TimeoutExpired):
        rehearsal._call([sys.executable, "-c", "import time; time.sleep(5)"], 0.2)
    with pytest.raises(subprocess.TimeoutExpired):
        rehearsal._pipe([sys.executable, "-c", "import time; time.sleep(5)"], [sys.executable, "-c", "pass"], 0.2)


def test_rule_7_a_failed_or_raising_ssh_call_refuses_and_prints_no_raw_answer(home, monkeypatch, capsys):
    stack = Stack(raise_at="SecurityOptions").install(monkeypatch)
    assert _rehearse() == rehearsal.NO_ROOM
    stack = Stack(root=True).install(monkeypatch)
    assert _rehearse() == rehearsal.NO_ROOM
    _assert_no_secret(stack, capsys.readouterr().out)


# --- points 16 and 22, F7, rule 8: the release entry ---------------------------------------------------------------


def _config(root: Path, value: object = "unset") -> None:
    """The root home's config.yaml with the rehearsal setting ``value`` ("unset": an older config
    with no owner_app key at all)."""
    config = yaml.safe_load((root / "config.yaml").read_text())
    if value != "unset":
        config["release"]["owner_app"] = {"rehearse_on_journeys": value}
    (root / "config.yaml").write_text(yaml.safe_dump(config))


def _entry(monkeypatch, root, *kinds, stack=None, value="unset", settings=None, host=None, **app):
    _config(root, value)
    _home(root.parent, monkeypatch, settings)
    stack = (stack or Stack()).install(monkeypatch)
    batch_id = _accepted_parts(*kinds)
    host = host or PlatformHost()
    stub = App(root.parent, host.note, rehearsal=REAL_REHEARSE, **app).install(monkeypatch)
    return batch_id, _run(monkeypatch, host), host, stub, stack


def test_rule_8_a_passed_rehearsal_with_an_older_config_admits_the_production_runner(
    root, monkeypatch, capsys, sent, journeys
):
    batch_id, code, host, app, stack = _entry(monkeypatch, root, "app", result=None)
    assert code == 0 and sent == [RELEASED.format(batch_id)] and journeys == [1]
    assert host.journal[:6] == ["app label", "begin", *APP_STEPS[:4]]
    assert stack.converges == [APP_NEW, BASE_REV, APP_NEW, APP_NEW, BASE_REV]
    out = capsys.readouterr().out.splitlines()
    assert out.index(PASSED) < len(out) and _batch(batch_id)["state"] == "released"


def test_rule_8_false_skips_the_rehearsal_and_keeps_the_release_of_before(root, monkeypatch, sent, journeys):
    batch_id, code, host, _app, stack = _entry(monkeypatch, root, "app", value=False, result=None)
    assert code == 0 and stack.calls == [] and "app runner" in host.journal


@pytest.mark.parametrize("value", ["yes", "ü", "a\0b", 0], ids=["string", "multibyte", "nul", "zero"])
def test_rule_8_a_malformed_setting_refuses_the_owner_app_part_at_the_entry(root, monkeypatch, sent, value, capsys):
    batch_id, code, host, _app, stack = _entry(monkeypatch, root, "app", value=value)
    assert code == 1 and stack.calls == [] and sent == [REFUSED.format(batch_id)]
    assert "app runner" not in host.journal
    assert f"Refused: {rehearsal.NOT_VALID_SETTING}." in capsys.readouterr().out.splitlines()


def test_rule_8_an_app_only_failed_rehearsal_is_refused_with_no_runner_cleanup_or_journeys(
    root, monkeypatch, capsys, sent, delivered, journeys
):
    stack = Stack(converge_fail={2: "before"})
    batch_id, code, host, app, _stack = _entry(monkeypatch, root, "app", stack=stack)
    assert code == 1
    assert host.journal == ["app label", "begin", *APP_STEPS[:3], "app move back", "outcome refused"]
    assert "runner" not in app.calls and "cleanup" not in app.calls
    assert sent == [REFUSED.format(batch_id)] and journeys == [] and delivered == []
    out = capsys.readouterr().out.splitlines()
    assert f"Refused: {rehearsal.RESTORED}." in out
    _assert_no_secret(stack, "\n".join(out))


def test_rule_8_a_mixed_failed_rehearsal_uses_the_card_10_take_back(root, monkeypatch, capsys, sent, journeys):
    _config(root)
    _home(root.parent, monkeypatch)
    stack = Stack(unhealthy=(APP_NEW,)).install(monkeypatch)
    batch_id, code, host, app = _run_parts(monkeypatch, root, "platform", "app", rehearsal=REAL_REHEARSE)
    assert code == release_unit.RESTORED_EXIT_STATUS
    assert "app runner" not in host.journal and "runner" not in app.calls and "cleanup" not in app.calls
    assert "app move back" in host.journal and "outcome restored" in host.journal
    assert sent == [RESTORED.format(batch_id)] and journeys == []
    assert stack.app["image"] == BASE_ID
    assert "The owner app part was refused: the platform goes back to PREV" in capsys.readouterr().out


def test_f7_the_stop_flag_after_a_passed_rehearsal_refuses_before_the_production_runner(
    root, monkeypatch, capsys, sent, journeys
):
    stack = Stack()
    real_converge = stack.converge

    def converge(command):
        answer = real_converge(command)
        if len(stack.converges) == 5:
            _stop_signal()
        return answer

    stack.converge = converge
    batch_id, code, host, app, _stack = _entry(monkeypatch, root, "app", stack=stack)
    assert code == 1 and "runner" not in app.calls
    assert host.journal == ["app label", "begin", *APP_STEPS[:3], "app move back", "outcome refused"]
    out = capsys.readouterr().out.splitlines()
    assert out.index(PASSED) < out.index(STOPPED)


def test_rule_8_a_platform_only_batch_makes_no_rehearsal_call(root, monkeypatch, sent):
    _config(root)
    _home(root.parent, monkeypatch)
    stack = Stack().install(monkeypatch)
    _accepted_parts("platform")
    host = PlatformHost()
    App(root.parent, host.note, rehearsal=REAL_REHEARSE).install(monkeypatch)
    assert _run(monkeypatch, host) == 0
    assert stack.calls == [] and not (root / "journeys" / "run.lock").exists()


def test_rule_8_a_recovery_makes_no_rehearsal_call(root, monkeypatch, sent):
    _config(root)
    _home(root.parent, monkeypatch)
    stack = Stack().install(monkeypatch)
    _app_recovery(monkeypatch, root, RecoverHost(), "platform", "app", rehearsal=REAL_REHEARSE)
    assert stack.calls == [] and not (root / "journeys" / "run.lock").exists()


def test_rule_8_the_release_command_calls_the_sibling_it_imported_when_it_loaded():
    assert release_cmd.release_owner_app_rehearsal is rehearsal
    assert "release_owner_app_rehearsal" in release_cmd.__dict__


# --- points 25-27, 33 and 36, rule 9: accepted limits and the shared App fake -------------------------


def test_rule_9_the_rehearsal_stays_inside_its_accepted_limits(home, monkeypatch):
    stack = Stack().install(monkeypatch)
    before = {path.relative_to(home) for path in home.rglob("*")}
    assert _rehearse() is None
    # No pruning or removal of the unused candidate, no refresh, reset, isolation, journey or unit action.
    forbidden = ("prune", "rmi", " rm ", "refresh_stack", "reset_stack", "isolation_check", "run_once", "systemctl")
    assert not any(word in " ".join(argv) for argv in stack.calls for word in forbidden)
    # No durable phase record: the existing lock file is all the rehearsal leaves, and it stays in place.
    assert {path.relative_to(home) for path in home.rglob("*")} == before | {Path("journeys/run.lock")}


def test_rule_9_the_shared_app_fake_passes_the_rehearsal_through_its_install_seam(root, monkeypatch, sent, journeys):
    batch_id = _accepted_parts("app")
    host = PlatformHost()
    app = App(root.parent, host.note, result=None).install(monkeypatch)
    assert rehearsal.rehearse == app.rehearse
    assert _run(monkeypatch, host) == 0 and sent == [RELEASED.format(batch_id)] and journeys == [1]
    assert [(image, pins.new, pins.prev) for image, pins in app.rehearsed] == [
        (f"raphael-workspace:{APP_NEW}", APP_NEW, APP_PREV)
    ]
    assert "app runner" in host.journal and not any("rehears" in line for line in host.journal)
