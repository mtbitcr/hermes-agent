"""Card 11 of the owner app release plan: the owner app part is rehearsed on the Server 2 journeys
stack before production (owner facts m3-card-11, points 15 to 24 and 37).

Stack is a local fake of Server 1's docker and of Server 2 behind ``ssh``: it notes every command,
answers as stack_up.sh and docker answer, and moves the stack's app and gateway as the rehearsal's own
move makes them again.
The journeys run lock is a real lock on the temporary root home. The release entry tests run the
registered command with test_release_owner_app_run's App, given the real rehearsal through its
``rehearsal`` seam. No test makes a network, ssh or docker call."""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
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
STAGED_SHA = "5" * 64  # the staged stack-app.settings' digest, the running app's too (review 3 finding 1)
RUNNER = "raphael-runner@server-2.example"
SCRIPTS = "/home/raphael-runner/raphael-journeys"
ROOT_DIR = "/home/raphael-runner/.local/share/docker"
ENOUGH = 20 * 1024 * 1024  # KiB: exactly 20 GiB passes
SENTINEL = "SENTINEL-token-9f8e7d"  # a secret value: never on a command line, never printed
APP_C, GW_C = "raphael-journeys-app", "raphael-journeys-gateway"
CONTAINERS = tuple(f"raphael-journeys-{role}" for role in ("proxy", "app", "dashboard", "gateway", "browser"))
PASSED = rehearsal.PASSED_LINE
# The app's and the gateway's configuration as Docker prints it for a stack that stack_up.sh made.
APP_FORMED = "raphael-journeys-net 1 workspace volume:raphael-journeys-tokens:/var/lib/raphael-tokens:false; unless-stopped false false"
GATEWAY_FORMED = (
    f"raphael-journeys-platform:{PLATFORM}|gateway run|CMD-SHELL curl --silent --fail --max-time 5"
    " 127.0.0.1:8642/health > /dev/null 5s 10s 20s 3|volume:raphael-journeys-home:/opt/data:false;|unless-stopped false false home"
)


def _app_id(number: int) -> str:
    return f"{number:064x}"


class Stack:
    """Server 1's docker and Server 2 over ssh as the rehearsal asks them; every command noted.

    ``faults`` names one failure: versions, role (a container's state line, None for absent), form
    (the app's or the gateway's configuration line), base_tag_moved, rootful, root, avail (KiB answer or "short"), local,
    present (an unreadable answer), producer, consumer, loaded_label, tag, build, ca, cand_label,
    move_fail ({number: kind}), gateway_stale (move numbers), wrong_image (move numbers),
    unhealthy (revisions), created (containers stack_up.sh made with docker create), gateway_unhealthy (move numbers: running, its own health check failing), baseline_mode, settings_drift (move numbers), read_fault (a role), listing,
    space_drop, raise_at (command part), status_at ((command part, status)), staged (the staged settings check's answer),
    restarted (move numbers, 0 the baseline: the app restarts once after R6 has read), staged_changed (move numbers: the
    staged file no longer gives the proved digest from that move on), app_settings (move numbers: the app that move made
    runs with other settings than the pinned ones). A held ``lock`` path is probed at every command."""

    def __init__(self, **faults):
        self.faults = faults
        self.calls: list[list[str]] = []
        self.streams: list[tuple[list[str], list[str]]] = []
        self.moves: list[str] = []
        self.lock: Path | None = None
        self.lock_free_during: list[bool] = []
        self.s2 = {BASE_ID: BASE_REV} | ({NEW_ID: APP_NEW} if "present_already" in faults else {})
        self.tags = {f"raphael-journeys-app:{BASE_REV}-{CA}": BASE_ID}
        if "base_tag_moved" in faults:  # the prior revision's tag names another build than the running one
            self.s2[WRONG_ID] = BASE_REV
            self.tags[f"raphael-journeys-app:{BASE_REV}-{CA}"] = WRONG_ID
        self.staged_sha = STAGED_SHA  # the staged file's digest now (review 3 finding 1)
        self.app = {"id": _app_id(1), "image": BASE_ID, "ref": f"raphael-journeys-app:{BASE_REV}-{CA}", "settings": STAGED_SHA}
        self.gateway = {"id": _app_id(201), "image": GW_IMAGE, "mode": f"container:{_app_id(1)}", "running": "true",
                        "health": "healthy", "sha": SETTINGS_SHA}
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
        if (fault := self.faults.get("status_at")) and fault[0] in " ".join(argv):  # (part, status or "oserror")
            if fault[1] == "oserror":
                raise OSError("ssh could not start")
            return fault[1], (self.local(argv) if argv[0] == "docker" else self.answer(argv[2]))[1]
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
            status, avail = 0, (9 if "space_drop" in faults and self.moves else faults.get("avail", ENOUGH + 1))
            status, avail = faults.get("df_at", {}).get(len(self.remote("df -Pk")), (status, avail))  # (status, KiB) of that df
            if avail == "short":
                return status, b"Filesystem 1024-blocks Used Available Capacity Mounted on\n/dev/sdb1 9"
            return status, f"Filesystem 1024-blocks Used Available Capacity Mounted on\n/dev/sdb1 99 9 {avail} 9% /home\n".encode()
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
        if (role := faults.get("read_fault")) and role in command and not command.endswith(" " + " ".join(CONTAINERS)):
            return 1, self.raw  # any read of that role but the five roles' check before any write
        if command.startswith("docker ps --all --no-trunc --format "):  # the containers, for a move
            if "listing" in faults:
                return 1, self.raw
            others = [f"{name} {_app_id(80 + n)} owned" for n, name in enumerate(CONTAINERS) if name not in (APP_C, GW_C)]
            ours = [f"{name} {made['id']} owned" for name, made in ((APP_C, self.app), (GW_C, self.gateway)) if made["id"]]
            return 0, "".join(f"{line}\n" for line in others + ours).encode()
        if command.endswith("echo 'rehearsal: staged'"):  # the staged settings, read only (round 3 finding F-1)
            assert command.startswith(f"cd '{SCRIPTS}' || exit 3\n") and f"\ndocker exec --env-file stack-app.settings {APP_C} sh -c " in command
            assert not re.search(r"\bdocker (run|create|container|start)\b", command)  # review 3 finding 2: no container made
            if "staged" in faults:
                return faults["staged"]
            if 'test "$g" = "$h" || exit 16\necho "$h"\n' not in command:  # a check without the comparison prints the line
                return 0, b"rehearsal: staged\n"
            if self.app["settings"] != self.staged_sha:  # review 3 finding 1: not the running app's settings
                return 16, b""
            return 0, f"{self.staged_sha}  -\nrehearsal: staged\n".encode()
        if command.endswith('\necho "$g"'):  # the app's settings of the template's names, read only (review 3 finding 1)
            assert command.startswith(f"cd '{SCRIPTS}' || exit 3\n") and "'{{range .Config.Env}}{{println .}}{{end}}' " in command
            return (0, f"{self.app['settings']}  -\n".encode()) if self.app["id"] else (15, b"")
        if "--name raphael-journeys-app " in command:
            return self.move(command)
        if command.startswith("docker exec"):
            assert command.startswith(f"docker exec {APP_C} node -e ")
            if not self.app["id"]:
                return 1, b""
            r6 = command == f"docker exec {APP_C} node -e {shlex.quote(rehearsal._WORKSPACE_READS)}"
            if r6 and len(self.moves) in faults.get("restarted", ()):  # R6 has read; then the app restarts once
                self.app["state"] = "restarting 1 starting"
            return (1, b"") if self.s2[self.app["image"]] in faults.get("unhealthy", ()) else (0, b"")
        if not (self.app["id"] and self.gateway["id"]) and command.startswith("docker inspect"):
            return 1, b"Error: No such container\n"  # a half-made move left them out
        if command.startswith("docker inspect --type container") and command.endswith(f" {APP_C}"):
            app = self.app
            label = self.s2.get(app["image"], "")
            return 0, f"{app['id']} {app['image']} {app['ref']} {label} {app.get('state', 'running 0 healthy')}\n".encode()
        if command.endswith(" " + " ".join(CONTAINERS)):  # the five roles, read only
            assert command.startswith("docker inspect --type container --format ")
            roles = {name: "owned true healthy" for name in CONTAINERS} | faults.get("role", {})
            lines = "".join(f"/{name} {roles[name]}\n" for name in CONTAINERS if roles[name] is not None)
            return (1 if None in roles.values() else 0), lines.encode()
        if "AttachStdout" in command:  # the app's and the gateway's configuration, read only
            assert command.endswith(f" && docker image inspect --format '{{{{.Id}}}}' 'raphael-journeys-platform:{PLATFORM}'")
            made = {name: _attached(formed) if name in faults.get("created", ()) else formed
                    for name, formed in ((APP_C, APP_FORMED), (GW_C, GATEWAY_FORMED))}
            form = {"app": made[APP_C], "gateway": made[GW_C], "platform": GW_IMAGE} | faults.get("form", {})
            return 0, f"{form['app']}\n{form['gateway']}\n{form['platform']}\n".encode()
        if GW_C in command and "sha256sum" in command:
            return 0, f"{self.gateway['sha']}  -\n".encode()
        if command.startswith("docker inspect --type container") and command.endswith(f" {GW_C}"):
            gate = self.gateway
            return 0, f"{gate['image']} {gate['mode']} {gate['running']} {gate['health']}\n".encode()
        raise AssertionError(f"unexpected command {command!r}")

    def move(self, command: str):
        """The rehearsal's move as Server 2's shell runs it: both references must still name the
        pinned images and both containers be removed by the IDs just read, or nothing is written;
        then the app is made from its reference and the gateway in its namespace. Every write names
        the app or the gateway, and none is a converge, a build or a pull."""
        found = re.match(
            rf"""a=\$\(docker image inspect --format '{{{{\.Id}}}}' 'raphael-journeys-app:([0-9a-f]{{40}})-{CA}'\) && test "\$a" = '(sha256:[0-9a-f]{{64}})'"""
            rf""" && p=\$\(docker image inspect --format '{{{{\.Id}}}}' 'raphael-journeys-platform:{PLATFORM}'\) && test "\$p" = '([^']*)' && """,
            command,
        )
        assert found, command
        revision, pinned, platform_image = found.groups()
        assert re.findall(r"--name (\S+)", command) == [APP_C, GW_C]
        created = self.faults.get("created", ())  # round 3 finding F-2: each made again in the shape stack_up.sh gave it
        made = re.findall(r"=\$\(docker (run --detach|create) --pull never --label raphael-journeys\.made-by=stack_up"
                          r" --restart unless-stopped --name (\S+) ", command)
        assert made == [("create" if name in created else "run --detach", name) for name in (APP_C, GW_C)], command
        assert re.findall(r'docker start "\$(\w)" > /dev/null', command) == [v for name, v in ((APP_C, "n"), (GW_C, "g")) if name in created]
        assert not re.search(r"stack_up\.sh|docker (restart|stop|kill|rename|update|network|volume|build|tag|pull|load|rmi|image rm)\b", command)
        assert f" --env-file '{SCRIPTS}/stack-app.settings' 'raphael-journeys-app:{revision}-{CA}')" in command
        assert f""" --network "container:$n" """ in command and command.endswith(" && echo 'rehearsal: moved'")
        removed = re.findall(r"docker rm --force ([0-9a-f]{64}) > /dev/null && ", command)
        pin = re.search(r""" && test "\$h" = '([0-9a-f]*)  -' && """, command)  # review 3 finding 1: the proved settings
        if pin is not None:  # the staged file's digest, taken before the first removal
            assert "docker rm" not in command[:pin.start()]
            assert f"sed -e '/^#/d' -e '/^[[:space:]]*$/d' '{SCRIPTS}/stack-app.settings')" in command[:pin.start()]
        self.moves.append(revision)
        number = len(self.moves)
        if number in self.faults.get("staged_changed", ()):
            self.staged_sha = "4" * 64
        kind = self.faults.get("move_fail", {}).get(number)
        ref = f"raphael-journeys-app:{revision}-{CA}"
        present = [made["id"] for made in (self.gateway, self.app) if made["id"]]
        if kind == "killed":  # the local ssh client was killed by a signal: no terminal reply, nothing seen applied
            return -9, b""
        if kind == "before" or self.tags.get(ref) != pinned or platform_image != GW_IMAGE or removed != present:
            return 1, self.raw  # the shell stops before its first write
        if pin is not None and pin.group(1) != self.staged_sha:
            return 1, b""  # so does a staged file that no longer gives the pinned digest
        if kind == "half":  # both removed, then the app could not be made
            self.app, self.gateway["id"] = {"id": "", "image": "", "ref": ""}, ""
            return 1, self.raw
        image = WRONG_ID if number in self.faults.get("wrong_image", ()) else pinned
        if image == WRONG_ID:
            self.s2[WRONG_ID] = revision
        self.app = {"id": _app_id(number + 1), "image": image, "ref": ref,
                    "settings": "3" * 64 if number in self.faults.get("app_settings", ()) else self.staged_sha}
        self.gateway["id"] = _app_id(number + 201)
        self.gateway["health"] = "unhealthy" if number in self.faults.get("gateway_unhealthy", ()) else "healthy"
        if number not in self.faults.get("gateway_stale", ()):
            self.gateway["mode"] = f"container:{self.app['id']}"
        if number in self.faults.get("settings_drift", ()):
            self.gateway["sha"] = "8" * 64
        if kind == "after":  # applied, then the answer failed
            return 1, self.raw
        if kind == "lost":  # applied, then ssh itself failed: no answer of the command came back
            return 255, b""
        if kind == "killed_applied":  # applied, then the local ssh client was killed by a signal
            return -9, b""
        return 0, b"rehearsal: moved\n"


def _attached(formed: str) -> str:
    """A configuration line of a container stack_up.sh made with docker create (its first reset, the
    token files missing): docker create attaches standard output and error, docker run --detach not."""
    assert formed.count("unless-stopped false false") == 1
    return formed.replace("unless-stopped false false", "unless-stopped true true")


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
    assert stack.moves == [APP_NEW, BASE_REV, APP_NEW, APP_NEW, BASE_REV]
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


# Review finding A: the root config.yaml as the gate's strict, silent reader sees it.
_CONFIGS = {
    "missing": (None, True),
    "empty": (b"", True),
    "older": (b"release:\n  checkout: /srv/hermes\n", True),
    "empty-owner-app": (b"release:\n  owner_app: {}\n", True),
    "true": (b"release:\n  owner_app:\n    rehearse_on_journeys: true\n", True),
    "false": (b"release:\n  owner_app:\n    rehearse_on_journeys: false\n", False),
    "string-false": (b"release:\n  owner_app:\n    rehearse_on_journeys: 'false'\n", None),
    "zero": (b"release:\n  owner_app:\n    rehearse_on_journeys: 0\n", None),
    "negative": (b"release:\n  owner_app:\n    rehearse_on_journeys: -1\n", None),
    "multibyte": ("release:\n  owner_app:\n    rehearse_on_journeys: ja ✓\n".encode(), None),
    "unparseable": (f"release:\n  owner_app: {{rehearse_on_journeys: '{SENTINEL}\n".encode(), None),
    "nul": (b"release:\n  owner_app:\n    rehearse_on_journeys: fa\x00lse\n", None),
    "not-utf8": (b"release:\n  owner_app:\n    rehearse_on_journeys: \xff\xfe\n", None),
    "null-root": (b"null\n", None),
    "list-root": (f"- {SENTINEL}\n".encode(), None),
    "release-not-mapping": (f"release: {SENTINEL}\n".encode(), None),
    "release-null": (b"release:\n", None),
    "folder": ("folder", None),
}


@pytest.mark.parametrize("name", list(_CONFIGS))
def test_finding_a_the_gate_reads_the_root_config_strictly_and_silently(home, monkeypatch, capsys, caplog, name):
    data, expected = _CONFIGS[name]
    config = home / "config.yaml"
    if data == "folder":  # a read that raises
        config.mkdir()
    elif data is not None:
        config.write_bytes(data)
    caplog.set_level("DEBUG")
    assert rehearsal._enabled(rehearsal.release_settings) is expected
    stack = Stack().install(monkeypatch)
    answer = _rehearse(settings=rehearsal.release_settings)
    assert answer == (rehearsal.NOT_VALID_SETTING if expected is None else None)
    assert (stack.calls == []) is (expected is not True)
    captured = capsys.readouterr()
    assert "config" not in captured.err and SENTINEL not in captured.out + captured.err
    assert SENTINEL not in caplog.text and not any("parse" in record.getMessage() for record in caplog.records)


# Review 3 finding 4: the loader keeps only the last definition of a key, so the gate reads each key
# of its path on config.yaml's text: two definitions on the path refuse, a key merged in by << counting.
_GATE = "release:\n  owner_app:\n"
_DEFINED = {
    "quoted-again": (_GATE + '    rehearse_on_journeys: true\n    "rehearse_on_journeys": false\n', None),
    "flow": ("release:\n  owner_app: {rehearse_on_journeys: true, rehearse_on_journeys: false}\n", None),
    "explicit-key": (_GATE + "    rehearse_on_journeys: true\n    ? rehearse_on_journeys\n    : false\n", None),
    "tagged-key": (_GATE + "    !!str rehearse_on_journeys: true\n    rehearse_on_journeys: false\n", None),
    "zero-then-false": (_GATE + "    rehearse_on_journeys: 0\n    rehearse_on_journeys: false\n", None),
    "negative-then-false": (_GATE + "    rehearse_on_journeys: -1\n    rehearse_on_journeys: false\n", None),
    "empty-then-false": (_GATE + "    rehearse_on_journeys:\n    rehearse_on_journeys: false\n", None),
    "merged-and-written": (_GATE + "    <<: {rehearse_on_journeys: true}\n    rehearse_on_journeys: false\n", None),
    "merged-twice": (_GATE + "    <<: [{rehearse_on_journeys: false}, {rehearse_on_journeys: true}]\n", None),
    "release-merged-at-the-root": (
        "<<: {release: {owner_app: {rehearse_on_journeys: true}}}\nrelease:\n  owner_app:\n    rehearse_on_journeys: false\n", None
    ),
    "owner-app-by-anchor-and-written": (
        "x: &o {rehearse_on_journeys: true}\nrelease:\n  <<: {owner_app: *o}\n  owner_app: {rehearse_on_journeys: false}\n", None
    ),
    # One definition of each key on the path: the opt-out stands.
    "merged-once": (_GATE + "    <<: {rehearse_on_journeys: false}\n", False),
    "by-alias": ("x: &o {rehearse_on_journeys: false}\nrelease:\n  owner_app: *o\n", False),
    "multibyte-look-alike": (_GATE + "    rehearse_on_journeyś: true\n    rehearse_on_journeys: false\n", False),
    "nul-in-another-key": (_GATE + '    "rehearse_on_journeys\\0": true\n    rehearse_on_journeys: false\n', False),
    "twice-off-the-path": ("release:\n  checkout: /a\n  checkout: /b\n  owner_app:\n    rehearse_on_journeys: false\n", False),
}


@pytest.mark.parametrize("name", list(_DEFINED))
def test_review_3_finding_4_each_key_of_the_gate_s_path_is_defined_once_in_the_text(home, capsys, caplog, name):
    data, expected = _DEFINED[name]
    (home / "config.yaml").write_text(f"# {SENTINEL}\n{data}", encoding="utf-8")
    caplog.set_level("DEBUG")
    assert rehearsal._enabled(rehearsal.release_settings) is expected
    captured = capsys.readouterr()
    assert captured.out == captured.err == "" and caplog.text == ""


def test_review_3_finding_4_a_text_read_that_raises_refuses_silently(home, monkeypatch, capsys, caplog):
    (home / "config.yaml").write_text("release:\n  owner_app:\n    rehearse_on_journeys: false\n")

    def raising() -> str:
        raise OSError(f"cannot read {SENTINEL}")

    monkeypatch.setattr(rehearsal, "_config_text", raising)
    caplog.set_level("DEBUG")
    assert rehearsal._enabled(rehearsal.release_settings) is None
    captured = capsys.readouterr()
    assert captured.out == captured.err == "" and caplog.text == ""


_TWICE = _GATE + "    rehearse_on_journeys: true\n    rehearse_on_journeys: false\n"
_FALSE = _GATE + "    rehearse_on_journeys: false\n"


@pytest.mark.parametrize("window", ["before-the-strict-read", "after-the-strict-read"])
@pytest.mark.parametrize(
    "first, then, expected",
    [(_TWICE, _FALSE, None), (_FALSE, _TWICE, None), (_FALSE, _GATE + "    rehearse_on_journeys: true\n", None),
     (_FALSE, None, None), (_FALSE, "release: {owner_app: [\n", None), (_FALSE, _FALSE, False)],
    ids=["twice-then-once", "once-then-twice", "false-then-true", "then-missing", "then-unparseable", "same-bytes-again"],
)
def test_review_3_finding_4_the_check_reads_the_bytes_the_strict_read_parsed(home, monkeypatch, window, first, then, expected):
    """The text is read before and after the strict read and must be the same: a config.yaml
    changed on either side of the strict read refuses; one written again with its bytes does not."""
    config = home / "config.yaml"
    config.write_text(first)
    name = "_config_text" if window == "before-the-strict-read" else "_read_raw_config_impl"
    real, changed = getattr(rehearsal, name), []

    def read_then_change(**kwargs):
        answer = real(**kwargs)
        if not changed:
            changed.append(config.unlink())
            if then is not None:
                config.write_text(then)
        return answer

    monkeypatch.setattr(rehearsal, name, read_then_change)
    assert rehearsal._enabled(rehearsal.release_settings) is expected and changed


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
    assert stack.streams == [] and stack.moves == []
    assert stack.remote("docker tag") == [] and stack.remote("build app") == []


_STACK_UP = Path(rehearsal.__file__).resolve().parents[1] / "scripts" / "journeys" / "stack_up.sh"
_VERSIONS_DOCKER = """#!{python}
import json, sys
state = json.load(open({state!r}))
form, target = sys.argv[sys.argv.index("--format") + 1], sys.argv[-1]
found = [made for name, made in state.items() if target in (name, made["id"])]
if not found:
    sys.stderr.write("Error: No such container: " + target + "\\n")
    sys.exit(1)
print(found[0]["image"] if form == "{{{{.Config.Image}}}}" else found[0]["id"] + " owned")
"""


def _versions_reply(tmp_path: Path, absent: str | None = None) -> tuple[int, bytes]:
    """stack_up.sh versions itself, run with a stand-in docker for the healthy stack or with the
    container ``absent``: the script's actual reply."""
    folder = tmp_path / "versions"
    folder.mkdir()
    images = {
        "proxy": f"raphael-journeys-proxy:{PROXY}", "app": f"raphael-journeys-app:{BASE_REV}-{CA}",
        "dashboard": f"raphael-journeys-platform:{PLATFORM}", "gateway": f"raphael-journeys-platform:{PLATFORM}",
        "browser": f"raphael-journeys-browser:{BASE_REV}-{CA}",
    }
    state = {f"raphael-journeys-{role}": {"id": _app_id(number + 50), "image": image}
             for number, (role, image) in enumerate(images.items()) if f"raphael-journeys-{role}" != absent}
    (folder / "state").write_text(json.dumps(state))
    (folder / "docker").write_text(_VERSIONS_DOCKER.format(python=sys.executable, state=str(folder / "state")))
    (folder / "hostname").write_text("#!/bin/sh\necho server-2\n")
    for name in ("docker", "hostname"):
        (folder / name).chmod(0o755)
    done = subprocess.run(
        ["bash", str(_STACK_UP), "versions"], stdin=subprocess.DEVNULL, capture_output=True, timeout=60,
        env={**os.environ, "PATH": f"{folder}:{os.environ['PATH']}", "JOURNEY_STACK_HOST": "server-2", "TMPDIR": str(folder)},
    )
    return done.returncode, done.stdout


def _no_write(stack: Stack) -> None:
    assert stack.streams == [] and stack.moves == []
    assert stack.remote("docker tag") == [] and stack.remote("build app") == []


def test_finding_b_the_script_s_reply_for_a_missing_proxy_refuses_before_any_write(home, monkeypatch, tmp_path):
    """Review finding B: stack_up.sh versions answers "proxy none" for a missing proxy, and exit 0."""
    reply = _versions_reply(tmp_path, absent="raphael-journeys-proxy")
    assert reply[0] == 0 and reply[1].startswith(b"proxy none\napp ")
    stack = Stack(versions=reply, role={"raphael-journeys-proxy": None}).install(monkeypatch)
    assert _rehearse() == rehearsal.NOT_PROVED
    _no_write(stack)


def test_finding_b_a_stopped_browser_that_versions_cannot_tell_refuses_before_any_write(home, monkeypatch, tmp_path):
    """versions reads tags only: its actual reply for a stack with a stopped browser is the healthy
    stack's. The read-only check of the five roles tells it."""
    reply = _versions_reply(tmp_path)
    assert reply == Stack().answer(f"cd '{SCRIPTS}' && ./stack_up.sh versions")
    stack = Stack(versions=reply, role={"raphael-journeys-browser": "owned false unhealthy"}).install(monkeypatch)
    assert _rehearse() == rehearsal.NOT_PROVED
    _no_write(stack)
    assert len(stack.remote("raphael-journeys-browser")) == 1  # one read of it, and no write


@pytest.mark.parametrize(
    "role",
    [{"raphael-journeys-dashboard": None}, {"raphael-journeys-browser": None},
     {"raphael-journeys-proxy": "owned false none"}, {"raphael-journeys-dashboard": "owned true unhealthy"},
     {"raphael-journeys-browser": "owned true starting"}, {"raphael-journeys-proxy": "foreign true healthy"},
     {"raphael-journeys-gateway": "owned true none"}, {"raphael-journeys-app": "owned true healthy extra"}],
    ids=["dashboard-absent", "browser-absent", "proxy-stopped", "dashboard-unhealthy", "browser-starting",
         "proxy-foreign", "gateway-no-health", "unreadable"],
)
def test_finding_b_an_absent_stopped_unhealthy_or_foreign_role_refuses_before_any_write(home, monkeypatch, role):
    stack = Stack(role=role).install(monkeypatch)
    assert _rehearse() == rehearsal.NOT_PROVED
    _no_write(stack)


@pytest.mark.parametrize(
    "faults",
    [{"form": {"app": APP_FORMED.replace(" workspace ", " ")}},
     {"form": {"app": APP_FORMED.replace("raphael-journeys-net 1", "raphael-journeys-net 2")}},
     {"form": {"app": APP_FORMED.replace(":false;", ":true;")}},
     {"form": {"app": APP_FORMED.replace("unless-stopped false false", "unless-stopped true false")}},
     {"form": {"gateway": GATEWAY_FORMED.replace("unless-stopped false false", "unless-stopped false true")}},
     {"form": {"gateway": GATEWAY_FORMED.replace("gateway run", "gateway run --replace")}},
     {"form": {"gateway": GATEWAY_FORMED.replace(" 5s ", " 30s ")}},
     {"form": {"gateway": GATEWAY_FORMED.replace("raphael-journeys-home", "raphael-journeys-tokens")}},
     {"form": {"gateway": GATEWAY_FORMED.replace(" home", " ")}},
     {"form": {"gateway": GATEWAY_FORMED.replace("unless-stopped", "always")}},
     {"form": {"platform": WRONG_ID}},
     {"base_tag_moved": True}],
    ids=["app-alias", "app-second-network", "app-read-only-tokens", "app-half-attached", "gateway-half-attached",
         "gateway-command",
         "gateway-health-check", "gateway-volume", "gateway-home", "gateway-restart", "gateway-image-tag",
         "app-tag-moved"],
)
def test_finding_b_an_app_or_gateway_not_configured_as_the_stack_makes_it_refuses_before_any_write(
    home, monkeypatch, faults
):
    """The rehearsal makes the app and the gateway again as stack_up.sh makes them, from the exact
    images the baseline pins: an original that is configured otherwise, or a tag that names another
    image, cannot come back as it was and refuses before any write."""
    stack = Stack(**faults).install(monkeypatch)
    assert _rehearse() == rehearsal.NOT_PROVED
    _no_write(stack)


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
    [{"move_fail": {2: "before"}}, {"raise_at": "docker rm --force"}, {"producer": 1}],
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
    assert _lock_free(home / "journeys" / "run.lock") and stack.moves == []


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
    assert stack.streams == [] and stack.remote("build app") == [] and stack.moves == []


_SCRIPTS_SOURCE = Path(__file__).resolve().parents[2] / "scripts" / "journeys"
_STAGED_FILES = ("stack-app.settings", "synthetic_proxy.py", "stack.env.template")
_ENV_FORMAT = "{{range .Config.Env}}{{println .}}{{end}}"  # a container's settings, one a line (review 3 finding 1)


def _staged_on_server_2(tmp_path, monkeypatch, change=None, *, helper="exit 0", sed=None, running=None, inspect=0):
    """The staged settings check run by a real shell in a copy of the scripts folder; ``change``
    edits the copied stack-app.settings (None: kept; "absent": removed); the stand-in docker notes
    the helper's arguments and runs ``helper``; asked to inspect, it prints ``running`` as the
    running app's settings (by default those the unchanged file made) and exits ``inspect``.
    Answers (proved, the docker calls)."""
    scripts = tmp_path / "raphael-journeys"
    scripts.mkdir(parents=True)
    for name in _STAGED_FILES:
        (scripts / name).write_bytes((_SCRIPTS_SOURCE / name).read_bytes())
    settings = scripts / "stack-app.settings"
    (tmp_path / "running").write_text(_running_env(settings.read_bytes()) if running is None else running)
    if change == "absent":
        settings.unlink()
    elif change is not None:
        settings.write_text(change(settings.read_text()))
    log = tmp_path / "docker.log"
    log.touch()
    stand_ins = {"docker": f'printf "%s\\n" "$*" >> {log}\ncase $1 in inspect) cat {tmp_path / "running"}; exit {inspect} ;; esac\n{helper}'}
    if sed is not None:
        stand_ins["sed"] = sed.format(real=shutil.which("sed"))
    _shell_with(tmp_path, monkeypatch, **stand_ins)
    stack = rehearsal._Rehearsal(RUNNER, str(scripts), NEW_ID, APP_NEW)
    stack.platform, stack.gateway = PLATFORM, {"image": GW_IMAGE, "settings": SETTINGS_SHA}
    try:
        proved = stack._staged()
    except Exception:
        proved = False
    return proved, log.read_text().splitlines()


def _line_of(name: str, text: str) -> str:
    return next(line for line in text.splitlines() if line.startswith(f"{name}="))


_STAGED_FAULTS = {
    "absent": "absent",
    "not-name-value": lambda text: text + "not a setting\n",
    "not-on-template": lambda text: text + "RAPHAEL_UNLISTED=1\n",
    "named-twice": lambda text: text + _line_of("PORT", text) + "\n",
    "issuer-not-the-proxy-s": lambda text: text.replace(_line_of("RAPHAEL_ACCESS_ISSUER", text),
                                                        "RAPHAEL_ACCESS_ISSUER=https://team.example.invalid"),
    "token-file-outside": lambda text: text.replace(_line_of("HERMES_API_TOKEN_FILE", text), "HERMES_API_TOKEN_FILE=/tmp/t"),
    "no-issuer": lambda text: text.replace(_line_of("RAPHAEL_ACCESS_ISSUER", text) + "\n", ""),
    "empty": lambda text: "",
}


@pytest.mark.parametrize("change", list(_STAGED_FAULTS.values()), ids=list(_STAGED_FAULTS))
def test_finding_f1_missing_or_invalid_staged_settings_are_not_proved(tmp_path, monkeypatch, change):
    """Round 3 finding F-1: the staged stack-app.settings that every move and the restore hand to
    docker is proved on Server 2, read only, with stack_up.sh's own rules: there, NAME=value lines
    of the owner app's template names, each once, the proxy's own issuer, token files under the
    token folder. A fault refuses with no helper started."""
    proved, helper = _staged_on_server_2(tmp_path, monkeypatch, change)
    assert not proved and helper == []


def test_finding_f1_the_stack_s_own_settings_are_proved_and_values_stay_on_server_2(tmp_path, monkeypatch):
    plain = _staged_on_server_2(tmp_path / "a", monkeypatch)
    spaced = _staged_on_server_2(tmp_path / "b", monkeypatch, lambda text: "# a note\n\n   \n" + text + "\n")
    for proved, helper in (plain, spaced):
        # Review 3 finding 1 (this was len(helper) == 1): then the running app's settings are read, nothing else.
        assert proved and len(helper) == 2 and helper[1] == f"inspect --type container --format {_ENV_FORMAT} {APP_C}"
        # Review 3 finding 2 (this assertion was the docker run helper's): the token test runs in the running app.
        assert helper[0].startswith(f"exec --env-file stack-app.settings {APP_C} sh -c ")
        assert "https://" not in helper[0] and "/var/lib/raphael-tokens/" not in helper[0]  # names only, no value
        assert helper[0].count("test -s ") == 7


@pytest.mark.parametrize(
    "helper, sed",
    [("exit 1", None), ("echo plausible; exit 125", None), ("exit 0", '{real} "$@"; exit 1'), ("exit 0", "exit 0"),
     ("exit 0", 'case "$*" in *stack.env.template*) {real} "$@"; exit 1 ;; esac; exec {real} "$@"')],
    ids=["token-files-missing", "helper-fails-after-output", "sed-fails-after-output", "sed-gives-nothing",
         "template-read-fails-after-output"],
)
def test_finding_f1_every_producer_of_the_staged_proof_must_succeed(tmp_path, monkeypatch, helper, sed):
    proved, _helper = _staged_on_server_2(tmp_path, monkeypatch, helper=helper, sed=sed)
    assert not proved


def test_finding_f1_unproved_staged_settings_refuse_before_any_write(home, monkeypatch, capsys):
    stack = Stack(staged=(4, b"")).install(monkeypatch)
    assert _rehearse() == rehearsal.NOT_PROVED
    _no_write(stack)
    assert stack.app["id"] == _app_id(1) and stack.gateway["id"] == _app_id(201)
    assert stack.remote("df -Pk") == [f"df -Pk '{ROOT_DIR}'"]  # nothing past the first checks
    _assert_no_secret(stack, capsys.readouterr().out)


def test_finding_f1_unproved_staged_settings_refuse_the_registered_release(root, monkeypatch, capsys, sent, journeys):
    stack = Stack(staged=(1, b"rehearsal: staged\n"))  # the right line, then a failure: not proved
    batch_id, code, host, app, _stack = _entry(monkeypatch, root, "app", stack=stack)
    assert code == 1 and sent == [REFUSED.format(batch_id)] and journeys == []
    assert "app runner" not in host.journal and stack.moves == [] and stack.streams == []
    assert f"Refused: {rehearsal.NOT_PROVED}." in capsys.readouterr().out.splitlines()


_TOKENS = ("workspace", "recommendations", "connections", "automations", "models", "executor", "planner")
_EXEC_DOCKER = """#!{python}
import json, os, subprocess, sys
args, state = sys.argv[1:], json.load(open({state!r}))
with open({log!r}, "a") as noted:
    noted.write(json.dumps(args) + "\\n")
if args[:2] == ["exec", "--env-file"] and args[3:6] == ["raphael-journeys-app", "sh", "-c"]:
    env = dict(os.environ)  # the running app's process, the file's settings over its own as docker reads them
    for line in open(args[2], encoding="utf-8").read().splitlines():
        if line.strip() and not line.lstrip().startswith("#"):
            name, _is, value = line.lstrip().partition("=")
            env[name] = value.replace("/var/lib/raphael-tokens/", state["tokens"] + "/")
    sys.exit(subprocess.run(args[4:], env=env).returncode)
if args == ["inspect", "--type", "container", "--format", "{{{{range .Config.Env}}}}{{{{println .}}}}{{{{end}}}}", "raphael-journeys-app"]:
    sys.stdout.buffer.write(state["env"].encode())
    sys.exit(state["inspect"])
sys.exit(125)
"""


def _running_env(made_with: bytes) -> str:
    """The running app's settings as docker inspect prints them: the image's own, not on the
    template, around the ones it was made with, in another order than the file's."""
    lines = [line for line in made_with.decode().splitlines() if line.strip() and not line.startswith("#")]
    return "".join(f"{line}\n" for line in ["PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
                                             *reversed(lines), "NODE_VERSION=22.12.0"])


def _digest(lines) -> str:
    """The digest Server 2's shell gives settings lines: sorted bytewise, each ended by a newline."""
    return hashlib.sha256(b"".join(line + b"\n" for line in sorted(lines))).hexdigest()


def _staged_digest(data: bytes) -> str:
    """A staged file's settings as docker reads them: # and blank lines skipped (review 3 finding 1)."""
    return _digest(line for line in data.split(b"\n") if line.strip() and not line.startswith(b"#"))


def _app_digest(env: bytes) -> str:
    """A container's settings of the names on the template's owner app section, as inspect prints them."""
    lines = (_SCRIPTS_SOURCE / "stack.env.template").read_bytes().split(b"\n")
    section = lines[lines.index(b"[env raphael-journeys-app]") + 1:]
    names = set(section[:next(n for n, line in enumerate(section) if line.startswith(b"["))]) - {b""}
    return _digest(line for line in env.split(b"\n") if line.partition(b"=")[0] in names)


_REAL_TIME = {name: getattr(time, name) for name in ("sleep", "monotonic", "time")}  # as the module loads: no fake clock yet


@contextlib.contextmanager
def _real_time():
    """The time module's real clock around a stand-in Server 2's own child process, and what was there
    back after: subprocess sleeps until it can reap the child, and the release's fake clock would move
    the rehearsal's box on a day at each of those sleeps (the code host's CI, run 49562596001)."""
    with pytest.MonkeyPatch.context() as patch:
        for name, real in _REAL_TIME.items():
            patch.setattr(time, name, real)
        yield


def _release_with_staged_shell(tmp_path, monkeypatch, root, *, change=None, absent=(), empty=(), running=None, inspect=0,
                               stack=None, tools=None, unreaped=None, **app):
    """The registered release with the actual staged settings check run by a real local sh in a copy
    of the staged files, its docker a stand-in that notes every call: exec runs in the running app as
    docker would, the token folder a local one; inspect gives the running app's settings (by default
    those the unchanged file made); any other docker call fails. ``change`` edits the staged file's
    bytes; ``tools`` adds stand-in programs and the staged shell's exit status is kept in the folder's
    ``status`` (review 4). With ``unreaped``, a list, the staged shell's child reads as not yet reaped
    at its first os.WNOHANG poll, as on the code host's loaded runner, and the list notes its pid. The
    Stack answers every other command. Answers _entry's five and the docker calls."""
    scripts, folder, tokens = (tmp_path / name for name in ("raphael-journeys", "server-2", "tokens"))
    for path in (scripts, folder, tokens):
        path.mkdir(parents=True)
    for name, body in (tools or {}).items():
        (folder / name).write_text(f"#!/bin/sh\n{body}\n")
        (folder / name).chmod(0o755)
    for name in _STAGED_FILES:
        (scripts / name).write_bytes((_SCRIPTS_SOURCE / name).read_bytes())
    made_with = (scripts / "stack-app.settings").read_bytes()
    if change is not None:
        (scripts / "stack-app.settings").write_bytes(change(made_with))
    for name in _TOKENS:
        if name not in absent:
            (tokens / f"{name}.token").write_text("" if name in empty else SENTINEL)
    state = {"tokens": str(tokens), "env": _running_env(made_with) if running is None else running, "inspect": inspect}
    (folder / "state").write_text(json.dumps(state))
    (folder / "log").touch()
    (folder / "docker").write_text(_EXEC_DOCKER.format(python=sys.executable, state=str(folder / "state"), log=str(folder / "log")))
    (folder / "docker").chmod(0o755)
    stack = stack or Stack()
    stack.staged_sha = _staged_digest((scripts / "stack-app.settings").read_bytes())  # what the moves' shells read
    stack.app["settings"] = _app_digest(state["env"].encode())
    answer = stack.answer

    def staged_in_sh(command):
        if not command.endswith("echo 'rehearsal: staged'"):
            return answer(command)
        assert command.startswith(f"cd '{SCRIPTS}' ")
        reap = os.waitpid

        def first_poll_unreaped(pid, options):  # the child's pipes ended before the child could be reaped
            if options & os.WNOHANG and pid not in unreaped:
                unreaped.append(pid)
                return 0, 0
            return reap(pid, options)

        with _real_time(), pytest.MonkeyPatch.context() as patch:
            if unreaped is not None:
                patch.setattr(os, "waitpid", first_poll_unreaped)
            done = subprocess.run(["sh", "-c", command.replace(f"cd '{SCRIPTS}' ", f"cd '{scripts}' ", 1)], stdin=subprocess.DEVNULL,
                                  capture_output=True, timeout=60, env={**os.environ, "PATH": f"{folder}:{os.environ['PATH']}"})
        (folder / "status").write_text(f"{done.returncode}\n")
        return done.returncode, done.stdout

    stack.answer = staged_in_sh
    entry = _entry(monkeypatch, root, "app", stack=stack, **app)
    return *entry, [json.loads(line) for line in (folder / "log").read_text().splitlines()]


@pytest.mark.parametrize("absent, empty", [(("planner",), ()), ((), ("models",))], ids=["missing", "empty"])
def test_review_3_finding_2_an_unusable_staged_token_file_refuses_the_registered_release_and_makes_no_container(
    tmp_path, root, monkeypatch, capsys, sent, journeys, absent, empty
):
    """Review 3, finding 2: a token file that the staged settings name and the baseline's R6 does not
    read is missing or empty. The registered release refuses before any load, tag, build or move,
    and its read-only check made no container, not even a throw-away helper: it ran test -s inside
    the running app, which has the token volume mounted."""
    batch_id, code, host, _app, stack, docker = _release_with_staged_shell(tmp_path, monkeypatch, root, absent=absent, empty=empty)
    assert code == 1 and sent == [REFUSED.format(batch_id)] and journeys == [] and "app runner" not in host.journal
    assert [args[:4] for args in docker] == [["exec", "--env-file", "stack-app.settings", APP_C]]  # no run, create or start
    assert not re.search(r"\bdocker (run|create|container|start)\b", stack.remote("rehearsal: staged")[0])
    _no_write(stack)
    assert stack.app["id"] == _app_id(1) and stack.gateway["id"] == _app_id(201)
    out = capsys.readouterr().out
    assert f"Refused: {rehearsal.NOT_PROVED}." in out.splitlines() and SENTINEL not in out


def test_review_3_finding_2_control_usable_token_files_pass_and_the_check_makes_no_container(
    tmp_path, root, monkeypatch, capsys, sent, journeys
):
    batch_id, code, _host, _app, stack, docker = _release_with_staged_shell(tmp_path, monkeypatch, root, result=None)
    assert code == 0 and sent == [RELEASED.format(batch_id)] and journeys == [1] and stack.moves == _ALL_MOVES
    assert docker[0][:4] == ["exec", "--env-file", "stack-app.settings", APP_C]
    assert not any(args[0] in _WRITES for args in docker)
    out = capsys.readouterr().out
    assert PASSED in out.splitlines() and SENTINEL not in out


def _blanked(name: str):
    """An edit of the staged file's bytes: ``name``'s value alone made empty."""
    return lambda made_with: re.sub(rb"(?m)^" + name.encode() + rb"=.*$", name.encode() + b"=", made_with)


@pytest.mark.parametrize("name", ["HERMES_API_BASE_URL", "HERMES_CONVERSATION_API_BASE_URL"],
                         ids=["dashboard-api-url", "conversation-api-url"])
def test_review_3_finding_1_a_staged_url_unlike_the_running_app_s_refuses_the_registered_release_before_any_write(
    tmp_path, root, monkeypatch, capsys, sent, journeys, name
):
    """Review 3, finding 1: the staged stack-app.settings blanks one URL that the running app has
    and passes every other check of the staged file. The registered release refuses before any
    shipment, tag, build or move, with the pair unchanged and no production runner call; the
    comparison ran on Server 2, read only, and printed no value."""
    batch_id, code, host, app, stack, docker = _release_with_staged_shell(tmp_path, monkeypatch, root, change=_blanked(name))
    assert code == 1 and sent == [REFUSED.format(batch_id)] and journeys == []
    assert "app runner" not in host.journal and "runner" not in app.calls
    _no_write(stack)
    assert (stack.app["id"], stack.app["image"], stack.gateway["id"]) == (_app_id(1), BASE_ID, _app_id(201))
    assert [args[0] for args in docker] == ["exec", "inspect"]  # the token test, then the running app's settings
    out = capsys.readouterr().out
    assert f"Refused: {rehearsal.NOT_PROVED}." in out.splitlines()
    assert not any(value in out for value in ("raphael-journeys-dashboard:9119", "127.0.0.1:8642", SENTINEL))


def test_review_3_finding_1_control_the_unchanged_staged_settings_pass_and_admit_the_production_runner(
    tmp_path, root, monkeypatch, capsys, sent, journeys
):
    """The unchanged staged file gives the running app's settings (the image's own names aside, in
    another order): the release passes and calls the production runner. Each move checked the
    pinned digest before its first removal, and the restore's proof read the restored app's."""
    batch_id, code, host, _app, stack, docker = _release_with_staged_shell(tmp_path, monkeypatch, root, result=None)
    assert code == 0 and sent == [RELEASED.format(batch_id)] and journeys == [1] and "app runner" in host.journal
    assert stack.moves == _ALL_MOVES and [args[0] for args in docker] == ["exec", "inspect"]
    pinned = f"""test "$h" = '{_staged_digest((_SCRIPTS_SOURCE / "stack-app.settings").read_bytes())}  -'"""
    moves = stack.remote("--name raphael-journeys-app ")
    assert len(moves) == 5 and all(pinned in move and move.index(pinned) < move.index("docker rm ") for move in moves)
    assert stack.remote('echo "$g"') != []
    out = capsys.readouterr().out
    assert PASSED in out.splitlines() and SENTINEL not in out


def test_review_3_finding_1_a_restored_app_unlike_the_pin_refuses_the_registered_release_as_unconfirmed(
    root, monkeypatch, capsys, sent, journeys, waits
):
    """The final restore's app runs with other settings than the pinned ones: its proof fails on
    each of the 12 reads, the restoration is unconfirmed, no pass and no production runner."""
    batch_id, code, host, app, stack = _entry(monkeypatch, root, "app", stack=Stack(app_settings=(5,)))
    assert code == 1 and sent == [REFUSED.format(batch_id)] and journeys == []
    assert "app runner" not in host.journal and "runner" not in app.calls
    assert stack.moves == _ALL_MOVES and waits == [5] * 11
    out = capsys.readouterr().out.splitlines()
    assert f"Refused: {rehearsal.UNCONFIRMED}." in out and PASSED not in out


def test_review_3_finding_1_a_staged_file_changed_after_the_proof_refuses_the_registered_release_with_the_pair_kept(
    root, monkeypatch, capsys, sent, journeys
):
    """The staged file no longer gives the proved digest at the first move: that move and the
    restore's stop before any removal, the original pair is proved and kept, no production runner."""
    batch_id, code, host, app, stack = _entry(monkeypatch, root, "app", stack=Stack(staged_changed=(1,)))
    assert code == 1 and sent == [REFUSED.format(batch_id)] and journeys == []
    assert "app runner" not in host.journal and "runner" not in app.calls
    assert stack.moves == [APP_NEW, BASE_REV] and (stack.app["id"], stack.gateway["id"]) == (_app_id(1), _app_id(201))
    out = capsys.readouterr().out.splitlines()
    assert f"Refused: {rehearsal.RESTORED}." in out and PASSED not in out


@pytest.mark.parametrize(
    "faults, result, moves",
    [({"staged_changed": (2,)}, rehearsal.UNCONFIRMED, [APP_NEW, BASE_REV, BASE_REV]),
     ({"staged_changed": (5,)}, rehearsal.UNCONFIRMED, [APP_NEW, BASE_REV, APP_NEW, APP_NEW, BASE_REV]),
     ({"move_fail": {2: "before"}, "app_settings": (3,)}, rehearsal.UNCONFIRMED, [APP_NEW, BASE_REV, BASE_REV])],
    ids=["file-changed-before-the-back-move", "file-changed-before-the-final-restore", "restore-after-a-failed-move-unlike-the-pin"],
)
def test_review_3_finding_1_the_pin_holds_every_later_move_and_the_restore_s_proof(home, monkeypatch, capsys, faults, result, moves):
    """A move whose staged file no longer gives the pinned digest writes nothing; a restored app
    unlike the pin is no proved restoration. Never a pass."""
    stack = Stack(**faults).install(monkeypatch)
    assert _rehearse() == result and stack.moves == moves and PASSED not in capsys.readouterr().out


@pytest.mark.parametrize(
    "answer",
    [(0, b"rehearsal: staged\n"), (0, f"{STAGED_SHA}  -\n".encode()), (1, f"{STAGED_SHA}  -\nrehearsal: staged\n".encode()),
     (0, f"{STAGED_SHA}  -\nrehearsal: staged\nrehearsal: staged\n".encode()), (0, f"{STAGED_SHA[:63]}  -\nrehearsal: staged\n".encode()),
     (0, f"{'AB' * 32}  -\nrehearsal: staged\n".encode()), (0, f"{STAGED_SHA}  -\nrehearsal: staged\n".encode()[1:])],
    ids=["the-previous-version-s-line-alone", "a-digest-alone", "both-then-a-failure", "a-line-more", "a-short-digest",
         "upper-case", "cut"],
)
def test_review_3_finding_1_a_staged_answer_without_one_digest_and_the_line_refuses_before_any_write(home, monkeypatch, answer):
    stack = Stack(staged=answer).install(monkeypatch)
    assert _rehearse() == rehearsal.NOT_PROVED
    _no_write(stack)


def _set(name: str, value: str):
    """An edit of a settings text: ``name``'s line given ``value``."""
    return lambda text: re.sub(rf"(?m)^{name}=.*$", lambda _line: f"{name}={value}", text)


def _without(name: str):
    return lambda text: "".join(line for line in text.splitlines(keepends=True) if not line.startswith(f"{name}="))


_COMPARED = {  # (edit of the staged file's text, edit of the running app's settings, inspect's status): proved
    "unchanged-in-another-order-with-the-image-s-own-names": (None, None, 0, True),
    "comments-blank-lines-and-no-last-newline": (lambda text: "# a note\n\n \t\n" + text.rstrip("\n"), None, 0, True),
    "an-empty-value-on-both-sides": (_set("NODE_ENV", ""), _set("NODE_ENV", ""), 0, True),
    "the-same-multibyte-value": (_set("RAPHAEL_ACCESS_AUDIENCE", "rapha\u00ebl-\u00fc"), _set("RAPHAEL_ACCESS_AUDIENCE", "rapha\u00ebl-\u00fc"), 0, True),
    "a-previous-stack-s-name-off-the-template": (None, lambda env: env + "RAPHAEL_RETIRED_SETTING=1\n", 0, True),
    "dashboard-url-blanked": (_set("HERMES_API_BASE_URL", ""), None, 0, False),
    "conversation-url-blanked": (_set("HERMES_CONVERSATION_API_BASE_URL", ""), None, 0, False),
    "a-name-the-running-app-lacks": (None, _without("RAPHAEL_PLANNER_MODEL"), 0, False),
    "a-name-the-staged-file-lacks": (_without("RAPHAEL_EXECUTOR_MODEL"), None, 0, False),
    "a-trailing-space": (_set("PORT", "3000 "), None, 0, False),
    "zero": (_set("PORT", "0"), None, 0, False),
    "negative": (_set("PORT", "-3000"), None, 0, False),
    "multibyte-alike-in-other-bytes": (_set("RAPHAEL_ACCESS_AUDIENCE", "rapha\u00ebl"), _set("RAPHAEL_ACCESS_AUDIENCE", "raphae\u0308l"), 0, False),
    "a-nul-in-a-staged-value": (_set("PORT", "3000\0"), None, 0, False),
    "a-carriage-return-ending-a-line": (_set("PORT", "3000\r"), None, 0, False),
    "no-running-settings": (None, lambda env: "", 0, False),
    "only-the-image-s-own-names": (None, lambda env: "PATH=/usr/bin\nNODE_VERSION=22.12.0\n", 0, False),
    "inspect-prints-them-then-fails": (None, None, 1, False),
    "inspect-fails-with-nothing": (None, lambda env: "", 1, False),
}


@pytest.mark.parametrize("name", list(_COMPARED))
def test_review_3_finding_1_the_staged_settings_must_be_the_running_app_s_on_server_2(tmp_path, monkeypatch, name):
    """The staged file's NAME=value lines as docker reads them (# and blank lines skipped, every byte
    of a value kept, no NUL) against the running app's settings of the template's names, compared by
    one digest on Server 2: a changed value or a name on one side only is not proved."""
    staged, running, status, proved = _COMPARED[name]
    env = _running_env((_SCRIPTS_SOURCE / "stack-app.settings").read_bytes())
    found, docker = _staged_on_server_2(tmp_path, monkeypatch, staged, running=env if running is None else running(env), inspect=status)
    # A NUL refuses at the staged file's own digest, before the running app is read (a shell's read would drop it).
    read = [] if name == "a-nul-in-a-staged-value" else [f"inspect --type container --format {_ENV_FORMAT} {APP_C}"]
    assert found is proved and docker[0].startswith("exec ") and docker[1:] == read


def _restored_on_server_2(tmp_path, monkeypatch, running: str, status: int = 0) -> bool:
    """The restore's read of the app's settings run by a real shell in a copy of the scripts folder,
    its docker a stand-in that prints ``running`` and exits ``status``; the pin is the unchanged staged
    file's digest. Answers whether the app's settings are the pinned ones."""
    scripts = tmp_path / "raphael-journeys"
    scripts.mkdir(parents=True)
    (scripts / "stack.env.template").write_bytes((_SCRIPTS_SOURCE / "stack.env.template").read_bytes())
    (tmp_path / "running").write_text(running)
    log = tmp_path / "docker.log"
    _shell_with(tmp_path, monkeypatch, docker=f'printf "%s\\n" "$*" >> {log}\ncat {tmp_path / "running"}\nexit {status}')
    stack = rehearsal._Rehearsal(RUNNER, str(scripts), NEW_ID, APP_NEW)
    stack.settings = _staged_digest((_SCRIPTS_SOURCE / "stack-app.settings").read_bytes())
    pinned = stack.settings_pinned()
    assert log.read_text() == f"inspect --type container --format {_ENV_FORMAT} {APP_C}\n"  # read only
    return pinned


@pytest.mark.parametrize(
    "running, status, pinned",
    [(None, 0, True), (_set("HERMES_CONVERSATION_API_BASE_URL", ""), 0, False), (_without("PORT"), 0, False),
     (None, 1, False), (lambda env: "", 0, False), (lambda env: "", 1, False)],
    ids=["the-pinned-settings", "a-url-blanked", "a-name-missing", "printed-then-failed", "nothing", "no-container"],
)
def test_review_3_finding_1_the_restore_s_proof_reads_the_restored_app_s_settings_on_server_2(
    tmp_path, monkeypatch, running, status, pinned
):
    env = _running_env((_SCRIPTS_SOURCE / "stack-app.settings").read_bytes())
    assert _restored_on_server_2(tmp_path, monkeypatch, env if running is None else running(env), status) is pinned


@pytest.mark.parametrize(
    "edit, moved",
    [(lambda data: b"# a note written after the proof\n" + data, True), (_blanked("HERMES_API_BASE_URL"), False),
     (lambda data: data.replace(b"PORT=3000", b"PORT=3000\0"), False), (lambda data: None, False)],
    ids=["a-comment-added", "a-url-blanked", "a-nul-added", "the-file-removed"],
)
def test_review_3_finding_1_a_move_whose_staged_file_no_longer_gives_the_pin_writes_nothing(tmp_path, monkeypatch, edit, moved):
    """A move's own shell takes the staged file's digest again before its first removal: unlike
    the pinned one, or unreadable, it writes nothing. A comment does not change the settings."""
    done, writes, after = _move_on_server_2(tmp_path, monkeypatch, APP_NEW, edit=edit)
    assert done is moved and (writes != []) is moved
    if not moved:
        assert {name: after[name]["id"] for name in (APP_C, GW_C)} == {APP_C: _app_id(61), GW_C: _app_id(63)}


# Review 4: each producer of the settings proof, by its program and the test that tells its own call from
# any other use of that program: the two wc by what they read (the filtered bytes' count a pipe, the file's
# own count the file), the settings sed by the file it reads. Sort and sha256sum also serve the running
# app's settings, read after the file's digest: the staged shell's exit status tells which use refused.
_PRODUCERS = {
    "tr-filter": ("tr", "true"),
    "wc-counting-the-pipe": ("wc", "test -p /dev/stdin"),
    "wc-counting-the-file": ("wc", "test -f /dev/stdin"),
    "settings-sed": ("sed", 'case "$*" in *stack-app.settings*) true ;; *) false ;; esac'),
    "sort": ("sort", "true"),
    "sha256sum": ("sha256sum", "true"),
}


def _producers(fault=None) -> dict[str, str]:
    """Stand-ins for the programs of the settings proof: each notes its name in the folder's
    ``called`` and runs the real program; on ``fault``'s own call, that program prints exactly
    its normal output, notes ``<fault>-failed`` and exits 1."""
    stand_ins = {tool: f'echo {tool} >> "${{0%/*}}/called"\nexec {shutil.which(tool)} "$@"' for tool, _own in _PRODUCERS.values()}
    if fault is not None:
        tool, own = _PRODUCERS[fault]
        real = shutil.which(tool)
        stand_ins[tool] = (f'echo {tool} >> "${{0%/*}}/called"\n{own} || exec {real} "$@"\n'
                           f'{real} "$@"\necho {fault}-failed >> "${{0%/*}}/called"\nexit 1')
    return stand_ins


@pytest.mark.parametrize("producer", list(_PRODUCERS))
def test_review_4_a_settings_proof_producer_failing_after_its_output_refuses_the_registered_release_before_any_write(
    tmp_path, root, monkeypatch, capsys, sent, journeys, producer
):
    """Review 4: through the registered release, one producer of the actual staged shell's settings
    proof (the tr filter, the wc of its pipe, the wc of the file, the settings sed, the sort or the
    sha256sum) prints exactly its normal output and then exits 1. Its own status decides: refused
    with no transfer, tag, build or move, the pair unchanged and no production runner."""
    batch_id, code, host, app, stack, docker = _release_with_staged_shell(tmp_path, monkeypatch, root, tools=_producers(producer))
    assert code == 1 and sent == [REFUSED.format(batch_id)] and journeys == []
    assert "app runner" not in host.journal and "runner" not in app.calls
    _no_write(stack)
    assert (stack.app["id"], stack.app["image"], stack.gateway["id"]) == (_app_id(1), BASE_ID, _app_id(201))
    # The refusal is the settings proof's own: its fault fired once, and the staged shell stopped at the file's
    # digest (its exit 14), after the token test and before the running app's settings were read.
    assert (tmp_path / "server-2" / "called").read_text().split().count(f"{producer}-failed") == 1
    assert (tmp_path / "server-2" / "status").read_text() == "14\n" and [args[0] for args in docker] == ["exec"]
    out = capsys.readouterr().out
    assert f"Refused: {rehearsal.NOT_PROVED}." in out.splitlines() and SENTINEL not in out


def test_review_4_control_every_producer_of_the_settings_proof_succeeding_the_registered_release_passes(
    tmp_path, root, monkeypatch, capsys, sent, journeys
):
    """The same stand-ins, each succeeding: the release rehearses, passes and admits the production runner."""
    batch_id, code, host, _app, stack, docker = _release_with_staged_shell(tmp_path, monkeypatch, root, tools=_producers(), result=None)
    assert code == 0 and sent == [RELEASED.format(batch_id)] and journeys == [1] and "app runner" in host.journal
    assert stack.moves == _ALL_MOVES and [args[0] for args in docker] == ["exec", "inspect"]
    assert (tmp_path / "server-2" / "status").read_text() == "0\n"
    assert set((tmp_path / "server-2" / "called").read_text().split()) == {"tr", "wc", "sed", "sort", "sha256sum"}
    out = capsys.readouterr().out
    assert PASSED in out.splitlines() and SENTINEL not in out


@pytest.mark.parametrize("producers", [False, True], ids=["unchanged-settings", "every-producer"])
def test_ci_timing_a_staged_shell_child_not_yet_reaped_at_its_first_poll_moves_no_release_clock_and_the_control_passes(
    tmp_path, root, monkeypatch, capsys, sent, journeys, producers
):
    """The code host's timing (CI run 49562596001, slice 3/12): the staged shell's pipes end before
    its child can be reaped, so subprocess's wait for the child sleeps once. That wait is the
    stand-in's own: the release's fake clock, a day a sleep, must not see it, and the controls pass
    as on the build machine."""
    unreaped = []
    batch_id, code, host, _app, stack, _docker = _release_with_staged_shell(
        tmp_path, monkeypatch, root, tools=_producers() if producers else None, unreaped=unreaped, result=None
    )
    assert len(unreaped) == 1  # the child read as not yet reaped at its first poll: the code host's timing happened
    assert code == 0 and sent == [RELEASED.format(batch_id)] and journeys == [1] and "app runner" in host.journal
    assert stack.moves == _ALL_MOVES
    out = capsys.readouterr().out
    assert PASSED in out.splitlines() and SENTINEL not in out


@pytest.mark.parametrize("restore", [False, True], ids=["forward-move", "restore"])
@pytest.mark.parametrize("producer", list(_PRODUCERS))
def test_review_4_a_settings_proof_producer_failing_after_its_output_stops_the_move_and_the_restore_before_any_removal(
    tmp_path, monkeypatch, producer, restore
):
    """Review 4: the actual forward move's shell and the actual restore's, run by a real shell; one
    producer of the settings proof fails after printing its normal output, on its own call, the only
    use of its program in the move's shell. No docker rm, create, run or start is recorded and every
    container stays."""
    moved, writes, after = _move_on_server_2(tmp_path, monkeypatch, BASE_REV if restore else APP_NEW,
                                             tools=_producers(producer), restore=restore)
    assert not moved and writes == []
    assert {name: one["id"] for name, one in after.items()} == {name: _app_id(60 + n) for n, name in enumerate(CONTAINERS)}
    assert (tmp_path / "server-2" / "called").read_text().split().count(f"{producer}-failed") == 1


@pytest.mark.parametrize("restore", [False, True], ids=["forward-move", "restore"])
def test_review_4_control_every_producer_succeeding_the_move_and_the_restore_make_the_two_again(tmp_path, monkeypatch, restore):
    """The same stand-ins, each succeeding: the move and the restore remove and make the two again."""
    revision = BASE_REV if restore else APP_NEW
    moved, writes, after = _move_on_server_2(tmp_path, monkeypatch, revision, tools=_producers(), restore=restore)
    assert moved and writes == [("rm", GW_C), ("rm", APP_C), ("run", APP_C), ("run", GW_C)]
    assert after[APP_C]["args"][-1] == f"raphael-journeys-app:{revision}-{CA}"
    assert {"tr", "wc", "sed", "sort", "sha256sum"} <= set((tmp_path / "server-2" / "called").read_text().split())


def _digest_in_sh(tmp_path: Path, data: bytes) -> tuple[int, bytes]:
    """The settings proof's digest of a staged file holding ``data``, run by a real sh: its exit
    status and what it printed, the digest once the file's bytes are proved."""
    staged = tmp_path / "stack-app.settings"
    staged.write_bytes(data)
    done = subprocess.run(["sh", "-c", rehearsal._SETTINGS_DIGEST.replace("<file>", shlex.quote(str(staged))) + ' && echo "$h"'],
                          stdin=subprocess.DEVNULL, capture_output=True, timeout=60)
    return done.returncode, done.stdout


_COUNTED = {  # (an edit of the staged file's bytes, whether its bytes are proved, the staged proof's answer): as before review 4
    "empty": (lambda data: b"", True, "by-the-line-rules"),
    "no-final-newline": (lambda data: data.rstrip(b"\n"), True, "proved"),
    "several-final-newlines": (lambda data: data + b"\n\n\n", True, "proved"),
    "the-last-byte-a-dot-in-a-comment": (lambda data: data + b"# a note.", True, "proved"),
    "the-last-byte-a-dot-in-a-value": (lambda data: data.rstrip(b"\n") + b".", True, "proved"),
    "a-dot-alone": (lambda data: b".", True, "by-the-line-rules"),
    "multibyte-utf-8": (lambda data: data.replace(b"PORT=3000", "PORT=3000-rapha\u00ebl-\u65e5\u672c".encode()), True, "proved"),
    "a-nul-in-a-value": (lambda data: data.replace(b"PORT=3000", b"PORT=3000\0"), False, "by-the-file-s-own-digest"),
    "a-nul-the-last-byte": (lambda data: data + b"\0", False, "by-the-file-s-own-digest"),
    "a-nul-in-a-comment": (lambda data: b"# a\0note\n" + data, False, "by-the-file-s-own-digest"),
    "a-nul-alone": (lambda data: b"\0", False, "by-the-line-rules"),
}
# The docker calls the staged shell makes before each answer: the line rules refuse before the token test.
_ANSWERED = {"by-the-line-rules": [], "by-the-file-s-own-digest": ["exec"], "proved": ["exec", "inspect"]}


@pytest.mark.parametrize("name", list(_COUNTED))
def test_review_4_the_byte_check_counts_every_byte_of_the_staged_file_as_before(tmp_path, name):
    """The changed byte check, run by a real sh: the filtered bytes, kept whole with their last
    newlines and a last dot, are counted against the file's own count. A NUL anywhere still
    refuses; any other file is proved as before, with the digest of its settings lines."""
    edit, proved, _answer = _COUNTED[name]
    data = edit((_SCRIPTS_SOURCE / "stack-app.settings").read_bytes())
    status, out = _digest_in_sh(tmp_path, data)
    lines = [line for line in data.split(b"\n") if line.strip() and not line.startswith(b"#")]
    if proved:  # no settings line at all digests the one empty line the shell prints
        assert (status, out) == (0, f"{_digest(lines or [b''])}  -\n".encode())
    else:
        assert status != 0 and out == b""


@pytest.mark.parametrize("name", list(_COUNTED))
def test_review_4_the_staged_proof_answers_every_edge_file_as_before_with_the_running_app_made_with_it(tmp_path, monkeypatch, name):
    """The same files through the actual staged shell, the running app made with each: proved as
    before, multibyte values too; a NUL refused at the file's own digest, before the running app is
    read; an empty file and a lone dot or NUL refused by the line rules, as before."""
    edit, _proved, answer = _COUNTED[name]
    data = edit((_SCRIPTS_SOURCE / "stack-app.settings").read_bytes())
    found, docker = _staged_on_server_2(tmp_path, monkeypatch, lambda _text: data.decode(), running=_running_env(data))
    assert found is (answer == "proved") and [call.split(" ")[0] for call in docker] == _ANSWERED[answer]


def test_f3_exactly_20_gib_passes(home, monkeypatch):
    assert Stack(avail=ENOUGH).install(monkeypatch) and _rehearse() is None


@pytest.mark.parametrize(
    "df_at, loaded",
    [({2: (0, ENOUGH - 1)}, False), ({2: (1, ENOUGH + 1)}, False), ({3: (0, ENOUGH - 1)}, True), ({3: (1, ENOUGH + 1)}, True)],
    ids=["space-drop-before-load", "failed-df-before-load", "space-drop-before-build", "failed-df-before-build"],
)
def test_finding_f4_a_fresh_capacity_check_gates_the_load_and_the_build(home, monkeypatch, df_at, loaded):
    """Round 3 finding F-4: the free space falls under 20 GiB after the first check, during the
    baseline probes, or df prints a plausible row and exits 1. A fresh check of its own right before
    the load and right before the build refuses there; the build script's guard is not relied on."""
    stack = Stack(df_at=df_at).install(monkeypatch)
    assert _rehearse() == rehearsal.NO_ROOM
    assert stack.remote("build app") == [] and stack.moves == []
    assert stack.streams == ([(["docker", "save", NEW_ID], ["ssh", RUNNER, "docker load"])] if loaded else [])
    assert len(stack.remote("df -Pk")) == max(df_at) and len(stack.remote("SecurityOptions")) == max(df_at)


def _shell_with(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **stand_ins: str) -> Path:
    """Each ssh command runs in a local sh, as Server 2's shell runs it, with these stand-in programs
    (sh scripts) first on PATH."""
    folder = tmp_path / "server-2"
    folder.mkdir(exist_ok=True)
    for name, body in stand_ins.items():
        (folder / name).write_text(f"#!/bin/sh\n{body}\n")
        (folder / name).chmod(0o755)

    def call(argv, timeout):
        assert argv[:2] == ["ssh", RUNNER] and len(argv) == 3 and SENTINEL not in argv[2]
        done = subprocess.run(["sh", "-c", argv[2]], stdin=subprocess.DEVNULL, capture_output=True, timeout=timeout,
                              env={**os.environ, "PATH": f"{folder}:{os.environ['PATH']}"})
        return done.returncode, done.stdout

    monkeypatch.setattr(rehearsal, "_call", call)
    return folder


_INFO = f"""case "$*" in
  *SecurityOptions*) echo name=seccomp,profile=builtin; echo name=rootless ;;
  *DockerRootDir*) echo {ROOT_DIR} ;;
  *) exit 2 ;;
esac"""


@pytest.mark.parametrize("status", [0, 1, 2])
def test_finding_f4_a_df_that_prints_a_plausible_row_then_fails_is_no_room(tmp_path, monkeypatch, status):
    """df's own status decides, in a real shell: a row with room enough, then a failure, is no room."""
    _shell_with(tmp_path, monkeypatch, docker=_INFO, df=(
        f"echo 'Filesystem 1024-blocks Used Available Capacity Mounted on'; echo '/dev/sdb1 99 9 {ENOUGH + 1} 9% /home'; exit {status}"
    ))
    assert rehearsal._Rehearsal(RUNNER, SCRIPTS, NEW_ID, APP_NEW)._room() is (status == 0)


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
    assert stack.moves == []
    if "producer" in faults or "consumer" in faults:
        assert stack.remote("docker tag") == []  # a failed stream is not published


# --- points 20 and 21, F5, F6, rules 5 and 6: moves and the final proof ----------------------------------------


def test_rules_5_and_6_the_card_6_moves_run_then_the_exact_prior_image_is_proved(home, monkeypatch, capsys):
    stack = Stack().install(monkeypatch)
    assert _rehearse() is None
    # forward, back, forward, forward-repeat, then the restore of the stack's own prior revision.
    assert stack.moves == [APP_NEW, BASE_REV, APP_NEW, APP_NEW, BASE_REV]
    assert stack.app["image"] == BASE_ID and stack.app["ref"] == f"raphael-journeys-app:{BASE_REV}-{CA}"
    gateway = {"id": _app_id(206), "image": GW_IMAGE, "mode": f"container:{stack.app['id']}", "running": "true",
               "health": "healthy", "sha": SETTINGS_SHA}
    assert stack.gateway == gateway  # made again by the restore, in the restored app's namespace
    out = capsys.readouterr().out
    assert out.splitlines()[-1] == PASSED
    _assert_no_secret(stack, out)


@pytest.mark.parametrize(
    "faults",
    [{"move_fail": {1: "before"}}, {"move_fail": {2: "after"}}, {"unhealthy": (APP_NEW,)},
     {"gateway_stale": (3,)}, {"wrong_image": (1,)}, {"raise_at": "node -e"}],
    ids=["first-move", "applied-then-failed", "readback", "gateway-step", "wrong-candidate", "raised-readback"],
)
def test_f5_a_failed_move_or_readback_restores_and_proves_the_prior_image_and_refuses(home, monkeypatch, faults, capsys):
    stack = Stack(**faults)
    if "raise_at" in faults:  # the workspace read raises on APP_NEW only: the baseline and restore proofs hold
        stack.faults["raise_at"] = None
        real_move = stack.move

        def move(command):
            answer = real_move(command)
            stack.faults["raise_at"] = "node -e" if stack.moves[-1] == APP_NEW else None
            return answer

        stack.move = move
    stack.install(monkeypatch)
    refusal = _rehearse()
    assert refusal == rehearsal.RESTORED
    assert stack.moves[-1] == BASE_REV and BASE_REV in stack.moves
    assert stack.app["image"] == BASE_ID and stack.gateway["mode"] == f"container:{stack.app['id']}"
    out = capsys.readouterr().out
    assert PASSED not in out
    _assert_no_secret(stack, out)


@pytest.mark.parametrize(
    "faults",
    [{"move_fail": {5: "before"}}, {"wrong_image": (5,)}, {"gateway_stale": (5,)}, {"settings_drift": (5,)},
     {"unhealthy": (BASE_REV,), "after_baseline": True}, {"move_fail": {2: "before"}, "unhealthy": (APP_NEW,)}],
    ids=["final-restore", "healthy-wrong-image", "gateway-namespace", "gateway-settings", "unhealthy-prior",
         "restore-after-move"],
)
def test_f6_a_failed_final_restore_or_proof_refuses_as_unconfirmed(home, monkeypatch, faults, capsys):
    faults = dict(faults)
    after_baseline = faults.pop("after_baseline", False)
    stack = Stack(**faults)
    if after_baseline:  # the prior image fails only once the moves began
        stack.faults["unhealthy"] = ()
        real_move = stack.move

        def move(command):
            answer = real_move(command)
            stack.faults["unhealthy"] = (BASE_REV,) if len(stack.moves) == 5 else ()
            return answer

        stack.move = move
    stack.install(monkeypatch)
    assert _rehearse() == rehearsal.UNCONFIRMED
    assert PASSED not in capsys.readouterr().out


_STAND_IN_DOCKER = """#!{python}
import json, re, sys
document = json.load(open({document!r}))
form = sys.argv[sys.argv.index("--format") + 1]


def field(path):
    node = document
    for key in path.split(".")[1:]:
        node = node[key]
    return json.dumps(node, separators=(",", ":"))


if document:
    sys.stdout.write(re.sub(r"\\{{\\{{json (\\.[A-Za-z.]+)\\}}\\}}", lambda found: field(found.group(1)), form) + "\\n")
sys.exit({status})
"""


def _server_2_shell(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, document: dict, status: int) -> None:
    """Each ssh command runs in a local sh, as Server 2's shell runs it, with a stand-in docker
    that prints the ``{{json ...}}`` fields of its --format from the inspect ``document`` and exits
    ``status``; sed and sha256sum are the real ones."""
    folder = tmp_path / "server-2"
    folder.mkdir(exist_ok=True)
    (folder / "document").write_text(json.dumps(document))
    docker = folder / "docker"
    docker.write_text(_STAND_IN_DOCKER.format(python=sys.executable, document=str(folder / "document"), status=status))
    docker.chmod(0o755)

    def call(argv, timeout):
        assert argv[:2] == ["ssh", RUNNER] and len(argv) == 3
        done = subprocess.run(
            ["sh", "-c", argv[2]], env={**os.environ, "PATH": f"{folder}:{os.environ['PATH']}"},
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=timeout,
        )
        return done.returncode, done.stdout

    monkeypatch.setattr(rehearsal, "_call", call)


def _gateway_inspect(**changes) -> dict:
    """The gateway's inspect document, as the stack makes the gateway, with ``changes``."""
    fields = {
        "hostname": "0123456789ab", "mode": f"container:{_app_id(1)}", "interval": 5000000000,
        "restart": "unless-stopped", "home": "HERMES_HOME=/opt/data", "attached": False,
    } | changes
    return {
        "Config": {
            "Hostname": fields["hostname"], "Domainname": "", "Env": ["PATH=/usr/bin", fields["home"]],
            "AttachStdout": fields["attached"], "AttachStderr": fields["attached"],
            "Cmd": ["gateway", "run"], "Entrypoint": None, "Image": f"raphael-journeys-platform:{PLATFORM}",
            "Healthcheck": {"Test": ["CMD-SHELL", "curl --silent --fail 127.0.0.1:8642/health"],
                            "Interval": fields["interval"], "Retries": 3},
            "Labels": {"raphael-journeys.made-by": "stack_up"},
        },
        "HostConfig": {
            "Binds": None, "NetworkMode": fields["mode"],
            "RestartPolicy": {"Name": fields["restart"], "MaximumRetryCount": 0},
            "Mounts": [{"Type": "volume", "Source": "raphael-journeys-home", "Target": "/opt/data"}],
        },
    }


def _fingerprint(tmp_path, monkeypatch, document: dict, status: int = 0) -> str:
    _server_2_shell(tmp_path, monkeypatch, document, status)
    return rehearsal._Rehearsal(RUNNER, SCRIPTS, NEW_ID, APP_NEW)._gateway_settings()


def test_finding_e_bytes_followed_by_a_failed_inspect_give_no_fingerprint(tmp_path, monkeypatch):
    """Review finding E: the inspect wrote the gateway's whole answer, then failed. Its own status
    decides; the digest of what it wrote is no proof."""
    assert re.fullmatch(r"[0-9a-f]{64}", _fingerprint(tmp_path, monkeypatch, _gateway_inspect()))
    for status in (1, 125):
        with pytest.raises(RuntimeError):
            _fingerprint(tmp_path, monkeypatch, _gateway_inspect(), status)
    with pytest.raises(RuntimeError):  # an inspect that succeeds with nothing is no fingerprint either
        _fingerprint(tmp_path, monkeypatch, {})


@pytest.mark.parametrize(
    "tool, stand_in",
    [("sed", "exit 1"), ("sed", '{real} "$@"; exit 1'), ("sed", "exit 0"), ("sha256sum", '{real} "$@"; exit 1')],
    ids=["normalize-fails-silent", "normalize-fails-after-output", "normalize-gives-nothing", "hash-fails-after-output"],
)
def test_finding_f6_every_producer_of_the_fingerprint_must_succeed_with_a_value(tmp_path, monkeypatch, tool, stand_in):
    """Round 3 finding F-6: the normalization (sed) or the hash fails, before or after printing, or
    the normalization succeeds with nothing. No digest of what was printed is a fingerprint."""
    real = shutil.which(tool)
    _server_2_shell(tmp_path, monkeypatch, _gateway_inspect(), 0)
    (tmp_path / "server-2" / tool).write_text(f"#!/bin/sh\n{stand_in.format(real=real)}\n")
    (tmp_path / "server-2" / tool).chmod(0o755)
    with pytest.raises(RuntimeError):
        rehearsal._Rehearsal(RUNNER, SCRIPTS, NEW_ID, APP_NEW)._gateway_settings()


@pytest.mark.parametrize(
    "change",
    [{"interval": 60000000000}, {"restart": "no"}, {"home": "HERMES_HOME=/root"}, {"attached": True}],
    ids=["health-check", "restart-policy", "environment", "creation-shape"],
)
def test_finding_e_changed_gateway_settings_change_the_fingerprint(tmp_path, monkeypatch, change):
    original = _fingerprint(tmp_path, monkeypatch, _gateway_inspect())
    assert _fingerprint(tmp_path, monkeypatch, _gateway_inspect(**change)) != original


def test_finding_e_the_namespace_and_the_hostname_it_gives_are_left_out_of_the_fingerprint(tmp_path, monkeypatch):
    """A gateway made again in the restored app's namespace has a new network mode and, from it, a
    new host name: both are proved apart (the namespace) or follow from it."""
    original = _fingerprint(tmp_path, monkeypatch, _gateway_inspect())
    again = _gateway_inspect(hostname="ba9876543210", mode=f"container:{_app_id(6)}")
    assert _fingerprint(tmp_path, monkeypatch, again) == original


@pytest.mark.parametrize(
    "number, result", [(1, rehearsal.RESTORED), (3, rehearsal.RESTORED), (5, rehearsal.UNCONFIRMED)],
    ids=["first-forward", "second-forward", "final-restore"],
)
def test_finding_f3_a_running_but_unhealthy_gateway_fails_the_move_s_proof(home, monkeypatch, capsys, number, result):
    """Round 3 finding F-3: the gateway's container runs while its own health check fails after a
    forward move or after the final restore. Its health is read back with its image, settings and
    namespace, within the readback budget: the rehearsal refuses, never passes."""
    stack = Stack(gateway_unhealthy=(number,)).install(monkeypatch)
    assert _rehearse() == result
    assert PASSED not in capsys.readouterr().out
    assert stack.moves[-1] == BASE_REV and stack.app["image"] == BASE_ID


def test_finding_f3_an_unhealthy_restored_gateway_refuses_the_registered_release(root, monkeypatch, capsys, sent, journeys):
    batch_id, code, host, app, stack = _entry(monkeypatch, root, "app", stack=Stack(gateway_unhealthy=(5,)))
    assert code == 1 and sent == [REFUSED.format(batch_id)] and journeys == []
    assert "app runner" not in host.journal and "runner" not in app.calls
    assert f"Refused: {rehearsal.UNCONFIRMED}." in capsys.readouterr().out.splitlines()


_ALL_MOVES = [APP_NEW, BASE_REV, APP_NEW, APP_NEW, BASE_REV]


@pytest.mark.parametrize(
    "number, result, moves",
    [(1, rehearsal.RESTORED, [APP_NEW, BASE_REV]), (5, rehearsal.UNCONFIRMED, _ALL_MOVES)],
    ids=["first-forward-proof", "final-restore-proof"],
)
def test_review_3_finding_3_an_app_restart_after_r6_fails_the_proof_at_the_registered_release(
    root, monkeypatch, capsys, sent, journeys, waits, number, result, moves
):
    """Review 3 finding 3: the app restarts once after R6 has read, before the exact-image and the
    gateway's namespace checks; its record then shows restarting, one restart and starting. Each
    read attempt fails, within the 12 reads 5 s apart: the forward sequence stops and the prior
    image is restored and proved, or the final restore is unconfirmed; never a pass."""
    batch_id, code, host, app, stack = _entry(monkeypatch, root, "app", stack=Stack(restarted=(number,)))
    assert code == 1 and sent == [REFUSED.format(batch_id)] and journeys == []
    assert "app runner" not in host.journal and "runner" not in app.calls
    assert stack.moves == moves and stack.app["image"] == BASE_ID and waits == [5] * 11
    out = capsys.readouterr().out.splitlines()
    assert f"Refused: {result}." in out and PASSED not in out
    assert (rehearsal.MOVES_FAILED_LINE in out) is (number == 1)


@pytest.mark.parametrize(
    "number, result, moves",
    [(0, rehearsal.NOT_PROVED, []), (1, rehearsal.RESTORED, [APP_NEW, BASE_REV]),
     (2, rehearsal.RESTORED, [APP_NEW, BASE_REV, BASE_REV]), (3, rehearsal.RESTORED, [APP_NEW, BASE_REV, APP_NEW, BASE_REV]),
     (4, rehearsal.RESTORED, _ALL_MOVES), (5, rehearsal.UNCONFIRMED, _ALL_MOVES)],
    ids=["baseline", "forward", "back", "forward-again", "forward-repeat", "final-restore"],
)
def test_review_3_finding_3_a_late_restart_fails_every_proof_that_reads_the_stack(home, monkeypatch, capsys, number, result, moves):
    """The same restart after R6 of the baseline's proof (before any write), of each move's or of
    the final restore's."""
    stack = Stack(restarted=(number,)).install(monkeypatch)
    assert _rehearse() == result and stack.moves == moves and PASSED not in capsys.readouterr().out
    assert (stack.streams == [] and stack.remote("docker tag") == []) is (number == 0)


_RECORDS = {  # the end of the app's record and its label: whether the image and namespace checks hold
    "proved": ("running 0 healthy", BASE_REV, True),
    "restarting": ("restarting 1 starting", BASE_REV, False),
    "one-restart": ("running 1 healthy", BASE_REV, False),
    "negative-restarts": ("running -1 healthy", BASE_REV, False),
    "zero-written-twice": ("running 00 healthy", BASE_REV, False),
    "exited": ("exited 0 healthy", BASE_REV, False),
    "starting": ("running 0 starting", BASE_REV, False),
    "no-health-check": ("running 0 none", BASE_REV, False),
    "previous-version": ("running 0 healthy", APP_PREV, False),
    "multibyte": ("running 0 healthý", BASE_REV, False),
    "nul": ("running 0\0 healthy", BASE_REV, False),
    "empty": ("", BASE_REV, False),
}


@pytest.mark.parametrize("name", list(_RECORDS))
def test_review_3_finding_3_the_image_and_namespace_checks_each_read_one_proving_record(home, monkeypatch, name):
    state, label, holds = _RECORDS[name]
    stack = Stack().install(monkeypatch)
    stack.app["state"], stack.s2[BASE_ID] = state, label
    part = rehearsal._Rehearsal(RUNNER, SCRIPTS, NEW_ID, APP_NEW)
    part.images, part.gateway = {BASE_REV: BASE_ID}, {"image": GW_IMAGE, "settings": SETTINGS_SHA}
    assert part.image_is(BASE_REV) is holds and part.gateway_ok(BASE_REV) is holds


def test_review_3_finding_3_an_app_record_read_that_raises_fails_both_checks(home, monkeypatch):
    Stack(raise_at="RestartCount").install(monkeypatch)
    part = rehearsal._Rehearsal(RUNNER, SCRIPTS, NEW_ID, APP_NEW)
    part.images, part.gateway = {BASE_REV: BASE_ID}, {"image": GW_IMAGE, "settings": SETTINGS_SHA}
    assert part.image_is(BASE_REV) is False and part.gateway_ok(BASE_REV) is False


def test_f6_a_failed_final_restore_refuses_even_when_the_prior_image_reads_back(home, monkeypatch, capsys):
    stack = Stack(move_fail={5: "after"}).install(monkeypatch)  # applied, then its answer failed
    assert _rehearse() == rehearsal.RESTORED
    assert stack.moves == [APP_NEW, BASE_REV, APP_NEW, APP_NEW, BASE_REV] and stack.app["image"] == BASE_ID
    assert PASSED not in capsys.readouterr().out


def test_finding_f_a_move_still_running_after_its_deadline_leaves_the_stack_unconfirmed(home, monkeypatch, capsys):
    """Review finding F: ssh gives up on the first move at its deadline while the command goes on
    on Server 2 and ends there at a moment the rehearsal cannot know. The restore and its proof see
    the prior app; with the move's end unknown the answer is unconfirmed, never restored."""
    stack = Stack()
    real_move = stack.move

    def delayed(command):
        if not stack.moves:
            real_move(command)  # it ends on Server 2 after ssh gave up
            raise subprocess.TimeoutExpired(["ssh"], 1)
        return real_move(command)

    stack.move = delayed
    stack.install(monkeypatch)
    assert _rehearse() == rehearsal.UNCONFIRMED
    assert stack.moves == [APP_NEW, BASE_REV] and stack.app["image"] == BASE_ID  # the proof did hold
    assert PASSED not in capsys.readouterr().out


@pytest.mark.parametrize("number", [2, 5], ids=["move", "final-restore"])
def test_finding_f_a_write_answered_by_ssh_s_own_failure_is_unconfirmed(home, monkeypatch, number):
    """ssh's own exit status 255: the command may have run, or may still run. Even the exact prior
    state reading back after it is no restoration."""
    stack = Stack(move_fail={number: "lost"}).install(monkeypatch)
    assert _rehearse() == rehearsal.UNCONFIRMED
    assert stack.moves[-1] == BASE_REV and stack.app["image"] == BASE_ID


@pytest.mark.parametrize(
    "number, kind", [(1, "killed"), (2, "killed"), (5, "killed_applied")], ids=["first-move", "move", "final-restore"]
)
def test_finding_f7_a_write_whose_ssh_client_was_killed_is_unconfirmed(home, monkeypatch, capsys, number, kind):
    """Round 3 finding F-7: a negative status is a local signal to the ssh client, not a reply of the
    remote shell; the command may still run. The prior stack reading back after it is no restoration."""
    stack = Stack(move_fail={number: kind}).install(monkeypatch)
    assert _rehearse() == rehearsal.UNCONFIRMED
    assert stack.moves[-1] == BASE_REV and stack.app["image"] == BASE_ID
    assert PASSED not in capsys.readouterr().out


def test_finding_f7_a_killed_first_write_is_unconfirmed_at_the_registered_release(
    root, monkeypatch, capsys, sent, journeys
):
    batch_id, code, host, app, stack = _entry(monkeypatch, root, "app", stack=Stack(move_fail={1: "killed"}))
    assert code == 1 and sent == [REFUSED.format(batch_id)] and journeys == []
    assert "app runner" not in host.journal and "runner" not in app.calls
    out = capsys.readouterr().out.splitlines()
    assert f"Refused: {rehearsal.UNCONFIRMED}." in out and f"Refused: {rehearsal.RESTORED}." not in out


def test_finding_f_a_known_failed_move_still_reads_back_as_restored(home, monkeypatch):
    """The command's own failure status is a known end: the restore proof after it decides."""
    stack = Stack(move_fail={2: "after"}).install(monkeypatch)
    assert _rehearse() == rehearsal.RESTORED and stack.app["image"] == BASE_ID


# --- review findings C and D: the app and the gateway alone, made again from pinned, present images ---------


_OTHERS = tuple(name for name in CONTAINERS if name not in (APP_C, GW_C))


@pytest.mark.parametrize("role", _OTHERS)
def test_finding_c_a_read_fault_on_another_role_writes_to_no_other_role(home, monkeypatch, role):
    """Review finding C: once the five roles are proved, no step reads or writes the proxy, the
    dashboard or the browser, so a fault reading one of them changes nothing; there is no converge."""
    stack = Stack(read_fault=role).install(monkeypatch)
    assert _rehearse() is None
    assert stack.moves == [APP_NEW, BASE_REV, APP_NEW, APP_NEW, BASE_REV] and stack.app["image"] == BASE_ID
    assert stack.remote(role) == [command for command in stack.remote(role) if command.endswith(" ".join(CONTAINERS))]
    assert stack.remote("stack_up.sh converge") == [] and len(stack.remote("stack_up.sh")) == 2  # versions, build app


_MOVE_DOCKER = """#!{python}
import json, sys
path, log = {state!r}, {log!r}
state = json.load(open(path))
args = sys.argv[1:]
with open(log, "a") as noted:
    noted.write(json.dumps(args) + "\\n")
made = state["containers"]
if args[0] in state["faulty"] or any(name in args or made[name]["id"] in args for name in state["faulty"] if name in made):
    sys.stderr.write("Error response from daemon: a read fault\\n")
    sys.exit(1)
if args[0] == "ps":
    for name, one in made.items():
        print(name, one["id"], "owned" if one["owned"] else "foreign")
elif args[:2] == ["image", "inspect"]:
    if args[-1] not in state["images"]:
        sys.exit(1)
    print(state["images"][args[-1]])
    if args[-1] in state["lying"]:  # the right ID printed, then a failed inspect
        sys.exit(1)
elif args[:2] == ["rm", "--force"]:
    del made[next(name for name, one in made.items() if one["id"] == args[2])]
elif args[0] in ("run", "create"):
    name = args[args.index("--name") + 1]
    if name in made:
        sys.exit(125)
    made[name] = {{"id": format(len(open(log).readlines()), "064x"), "owned": True, "args": args, "running": args[0] == "run"}}
    if state["bad_made"].get(name) == "not-an-id":
        print("WARNING: plausible")
    print(made[name]["id"])
    if state["bad_made"].get(name) == "fails-after-id":
        json.dump(state, open(path, "w"))
        sys.exit(1)
elif args[0] == "start":
    name = next((name for name, one in made.items() if one["id"] == args[1]), None)
    if name is None:
        sys.exit(1)
    made[name]["running"] = True
    print(args[1])
else:
    sys.exit(2)
json.dump(state, open(path, "w"))
"""
_WRITES = {"rm", "run", "create", "start", "restart", "stop", "kill", "rename", "update", "network", "volume",
           "build", "tag", "pull", "load", "rmi", "container", "compose", "system"}


def _move_on_server_2(tmp_path, monkeypatch, revision, *, faulty=(), absent=(), foreign=(), images=None, lying=(), created=(),
                      bad_made=None, edit=None, tools=None, restore=False):
    """The rehearsal's move of ``revision``, its commands run by a real shell against a stand-in
    docker that notes every call, the staged settings in a copy of the scripts folder and their
    digest pinned; ``edit`` changes the file's bytes after the proof (None from it: removed) (review
    3, finding 1); ``tools`` adds stand-in programs and ``restore`` runs the actual restore instead,
    its move back to the prior revision and its proof's reads (review 4): (moved, the calls that
    write, by the container they name, the containers after it)."""
    folder, scripts = tmp_path / "server-2", tmp_path / "raphael-journeys"
    folder.mkdir()
    scripts.mkdir()
    for name, body in (tools or {}).items():
        (folder / name).write_text(f"#!/bin/sh\n{body}\n")
        (folder / name).chmod(0o755)
    staged = (_SCRIPTS_SOURCE / "stack-app.settings").read_bytes()
    if (now := staged if edit is None else edit(staged)) is not None:
        (scripts / "stack-app.settings").write_bytes(now)
    made = {name: {"id": _app_id(60 + n), "owned": name not in foreign} for n, name in enumerate(CONTAINERS) if name not in absent}
    named = {one["id"]: name for name, one in made.items()}
    state = {"containers": made, "faulty": list(faulty), "lying": list(lying), "bad_made": bad_made or {}, "images": {
        f"raphael-journeys-app:{APP_NEW}-{CA}": CAND_ID, f"raphael-journeys-app:{BASE_REV}-{CA}": BASE_ID,
        f"raphael-journeys-platform:{PLATFORM}": GW_IMAGE} | (images or {})}
    (folder / "state").write_text(json.dumps(state))
    (folder / "log").touch()
    (folder / "docker").write_text(_MOVE_DOCKER.format(python=sys.executable, state=str(folder / "state"), log=str(folder / "log")))
    (folder / "docker").chmod(0o755)

    def call(argv, timeout):
        assert argv[:2] == ["ssh", RUNNER] and len(argv) == 3 and SENTINEL not in argv[2]
        done = subprocess.run(["sh", "-c", argv[2]], stdin=subprocess.DEVNULL, capture_output=True, timeout=timeout,
                              env={**os.environ, "PATH": f"{folder}:{os.environ['PATH']}"})
        return done.returncode, done.stdout

    monkeypatch.setattr(rehearsal, "_call", call)
    stack = rehearsal._Rehearsal(RUNNER, str(scripts), NEW_ID, APP_NEW)
    stack.base, stack.ca, stack.platform, stack.settings = BASE_REV, CA, PLATFORM, _staged_digest(staged)
    stack.images, stack.gateway = {BASE_REV: BASE_ID, APP_NEW: CAND_ID}, {"image": GW_IMAGE, "settings": SETTINGS_SHA}
    stack.created = {APP_C: APP_C in created, GW_C: GW_C in created}
    if restore:
        moved = stack._restore()[0]
    else:
        try:
            stack._move(revision)
        except RuntimeError:
            moved = False
        else:
            moved = True
    calls = [json.loads(line) for line in (folder / "log").read_text().splitlines()]
    after = json.loads((folder / "state").read_text())["containers"]
    named |= {one["id"]: name for name, one in after.items()}
    writes = [(args[0], args[args.index("--name") + 1] if args[0] in ("run", "create") else named.get(args[-1], args[-1]))
              for args in calls if args[0] in _WRITES or args[:2] == ["image", "rm"]]
    return moved, writes, after


@pytest.mark.parametrize(
    "ref", [f"raphael-journeys-app:{APP_NEW}-{CA}", f"raphael-journeys-platform:{PLATFORM}"], ids=["app-pin", "platform-pin"]
)
def test_finding_f5_a_pin_inspect_that_prints_the_pinned_id_then_fails_writes_nothing(tmp_path, monkeypatch, ref):
    """Round 3 finding F-5: the inspect behind either image pin prints the exact pinned ID, then
    exits 1. Its own status decides: nothing is removed or made and the move fails."""
    moved, writes, after = _move_on_server_2(tmp_path, monkeypatch, APP_NEW, lying=(ref,))
    assert not moved and writes == []
    assert {name: one["id"] for name, one in after.items()} == {name: _app_id(60 + n) for n, name in enumerate(CONTAINERS)}


@pytest.mark.parametrize("created", [(APP_C,), (GW_C,), (APP_C, GW_C)], ids=["app", "gateway", "both"])
def test_finding_f2_a_stack_made_by_the_first_reset_passes_and_keeps_its_shape(home, monkeypatch, capsys, created):
    """Round 3 finding F-2: the first reset, its token files missing, makes the app and the gateway
    with docker create (standard output and error attached) and a later reset starts the same IDs.
    That healthy stack is supported: every move and the restore make each again in its own shape."""
    stack = Stack(created=created).install(monkeypatch)
    assert _rehearse() is None and capsys.readouterr().out.splitlines()[-1] == PASSED
    assert stack.moves == [APP_NEW, BASE_REV, APP_NEW, APP_NEW, BASE_REV] and stack.app["image"] == BASE_ID


@pytest.mark.parametrize("created", [(), (APP_C,), (GW_C,), (APP_C, GW_C)], ids=["none", "app", "gateway", "both"])
def test_finding_f2_a_move_run_by_a_shell_makes_each_again_in_its_own_shape(tmp_path, monkeypatch, created):
    moved, writes, after = _move_on_server_2(tmp_path, monkeypatch, APP_NEW, created=created)
    made = [step for name in (APP_C, GW_C) for step in ((("create", name), ("start", name)) if name in created else (("run", name),))]
    assert moved and writes == [("rm", GW_C), ("rm", APP_C), *made]
    assert all(after[name]["running"] for name in (APP_C, GW_C))
    assert all(("--detach" in after[name]["args"]) is (name not in created) for name in (APP_C, GW_C))
    assert after[GW_C]["args"][after[GW_C]["args"].index("--network") + 1] == f"container:{after[APP_C]['id']}"


@pytest.mark.parametrize("created", [(), (APP_C, GW_C)], ids=["run", "create"])
@pytest.mark.parametrize("bad", ["fails-after-id", "not-an-id"])
@pytest.mark.parametrize("name", [APP_C, GW_C], ids=["app", "gateway"])
def test_class_audit_a_made_container_s_id_must_come_from_a_successful_docker_call(tmp_path, monkeypatch, created, bad, name):
    """Class audit of the move's producers n and g: docker run or create prints a plausible ID and
    then fails, or prints more than an ID. No later step uses it and the move fails."""
    moved, writes, _after = _move_on_server_2(tmp_path, monkeypatch, APP_NEW, created=created, bad_made={name: bad})
    first = ("create" if created else "run", name)
    assert not moved and writes[-1] == first and ("start", name) not in writes
    if name == APP_C:
        assert all(step[1] != GW_C for step in writes[2:])


_READS = {
    "versions": "stack_up.sh versions", "rootless": "SecurityOptions", "root-dir": "DockerRootDir", "df": "df -Pk",
    "roles": "raphael-journeys-browser", "app-record": "{{.RestartCount}}", "gateway-record": "{{.HostConfig.NetworkMode}} {{.State.Running}}",
    "form": "AttachStdout", "settings": "sha256sum", "staged": "rehearsal: staged", "image": "docker image inspect --format '{{.Id}} {{index",
    "local-image": "raphael-workspace:", "containers": "docker ps --all", "probe": "node -e",
    "app-settings": 'echo "$g"',  # review 3 finding 1: the restored app's settings
}


@pytest.mark.parametrize("status", [255, -9, 1, "oserror"], ids=["ssh-255", "signal", "nonzero", "oserror"])
@pytest.mark.parametrize("part", list(_READS.values()), ids=list(_READS))
def test_class_audit_a_read_answered_by_ssh_s_failure_a_signal_or_an_oserror_refuses(home, monkeypatch, capsys, part, status):
    """Class audit of every Python subprocess result of a read: its plausible answer with ssh's own
    255, a negative status or any other failure, or an OSError, is a failed read that refuses."""
    stack = Stack(status_at=(part, status)).install(monkeypatch)
    assert _rehearse() is not None and any(part in " ".join(argv) for argv in stack.calls)  # that read was asked
    assert PASSED not in capsys.readouterr().out and stack.app["image"] == BASE_ID


@pytest.mark.parametrize("faulty", [(), *((role,) for role in _OTHERS)], ids=["none", *_OTHERS])
def test_finding_c_a_move_run_by_a_shell_writes_the_app_and_the_gateway_only(tmp_path, monkeypatch, faulty):
    moved, writes, after = _move_on_server_2(tmp_path, monkeypatch, APP_NEW, faulty=faulty)
    assert moved and writes == [("rm", GW_C), ("rm", APP_C), ("run", APP_C), ("run", GW_C)]
    assert {name: after[name]["id"] for name in _OTHERS} == {name: _app_id(60 + CONTAINERS.index(name)) for name in _OTHERS}
    app, gateway = after[APP_C]["args"], after[GW_C]["args"]
    # Review 3 finding 1 (was the SCRIPTS path): the move's shell reads the staged file, so the scripts folder is a real copy.
    assert app[-3:] == ["--env-file", f"{tmp_path}/raphael-journeys/stack-app.settings", f"raphael-journeys-app:{APP_NEW}-{CA}"]
    assert gateway[gateway.index("--network") + 1] == f"container:{after[APP_C]['id']}"
    assert gateway[-3:] == [f"raphael-journeys-platform:{PLATFORM}", "gateway", "run"] and "HERMES_HOME=/opt/data" in gateway
    assert gateway[gateway.index("--health-cmd") + 1] == "curl --silent --fail --max-time 5 127.0.0.1:8642/health > /dev/null"
    assert all(made[:5] == ["run", "--detach", "--pull", "never", "--label"] for made in (app, gateway))


@pytest.mark.parametrize(
    "case",
    [{"faulty": ("ps",)}, {"faulty": ("image",)}, {"foreign": (GW_C,)},
     {"images": {f"raphael-journeys-app:{APP_NEW}-{CA}": WRONG_ID}},
     {"images": {f"raphael-journeys-platform:{PLATFORM}": WRONG_ID}}],
    ids=["listing-fails", "pin-read-fails", "foreign-gateway", "app-tag-moved", "platform-tag-moved"],
)
def test_finding_c_a_move_that_cannot_read_or_pin_its_two_containers_writes_nothing(tmp_path, monkeypatch, case):
    moved, writes, _after = _move_on_server_2(tmp_path, monkeypatch, APP_NEW, **case)
    assert not moved and writes == []


def test_finding_d_the_restore_after_a_half_made_move_makes_both_from_the_pinned_prior_images(tmp_path, monkeypatch):
    """Review finding D: a move that removed the two and then failed leaves neither; the restore
    makes both again from the prior image and the gateway's, both present and pinned, with no build."""
    moved, writes, after = _move_on_server_2(tmp_path, monkeypatch, BASE_REV, absent=(APP_C, GW_C))
    assert moved and writes == [("run", APP_C), ("run", GW_C)]
    assert after[APP_C]["args"][-1] == f"raphael-journeys-app:{BASE_REV}-{CA}"


@pytest.mark.parametrize("faults", [{}, {"move_fail": {2: "before"}}], ids=["passed", "failed-move"])
def test_finding_d_free_space_falling_after_the_first_move_does_not_stop_the_restore(home, monkeypatch, faults):
    """Review finding D's regression: Docker's free space falls under 20 GiB once the first move is
    made. The 20 GiB guard is for the load and the build only: no move or restore looks at it."""
    stack = Stack(space_drop=True, **faults).install(monkeypatch)
    assert _rehearse() == (None if not faults else rehearsal.RESTORED)
    assert stack.moves[-1] == BASE_REV and stack.app["image"] == BASE_ID
    assert len(stack.remote("df -Pk")) == 3 and len(stack.remote("SecurityOptions")) == 3  # before the baseline, load, build


def test_finding_d_the_restore_runs_only_the_exact_pinned_prior_image(home, monkeypatch):
    """The restore makes the app from the prior revision's reference only while it names the image
    pinned at the baseline, and never pulls: a tag moved during the rehearsal leaves it unconfirmed."""
    stack = Stack(move_fail={2: "before"})
    real_move = stack.move

    def move(command):
        if len(stack.moves) == 2:  # the restore: the prior tag now names another build
            stack.s2[WRONG_ID] = BASE_REV
            stack.tags[f"raphael-journeys-app:{BASE_REV}-{CA}"] = WRONG_ID
        return real_move(command)

    stack.move = move
    stack.install(monkeypatch)
    assert _rehearse() == rehearsal.UNCONFIRMED
    restore = stack.remote("--name raphael-journeys-app ")[-1]
    assert f"'raphael-journeys-app:{BASE_REV}-{CA}') && test \"$a\" = '{BASE_ID}'" in restore and "--pull never" in restore
    assert stack.app["image"] != WRONG_ID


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


def _entry(monkeypatch, root, *kinds, stack=None, value="unset", settings=None, host=None, config=None, **app):
    if config is None:
        _config(root, value)
    else:  # config.yaml's text as an edit left it
        (root / "config.yaml").write_text(config, encoding="utf-8")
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
    assert stack.moves == [APP_NEW, BASE_REV, APP_NEW, APP_NEW, BASE_REV]
    out = capsys.readouterr().out.splitlines()
    assert out.index(PASSED) < len(out) and _batch(batch_id)["state"] == "released"


def test_finding_f2_a_first_reset_stack_admits_the_production_runner_at_the_registered_release(
    root, monkeypatch, capsys, sent, journeys
):
    batch_id, code, host, app, stack = _entry(monkeypatch, root, "app", stack=Stack(created=(APP_C, GW_C)), result=None)
    assert code == 0 and sent == [RELEASED.format(batch_id)] and journeys == [1]
    assert stack.moves == [APP_NEW, BASE_REV, APP_NEW, APP_NEW, BASE_REV] and PASSED in capsys.readouterr().out.splitlines()


def test_finding_f4_a_failed_df_before_the_build_refuses_the_registered_release(root, monkeypatch, capsys, sent, journeys):
    stack = Stack(df_at={3: (1, ENOUGH + 1)})  # a plausible row, then df failed
    batch_id, code, host, app, _stack = _entry(monkeypatch, root, "app", stack=stack)
    assert code == 1 and sent == [REFUSED.format(batch_id)] and journeys == []
    assert "app runner" not in host.journal and stack.remote("build app") == [] and stack.moves == []
    assert f"Refused: {rehearsal.NO_ROOM}." in capsys.readouterr().out.splitlines()


def test_rule_8_false_skips_the_rehearsal_and_keeps_the_release_of_before(root, monkeypatch, sent, journeys):
    batch_id, code, host, _app, stack = _entry(monkeypatch, root, "app", value=False, result=None)
    assert code == 0 and stack.calls == [] and "app runner" in host.journal


@pytest.mark.parametrize("value", ["yes", "ü", "a\0b", 0], ids=["string", "multibyte", "nul", "zero"])
def test_rule_8_a_malformed_setting_refuses_the_owner_app_part_at_the_entry(root, monkeypatch, sent, value, capsys):
    batch_id, code, host, _app, stack = _entry(monkeypatch, root, "app", value=value)
    assert code == 1 and stack.calls == [] and sent == [REFUSED.format(batch_id)]
    assert "app runner" not in host.journal
    assert f"Refused: {rehearsal.NOT_VALID_SETTING}." in capsys.readouterr().out.splitlines()


@pytest.mark.parametrize("name", ["unparseable", "folder", "list-root", "release-not-mapping", "nul"])
def test_finding_a_a_config_broken_after_the_build_refuses_at_the_entry_with_no_text_of_it(
    root, monkeypatch, capsys, caplog, sent, journeys, name
):
    """Review finding A through the registered release command: config.yaml breaks once the build
    and the page-check move are done. The gate refuses before any stack call, the production
    runner never runs, and no text of the file reaches the output or the log."""
    data = _CONFIGS[name][0]
    real_move = App.move

    def breaking_move(self, *args, **kwargs):
        answer = real_move(self, *args, **kwargs)
        config = root / "config.yaml"
        config.unlink()
        if data == "folder":
            config.mkdir()
        else:
            config.write_bytes(data)
        return answer

    monkeypatch.setattr(App, "move", breaking_move)
    caplog.set_level("DEBUG")
    batch_id, code, host, app, stack = _entry(monkeypatch, root, "app")
    assert code == 1 and stack.calls == [] and sent == [REFUSED.format(batch_id)] and journeys == []
    assert "runner" not in app.calls and "app runner" not in host.journal
    captured = capsys.readouterr()
    assert f"Refused: {rehearsal.NOT_VALID_SETTING}." in captured.out.splitlines()
    assert SENTINEL not in captured.out + captured.err and SENTINEL not in caplog.text


def _gate_text(root: Path, level: str, *values: bool) -> str:
    """config.yaml's text as an edit leaves it: the root's release settings with one definition of
    ``level`` (a key of the gate's path) per value; no value is an older config without owner_app."""
    release = yaml.safe_load((root / "config.yaml").read_text())["release"]
    text = f"# {SENTINEL}\n"
    if level == "release":
        return text + "".join(yaml.safe_dump({"release": {**release, "owner_app": {"rehearse_on_journeys": v}}}) for v in values)
    text += yaml.safe_dump({"release": release})
    lines = [f"rehearse_on_journeys: {str(v).lower()}\n" for v in values]
    if level == "owner_app":
        return text + "".join(f"  owner_app:\n    {line}" for line in lines)
    return text + "  owner_app:\n" + "".join(f"    {line}" for line in lines)


@pytest.mark.parametrize("values", [(True, False), (False, True)], ids=["true-then-false", "false-then-true"])
@pytest.mark.parametrize("level", ["release", "owner_app", "rehearse_on_journeys"])
def test_review_3_finding_4_two_definitions_on_the_gate_s_path_refuse_at_the_registered_release(
    root, monkeypatch, capsys, caplog, sent, journeys, level, values
):
    caplog.set_level("DEBUG")
    batch_id, code, host, app, stack = _entry(monkeypatch, root, "app", config=_gate_text(root, level, *values), result=None)
    assert code == 1 and stack.calls == [] and sent == [REFUSED.format(batch_id)] and journeys == []
    assert "runner" not in app.calls and "app runner" not in host.journal
    captured = capsys.readouterr()
    assert f"Refused: {rehearsal.NOT_VALID_SETTING}." in captured.out.splitlines()
    assert SENTINEL not in captured.out + captured.err and SENTINEL not in caplog.text


def test_review_3_finding_4_control_an_older_config_s_text_still_rehearses_by_default(
    root, monkeypatch, capsys, sent, journeys
):
    batch_id, code, host, app, stack = _entry(monkeypatch, root, "app", config=_gate_text(root, "owner_app"), result=None)
    assert code == 0 and sent == [RELEASED.format(batch_id)] and journeys == [1] and "app runner" in host.journal
    assert stack.moves == [APP_NEW, BASE_REV, APP_NEW, APP_NEW, BASE_REV] and PASSED in capsys.readouterr().out.splitlines()


def test_review_3_finding_4_control_one_explicit_false_in_the_text_still_skips(root, monkeypatch, sent, journeys):
    batch_id, code, host, app, stack = _entry(monkeypatch, root, "app", config=_gate_text(root, "owner_app", False), result=None)
    assert code == 0 and stack.calls == [] and sent == [RELEASED.format(batch_id)] and "app runner" in host.journal


def test_rule_8_an_app_only_failed_rehearsal_is_refused_with_no_runner_cleanup_or_journeys(
    root, monkeypatch, capsys, sent, delivered, journeys
):
    stack = Stack(move_fail={2: "before"})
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
    real_move = stack.move

    def move(command):
        answer = real_move(command)
        if len(stack.moves) == 5:
            _stop_signal()
        return answer

    stack.move = move
    batch_id, code, host, app, _stack = _entry(monkeypatch, root, "app", stack=stack)
    assert code == 1 and "runner" not in app.calls
    assert host.journal == ["app label", "begin", *APP_STEPS[:3], "app move back", "outcome refused"]
    out = capsys.readouterr().out.splitlines()
    assert out.index(PASSED) < out.index(STOPPED)


def test_finding_g_a_stop_set_before_the_rehearsal_skips_it_and_refuses_before_the_runner(
    root, monkeypatch, capsys, sent, journeys
):
    """Review finding G, the other order: the stop arrives as the page-check move completes, so
    the rehearsal never starts; the existing stop check refuses and the page check moves back."""
    real_move = App.move

    def stopping_move(self, *args, **kwargs):
        answer = real_move(self, *args, **kwargs)
        _stop_signal()
        return answer

    monkeypatch.setattr(App, "move", stopping_move)
    batch_id, code, host, app, stack = _entry(monkeypatch, root, "app")
    assert code == 1 and stack.calls == [] and not (root / "journeys" / "run.lock").exists()
    assert "runner" not in app.calls and sent == [REFUSED.format(batch_id)] and journeys == []
    assert host.journal == ["app label", "begin", *APP_STEPS[:3], "app move back", "outcome refused"]
    out = capsys.readouterr().out.splitlines()
    assert STOPPED in out and not any(line.startswith("Owner app rehearsal") for line in out)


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
    forbidden = ("prune", "rmi", "image rm", "volume rm", "network rm", "refresh_stack", "reset_stack", "isolation_check",
                 "run_once", "systemctl")
    assert not any(word in " ".join(argv) for argv in stack.calls for word in forbidden)
    # The one removal is a move's own: the gateway and then the app, each by the ID just read.
    removed = [found for argv in stack.ssh for found in re.findall(r"docker rm --force (\S+)", argv[2])]
    assert removed == [_app_id(n) for move in range(5) for n in (201 + move, 1 + move)]
    assert not any(" rm " in argv[2] and "docker rm --force" not in argv[2] for argv in stack.ssh)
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
