"""The room of both servers: G8's margin on Server 1 and Docker's margin on Server 2.

Every test uses a fake reader, a fake `run` or a temporary folder; none reads a real host.
"""

from __future__ import annotations

import builtins
import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass, field

import pytest

from hermes_cli import release_guards, server_cleanup_room
from hermes_cli.release_guards import MIN_FREE_DISK_BYTES, Pins, _snapshot_fits
from hermes_cli.server_cleanup_room import RoomMargin, docker_margin, g8_margin

GiB = 1024**3
DOCKER_ROOM_KIB = 28 * 1024 * 1024  # 28 GiB, the owner's decision of 2026-12-02
PINS = Pins(new="new", prev="prev")


@dataclass
class FakeReader:
    """A host reader in memory. It has the five reads G8 uses and no other method, so a
    write or any other ask is an AttributeError; each ask is logged in order."""

    free: int = 0
    sizes: dict[str, int] = field(default_factory=dict)  # oldest first
    sync_available: bool = True
    environment: int | None = 0
    raises: dict[str, Exception] = field(default_factory=dict)
    calls: list[tuple] = field(default_factory=list)

    def _ask(self, name: str, *args):
        self.calls.append((name, *args))
        if name in self.raises:
            raise self.raises[name]

    def free_disk_bytes(self):
        self._ask("free_disk_bytes")
        return self.free

    def snapshots(self):
        self._ask("snapshots")
        return list(self.sizes)

    def snapshot_bytes(self, name):
        self._ask("snapshot_bytes", name)
        return self.sizes[name]

    def environment_sync_available(self):
        self._ask("environment_sync_available")
        return self.sync_available

    def environment_snapshot_bytes(self):
        self._ask("environment_snapshot_bytes")
        return self.environment


def fits(reader: FakeReader) -> bool:
    """The decision of G8 itself, on a copy of the reader so the ask logs stay apart."""
    return _snapshot_fits(reader, PINS, ())


def reader_with_margin(margin: int, snapshots: tuple[int, ...] = (3 * GiB, 5 * GiB)) -> FakeReader:
    """A reader whose G8 margin is exactly `margin` bytes; the last snapshot is the newest."""
    environment = 7 * GiB
    older = sum(snapshots[:-1])
    newest = snapshots[-1] if snapshots else 0
    free = newest + environment + MIN_FREE_DISK_BYTES + margin - older
    return FakeReader(
        free=free,
        sizes={f"snap-{i}": size for i, size in enumerate(snapshots)},
        environment=environment,
    )


# --- g8_margin: the number, and its agreement with G8 ---


@pytest.mark.parametrize("margin", [-1, 0, 1])
@pytest.mark.parametrize("snapshots", [(), (5 * GiB,), (3 * GiB, 5 * GiB), (1, 2, 3, 4)])
def test_g8_margin_is_exact_and_agrees_with_the_decision_of_snapshot_fits(margin, snapshots):
    reader = reader_with_margin(margin, snapshots)
    result = g8_margin(reader)
    assert result == RoomMargin(unit="bytes", margin=margin)
    assert result.margin == margin
    assert (result.margin >= 0) is fits(reader_with_margin(margin, snapshots))
    assert fits(reader_with_margin(margin, snapshots)) is (margin >= 0)


def test_g8_margin_counts_the_older_snapshots_as_free_and_the_newest_as_needed():
    reader = FakeReader(
        free=10, sizes={"a": 100, "b": 1000, "c": 20}, environment=30
    )
    assert g8_margin(reader).margin == 10 + 100 + 1000 - (20 + 30 + MIN_FREE_DISK_BYTES)


def test_g8_margin_with_no_snapshot_counts_the_newest_as_zero():
    reader = FakeReader(free=MIN_FREE_DISK_BYTES + 50 + 4, sizes={}, environment=50)
    assert g8_margin(reader).margin == 4
    assert fits(reader)


def test_g8_margin_with_one_snapshot_counts_it_as_the_newest_not_as_free():
    reader = FakeReader(free=0, sizes={"only": 500}, environment=0)
    assert g8_margin(reader).margin == -(500 + MIN_FREE_DISK_BYTES)


def test_g8_margin_below_zero_is_a_number_not_unreadable():
    result = g8_margin(FakeReader(free=0, environment=0))
    assert result.margin == -MIN_FREE_DISK_BYTES
    assert result.unreadable is None
    assert result.readable


def test_g8_margin_makes_the_same_reads_in_the_same_order_as_snapshot_fits():
    seen = FakeReader(free=9 * GiB, sizes={"a": 1, "b": 2, "c": 3}, environment=4)
    gate = FakeReader(free=9 * GiB, sizes={"a": 1, "b": 2, "c": 3}, environment=4)
    g8_margin(seen)
    fits(gate)
    assert seen.calls == gate.calls


def test_g8_margin_passes_snapshot_names_with_multibyte_and_nul_text_as_they_are():
    names = ["état-ü", "a\x00b"]
    reader = FakeReader(free=0, sizes={names[0]: 5, names[1]: 7}, environment=0)
    assert g8_margin(reader).margin == 5 - (7 + MIN_FREE_DISK_BYTES)
    assert [c for c in reader.calls if c[0] == "snapshot_bytes"] == [
        ("snapshot_bytes", names[0]),
        ("snapshot_bytes", names[1]),
    ]


# --- g8_margin: the decision boundary is the one of `_snapshot_fits`, reused ---


class Shifted:
    """A host that gives `shift` fewer free bytes than the real one: a rule that needs `shift`
    more bytes. Every other ask goes to the host as it is."""

    def __init__(self, host, shift: int):
        self._host = host
        self._shift = shift

    def __getattr__(self, name):
        return getattr(self._host, name)

    def free_disk_bytes(self):
        return self._host.free_disk_bytes() - self._shift


def stricter_rule(shift: int):
    def rule(host, pins, merges):
        return _snapshot_fits(Shifted(host, shift), pins, merges)

    return rule


@pytest.mark.parametrize("shift", [1, 4096, 10**12, -1, -7])
@pytest.mark.parametrize("margin", [-1, 0, 1])
def test_g8_margin_moves_by_exactly_the_amount_the_rule_it_reuses_moves(
    monkeypatch, margin, shift
):
    monkeypatch.setattr(server_cleanup_room, "_snapshot_fits", stricter_rule(shift))
    result = g8_margin(reader_with_margin(margin))
    assert result == RoomMargin(unit="bytes", margin=margin - shift)


def test_g8_margin_takes_the_rule_from_the_name_it_binds_at_import():
    assert server_cleanup_room._snapshot_fits is release_guards._snapshot_fits


@pytest.mark.parametrize(
    "margin", [-(10**30), -(10**18), -MIN_FREE_DISK_BYTES, -2, 2, 10**18, 10**30]
)
def test_g8_margin_is_exact_for_huge_and_far_below_zero_margins(margin):
    reader = reader_with_margin(margin)
    assert g8_margin(reader) == RoomMargin(unit="bytes", margin=margin)
    assert fits(reader_with_margin(margin)) is (margin >= 0)


def test_g8_margin_is_exact_where_the_free_space_is_negative():
    reader = FakeReader(free=-50, sizes={"a": 7, "b": 9}, environment=3)
    assert g8_margin(reader).margin == -50 + 7 - (9 + 3 + MIN_FREE_DISK_BYTES)


@pytest.mark.parametrize("margin", [-(10**9), -1, 0, 1, 10**9])
def test_the_live_reader_is_asked_once_for_each_read_and_the_probes_never_touch_it(margin):
    reader = reader_with_margin(margin, (1, 2, 3))
    g8_margin(reader)
    assert reader.calls.count(("free_disk_bytes",)) == 1
    assert reader.calls == [
        ("environment_sync_available",),
        ("environment_snapshot_bytes",),
        ("snapshots",),
        ("snapshot_bytes", "snap-0"),
        ("snapshot_bytes", "snap-1"),
        ("snapshot_bytes", "snap-2"),
        ("free_disk_bytes",),
    ]


def test_a_rule_that_fails_without_asking_the_free_space_or_a_known_reason_is_unreadable(
    monkeypatch,
):
    monkeypatch.setattr(server_cleanup_room, "_snapshot_fits", lambda host, pins, merges: False)
    reader = FakeReader(free=10**12, environment=1)
    assert_unreadable(g8_margin(reader), "bytes")


def test_a_rule_that_passes_without_asking_the_free_space_is_unreadable(monkeypatch):
    monkeypatch.setattr(server_cleanup_room, "_snapshot_fits", lambda host, pins, merges: True)
    assert_unreadable(g8_margin(FakeReader(free=10**12, environment=1)), "bytes")


def test_the_sync_not_available_is_named_even_where_the_environment_is_not_found_either():
    reader = FakeReader(sync_available=False, environment=None)
    assert_unreadable(g8_margin(reader), "bytes", "sync")


# --- g8_margin: the closed list of failures, each unreadable and never a number ---


def assert_unreadable(result: RoomMargin, unit: str, *words: str) -> None:
    assert result.unreadable
    assert result.margin is None
    assert not result.readable
    assert result.unit == unit
    for word in words:
        assert word in result.unreadable


@pytest.mark.parametrize(
    "name",
    [
        "free_disk_bytes",
        "snapshots",
        "snapshot_bytes",
        "environment_sync_available",
        "environment_snapshot_bytes",
    ],
)
def test_a_read_of_the_reader_that_raises_is_unreadable(name):
    reader = FakeReader(
        free=100 * GiB, sizes={"a": 1, "b": 2}, environment=1, raises={name: OSError("disk gone")}
    )
    assert_unreadable(g8_margin(reader), "bytes", "disk gone")


def test_the_environment_not_found_is_unreadable_where_g8_fails():
    reader = FakeReader(free=100 * GiB, environment=None)
    assert fits(reader) is False
    assert_unreadable(g8_margin(reader), "bytes", "environment")


def test_the_environment_sync_not_available_is_unreadable_where_g8_fails():
    reader = FakeReader(free=100 * GiB, sync_available=False, environment=0)
    assert fits(reader) is False
    assert_unreadable(g8_margin(reader), "bytes", "sync")


def test_the_sync_not_available_is_checked_before_the_environment_like_g8():
    reader = FakeReader(sync_available=False, environment=None)
    g8_margin(reader)
    assert reader.calls == [("environment_sync_available",)]


# --- docker_margin ---

DOCKER_ROOM_BYTES = DOCKER_ROOM_KIB * 1024


def df_answer(avail: int) -> str:
    """What GNU `df --output=avail -B1` prints: the header and one number."""
    return f"Avail\n{avail}\n"


@dataclass
class FakeRun:
    answer: object = ""
    error: Exception | None = None
    calls: list[tuple] = field(default_factory=list)

    def __call__(self, command, *, user, timeout):
        self.calls.append((command, user, timeout))
        if self.error is not None:
            raise self.error
        return self.answer


@pytest.mark.parametrize(
    ("delta", "margin"),
    [
        (-1025, -2),
        (-1024, -1),
        (-1023, -1),
        (-1, -1),
        (0, 0),
        (1, 0),
        (1023, 0),
        (1024, 1),
    ],
)
def test_docker_margin_pins_28_gib_and_never_rounds_a_shortfall_up(delta, margin):
    run = FakeRun(df_answer(DOCKER_ROOM_BYTES + delta))
    assert docker_margin(run) == RoomMargin(unit="KiB", margin=margin)


def test_docker_margin_below_the_room_is_a_negative_number():
    assert docker_margin(FakeRun(df_answer(20 * GiB))).margin == -8 * 1024 * 1024


def test_docker_margin_with_nothing_free_is_the_whole_room_below_zero_not_unreadable():
    result = docker_margin(FakeRun(df_answer(0)))
    assert result.margin == -DOCKER_ROOM_KIB
    assert result.unreadable is None


@pytest.mark.parametrize(
    ("avail", "margin"),
    [
        (-1, -DOCKER_ROOM_KIB - 1),
        (-1024, -DOCKER_ROOM_KIB - 1),
        (-1025, -DOCKER_ROOM_KIB - 2),
        (-4095, -DOCKER_ROOM_KIB - 4),
        (-4096, -DOCKER_ROOM_KIB - 4),
    ],
)
def test_docker_margin_with_a_negative_value_is_the_exact_negative_margin(avail, margin):
    result = docker_margin(FakeRun(df_answer(avail)))
    assert result == RoomMargin(unit="KiB", margin=margin)
    assert result.readable


def test_docker_margin_with_a_minus_zero_value_is_the_whole_room_below_zero():
    assert docker_margin(FakeRun("Avail\n-0\n")).margin == -DOCKER_ROOM_KIB


@pytest.mark.parametrize(
    "answer",
    [
        "Avail\n39800885248\n",
        "Avail\n39800885248",
        "      Avail\n39800885248\n",
        "      Avail\n 39800885248\n",
        "Avail\n    1234\n",
    ],
)
def test_docker_margin_accepts_the_header_and_one_number_as_gnu_df_pads_them(answer):
    number = int(answer.split("\n")[1])
    assert docker_margin(FakeRun(answer)).margin == (number - DOCKER_ROOM_BYTES) // 1024


def test_docker_margin_with_a_value_of_4300_digits_is_a_number_not_an_error():
    digits = "9" * 4300
    result = docker_margin(FakeRun(f"Avail\n{digits}\n"))
    assert result.margin == (int(digits) - DOCKER_ROOM_BYTES) // 1024


def test_docker_call_uses_the_runner_identity_and_a_bound_of_time():
    run = FakeRun(df_answer(DOCKER_ROOM_BYTES))
    docker_margin(run)
    [(command, user, timeout)] = run.calls
    assert user == "raphael-runner"
    assert isinstance(timeout, (int, float)) and not isinstance(timeout, bool)
    assert 0 < timeout <= 300
    assert "df --output=avail -B1" in command and "DockerRootDir" in command
    assert "-Pk" not in command


def test_docker_call_is_one_read_only_command():
    run = FakeRun(df_answer(DOCKER_ROOM_BYTES))
    docker_margin(run)
    [(command, _, _)] = run.calls
    for verb in ("rm ", "prune", "mv ", "tee", ">", "docker system", "docker image", "kill"):
        assert verb not in command


# --- docker_margin: the closed list of failures ---


@pytest.mark.parametrize("error", [TimeoutError("slow"), subprocess.TimeoutExpired("ssh", 30)])
def test_a_call_to_server_2_that_times_out_is_unreadable(error):
    assert_unreadable(docker_margin(FakeRun(error=error)), "KiB", "timed out")


def test_a_call_to_server_2_that_errors_is_unreadable():
    assert_unreadable(docker_margin(FakeRun(error=OSError("no route"))), "KiB", "no route")


@pytest.mark.parametrize(
    "answer",
    [
        "",
        "\n",
        "   \n",
        "Avail",
        "Avail\n",
        "Avail\n\n",
        "Avail\n5\n6\n",
        "Avail\n5\n5\n",
        "Avail\n5\n\n",
        "Avail\n5\nextra\n",
        "Avail\n5\n 6",
        "\nAvail\n5\n",
        "Avail\n\n5\n",
        "Avail\nAvail\n5\n",
        "5\n",
        "5",
        "Used\n5\n",
        "avail\n5\n",
        "Available\n5\n",
        "Avail Used\n5\n",
        "Avail \n5\n",
        "Avail\n5 6\n",
        "Avail 5\n",
        "Avail\n5 \n",
        "Avail\n5\t\n",
        "Avail\n\t5\n",
        "Avail\r\n5\r\n",
        "Avail\nabc\n",
        "Avail\n-\n",
        "Avail\n--4\n",
        "Avail\n+4\n",
        "Avail\n4.5\n",
        "Avail\n4e3\n",
        "Avail\n0x10\n",
        "Avail\n1,000\n",
        "Avail\n4-\n",
        "Avail\n٤\n",
        "Avail\n日本\n",
        "Avail日本\n5\n",
        "Avail\n5\x00\n",
        "Avail\n\x00\n",
        "Avail\x00\n5\n",
        "\x00",
        "Avail\n" + "9" * 4301 + "\n",
        "Avail\n-" + "9" * 4301 + "\n",
        "Filesystem 1024-blocks Used Available Capacity Mounted on\nx 10 5 4 50% /m\n",
        "x 10 5 4 50% /m\n",
        "docker: command not found\n",
        "Cannot connect to the Docker daemon\n",
        "df: '': No such file or directory\n",
        b"Avail\n5\n",
        None,
    ],
)
def test_an_answer_that_is_not_the_header_and_one_integer_is_unreadable(answer):
    assert_unreadable(docker_margin(FakeRun(answer)), "KiB", "Avail")


# --- the command of Server 2, run with fakes of docker and df ---

FAKE_ROOT = "/fake/docker root"
FAKE_AVAIL = 30 * GiB


def fake_tools(tmp_path, *, docker: str | None, df: str | None) -> dict[str, str]:
    """Fake `docker` and `df` executables in a folder that is the whole PATH; the real ones never
    run. Each fake refuses (exit 9) an ask that is not the one the module makes, and `df` also
    refuses a locale that is not C. A tool given as None is missing from the PATH."""
    folder = tmp_path / "fakebin"
    folder.mkdir()
    bodies = {
        "docker": (
            '[ "$1 $2 $3" = "info --format {{.DockerRootDir}}" ] || exit 9\n'
            '[ "$#" = 3 ] || exit 9\n' + (docker or "")
        ),
        "df": (
            '[ "$1" = "--output=avail" ] || exit 9\n'
            '[ "$2" = "-B1" ] || exit 9\n'
            '[ "$#" = 4 ] || exit 9\n'
            'for last; do :; done\n'
            f'[ "$last" = "{FAKE_ROOT}" ] || exit 9\n'
            '[ "$LC_ALL" = C ] || exit 9\n' + (df or "")
        ),
    }
    for name, body in bodies.items():
        if (docker if name == "docker" else df) is None:
            continue
        tool = folder / name
        tool.write_text("#!/bin/sh\n" + body, encoding="utf-8")
        tool.chmod(0o755)
    return {"PATH": str(folder)}


def df_prints(*lines: str, exit_code: int = 0) -> str:
    return "".join(f"printf '%s\\n' '{line}'\n" for line in lines) + f"exit {exit_code}\n"


def sh_run(env: dict[str, str]):
    """A `run` that executes the command with /bin/sh and raises on a non-zero exit, like the
    real runner."""

    def run(command, *, user, timeout):
        done = subprocess.run(
            ["/bin/sh", "-c", command],
            capture_output=True, text=True, env=env, timeout=timeout, check=True,
        )  # fmt: skip
        return done.stdout

    return run


GOOD_DOCKER = f"echo '{FAKE_ROOT}'\nexit 0\n"
GOOD_DF = df_prints("Avail", str(FAKE_AVAIL))


def run_command(env: dict[str, str]) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["/bin/sh", "-c", server_cleanup_room.DOCKER_DF_COMMAND],
        capture_output=True, text=True, env=env, timeout=30,
    )  # fmt: skip


def margin_of(tmp_path, df: str, *, docker: str | None = GOOD_DOCKER) -> RoomMargin:
    return docker_margin(sh_run(fake_tools(tmp_path, docker=docker, df=df)))


def test_the_command_on_success_prints_exactly_what_df_printed(tmp_path):
    done = run_command(fake_tools(tmp_path, docker=GOOD_DOCKER, df=GOOD_DF))
    assert done.returncode == 0
    assert done.stdout == f"Avail\n{FAKE_AVAIL}\n"


def test_a_normal_answer_gives_the_margin_in_kib(tmp_path):
    result = margin_of(tmp_path, GOOD_DF)
    assert result == RoomMargin(unit="KiB", margin=2 * 1024 * 1024)


@pytest.mark.parametrize("delta", [-1, 0, 1])
def test_the_exact_28_gib_boundary_at_minus_1_0_and_plus_1_byte(tmp_path, delta):
    df = df_prints("Avail", str(DOCKER_ROOM_BYTES + delta))
    result = margin_of(tmp_path, df)
    assert result.readable
    assert (result.margin >= 0) is (delta >= 0)
    assert result.margin == (-1 if delta < 0 else 0)


def test_a_negative_value_gives_the_exact_signed_margin(tmp_path):
    result = margin_of(tmp_path, df_prints("Avail", "-5000"))
    assert result == RoomMargin(unit="KiB", margin=(-5000 - DOCKER_ROOM_BYTES) // 1024)
    assert result.margin == -DOCKER_ROOM_KIB - 5


def test_a_zero_value_is_the_whole_room_below_zero(tmp_path):
    assert margin_of(tmp_path, df_prints("Avail", "0")).margin == -DOCKER_ROOM_KIB


def test_the_answer_padded_as_gnu_df_pads_it_gives_the_margin(tmp_path):
    df = df_prints("      Avail", "39800885248")
    assert margin_of(tmp_path, df).margin == (39800885248 - DOCKER_ROOM_BYTES) // 1024


@pytest.mark.parametrize(
    "df",
    [
        df_prints("Avail"),
        df_prints("Avail", ""),
        df_prints("Avail", "5", "6"),
        df_prints("Avail", "5", "5"),
        df_prints("Avail", "5", ""),
        df_prints("Avail", "5", "", ""),
        df_prints("Avail", "5", "extra"),
        df_prints("", "Avail", "5"),
        df_prints("Avail", "abc"),
        df_prints("Avail", "4.5"),
        df_prints("Avail", "5 6"),
        df_prints("Avail 5"),
        df_prints("5"),
        df_prints("Used", "5"),
        df_prints("Avail Used", "5"),
        df_prints("Filesystem 1024-blocks Used Available Capacity Mounted on", "x 10 5 4 50% /m"),
        df_prints("Avail", "日本"),
        df_prints("Avail日本", "5"),
        "exit 0\n",
        "printf ''\nexit 0\n",
        "printf '\\n'\nexit 0\n",
        "printf 'Avail\\n5\\000\\n'\nexit 0\n",
        "printf 'Avail\\n\\000\\n'\nexit 0\n",
        "printf 'Avail'\nexit 0\n",
    ],
    ids=[
        "header-only",
        "header-and-blank-line",
        "second-data-line",
        "second-data-line-equal",
        "trailing-blank-line",
        "two-trailing-blank-lines",
        "trailing-extra-line",
        "leading-blank-line",
        "non-numeric",
        "decimal",
        "two-fields-on-the-data-line",
        "one-line-header-and-value",
        "missing-header",
        "different-header",
        "header-with-an-extra-field",
        "the-old-df-pk-answer",
        "multibyte-value",
        "multibyte-header",
        "empty-answer",
        "empty-printf",
        "newline-only",
        "nul-in-the-value",
        "nul-as-the-value",
        "header-without-newline",
    ],
)
def test_the_real_command_with_an_answer_that_is_not_the_header_and_one_integer(tmp_path, df):
    assert_unreadable(margin_of(tmp_path, df), "KiB", "Avail")


def test_the_one_number_without_a_final_newline_is_still_the_one_number(tmp_path):
    result = margin_of(tmp_path, "printf 'Avail\\n5'\nexit 0\n")
    assert result.margin == (5 - DOCKER_ROOM_BYTES) // 1024


def test_the_command_keeps_every_line_df_printed_so_the_answer_shows_the_extra_line(tmp_path):
    df = df_prints("Avail", "5", "")
    done = run_command(fake_tools(tmp_path, docker=GOOD_DOCKER, df=df))
    assert done.returncode == 0
    assert done.stdout == "Avail\n5\n\n"


@pytest.mark.parametrize(
    ("docker", "df"),
    [
        (f"echo '{FAKE_ROOT}'\nexit 1\n", GOOD_DF),
        ("exit 1\n", GOOD_DF),
        ("exit 0\n", GOOD_DF),
        ("echo\nexit 0\n", GOOD_DF),
        (None, GOOD_DF),
        (GOOD_DOCKER, df_prints("Avail", str(FAKE_AVAIL), exit_code=1)),
        (GOOD_DOCKER, df_prints("Avail", str(FAKE_AVAIL), exit_code=2)),
        (GOOD_DOCKER, "exit 1\n"),
        (GOOD_DOCKER, None),
    ],
    ids=[
        "docker-info-root-then-exit-1",
        "docker-info-nothing-exit-1",
        "docker-info-nothing-exit-0",
        "docker-info-empty-line-exit-0",
        "docker-missing",
        "df-valid-answer-then-exit-1",
        "df-valid-answer-then-exit-2",
        "df-nothing-exit-1",
        "df-missing",
    ],
)
def test_the_command_fails_and_docker_margin_is_unreadable_when_a_read_fails(tmp_path, docker, df):
    env = fake_tools(tmp_path, docker=docker, df=df)
    assert run_command(env).returncode != 0
    assert_unreadable(docker_margin(sh_run(env)), "KiB", "failed")


def test_the_command_asks_df_in_the_c_locale_whatever_the_environment_says(tmp_path):
    env = fake_tools(tmp_path, docker=GOOD_DOCKER, df=GOOD_DF)
    env["LC_ALL"] = "de_DE.UTF-8"
    assert docker_margin(sh_run(env)).margin == 2 * 1024 * 1024


def test_the_command_reads_one_number_and_no_filesystem_name_or_mount_point():
    command = server_cleanup_room.DOCKER_DF_COMMAND
    assert "--output=avail" in command and "-B1" in command
    assert "-Pk" not in command and "-P " not in command
    assert "Filesystem" not in command and "Mounted" not in command


def test_the_command_is_one_call_as_the_runner_with_a_bound_of_time():
    run = FakeRun(df_answer(DOCKER_ROOM_BYTES))
    docker_margin(run)
    assert len(run.calls) == 1
    assert run.calls[0][0] == server_cleanup_room.DOCKER_DF_COMMAND


def test_the_old_df_pk_parser_is_gone():
    for name in ("_df_available", "_DF_NUMBERS", "_DF_LINE_TEXT"):
        assert not hasattr(server_cleanup_room, name)


# --- the module only reads ---


def each_path_of_both_functions():
    """Both functions on their success and failure paths, with fakes only."""
    ok = FakeReader(free=1, sizes={"a": 1, "b": 2}, environment=1)
    yield lambda: g8_margin(ok)
    yield lambda: g8_margin(FakeReader(sync_available=False))
    yield lambda: g8_margin(FakeReader(environment=None))
    yield lambda: g8_margin(FakeReader(raises={"free_disk_bytes": OSError("gone")}))
    yield lambda: docker_margin(FakeRun(df_answer(DOCKER_ROOM_BYTES)))
    yield lambda: docker_margin(FakeRun(error=TimeoutError("slow")))
    yield lambda: docker_margin(FakeRun(error=subprocess.TimeoutExpired("ssh", 30)))
    yield lambda: docker_margin(FakeRun(error=OSError("no route")))
    yield lambda: docker_margin(FakeRun("not a df line"))


def test_no_call_writes_removes_moves_or_starts_a_process(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError(f"a write, removal or process was asked: {args!r}")

    real_open = builtins.open

    def guarded_open(file, mode="r", *args, **kwargs):
        if set(str(mode)) & set("wax+"):
            refuse(file, mode)
        return real_open(file, mode, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", guarded_open)
    for module, name in [
        (os, "remove"), (os, "unlink"), (os, "rename"), (os, "replace"), (os, "mkdir"),
        (os, "makedirs"), (shutil, "rmtree"), (subprocess, "Popen"), (os, "system"),
    ]:  # fmt: skip
        monkeypatch.setattr(module, name, refuse)
    for call in each_path_of_both_functions():
        assert isinstance(call(), RoomMargin)


def test_both_functions_make_every_import_when_the_module_loads(monkeypatch):
    """A fresh interpreter, so an earlier test cannot have loaded a module for the functions."""
    child = """
import json, subprocess, sys
from hermes_cli.server_cleanup_room import docker_margin, g8_margin

class Reader:
    def __init__(self, sync=True, env=1, boom=False):
        self.sync, self.env, self.boom = sync, env, boom
    def environment_sync_available(self): return self.sync
    def environment_snapshot_bytes(self): return self.env
    def snapshots(self): return ["a", "b"]
    def snapshot_bytes(self, name): return 1
    def free_disk_bytes(self):
        if self.boom: raise OSError("gone")
        return 1

def answer(text=None, error=None):
    def run(command, *, user, timeout):
        if error: raise error
        return text
    return run

loaded = set(sys.modules)
for reader in (Reader(), Reader(sync=False), Reader(env=None), Reader(boom=True)):
    g8_margin(reader)
for run in (
    answer("Avail\\n5\\n"), answer("junk"), answer(error=TimeoutError("slow")),
    answer(error=subprocess.TimeoutExpired("ssh", 30)), answer(error=OSError("no route")),
):
    docker_margin(run)
print(json.dumps(sorted(set(sys.modules) - loaded)))
"""
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(sys.path))
    done = subprocess.run(
        [sys.executable, "-c", child], capture_output=True, text=True, timeout=120, check=True
    )
    assert json.loads(done.stdout.splitlines()[-1]) == []


def test_the_rule_of_g8_is_the_one_constant_of_release_guards():
    assert server_cleanup_room.MIN_FREE_DISK_BYTES is release_guards.MIN_FREE_DISK_BYTES


def test_g8_margin_makes_no_ask_that_is_not_one_of_the_five_reads(tmp_path):
    folder = tmp_path / "state"
    (folder / "snap").mkdir(parents=True)
    (folder / "snap" / "file").write_bytes(b"x" * 10)
    before = sorted((p.relative_to(tmp_path), p.stat().st_mtime_ns) for p in tmp_path.rglob("*"))
    reader = FakeReader(free=1, sizes={"snap": 10}, environment=2)
    g8_margin(reader)
    docker_margin(FakeRun(df_answer(DOCKER_ROOM_BYTES)))
    assert {call[0] for call in reader.calls} <= {
        "free_disk_bytes",
        "snapshots",
        "snapshot_bytes",
        "environment_sync_available",
        "environment_snapshot_bytes",
    }
    after = sorted((p.relative_to(tmp_path), p.stat().st_mtime_ns) for p in tmp_path.rglob("*"))
    assert after == before
    assert (folder / "snap" / "file").read_bytes() == b"x" * 10


def test_a_read_only_temporary_folder_is_not_touched_by_either_function(tmp_path, monkeypatch):
    folder = tmp_path / "ro"
    folder.mkdir()
    folder.chmod(0o555)
    try:
        monkeypatch.chdir(folder)
        assert g8_margin(FakeReader(free=1, environment=1)).margin is not None
        assert docker_margin(FakeRun(df_answer(1))).margin is not None
        assert list(folder.iterdir()) == []
    finally:
        folder.chmod(0o755)


def test_each_call_of_docker_margin_asks_server_2_exactly_once():
    run = FakeRun(df_answer(DOCKER_ROOM_BYTES))
    docker_margin(run)
    assert len(run.calls) == 1


def test_an_unreadable_result_holds_either_a_margin_or_a_reason_never_both_or_neither():
    with pytest.raises(ValueError):
        RoomMargin(unit="bytes")
    with pytest.raises(ValueError):
        RoomMargin(unit="bytes", margin=0, unreadable="why")
    with pytest.raises(ValueError):
        RoomMargin(unit="bytes", unreadable="")
    assert RoomMargin(unit="bytes", margin=0).readable
