"""The monthly model check script opens one Planner card for each Vienna clock hour.

The real script file runs under bash against two stand-ins in a temporary folder: a platform command that keeps its
cards in a file and returns the existing card for a repeated idempotency key, and a date command that formats a fixed
instant with the machine's zone rules.
"""

import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import pytest

pytestmark = pytest.mark.linux_only  # The stand-in clock uses GNU date -d @epoch and the script is Bash.

JOB_DIR = Path(__file__).resolve().parents[2] / "scripts" / "release-jobs"
SCRIPT = JOB_DIR / "model-steward-monthly.sh"
RECORD = JOB_DIR / "model-steward-monthly.release.json"
BASH = shutil.which("bash") or "/bin/bash"

# The card body. The hour rule does not touch it; {month} is the Vienna month, YYYY-MM.
BODY = (
    "Monthly model check for {month}. Step 1. Run hermes model update-check for this card with the board "
    "tool for it; the tool takes no arguments. Note its answer. Step 2, only when step 1 filed no "
    "suggestion. Read the official model catalogs of the providers the team uses and the run receipts "
    "summary of the last 30 days (kanban_receipts_summary). If one change to a role's model or effort is "
    "clearly justified by quality, cost or availability, file it as one suggestion with its reason, its "
    "expected effect and its rollback (kanban_recommend), giving it a short label in plain words that names "
    "the role and the change but no provider or model name, because the owner's Decisions page hides any "
    "title that names one (for example: Lower the checking role's effort by one step); otherwise write one "
    "short note that nothing should change. Change no setting, start no other work, and ask for no new "
    "access. Finish the card with the answer of step 1 and the result of step 2."
)

# The platform command. It records every call, accepts only
# "kanban --board team-operating-system create <title> ... --json" and keeps its cards in a store file.
_PLATFORM_STANDIN = r'''
import json
import os
import sys

args = sys.argv[1:]


def finish(code, **extra):
    record = {"argv": args, "hermes_home": os.environ.get("HERMES_HOME")}
    record.update(extra)
    with open(os.environ["STANDIN_CALLS"], "a", encoding="utf-8") as calls:
        calls.write(json.dumps(record) + "\n")
    sys.exit(code)


mode = os.environ.get("STANDIN_PLATFORM", "")
if mode == "fail":
    finish(3)
if mode == "empty":
    finish(0)
if mode == "text":
    print("this is not json")
    finish(0)

if args[:4] != ["kanban", "--board", "team-operating-system", "create"] or len(args) < 6 or args[-1] != "--json":
    finish(64)
options = {}
rest = args[5:-1]
while rest:
    name = rest.pop(0)
    if name == "--read-only":
        options[name] = True
    elif name in ("--assignee", "--project", "--idempotency-key", "--created-by", "--body") and rest:
        options[name] = rest.pop(0)
    else:
        finish(64)
key = options.get("--idempotency-key")
if key is None:
    finish(64)

store = os.environ["STANDIN_STORE"]
cards = []
if os.path.exists(store):
    with open(store, encoding="utf-8") as saved:
        cards = json.load(saved)
card = next((c for c in cards if c["idempotency_key"] == key), None)
created = card is None
if created:
    card = {
        "id": "t_%04d" % (len(cards) + 1),
        "title": args[4],
        "created_at": int(os.environ["STANDIN_NOW"]),
        "idempotency_key": key,
        "assignee": options.get("--assignee"),
    }
    cards.append(card)
    with open(store, "w", encoding="utf-8") as saved:
        json.dump(cards, saved)
print(json.dumps(card, indent=2))
finish(0, answered=card["id"], created=created)
'''

# The date command. It records its arguments and TZ, then runs the real date at the fixed instant.
_DATE_STANDIN = r'''
import json
import os
import sys

with open(os.environ["STANDIN_DATE_LOG"], "a", encoding="utf-8") as log:
    log.write(json.dumps({"argv": sys.argv[1:], "tz": os.environ.get("TZ")}) + "\n")
if os.environ.get("STANDIN_DATE_FAILS"):
    sys.exit(1)
real = "__REAL_DATE__"
os.execv(real, [real, "-d", "@" + os.environ["STANDIN_NOW"], *sys.argv[1:]])
'''


def at(text: str) -> int:
    """The UTC instant 'YYYY-MM-DD HH:MM:SS' as epoch seconds."""
    return int(datetime.strptime(text, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc).timestamp())


def owner_line(day: str, hour: str) -> str:
    return (
        f"Raphael opened a new model check ({day}, {hour}:00 to {hour}:59). "
        "A second run in the same hour keeps this check, and a run in a later hour opens a new one. "
        "Any suggestion it makes will wait for you on the Decisions page."
    )


def expected_call(title: str, key: str, month: str) -> list[str]:
    return [
        "kanban", "--board", "team-operating-system", "create", title,
        "--assignee", "raphael-planner", "--project", "team-operating-system", "--read-only",
        "--idempotency-key", key, "--created-by", "model-update-check",
        "--body", BODY.format(month=month), "--json",
    ]  # fmt: skip


@dataclass
class Run:
    returncode: int
    stdout: str
    stderr: str
    calls: list  # the platform command's calls during this run
    date_calls: list  # the date command's calls during this run
    cards: list  # the platform command's store after this run


class World:
    """A temporary account home with the stand-ins, and a way to run the real script against them."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.root_home = root / "home" / ".hermes"
        self.profile_home = self.root_home / "profiles" / "raphael-planner"
        self.store = root / "cards.json"
        self.calls_log = root / "platform-calls.jsonl"
        self.date_log = root / "date-calls.jsonl"
        self.profile_home.mkdir(parents=True)
        self._install(root / "home" / ".local" / "bin" / "hermes", _PLATFORM_STANDIN)
        real_date = shutil.which("date") or "/usr/bin/date"
        self._install(root / "bin" / "date", _DATE_STANDIN.replace('"__REAL_DATE__"', repr(real_date)))

    @staticmethod
    def _install(path: Path, source: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"#!{sys.executable}\n{source}", encoding="utf-8")
        path.chmod(0o755)

    def seed(self, *cards: dict) -> None:
        self.store.write_text(json.dumps(list(cards)), encoding="utf-8")

    def cards(self) -> list:
        if not self.store.exists():
            return []
        return json.loads(self.store.read_text(encoding="utf-8"))

    @staticmethod
    def _lines(log: Path) -> list:
        return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]

    def run(self, now: int, *, env: dict | None = None, stdout=None) -> Run:
        """Run the script at the instant `now` (epoch seconds). A None value in `env` removes that variable."""
        python_dir = Path(shutil.which("python3") or "/usr/bin/python3").parent
        full = {
            "PATH": os.pathsep.join([str(self.root / "bin"), str(python_dir), "/usr/bin", "/bin"]),
            "HOME": str(self.profile_home),
            "HERMES_HOME": str(self.profile_home),
            "TZ": "Pacific/Auckland",
            "STANDIN_NOW": str(now),
            "STANDIN_STORE": str(self.store),
            "STANDIN_CALLS": str(self.calls_log),
            "STANDIN_DATE_LOG": str(self.date_log),
        }
        for name, value in (env or {}).items():
            if value is None:
                full.pop(name, None)
            else:
                full[name] = value
        for log in (self.calls_log, self.date_log):
            log.write_text("", encoding="utf-8")
        done = subprocess.run(
            [BASH, str(SCRIPT)],
            env=full,
            cwd=self.root,
            stdout=subprocess.PIPE if stdout is None else stdout,
            stderr=subprocess.PIPE,
            encoding="utf-8",
            timeout=60,
            check=False,
        )
        return Run(
            done.returncode,
            done.stdout or "",
            done.stderr,
            self._lines(self.calls_log),
            self._lines(self.date_log),
            self.cards(),
        )


@pytest.fixture
def world(tmp_path: Path) -> World:
    return World(tmp_path)


# The first run of a month, at the scheduled time (10:00 in Vienna on the first day).
@pytest.mark.parametrize(
    ("instant", "title", "key", "day", "hour"),
    [
        pytest.param(
            "2027-01-01 09:00:00",
            "Monthly model check for 2027-01",
            "model-update-check:2027-01-01T10+0100",
            "2027-01-01",
            "10",
            id="winter",
        ),
        pytest.param(
            "2027-07-01 08:00:00",
            "Monthly model check for 2027-07",
            "model-update-check:2027-07-01T10+0200",
            "2027-07-01",
            "10",
            id="summer",
        ),
    ],
)
def test_first_run_of_a_month_opens_one_card(world, instant, title, key, day, hour):
    run = world.run(at(instant))

    assert (run.returncode, run.stderr) == (0, "")
    assert [(c["title"], c["idempotency_key"], c["assignee"]) for c in run.cards] == [(title, key, "raphael-planner")]
    assert run.stdout == owner_line(day, hour) + "\n"


# A second run in the same hour keeps the card; the next full hour opens a new one.
def test_runs_in_the_same_hour_keep_the_same_card(world):
    first = world.run(at("2027-01-01 09:00:00"))  # 10:00:00 in Vienna
    assert first.stdout == owner_line("2027-01-01", "10") + "\n"
    (card,) = first.cards

    for instant in ("2027-01-01 09:30:00", "2027-01-01 09:59:59"):  # 10:30:00 and 10:59:59 in Vienna
        run = world.run(at(instant))
        assert (run.returncode, run.stdout, run.stderr) == (0, "", "")
        assert run.cards == [card]
        assert [(c["answered"], c["created"]) for c in run.calls] == [(card["id"], False)]

    later = world.run(at("2027-01-01 10:00:00"))  # 11:00:00 in Vienna
    assert [c["idempotency_key"] for c in later.cards] == [
        "model-update-check:2027-01-01T10+0100",
        "model-update-check:2027-01-01T11+0100",
    ]
    assert later.stdout == owner_line("2027-01-01", "11") + "\n"


def test_a_run_one_second_after_the_hour_ends_opens_a_new_card(world):
    world.run(at("2027-01-01 09:59:59"))  # 10:59:59 in Vienna
    run = world.run(at("2027-01-01 10:00:00"))  # 11:00:00 in Vienna

    assert len(run.cards) == 2
    assert run.cards[0]["id"] != run.cards[1]["id"]
    assert run.stdout == owner_line("2027-01-01", "11") + "\n"


# A run in a later hour of the same day opens a new card with its own key.
@pytest.mark.parametrize(
    ("first", "second", "title", "keys", "day"),
    [
        pytest.param(
            "2027-01-01 09:00:00",
            "2027-01-01 10:00:00",
            "Monthly model check for 2027-01",
            ["model-update-check:2027-01-01T10+0100", "model-update-check:2027-01-01T11+0100"],
            "2027-01-01",
            id="first-day-keeps-the-title",
        ),
        pytest.param(
            "2027-01-15 09:00:00",
            "2027-01-15 10:00:00",
            "Monthly model check for 2027-01 (2027-01-15)",
            ["model-update-check:2027-01-15T10+0100", "model-update-check:2027-01-15T11+0100"],
            "2027-01-15",
            id="other-day-carries-the-date",
        ),
    ],
)
def test_a_later_hour_of_the_same_day_opens_a_new_card(world, first, second, title, keys, day):
    world.run(at(first))
    run = world.run(at(second))

    assert [c["title"] for c in run.cards] == [title, title]
    assert [c["idempotency_key"] for c in run.cards] == keys
    assert len({c["id"] for c in run.cards}) == 2
    assert run.stdout == owner_line(day, "11") + "\n"


# A run on a later day of the same month opens a new card.
def test_a_later_day_of_the_same_month_opens_a_new_card(world):
    first = world.run(at("2027-01-01 09:00:00"))
    run = world.run(at("2027-01-15 09:00:00"))

    assert run.cards[0] == first.cards[0]
    assert [(c["title"], c["idempotency_key"]) for c in run.cards[1:]] == [
        ("Monthly model check for 2027-01 (2027-01-15)", "model-update-check:2027-01-15T10+0100")
    ]
    assert run.stdout == owner_line("2027-01-15", "10") + "\n"


# The date and the hour are Vienna's, whatever zone the machine and the caller have.
@pytest.mark.parametrize(
    ("instant", "title", "key", "day", "hour"),
    [
        pytest.param(
            "2027-01-31 23:30:00",
            "Monthly model check for 2027-02",
            "model-update-check:2027-02-01T00+0100",
            "2027-02-01",
            "00",
            id="next-month-in-vienna",
        ),
        pytest.param(
            "2027-01-31 22:30:00",
            "Monthly model check for 2027-01 (2027-01-31)",
            "model-update-check:2027-01-31T23+0100",
            "2027-01-31",
            "23",
            id="last-day-in-vienna",
        ),
        pytest.param(
            "2027-01-15 08:30:00",
            "Monthly model check for 2027-01 (2027-01-15)",
            "model-update-check:2027-01-15T09+0100",
            "2027-01-15",
            "09",
            id="hour-is-zero-padded",
        ),
    ],
)
def test_the_date_and_the_hour_are_taken_in_vienna(world, instant, title, key, day, hour):
    run = world.run(at(instant))

    assert run.returncode == 0
    assert [(c["title"], c["idempotency_key"]) for c in run.cards] == [(title, key)]
    assert run.stdout == owner_line(day, hour) + "\n"
    assert [call["tz"] for call in run.date_calls] == ["Europe/Vienna"]


# Vienna's clocks go back on 2026-10-25, so 02:00 to 02:59 happens twice, with offsets +0200 and then +0100.
def test_the_hour_that_repeats_when_the_clocks_go_back_has_two_cards(world):
    title = "Monthly model check for 2026-10 (2026-10-25)"
    summer = world.run(at("2026-10-25 00:30:00"))  # 02:30 at +0200
    assert [(c["title"], c["idempotency_key"]) for c in summer.cards] == [
        (title, "model-update-check:2026-10-25T02+0200")
    ]
    assert summer.stdout == owner_line("2026-10-25", "02") + "\n"

    summer_again = world.run(at("2026-10-25 00:45:00"))  # still the first 02:00 hour
    assert summer_again.cards == summer.cards
    assert summer_again.stdout == ""

    winter = world.run(at("2026-10-25 01:30:00"))  # 02:30 at +0100
    assert [(c["title"], c["idempotency_key"]) for c in winter.cards] == [
        (title, "model-update-check:2026-10-25T02+0200"),
        (title, "model-update-check:2026-10-25T02+0100"),
    ]
    assert winter.stdout == owner_line("2026-10-25", "02") + "\n"

    winter_again = world.run(at("2026-10-25 01:45:00"))  # still the second 02:00 hour
    assert winter_again.cards == winter.cards
    assert winter_again.stdout == ""

    after = world.run(at("2026-10-25 02:30:00"))  # 03:30 at +0100
    assert [c["idempotency_key"] for c in after.cards] == [
        "model-update-check:2026-10-25T02+0200",
        "model-update-check:2026-10-25T02+0100",
        "model-update-check:2026-10-25T03+0100",
    ]
    assert len({c["id"] for c in after.cards}) == 3


# The line for the owner.
def test_the_line_for_the_owner_states_the_hour_rule(world):
    run = world.run(at("2027-01-15 09:00:00"))

    assert run.stdout == (
        "Raphael opened a new model check (2027-01-15, 10:00 to 10:59). "
        "A second run in the same hour keeps this check, and a run in a later hour opens a new one. "
        "Any suggestion it makes will wait for you on the Decisions page.\n"
    )
    assert run.stdout.count("\n") == 1
    assert "second run in the same hour keeps this check" in run.stdout
    assert "run in a later hour opens a new one" in run.stdout
    assert "month" not in run.stdout.lower()


# Apart from the title and the key, the call and the body of the card are fixed.
@pytest.mark.parametrize(
    ("instant", "title", "key", "month"),
    [
        pytest.param(
            "2027-01-01 09:00:00",
            "Monthly model check for 2027-01",
            "model-update-check:2027-01-01T10+0100",
            "2027-01",
            id="first-day",
        ),
        pytest.param(
            "2027-01-15 09:00:00",
            "Monthly model check for 2027-01 (2027-01-15)",
            "model-update-check:2027-01-15T10+0100",
            "2027-01",
            id="later-day",
        ),
        pytest.param(
            "2027-01-31 23:30:00",
            "Monthly model check for 2027-02",
            "model-update-check:2027-02-01T00+0100",
            "2027-02",
            id="month-of-the-vienna-date",
        ),
    ],
)
def test_the_platform_call_and_the_body_are_unchanged(world, instant, title, key, month):
    run = world.run(at(instant))

    assert run.returncode == 0
    assert [(c["argv"], c["hermes_home"]) for c in run.calls] == [
        (expected_call(title, key, month), str(world.root_home))
    ]


@pytest.mark.parametrize(
    ("instant", "month"),
    [("2027-01-01 09:00:00", "2027-01"), ("2027-01-15 09:00:00", "2027-01"), ("2027-01-31 23:30:00", "2027-02")],
    ids=["first-day", "later-day", "month-of-the-vienna-date"],
)
def test_everything_but_the_title_and_the_key_of_the_call_is_unchanged(world, instant, month):
    run = world.run(at(instant))

    (call,) = run.calls
    argv = list(call["argv"])
    argv[4] = "<title>"
    argv[argv.index("--idempotency-key") + 1] = "<key>"
    assert argv == expected_call("<title>", "<key>", month)
    assert call["hermes_home"] == str(world.root_home)


def test_a_repeated_run_makes_the_same_single_call_and_no_listing(world):
    first = world.run(at("2027-01-01 09:00:00"))
    again = world.run(at("2027-01-01 09:30:00"))

    assert len(again.calls) == 1
    assert again.calls[0]["argv"] == first.calls[0]["argv"]
    assert again.calls[0]["argv"][:4] == ["kanban", "--board", "team-operating-system", "create"]


# A card whose key holds only the month is left alone, and the run opens its own card beside it.
def test_a_card_of_the_previous_version_is_left_untouched(world):
    old = {
        "id": "t_0001",
        "title": "Monthly model check for 2027-01",
        "created_at": at("2027-01-01 09:00:00"),
        "idempotency_key": "model-update-check:2027-01",
        "assignee": "raphael-planner",
    }
    world.seed(old)

    run = world.run(at("2027-01-15 09:00:00"))

    assert (run.returncode, run.stderr) == (0, "")
    assert run.cards[0] == old
    assert [(c["title"], c["idempotency_key"]) for c in run.cards[1:]] == [
        ("Monthly model check for 2027-01 (2027-01-15)", "model-update-check:2027-01-15T10+0100")
    ]
    assert run.stdout == owner_line("2027-01-15", "10") + "\n"


# The clock is read once per run, in Vienna's zone, for a new card and for a repeated one.
def test_the_clock_is_read_once_per_run(world):
    new = world.run(at("2027-01-01 09:00:00"))
    repeated = world.run(at("2027-01-01 09:30:00"))

    for run in (new, repeated):
        assert len(run.date_calls) == 1
        assert run.date_calls[0]["tz"] == "Europe/Vienna"


# Error handling and exit codes.
def test_a_failing_clock_ends_the_run_before_any_platform_call(world):
    run = world.run(at("2027-01-01 09:00:00"), env={"STANDIN_DATE_FAILS": "1"})

    assert run.returncode != 0
    assert run.stdout == ""
    assert len(run.date_calls) == 1
    assert run.calls == []
    assert world.cards() == []


@pytest.mark.parametrize("value", [None, ""], ids=["unset", "empty"])
def test_a_missing_or_empty_profile_home_ends_the_run_with_a_message(world, value):
    run = world.run(at("2027-01-01 09:00:00"), env={"HERMES_HOME": value})

    assert run.returncode != 0
    assert "no profile home is known" in run.stderr
    assert run.stdout == ""
    assert run.calls == []


def test_a_failing_platform_command_ends_the_run(world):
    run = world.run(at("2027-01-01 09:00:00"), env={"STANDIN_PLATFORM": "fail"})

    assert run.returncode != 0
    assert run.stdout == ""
    assert len(run.calls) == 1


@pytest.mark.parametrize("mode", ["text", "empty"])
def test_an_answer_that_is_not_json_ends_the_run(world, mode):
    run = world.run(at("2027-01-01 09:00:00"), env={"STANDIN_PLATFORM": mode})

    assert run.returncode != 0
    assert run.stdout == ""
    assert len(run.calls) == 1


def test_a_failed_write_of_the_line_for_the_owner_ends_the_run(world):
    with open("/dev/full", "wb") as full:
        run = world.run(at("2027-01-01 09:00:00"), stdout=full)

    assert len(run.cards) == 1
    assert run.returncode != 0


def test_a_full_output_does_not_matter_when_the_card_is_not_new(world):
    world.run(at("2027-01-01 09:00:00"))

    with open("/dev/full", "wb") as full:
        run = world.run(at("2027-01-01 09:30:00"), stdout=full)

    assert run.returncode == 0


# The syntax check.
def test_bash_syntax_check_passes():
    done = subprocess.run([BASH, "-n", str(SCRIPT)], capture_output=True, encoding="utf-8", timeout=60, check=False)

    assert (done.returncode, done.stdout, done.stderr) == (0, "", "")


# The release record pins the exact bytes of the script.
def test_release_record_holds_only_the_sha256_of_the_script_bytes():
    raw = RECORD.read_bytes()
    digest = hashlib.sha256(SCRIPT.read_bytes()).hexdigest()

    record = json.loads(raw.decode("utf-8"))
    assert list(record) == ["install_sha256"]
    assert record["install_sha256"] == digest
    assert raw == f'{{\n  "install_sha256": "{digest}"\n}}\n'.encode()
    assert len(raw) == 91


# The file's own shape.
def test_script_stays_executable():
    assert SCRIPT.stat().st_mode & stat.S_IXUSR


def test_comment_lines_are_wrapped_at_about_120_characters():
    comments = [line for line in SCRIPT.read_text(encoding="utf-8").splitlines() if line.startswith("#")]

    assert comments
    assert max(len(line) for line in comments) <= 120
