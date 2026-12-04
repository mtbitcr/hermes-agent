"""Card 8: the removal of the old owner app images after a released owner app part, run against
stand-ins.

The stand-in docker is the only docker on PATH, so no test can reach a real docker, image,
container or server. It keeps its images in a JSON file; it lists, inspects, untags, removes and
prunes them as docker does, refuses without force to remove the last tag of an image a container
uses, and records every call, so each test asserts the exact commands the cleanup issues and the
images they leave behind. The stand-in reader answers Docker's free space, or raises.
"""

from __future__ import annotations

import builtins
import dataclasses
import errno
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from hermes_cli import release_owner_app_host
from hermes_cli.release_owner_app_cleanup import CleanupRefused, CleanupResult, remove_old_images

REPOSITORY = "raphael-workspace"
# APP_PREV, the way back, and APP_NEW, which runs; OLD and OLDER are releases before them.
PREV, NEW, OLD, OLDER = "a1" * 20, "b2" * 20, "c3" * 20, "d4" * 20
FREE = 42 * 1024**3
# The closed list of refusals (point 11).
REASONS = ("bad_commit", "list_failed", "no_prev_image", "no_new_image")
LIST = ["image", "ls", "--no-trunc", "--quiet", REPOSITORY]
PRUNE = ["image", "prune", "--force"]
MISSING = object()


def tag(name: str) -> str:
    return f"{REPOSITORY}:{name}"


def image_id(number: int) -> str:
    return f"sha256:{number:064x}"


def record(number: int, tags: list[str], created: str) -> dict:
    """An image as docker image inspect prints it: the fields the cleanup reads, and two it does
    not."""
    return {
        "Id": image_id(number),
        "RepoTags": tags,
        "RepoDigests": [],
        "Created": created,
        "Size": 1_000_000 * number,
    }


def inspect_call(*numbers: int) -> list[str]:
    return ["image", "inspect", *(image_id(number) for number in numbers)]


def rm(name: str) -> list[str]:
    return ["image", "rm", tag(name)]


def server_1() -> list[dict]:
    """Server 1 once the owner app part released APP_NEW (point 3): APP_NEW's image runs,
    APP_PREV's is the way back and OLD's was the way back before it. Beside them stand images of
    other repositories, older than all three. No image is dangling."""
    return [
        record(1, [tag(OLD)], "2026-11-20T09:15:02.123456789Z"),
        record(2, [tag(PREV)], "2026-11-27T10:00:00.5Z"),
        record(3, [tag(NEW)], "2026-12-01T08:30:00.25Z"),
        record(4, ["node:22-bookworm"], "2026-10-01T00:00:00Z"),
        record(5, ["caddy:2"], "2026-09-01T00:00:00Z"),
        record(6, ["nikolaik/python-nodejs:python3.12-nodejs22"], "2026-08-01T00:00:00Z"),
    ]


def base_state() -> dict:
    # The owner app container runs on APP_NEW's image, and a container of another project runs on
    # an image of another repository.
    return {"images": server_1(), "used": [image_id(3), image_id(6)], "fail": []}


STAND_IN_DOCKER = r'''
import json
import os
import sys

STATE = os.environ["STAND_IN_DOCKER_STATE"]
args = sys.argv[1:]
with open(os.environ["STAND_IN_DOCKER_CALLS"], "a", encoding="utf-8") as calls:
    calls.write(json.dumps(args) + "\n")
with open(STATE, encoding="utf-8") as saved:
    state = json.load(saved)
images = state["images"]


def save():
    with open(STATE, "w", encoding="utf-8") as saved:
        json.dump(state, saved)


def write(text):
    # A lone surrogate in a printed text stands for a byte that is not UTF-8.
    sys.stdout.buffer.write(text.encode("utf-8", "surrogateescape"))


def refuse(message):
    sys.stderr.write(message + "\n")
    sys.exit(1)


def repository(reference):
    return reference.rpartition(":")[0]


# "fail" holds the calls docker refuses, each as the first words of the call.
if any(args[: len(words)] == words for words in state["fail"]):
    refuse("stand-in docker refused: " + " ".join(args))
if args[:4] == ["image", "ls", "--no-trunc", "--quiet"] and len(args) == 5:
    if state.get("ls_output") is not None:
        write(state["ls_output"])
    else:
        # docker lists one row for each tag of the repository: an image with two shows twice.
        for image in images:
            for reference in image["RepoTags"]:
                if repository(reference) == args[4]:
                    write(image["Id"] + "\n")
elif args[:2] == ["image", "inspect"] and len(args) > 2:
    if state.get("inspect_output") is not None:
        write(state["inspect_output"])
    else:
        found = [image for wanted in args[2:] for image in images if image["Id"] == wanted]
        write(json.dumps(found, indent=4) + "\n")
        if len(found) != len(args) - 2:
            refuse("Error: No such image")
elif args[:2] == ["image", "rm"] and len(args) == 3:
    holders = [image for image in images if args[2] in image["RepoTags"]]
    if not holders:
        refuse("Error response from daemon: No such image: " + args[2])
    image = holders[0]
    if image["RepoTags"] == [args[2]] and image["Id"] in state["used"]:
        refuse(
            "Error response from daemon: conflict: unable to remove repository reference "
            + args[2] + " (must force) - container is using its referenced image"
        )
    image["RepoTags"].remove(args[2])
    write("Untagged: " + args[2] + "\n")
    if not image["RepoTags"]:
        images.remove(image)
        write("Deleted: " + image["Id"] + "\n")
    save()
elif args == ["image", "prune", "--force"]:
    for image in [i for i in images if not i["RepoTags"] and i["Id"] not in state["used"]]:
        images.remove(image)
        write("Deleted: " + image["Id"] + "\n")
    save()
    write("Total reclaimed space: 0B\n")
else:
    refuse("stand-in docker: no such command: " + " ".join(args))
'''


class StandInDocker:
    """The stand-in's images and the calls it saw, read from and written to its files."""

    def __init__(self, directory: Path) -> None:
        self.state_file = directory / "docker-state.json"
        self.calls_file = directory / "docker-calls.jsonl"

    def state(self) -> dict:
        return json.loads(self.state_file.read_text(encoding="utf-8"))

    def save(self, state: dict) -> None:
        self.state_file.write_text(json.dumps(state), encoding="utf-8")

    def change(self, **values) -> None:
        self.save({**self.state(), **values})

    def calls(self) -> list[list[str]]:
        if not self.calls_file.exists():
            return []
        lines = self.calls_file.read_text(encoding="utf-8").splitlines()
        return [json.loads(line) for line in lines]

    def images(self) -> dict[str, list[str]]:
        """The images left, by Id, each with its tags."""
        return {image["Id"]: image["RepoTags"] for image in self.state()["images"]}


class StubReader:
    """The release host's reader, as the cleanup asks it: Docker's free space, or a read that
    raises. Each read notes how many docker calls the stand-in had seen by then."""

    def __init__(self, docker: StandInDocker, free: int | Exception = FREE) -> None:
        self.docker = docker
        self.free = free
        self.reads: list[int] = []

    def docker_free_bytes(self) -> int:
        self.reads.append(len(self.docker.calls()))
        if isinstance(self.free, Exception):
            raise self.free
        return self.free


@pytest.fixture(autouse=True)
def docker(tmp_path, monkeypatch) -> StandInDocker:
    """Every test runs with the stand-in docker alone on PATH, holding Server 1's images after a
    released owner app part, so none can reach a real docker, image, container or server."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "docker").write_text(f"#!{sys.executable}\n{STAND_IN_DOCKER}", encoding="utf-8")
    (bin_dir / "docker").chmod(0o755)
    monkeypatch.setenv("PATH", str(bin_dir))
    assert shutil.which("docker") == str(bin_dir / "docker")
    stand_in = StandInDocker(tmp_path)
    monkeypatch.setenv("STAND_IN_DOCKER_STATE", str(stand_in.state_file))
    monkeypatch.setenv("STAND_IN_DOCKER_CALLS", str(stand_in.calls_file))
    stand_in.save(base_state())
    return stand_in


def refusal(docker: StandInDocker, app_prev: object = PREV, app_new: object = NEW) -> str:
    """The reason the cleanup refuses with. It is one of the closed list, the message names it and
    nothing else (point 10), and the free space was not read."""
    reader = StubReader(docker)
    with pytest.raises(CleanupRefused) as refused:
        remove_old_images(app_prev, app_new, reader)  # type: ignore[arg-type]
    assert refused.value.reason in REASONS
    assert str(refused.value) == refused.value.reason
    assert refused.value.args == (refused.value.reason,)
    assert reader.reads == []
    return refused.value.reason


def without(docker: StandInDocker, *numbers: int) -> None:
    """Take the images `numbers` off the stand-in."""
    gone = {image_id(number) for number in numbers}
    docker.change(images=[image for image in docker.state()["images"] if image["Id"] not in gone])


def with_older(docker: StandInDocker) -> None:
    """Put a second old image, OLDER's, before Server 1's images."""
    docker.change(images=[record(7, [tag(OLDER)], "2026-11-10T07:00:00Z"), *server_1()])


# --- point 7: the parts of the module ---


def test_the_module_holds_the_refusal_the_result_and_the_one_function(docker):
    """Point 7: CleanupRefused is a RuntimeError with a reason; CleanupResult is a frozen dataclass
    of removed, failed, pruned and free_after; remove_old_images takes app_prev, app_new and the
    reader."""
    assert issubclass(CleanupRefused, RuntimeError)
    assert CleanupRefused("list_failed").reason == "list_failed"

    result = remove_old_images(app_prev=PREV, app_new=NEW, reader=StubReader(docker))

    assert isinstance(result, CleanupResult)
    fields = [field.name for field in dataclasses.fields(result)]
    assert fields == ["removed", "failed", "pruned", "free_after"]
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.pruned = False  # type: ignore[misc]


# --- 18a, 18b, 18c and 18g: which tags go ---


def test_exactly_the_old_tags_of_the_repository_go_and_the_prune_runs_one_time(docker):
    """18a, steps b to i: each tag of every image of the repository created before APP_PREV's goes,
    and nothing else; APP_PREV's image (the way back), APP_NEW's (which runs) and the images of
    other repositories, older ones included, stay; the prune runs one time and the free space is
    read after it; the result names the removed tags."""
    with_older(docker)
    reader = StubReader(docker)

    result = remove_old_images(PREV, NEW, reader)

    assert docker.calls() == [LIST, inspect_call(7, 1, 2, 3), rm(OLDER), rm(OLD), PRUNE]
    assert result == CleanupResult(
        removed=(tag(OLDER), tag(OLD)), failed=(), pruned=True, free_after=FREE
    )
    assert list(docker.images()) == [image_id(number) for number in (2, 3, 4, 5, 6)]
    assert reader.reads == [5]


def test_an_image_newer_than_app_prev_s_that_is_not_app_new_s_stays(docker):
    """18b and 14d: an image of the repository created after APP_PREV's, as the image of a refused
    build, stays; so do one created after APP_NEW's and one created at the very time of APP_PREV's,
    written with another offset and fraction."""
    docker.change(
        images=[
            *server_1(),
            record(7, [tag("e5" * 20)], "2026-11-29T12:00:00Z"),
            record(8, [tag("f6" * 20)], "2026-12-02T00:00:00Z"),
            record(9, [tag("0a" * 20)], "2026-11-27T11:00:00.500+01:00"),
        ]
    )

    result = remove_old_images(PREV, NEW, StubReader(docker))

    assert docker.calls() == [LIST, inspect_call(1, 2, 3, 7, 8, 9), rm(OLD), PRUNE]
    assert result.removed == (tag(OLD),)
    assert result.failed == ()
    assert {image_id(number) for number in (2, 3, 7, 8, 9)} <= docker.images().keys()


def test_the_image_of_app_new_stays_though_it_was_created_before_app_prev_s(docker):
    """Step e and the card's acceptance 2: an image that holds APP_NEW's tag is never old, even
    when it was created before APP_PREV's, as when a release goes back to a kept image; none of its
    tags goes."""
    images = server_1()
    images[2]["RepoTags"] = [tag(NEW), tag("latest")]
    images[2]["Created"] = "2026-11-25T00:00:00Z"
    docker.change(images=images)

    result = remove_old_images(PREV, NEW, StubReader(docker))

    assert docker.calls() == [LIST, inspect_call(1, 2, 3), rm(OLD), PRUNE]
    assert result.removed == (tag(OLD),)
    assert docker.images()[image_id(3)] == [tag(NEW), tag("latest")]
    assert docker.images()[image_id(2)] == [tag(PREV)]


def test_an_image_that_holds_app_prev_s_tag_is_never_old_whatever_its_created(docker):
    """Step e and 15a: a record that holds the tag of APP_PREV is not old, though it was created
    before the record found for APP_PREV, so no call removes the tag of APP_PREV."""
    images = server_1()
    images[0]["RepoTags"] = [tag(OLD), tag(PREV)]
    docker.change(images=[images[1], images[0], *images[2:]])

    result = remove_old_images(PREV, NEW, StubReader(docker))

    assert docker.calls() == [LIST, inspect_call(2, 1, 3), PRUNE]
    assert result == CleanupResult(removed=(), failed=(), pruned=True, free_after=FREE)


def test_an_old_image_with_two_tags_of_the_repository_gets_two_removal_calls(docker):
    """18c: an old image that holds two tags of the repository gets one removal call for each, in
    the order of its tags. docker lists it once for each tag; it is inspected once."""
    images = server_1()
    images[0]["RepoTags"] = [tag(OLD), tag("latest")]
    docker.change(images=images)

    result = remove_old_images(PREV, NEW, StubReader(docker))

    assert docker.calls() == [LIST, inspect_call(1, 2, 3), rm(OLD), rm("latest"), PRUNE]
    assert result.removed == (tag(OLD), tag("latest"))
    assert image_id(1) not in docker.images()


def test_a_tag_of_another_repository_on_an_old_image_never_goes(docker):
    """15a: of an old image's tags, only those of the repository raphael-workspace go: not a tag of
    another repository of the same last name, of a repository on a registry whose host is named
    raphael-workspace, or of a repository whose name begins alike; and no entry that is no docker
    tag, with multibyte or NUL text, reaches docker."""
    others = [
        f"backup/{REPOSITORY}:{OLD}",
        f"{REPOSITORY}:5000/owner/app:{OLD}",
        f"{REPOSITORY}-copy:{OLD}",
        f"{REPOSITORY}:ｏｌｄ",
        f"{REPOSITORY}:{OLD[:8]}\x00",
    ]
    images = server_1()
    images[0]["RepoTags"] = [*others[:2], tag(OLD), *others[2:]]
    docker.change(images=images)

    result = remove_old_images(PREV, NEW, StubReader(docker))

    assert docker.calls() == [LIST, inspect_call(1, 2, 3), rm(OLD), PRUNE]
    assert result.removed == (tag(OLD),)
    assert docker.images()[image_id(1)] == others


@pytest.mark.parametrize(
    ("old_created", "prev_created", "goes"),
    [
        # 0.1 s is before 0.12 s, though "1Z" sorts after "12Z".
        pytest.param("2026-11-27T10:00:00.1Z", "2026-11-27T10:00:00.12Z", True, id="one digit"),
        # No fraction is a fraction of zero, though "Z" sorts after ".5Z".
        pytest.param("2026-11-27T10:00:00Z", "2026-11-27T10:00:00.5Z", True, id="no fraction"),
        # Nine digits count to the nanosecond: 100 ns is before 120 ns in the same microsecond.
        pytest.param(
            "2026-11-27T10:00:00.0000001Z", "2026-11-27T10:00:00.00000012Z", True, id="nanoseconds"
        ),
        # One nanosecond later is not earlier, though "0" sorts before "Z".
        pytest.param(
            "2026-11-27T10:00:00.120000001Z", "2026-11-27T10:00:00.12Z", False, id="1 ns later"
        ),
        # The same point in time with a longer fraction is not earlier.
        pytest.param("2026-11-27T10:00:00.120Z", "2026-11-27T10:00:00.12Z", False, id="same time"),
        # An offset is part of the point in time: 11:00 at +02:00 is 09:00 Z, and 09:30 at -01:00
        # is 10:30 Z.
        pytest.param("2026-11-27T11:00:00+02:00", "2026-11-27T10:00:00Z", True, id="ahead of Z"),
        pytest.param("2026-11-27T09:30:00-01:00", "2026-11-27T10:00:00Z", False, id="behind Z"),
    ],
)
def test_created_values_whose_fractions_differ_in_length_compare_as_points_in_time(
    docker, old_created, prev_created, goes
):
    """18g and step e: Created is compared as a point in time, with its fraction of up to nine
    digits and its offset, never as text."""
    images = server_1()
    images[0]["Created"] = old_created
    images[1]["Created"] = prev_created
    docker.change(images=images)

    result = remove_old_images(PREV, NEW, StubReader(docker))

    removals = [rm(OLD)] if goes else []
    assert docker.calls() == [LIST, inspect_call(1, 2, 3), *removals, PRUNE]
    assert result.removed == ((tag(OLD),) if goes else ())
    assert (image_id(1) in docker.images()) is not goes


def test_image_records_an_earlier_docker_stored_are_read_alike(docker):
    """The case of a record stored by an earlier version: an image an earlier docker or another
    builder stored carries fields the cleanup does not read, and writes Created with no fraction,
    with an offset, or with the lower-case t and z RFC 3339 allows; each is read and compared
    alike."""
    images = server_1()
    images[0].update(
        Created="2026-11-20T10:15:02+01:00",
        Container="3b5e5f1f0c1d",
        ContainerConfig={"Hostname": "3b5e5f1f0c1d"},
        DockerVersion="20.10.24",
        Parent="",
    )
    images[1]["Created"] = "2026-11-27T10:00:00Z"
    images[2]["Created"] = "2026-12-01t08:30:00.25z"
    docker.change(images=images)

    result = remove_old_images(PREV, NEW, StubReader(docker))

    assert docker.calls() == [LIST, inspect_call(1, 2, 3), rm(OLD), PRUNE]
    assert result.removed == (tag(OLD),)


# --- 18d, 18i, 14c and point 12: failures that are recorded ---


def test_a_failed_removal_is_recorded_and_the_other_removals_and_the_prune_still_run(docker):
    """18d, step f and 15d: a removal docker refuses is recorded in failed; the next removal
    follows, the prune runs and the free space is read; the outcome is the same as without the
    failure but for that one tag."""
    with_older(docker)
    docker.change(fail=[rm(OLDER)])
    reader = StubReader(docker)

    result = remove_old_images(PREV, NEW, reader)

    assert docker.calls() == [LIST, inspect_call(7, 1, 2, 3), rm(OLDER), rm(OLD), PRUNE]
    assert result == CleanupResult(
        removed=(tag(OLD),), failed=(tag(OLDER),), pruned=True, free_after=FREE
    )
    assert image_id(7) in docker.images()
    assert image_id(1) not in docker.images()
    assert reader.reads == [5]


def test_a_removal_whose_docker_client_does_not_launch_is_recorded_as_failed(docker, monkeypatch):
    """Step f and point 12: a removal whose docker client the system refuses to launch, as fork does
    with EAGAIN, fails as one docker refuses: it is recorded in failed and the cleanup goes on."""
    with_older(docker)
    real_run = subprocess.run

    def launch(argv, **options):
        if argv == ["docker", *rm(OLDER)]:
            raise BlockingIOError(errno.EAGAIN, "Resource temporarily unavailable")
        return real_run(argv, **options)

    monkeypatch.setattr(subprocess, "run", launch)

    result = remove_old_images(PREV, NEW, StubReader(docker))

    assert docker.calls() == [LIST, inspect_call(7, 1, 2, 3), rm(OLD), PRUNE]
    assert result == CleanupResult(
        removed=(tag(OLD),), failed=(tag(OLDER),), pruned=True, free_after=FREE
    )


def test_an_old_image_a_container_uses_stays_and_its_tag_is_recorded_as_failed(docker):
    """14c and the card's acceptance 2: docker refuses, with no force, to remove the last tag of an
    image a container runs on; the image stays, its tag is recorded in failed and the cleanup goes
    on."""
    docker.change(used=[*docker.state()["used"], image_id(1)])

    result = remove_old_images(PREV, NEW, StubReader(docker))

    assert docker.calls() == [LIST, inspect_call(1, 2, 3), rm(OLD), PRUNE]
    assert result == CleanupResult(removed=(), failed=(tag(OLD),), pruned=True, free_after=FREE)
    assert docker.images()[image_id(1)] == [tag(OLD)]


def test_a_failed_prune_sets_pruned_to_false_and_the_cleanup_goes_on(docker):
    """Step g: a prune docker refuses sets pruned to False, and the free space is still read."""
    docker.change(fail=[PRUNE])
    reader = StubReader(docker)

    result = remove_old_images(PREV, NEW, reader)

    assert docker.calls() == [LIST, inspect_call(1, 2, 3), rm(OLD), PRUNE]
    assert result == CleanupResult(removed=(tag(OLD),), failed=(), pruned=False, free_after=FREE)
    assert reader.reads == [4]


@pytest.mark.parametrize(
    "error",
    [OSError("statvfs failed"), RuntimeError("the read timed out"), ValueError("no number")],
    ids=["OSError", "RuntimeError", "ValueError"],
)
def test_free_after_is_none_when_its_read_raises(docker, error):
    """18i and step h: a read of the free space that raises gives None, after the removals and the
    prune."""
    reader = StubReader(docker, free=error)

    result = remove_old_images(PREV, NEW, reader)

    assert result == CleanupResult(removed=(tag(OLD),), failed=(), pruned=True, free_after=None)
    assert reader.reads == [4]


def test_free_after_is_none_when_the_reader_has_no_free_space_read(docker):
    """Step h, the missing case: a reader without docker_free_bytes is a read that raises."""
    result = remove_old_images(PREV, NEW, object())  # type: ignore[arg-type]

    assert result == CleanupResult(removed=(tag(OLD),), failed=(), pruned=True, free_after=None)


@pytest.mark.parametrize("free", [0, -1], ids=["zero", "negative"])
def test_free_after_is_the_value_read_zero_and_negative_included(docker, free):
    """Step h and 14e: free_after is the value the read gave: zero is not None, and a negative
    value is returned as read, since the module only returns the free space and card 9 records
    it."""
    result = remove_old_images(PREV, NEW, StubReader(docker, free=free))

    assert result == CleanupResult(removed=(tag(OLD),), failed=(), pruned=True, free_after=free)


def test_a_failed_removal_prune_and_read_are_recorded_and_none_stops_the_steps_after_it(docker):
    """Point 12: a failed removal, a failed prune and a read that raises, all in one cleanup, are
    each recorded in the result; none of them is a refusal and none stops the steps after it."""
    with_older(docker)
    docker.change(fail=[rm(OLDER), PRUNE])
    reader = StubReader(docker, free=OSError("statvfs failed"))

    result = remove_old_images(PREV, NEW, reader)

    assert docker.calls() == [LIST, inspect_call(7, 1, 2, 3), rm(OLDER), rm(OLD), PRUNE]
    assert result == CleanupResult(
        removed=(tag(OLD),), failed=(tag(OLDER),), pruned=False, free_after=None
    )
    assert reader.reads == [5]


# --- 18h, 18e and 18f: the refusals ---

NOT_COMMITS = {
    "short": PREV[:39],
    "abbreviated": PREV[:7],
    "upper-case": PREV.upper(),
    "too long": PREV + "a",
    "not hex": "g" * 40,
    "empty": "",
    "missing": None,
    "zero": 0,
    "negative": -1,
    "an option": "-" + PREV[1:],
    "a trailing newline": PREV + "\n",
    "multibyte digits": "１" * 40,
    "NUL text": PREV[:39] + "\x00",
    "bytes": PREV.encode("ascii"),
}


@pytest.mark.parametrize("which", ["app_prev", "app_new"])
@pytest.mark.parametrize("commit", list(NOT_COMMITS.values()), ids=list(NOT_COMMITS))
def test_a_commit_that_is_not_forty_lowercase_hex_refuses_bad_commit_before_any_docker_call(
    docker, which, commit
):
    """18h and step a: a commit that is not 40 lowercase hex refuses with bad_commit before any
    docker call, whichever of the two it is."""
    commits = {"app_prev": PREV, "app_new": NEW, which: commit}

    assert refusal(docker, commits["app_prev"], commits["app_new"]) == "bad_commit"
    assert docker.calls() == []


def test_the_same_commit_twice_refuses_bad_commit_before_any_docker_call(docker):
    """18h and step a: APP_PREV and APP_NEW the same commit refuses with bad_commit before any
    docker call."""
    assert refusal(docker, PREV, PREV) == "bad_commit"
    assert docker.calls() == []


def prev_commit_only_in_another_repository(docker: StandInDocker) -> None:
    """APP_PREV's image holds APP_PREV's commit only in a tag of another repository, beside a tag
    of the repository that lists it."""
    images = server_1()
    images[1]["RepoTags"] = [f"backup/{tag(PREV)}", tag("latest")]
    docker.change(images=images)


@pytest.mark.parametrize(
    ("change", "calls", "reason"),
    [
        pytest.param(
            lambda docker: without(docker, 2),
            [LIST, inspect_call(1, 3)],
            "no_prev_image",
            id="no image of APP_PREV",
        ),
        pytest.param(
            prev_commit_only_in_another_repository,
            [LIST, inspect_call(1, 2, 3)],
            "no_prev_image",
            id="APP_PREV's commit only in another repository",
        ),
        pytest.param(
            lambda docker: without(docker, 3),
            [LIST, inspect_call(1, 2)],
            "no_new_image",
            id="no image of APP_NEW",
        ),
        pytest.param(
            lambda docker: without(docker, 2, 3),
            [LIST, inspect_call(1)],
            "no_prev_image",
            id="neither image",
        ),
    ],
)
def test_a_missing_image_of_app_prev_or_app_new_refuses_with_no_removal(
    docker, change, calls, reason
):
    """18e and step d: no image of the repository holding APP_PREV's tag refuses with no_prev_image,
    and none holding APP_NEW's refuses with no_new_image, before any removal; the old image
    stays."""
    change(docker)

    assert refusal(docker) == reason
    assert docker.calls() == calls
    assert image_id(1) in docker.images()


@pytest.mark.parametrize("printed", ["", "\n \n"], ids=["empty", "blank lines"])
def test_a_list_of_no_image_refuses_no_prev_image_with_no_inspect(docker, printed):
    """Steps b to d, the zero and empty case: a repository with no image holds no image of
    APP_PREV; with no id to read, no inspect is called."""
    docker.change(ls_output=printed)

    assert refusal(docker) == "no_prev_image"
    assert docker.calls() == [LIST]


@pytest.mark.parametrize(
    ("failing", "calls"),
    [
        pytest.param(["image", "ls"], [LIST], id="the list"),
        pytest.param(["image", "inspect"], [LIST, inspect_call(1, 2, 3)], id="the inspect"),
    ],
)
def test_a_failed_list_or_inspect_refuses_list_failed_with_no_removal(docker, failing, calls):
    """18f and steps b and c: a list or an inspect docker refuses refuses with list_failed, before
    any removal."""
    docker.change(fail=[failing])

    assert refusal(docker) == "list_failed"
    assert docker.calls() == calls
    assert image_id(1) in docker.images()


def test_a_list_whose_docker_client_does_not_launch_refuses_list_failed(docker, monkeypatch):
    """Step b, a read that raises: a list whose docker client does not launch refuses with
    list_failed."""
    real_run = subprocess.run

    def launch(argv, **options):
        if argv == ["docker", *LIST]:
            raise BlockingIOError(errno.EAGAIN, "Resource temporarily unavailable")
        return real_run(argv, **options)

    monkeypatch.setattr(subprocess, "run", launch)

    assert refusal(docker) == "list_failed"
    assert docker.calls() == []


LIST_OUTPUTS = {
    "an id with no algorithm": "1" * 64 + "\n",
    "a short id": "sha256:" + "1" * 12 + "\n",
    "an upper-case id": "sha256:" + "A" * 64 + "\n",
    "an option": "--force\n",
    "multibyte text": "sha256:" + "ａ" * 64 + "\n",
    "NUL text": image_id(1) + "\x00\n",
    "bytes that are not UTF-8": image_id(1) + "\udcff\n",
}


@pytest.mark.parametrize("printed", list(LIST_OUTPUTS.values()), ids=list(LIST_OUTPUTS))
def test_a_list_that_prints_anything_but_image_ids_refuses_list_failed_before_the_inspect(
    docker, printed
):
    """18f and step b: a list that prints anything but full image ids refuses with list_failed,
    though a valid id comes first; nothing it printed reaches another docker call."""
    docker.change(ls_output=image_id(2) + "\n" + printed)

    assert refusal(docker) == "list_failed"
    assert docker.calls() == [LIST]


def inspect_outputs() -> dict[str, str]:
    """What the inspect may print instead of one record for each listed id."""
    one, two, three = server_1()[:3]
    return {
        "not JSON": "Error: no such object",
        "nothing": "",
        "no record": "[]",
        "a record not in a list": json.dumps(two),
        "a record missing": json.dumps([one, two]),
        "a record too many": json.dumps(
            [one, two, three, record(9, [tag(OLDER)], "2026-11-01T00:00:00Z")]
        ),
        "a record twice": json.dumps([one, two, three, three]),
        "a record twice and one missing": json.dumps([one, two, two]),
        "a record of another id": json.dumps([one, two, {**three, "Id": image_id(9)}]),
        "a record that is not an object": json.dumps([one, two, tag(NEW)]),
        "a record with no Id": json.dumps(
            [one, two, {key: value for key, value in three.items() if key != "Id"}]
        ),
        "RepoTags missing": json.dumps(
            [one, two, {key: value for key, value in three.items() if key != "RepoTags"}]
        ),
        "RepoTags null": json.dumps([one, two, {**three, "RepoTags": None}]),
        "RepoTags not a list": json.dumps([one, two, {**three, "RepoTags": tag(NEW)}]),
        "RepoTags with a number": json.dumps([one, two, {**three, "RepoTags": [tag(NEW), 7]}]),
        "multibyte text": "［］",
        "NUL text": "[\x00]",
        "bytes that are not UTF-8": "[\udcff]",
        "nested too deep": "[" * 100_000 + "]" * 100_000,
    }


@pytest.mark.parametrize("name", list(inspect_outputs()))
def test_an_inspect_of_another_shape_refuses_list_failed_with_no_removal(docker, name):
    """18f and step c: an inspect that prints anything but one record for each listed id, each
    with its Id, its RepoTags as a list of tags and its Created, refuses with list_failed before
    any removal."""
    docker.change(inspect_output=inspect_outputs()[name])

    assert refusal(docker) == "list_failed"
    assert docker.calls() == [LIST, inspect_call(1, 2, 3)]
    assert image_id(1) in docker.images()


UNREADABLE_CREATED = {
    "missing": MISSING,
    "null": None,
    "a number": 1_763_630_102,
    "empty": "",
    "no zone": "2026-11-20T09:15:02.123456789",
    "ten digits": "2026-11-20T09:15:02.1234567890Z",
    "a dot with no digit": "2026-11-20T09:15:02.Z",
    "a space for the T": "2026-11-20 09:15:02Z",
    "no seconds": "2026-11-20T09:15Z",
    "a date only": "2026-11-20",
    "month 13": "2026-13-20T09:15:02Z",
    "November 31": "2026-11-31T09:15:02Z",
    "a leap second": "2026-12-31T23:59:60Z",
    "an offset of 24 hours": "2026-11-20T09:15:02+24:00",
    "a negative year": "-2026-11-20T09:15:02Z",
    "multibyte digits": "２０２６-11-20T09:15:02Z",
    "NUL text": "2026-11-20T09:15:02Z\x00",
}


@pytest.mark.parametrize("created", list(UNREADABLE_CREATED.values()), ids=list(UNREADABLE_CREATED))
def test_an_unreadable_created_refuses_list_failed_with_no_removal(docker, created):
    """18f and step c: a Created that cannot be read as RFC 3339 refuses with list_failed, before
    the removal of the very image that holds it."""
    images = server_1()
    if created is MISSING:
        del images[0]["Created"]
    else:
        images[0]["Created"] = created
    docker.change(images=images)

    assert refusal(docker) == "list_failed"
    assert docker.calls() == [LIST, inspect_call(1, 2, 3)]
    assert image_id(1) in docker.images()


@pytest.mark.parametrize("number", [2, 3], ids=["APP_PREV's", "APP_NEW's"])
def test_an_unreadable_created_of_any_image_of_the_repository_refuses(docker, number):
    """Step c: an unreadable Created refuses whichever image of the repository holds it."""
    images = server_1()
    images[number - 1]["Created"] = "yesterday"
    docker.change(images=images)

    assert refusal(docker) == "list_failed"
    assert docker.calls() == [LIST, inspect_call(1, 2, 3)]


# --- points 9, 10 and 11, and 18j: how the module calls docker and how it refuses ---


def refused_bad_commit(docker: StandInDocker) -> tuple[str, str]:
    return PREV.upper(), NEW


def refused_list_failed(docker: StandInDocker) -> tuple[str, str]:
    docker.change(fail=[["image", "inspect"]])
    return PREV, NEW


def refused_no_prev_image(docker: StandInDocker) -> tuple[str, str]:
    without(docker, 2)
    return PREV, NEW


def refused_no_new_image(docker: StandInDocker) -> tuple[str, str]:
    without(docker, 3)
    return PREV, NEW


REFUSALS = {
    "bad_commit": refused_bad_commit,
    "list_failed": refused_list_failed,
    "no_prev_image": refused_no_prev_image,
    "no_new_image": refused_no_new_image,
}


@pytest.mark.parametrize("reason", REASONS)
def test_each_refusal_of_the_closed_list_comes_before_any_removal_and_names_its_reason_only(
    docker, reason
):
    """Points 10, 11 and 15b: each refusal of the closed list comes before any removal, prune or
    read, and its message is its reason and nothing else."""
    app_prev, app_new = REFUSALS[reason](docker)
    images = docker.images()

    assert refusal(docker, app_prev, app_new) == reason
    assert all(call[:2] in (["image", "ls"], ["image", "inspect"]) for call in docker.calls())
    assert docker.images() == images


def forced(call: list[str]) -> bool:
    """Whether a docker call holds a force: --force, --force=..., or f among short flags."""
    return any(
        argument == "--force"
        or argument.startswith("--force=")
        or (argument.startswith("-") and not argument.startswith("--") and "f" in argument)
        for argument in call
    )


def test_no_call_holds_a_force_but_the_prune(docker):
    """18j, point 9 and 15c: in a cleanup that removes, and in one where a removal and the prune
    fail, no call holds --force or -f but the prune, docker image prune --force."""
    remove_old_images(PREV, NEW, StubReader(docker))
    docker.save(base_state())
    with_older(docker)
    docker.change(fail=[rm(OLD), PRUNE])
    remove_old_images(PREV, NEW, StubReader(docker))

    calls = docker.calls()
    assert len(calls) == 9
    assert [call for call in calls if forced(call)] == [PRUNE, PRUNE]


def test_each_docker_call_goes_through_the_host_adapter_s_docker(docker, monkeypatch):
    """Point 9 and 15e: each docker call of a cleanup, a refused removal included, goes through
    release_owner_app_host._docker as one argument list; the calls it was asked for are the calls
    docker saw, and they are those of steps b, c, f and g only."""
    asked = []
    real_docker = release_owner_app_host._docker

    def recorded(*args, **options):
        asked.append(list(args))
        return real_docker(*args, **options)

    monkeypatch.setattr(release_owner_app_host, "_docker", recorded)
    with_older(docker)
    docker.change(fail=[rm(OLDER)])

    remove_old_images(PREV, NEW, StubReader(docker))

    assert asked == docker.calls()
    assert asked == [LIST, inspect_call(7, 1, 2, 3), rm(OLDER), rm(OLD), PRUNE]


def test_a_cleanup_imports_nothing(docker, monkeypatch):
    """Point 10 (K6): the module makes every import when it loads; no cleanup, whether it removes,
    records failures or refuses, imports anything."""
    module = sys.modules[remove_old_images.__module__]
    imports = []
    real_import = builtins.__import__

    def watched(name, globals=None, locals=None, fromlist=(), level=0):
        if globals is module.__dict__:
            imports.append(name)
        return real_import(name, globals, locals, fromlist, level)

    loaded = set(sys.modules)
    with monkeypatch.context() as patch:
        patch.setattr(builtins, "__import__", watched)
        remove_old_images(PREV, NEW, StubReader(docker))
        for refused in REFUSALS.values():
            docker.save(base_state())
            refusal(docker, *refused(docker))
        docker.save(base_state())
        with_older(docker)
        docker.change(fail=[rm(OLDER), PRUNE])
        remove_old_images(PREV, NEW, StubReader(docker, free=OSError("statvfs failed")))

    assert imports == []
    assert set(sys.modules) - loaded == set()
