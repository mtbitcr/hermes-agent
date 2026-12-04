"""Card 8: remove the old owner app images once the owner app part of a release was released.

After a release, Server 1 holds the image of APP_NEW, which runs, the image of APP_PREV, the way
back, and the images of the releases before them. remove_old_images removes those older images, so
that the disk keeps room for the state snapshots of the platform. It does these steps in order:

- a. both commits are 40 lowercase hex and differ, before any docker call;
- b. one call lists the images of the repository raphael-workspace;
- c. one call inspects them, for the Id, RepoTags and Created of each;
- d. the images of APP_PREV and APP_NEW are both there;
- e. an old image was created before APP_PREV's, compared as a point in time to the nanosecond,
  and holds neither commit's tag;
- f. each tag of an old image in the repository is removed with a call of its own;
- g. docker image prune --force removes the dangling images;
- h. the free space of Docker's storage is read;
- i. the result names the removed and the failed tags, whether the prune went through, and the
  free space.

The refusals of steps a to d are the closed list: bad_commit, list_failed, no_prev_image and
no_new_image, each before any removal. A failed removal, prune or read is recorded in the result and
stops nothing: an old image that a container uses stays, because docker refuses its removal with no
force, and its tag is recorded as failed. Each docker call goes through
release_owner_app_host._docker as one argument list, and none holds a force but the prune, whose
--force only skips the question of the command.

Nothing calls this module yet: card 9 of the release plan does, and records the free space.

Design rule (K6, from the runner): every import happens when this module loads and no function
imports anything, because it runs while a release is under way.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import NamedTuple

from hermes_cli import release_owner_app_host
from hermes_cli.release_owner_app_guards import IMAGE, OwnerAppReader

_COMMIT = re.compile(r"[0-9a-f]{40}")
_ID = re.compile(r"sha256:[0-9a-f]{64}")
# A tag of the repository by docker's grammar; a tag of another repository never matches.
_TAG = re.compile(re.escape(IMAGE) + r":[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}")
# Created as RFC 3339 writes it, with a fraction of up to nine digits, and Z or an offset.
_CREATED = re.compile(
    r"([0-9]{4})-([0-9]{2})-([0-9]{2})[Tt]([0-9]{2}):([0-9]{2}):([0-9]{2})(?:\.([0-9]{1,9}))?"
    r"(?:[Zz]|([+-])([01][0-9]|2[0-3]):([0-5][0-9]))"
)
_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


class CleanupRefused(RuntimeError):
    """The cleanup refused before any removal. The message is the reason and nothing else."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class CleanupResult:
    removed: tuple[str, ...]  # each as raphael-workspace:<tag>
    failed: tuple[str, ...]  # the tags whose removal failed, as removed names them
    pruned: bool
    free_after: int | None  # None when the read raised


class _Image(NamedTuple):
    tags: tuple[str, ...]
    created: int  # nanoseconds since 1970-01-01T00:00:00Z


def remove_old_images(app_prev: str, app_new: str, reader: OwnerAppReader) -> CleanupResult:
    """Remove the tags of the images of the repository created before APP_PREV's, then prune.

    Raises CleanupRefused before any removal; a failed removal, prune or read is in the result.
    """
    if not (_is_commit(app_prev) and _is_commit(app_new)) or app_prev == app_new:
        raise CleanupRefused("bad_commit")
    images = _images()
    prev_tag, new_tag = f"{IMAGE}:{app_prev}", f"{IMAGE}:{app_new}"
    prev = next((image for image in images if prev_tag in image.tags), None)
    if prev is None:
        raise CleanupRefused("no_prev_image")
    if not any(new_tag in image.tags for image in images):
        raise CleanupRefused("no_new_image")

    removed, failed = [], []
    for image in images:
        if image.created >= prev.created or prev_tag in image.tags or new_tag in image.tags:
            continue
        for tag in image.tags:
            if not _TAG.fullmatch(tag):
                continue  # a tag of another repository stays
            try:
                release_owner_app_host._docker("image", "rm", tag)
            except Exception:  # refused, as for an image a container uses, or not launched
                failed.append(tag)
            else:
                removed.append(tag)
    try:
        release_owner_app_host._docker("image", "prune", "--force")
    except Exception:
        pruned = False
    else:
        pruned = True
    try:
        free_after = reader.docker_free_bytes()
    except Exception:
        free_after = None
    return CleanupResult(tuple(removed), tuple(failed), pruned, free_after)


def _is_commit(value: object) -> bool:
    return isinstance(value, str) and _COMMIT.fullmatch(value) is not None


def _images() -> list[_Image]:
    """Steps b and c, refused with list_failed on any failure or shape but the one docker prints."""
    try:
        return _read_images()
    except Exception:
        raise CleanupRefused("list_failed") from None


def _read_images() -> list[_Image]:
    listed = release_owner_app_host._docker("image", "ls", "--no-trunc", "--quiet", IMAGE)
    # docker lists an image once for each of its tags in the repository.
    ids = list(dict.fromkeys(listed.decode("ascii").split()))
    if not all(_ID.fullmatch(image_id) for image_id in ids):
        raise ValueError("the list holds more than image ids")
    if not ids:
        return []  # no image to read; step d refuses
    records = json.loads(release_owner_app_host._docker("image", "inspect", *ids).decode("utf-8"))
    if not isinstance(records, list) or len(records) != len(ids):
        raise ValueError("the inspect holds another number of records")
    by_id = {record["Id"]: record for record in records if isinstance(record, dict)}
    if by_id.keys() != set(ids):
        raise ValueError("the inspect holds records of other ids")
    return [_image(by_id[image_id]) for image_id in ids]


def _image(record: dict) -> _Image:
    tags = record["RepoTags"]
    if not isinstance(tags, list) or not all(isinstance(tag, str) for tag in tags):
        raise ValueError("RepoTags is not a list of tags")
    return _Image(tuple(tags), _instant(record["Created"]))


def _instant(created: object) -> int:
    """Created as nanoseconds since 1970, with all nine digits of its fraction."""
    match = _CREATED.fullmatch(created) if isinstance(created, str) else None
    if match is None:
        raise ValueError("Created is not RFC 3339")
    *fields, fraction, sign, hours, minutes = match.groups()
    offset = timedelta(hours=int(hours or 0), minutes=int(minutes or 0))
    moment = datetime(*map(int, fields), tzinfo=timezone(-offset if sign == "-" else offset))
    seconds = (moment - _EPOCH) // timedelta(seconds=1)
    return seconds * 1_000_000_000 + int((fraction or "0").ljust(9, "0"))
