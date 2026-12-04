"""The live owner app reader: what the owner app guards ask of the release host, read on it.

LiveOwnerAppReader implements OwnerAppReader (release_owner_app_guards) with reads only: docker
inspect of the owner app container and docker info for Docker's data folder, through the helpers of
release_owner_app_host; the platform reader's five git reads, run in the bare copy of
release_owner_app_source; and the platform reader's own snapshot reads. `on_main` is True only for
a recorded owner app merge of the release record, which the caller reads and gives (owner decision
of 2026-12-04): the class makes no GitHub call and no network call of any kind.

A read that fails raises, or gives the answer that makes the guard asking it fail: None for no
running container, a missing label or image, or an environment that is not found; False for a
commit that is not recorded. The class writes nothing, takes no lock and keeps nothing between two
reads, so each answer is that of its own moment. No error text of docker or git reaches a message
or a return value. Nothing calls this module yet; card 9 makes it live. Every import is made at
load.
"""

from __future__ import annotations

import os
import shutil
from collections.abc import Collection, Iterable, Sequence

from hermes_cli.kanban_delivery_github import _is_sha
from hermes_cli.release_host import LiveHostReader
from hermes_cli.release_host_actions import READBACK_TIMEOUT_SECONDS
from hermes_cli.release_owner_app_host import _docker, _inspect, _Refused, _runs
from hermes_cli.release_owner_app_source import copy_path


class LiveOwnerAppReader:
    """The release host as the owner app guards see it. Every method only reads.

    `container` is the owner app container's name, `label` the image label that holds the
    revision, `platform` the platform's LiveHostReader, and `recorded` the merge commits of the
    recorded owner app merges that the caller read from the release record.
    """

    def __init__(
        self, *, container: str, label: str, platform: LiveHostReader, recorded: Iterable[str]
    ) -> None:
        self._container = container
        self._label = label
        self._platform = platform
        self._recorded = frozenset(recorded)
        self._copy = LiveHostReader(
            checkout=copy_path(),
            root_home=platform.root_home,
            units=platform.units,
            snapshot_root=platform.snapshot_root,
            snapshot_name=platform.snapshot_name,
        )

    @staticmethod
    def _text(value: object, what: str) -> str:
        if not isinstance(value, str):
            raise ValueError(f"{what} of the container is not a string")
        return value

    @staticmethod
    def _require_commits(*commits: object) -> None:
        if not all(_is_sha(commit) for commit in commits):
            raise ValueError("a commit is not 40 lowercase hex characters")

    # The running owner app container.

    def _running_config(self) -> dict | None:
        # The container's Config, or None when no container has the name or it does not run. Any
        # other failure of the read raises.
        try:
            record = _inspect(self._container, timeout=READBACK_TIMEOUT_SECONDS)
        except _Refused as refused:
            if refused.missing:
                return None
            raise
        return record["Config"] if _runs(record) else None

    def running_revision_label(self) -> str | None:
        config = self._running_config()
        if config is None:
            return None
        labels = config.get("Labels")
        if labels is None:
            return None
        if not isinstance(labels, dict):
            raise ValueError("the container's labels are not a mapping")
        if self._label not in labels:
            return None
        return self._text(labels[self._label], "the revision label")

    def running_image(self) -> str | None:
        config = self._running_config()
        if config is None or "Image" not in config:
            return None
        return self._text(config["Image"], "the image")

    # History: a commit is read only in the form the fetch keeps, and only in the owner app copy.

    def on_main(self, commit: str) -> bool:
        return _is_sha(commit) and commit in self._recorded

    def first_parent_chain(self, prev: str, new: str) -> Sequence[str]:
        self._require_commits(prev, new)
        return self._copy.first_parent_chain(prev, new)

    def commit_parents(self, commit: str) -> tuple[str, ...]:
        self._require_commits(commit)
        return self._copy.commit_parents(commit)

    def commit_tree(self, commit: str) -> str:
        self._require_commits(commit)
        return self._copy.commit_tree(commit)

    def is_ancestor(self, ancestor: str, descendant: str) -> bool:
        self._require_commits(ancestor, descendant)
        return self._copy.is_ancestor(ancestor, descendant)

    def changed_paths(self, prev: str, new: str) -> Collection[str]:
        self._require_commits(prev, new)
        return self._copy.changed_paths(prev, new)

    # Docker's storage.

    def docker_free_bytes(self) -> int:
        printed = _docker("info", "--format", "{{.DockerRootDir}}", timeout=READBACK_TIMEOUT_SECONDS)
        try:
            path = printed.decode("utf-8").removesuffix("\n")
        except UnicodeDecodeError:
            path = ""  # not a path: refused below, outside this block, so no decoder error is chained
        if not os.path.isabs(path) or "\n" in path:
            raise ValueError("docker did not print one absolute path for its data folder")
        return shutil.disk_usage(path).free

    # The platform's state snapshots and environment, as the platform reads them.

    def snapshots(self) -> Sequence[str]:
        return self._platform.snapshots()

    def snapshot_bytes(self, name: str) -> int:
        return self._platform.snapshot_bytes(name)

    def environment_snapshot_bytes(self) -> int | None:
        return self._platform.environment_snapshot_bytes()
