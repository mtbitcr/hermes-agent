"""What the work of each installed role needs before it can start, and what the role can use now.

The owner app's list of roles carries this as the ``start`` block, so that a plan can be checked
before it is approved: work that needs a code folder and has none stops. The sources are the rules
in the code and the settings files. The report requests no machine, asks no live service and reads
no sign-in data.

The needs describe the ordinary work of a role. A card that lists files it may change needs its own
working copy of the code whichever role gets it (``kanban_db.create_task``); the card shows that,
not the role.

``kanban_db._resolve_worker_cli_toolsets`` gives a run its tool sets. The report keeps to its rules
without calling it, because that path looks up sign-in data, loads the role's plugins into this
process, creates folders in the role's home and answers a broken file with an older copy. The tests
hold the two to the same answers.
"""

from __future__ import annotations

import logging
from functools import cached_property
from pathlib import Path
from typing import Any, Callable

logger = logging.getLogger(__name__)

YES, NO, UNKNOWN = "yes", "no", "unknown"

# For the folder and the machine alike. The work of any other role depends on its card: what the
# planner looks into, the designer draws, the verifier reviews or the release builder brings
# together. ``SANDBOX_PROFILES`` only permits a machine, so it proves no need.
_WORK_NEEDS = {
    # Build work: ``create_task`` refuses files to change without a worktree, and the guide that
    # ``_owner_plan_task_skills`` adds, running-build-work, begins with a build machine.
    "raphael-claude-worker": YES,
    # Coordination and business work attach what they write: a card starts without a folder, and
    # ``kanban_attach`` asks for nothing but the card.
    "default": NO,
    "raphael-business": NO,
}

_DESIGN_TOOLS = "design_vision"  # The tool set of kanban_view_image and design_browser.
_MACHINE_PLUGIN = frozenset({"raphael_workspace", "dashboard_auth/raphael_workspace"})


class _Settings:
    """The settings of the role in ``home``, read when a check first asks for them.

    Both readers are strict: a file that cannot be read raises, where a run would go on with an
    older copy or the defaults. Neither creates a folder or looks up a value in the environment.
    """

    def __init__(self, home: Path) -> None:
        self._home = home

    @cached_property
    def own(self) -> dict[str, Any]:
        from hermes_cli.config import _read_raw_config_impl
        from hermes_constants import reset_hermes_home_override, set_hermes_home_override

        token = set_hermes_home_override(str(self._home))
        try:
            return _read_raw_config_impl(want_deepcopy=True, strict=True)
        finally:
            reset_hermes_home_override(token)

    @cached_property
    def in_force(self) -> dict[str, Any]:
        """The role's settings under the administrator's, which win."""
        from hermes_cli.config import _deep_merge
        from hermes_cli.managed_scope import load_managed_config

        return _deep_merge(self.own, load_managed_config(strict=True))

    @property
    def design(self) -> dict[str, Any]:
        """The section of the design tools, which read it from the role's own file alone."""
        section = self.own.get("design_browser")
        return section if isinstance(section, dict) else {}


def start_report(role: str, home: Path) -> dict[str, str]:
    """The ``start`` block of the role ``role``, whose home is ``home``."""
    needs = _WORK_NEEDS.get(role, UNKNOWN)
    settings = _Settings(home)
    return {
        "needs_folder": needs,
        "needs_machine": needs,
        "machine": _can_use(_machine_ruled_out, role, settings),
        "viewer": _can_use(_viewer_ruled_out, role, settings),
        "browser": _can_use(_browser_ruled_out, role, settings),
        "pdf": UNKNOWN,  # No working writer is proven.
    }


def _can_use(ruled_out: Callable[[str, _Settings], bool], role: str, settings: _Settings) -> str:
    """``no`` when a rule or a setting rules the use out. Everything else stays unknown: a card, a
    review, a preview or a live service would still decide, and an unreadable file proves nothing."""
    try:
        return NO if ruled_out(role, settings) else UNKNOWN
    except Exception as exc:  # The text of the error can hold a path or a line of the file.
        logger.warning("start report: a check of %s failed (%s)", role, type(exc).__name__)
        return UNKNOWN


def _machine_ruled_out(role: str, settings: _Settings) -> bool:
    """The role, the tool that requests a machine and the approved image. The card decides the
    rest: only one with its own worktree gets a machine, and a designer's may list no files."""
    from hermes_cli.config import cfg_get
    from hermes_constants import get_default_hermes_root
    from plugins.dashboard_auth.raphael_workspace import sandbox_dispatch

    if role not in sandbox_dispatch.SANDBOX_PROFILES:
        return True
    plugins_off = _plain((settings.in_force.get("plugins") or {}).get("disabled"))
    if isinstance(plugins_off, list) and not _MACHINE_PLUGIN.isdisjoint(plugins_off):
        return True
    if not _has_tool_set(settings.in_force, sandbox_dispatch.TOOLSET, on_by_default=True):
        return True

    # As ``_load_host_config`` finds it: one image for the host, and a role's own section only
    # where the host has none. ``_resolve_connection`` goes on to read the key of the service.
    missing = object()
    host = _Settings(get_default_hermes_root()).in_force
    section = cfg_get(host, "raphael", "sandbox", default=missing)
    if section is missing:
        section = cfg_get(settings.in_force, "raphael", "sandbox")
    image = _plain(section.get("image")) if isinstance(section, dict) else None
    return sandbox_dispatch._IMAGE_DIGEST_RE.fullmatch(str(image or "").strip()) is None


def _viewer_ruled_out(role: str, settings: _Settings) -> bool:
    from tools import design_access

    if role not in design_access.DESIGN_ROLES or not _has_tool_set(settings.in_force, _DESIGN_TOOLS):
        return True
    boards = settings.design.get("boards")
    if not isinstance(boards, list) or not any(map(_names_a_board, boards)):
        return True
    # The coding worker sees only the preview of its own build. A sample card shows whether the
    # settings hold the one address that such a preview can be below.
    return role == design_access.BUILDER and not design_access._builder_host(
        settings.design, "t", "t", None)


def _browser_ruled_out(role: str, settings: _Settings) -> bool:
    """The viewer's rules, and an address for the browser and a page that it may open."""
    from tools.design_url_policy import _allowed_hosts

    if _viewer_ruled_out(role, settings):
        return True
    address = settings.design.get("cdp_url")
    return (
        not isinstance(address, str) or not address.strip()
        or not _allowed_hosts(settings.design.get("allowed_hosts"))
    )


def _has_tool_set(settings: dict[str, Any], tool_set: str, *, on_by_default: bool = False) -> bool:
    """Whether a run gets ``tool_set``, one that the platform's default set does not include. A
    section of another type raises, as it does for a run."""
    from agent.skill_utils import parse_config_string_list

    def entry(section: str, key: str) -> Any:
        return _plain((settings.get(section) or {}).get(key))

    listed = entry("platform_toolsets", "cli")
    given = {str(name) for name in listed} if isinstance(listed, list) else set()
    # The tool set of a plugin is on until the role's tools were saved with it once.
    known = set(entry("known_plugin_toolsets", "cli") or [])
    if on_by_default and tool_set not in known:
        given.add(tool_set)
    # A denial works twice: on the names of the list, and on the tools that are left.
    denied = parse_config_string_list(entry("agent", "disabled_toolsets"))
    given.difference_update(name.strip() for name in denied)
    names = {tool_set, "all", "*"}
    return not names.isdisjoint(given) and names.isdisjoint(denied)


def _names_a_board(entry: Any) -> bool:
    from hermes_cli.kanban_db import _normalize_board_slug

    try:
        return isinstance(entry, str) and bool(_normalize_board_slug(entry))
    except ValueError:
        return False


def _plain(value: Any) -> Any:
    """``value``, unless it refers to the environment. Sign-in data is kept there, so the report
    does not look the value up, and a setting that it cannot see rules nothing out."""
    from hermes_cli.config import _ENV_REF_RE

    if _ENV_REF_RE.search(str(value)):
        raise ValueError("a setting refers to the environment")
    return value
