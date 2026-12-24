"""A role save must never wait for the plugin load while it holds the settings lock.

The plugin load holds its manager's ``_discovery_lock`` and reads the settings, which needs
``hermes_cli.config._CONFIG_LOCK``. A role save holds ``_CONFIG_LOCK`` while it pins the role's waiting cards and tells
the plugins about each of them. When the plugins were not loaded yet, that notice started or awaited the load: the two
threads then waited for each other for good.

The order is forced with events, never with sleeps. Every wait is bounded, a frozen scenario is ended at its limit and
fails with both stacks, and no helper thread outlives a test.
"""

from __future__ import annotations

import sys
import threading
import time
import traceback
from types import SimpleNamespace

import pytest
import yaml

from hermes_cli import config as hermes_config
from hermes_cli import kanban_db, owner_workspace as ow, plugins
from hermes_cli.profiles import get_profile_dir
from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from plugins.dashboard_auth.raphael_workspace import model_policy

_SCENARIO_LIMIT = 30.0  # a scenario that takes longer counts as frozen
_UNWIND_LIMIT = 10.0  # time the threads of an aborted scenario get to finish
_LOADER, _SAVER = "plugin-load", "role-save"

# A save of several roles writes them sorted by name. ``_ROLE``, whose plugins the other thread loads, comes last: the
# save must keep its mark (``_ROUTE_LOCKS_HELD``) from the first role to the last.
_OTHER_ROLE, _ROLE = "raphael-planner", "raphael-verifier"
_OLD_PROVIDER, _NEW_PROVIDER = "openai-codex", "anthropic"
_OTHER_SETTINGS = {"plugins": {"enabled": ["listener"]}, "timezone": "Europe/Vienna"}
_PLUGIN = """
heard = []

def register(ctx):
    ctx.register_hook("on_kanban_task_updated", lambda **kw: heard.append((kw["task_id"], tuple(kw["changed_fields"]))))
"""


class _Aborted(BaseException):
    """Ends a save that waits for the plugin lock. Not an ``Exception``: the card notice would swallow it."""


class _PluginLock:
    """The manager's real lock. The load stops when it has the lock, before it marks the plugins as loaded, until the
    save asks for the lock or has ended. A blocked wait goes in short steps, so it can be aborted."""

    def __init__(self, inner) -> None:
        self._inner = inner
        self.load_has_it, self.load_may_go_on, self.aborted = threading.Event(), threading.Event(), threading.Event()

    def __enter__(self) -> None:
        name = threading.current_thread().name
        if name == _SAVER:
            self.load_may_go_on.set()
        while not self._inner.acquire(timeout=0.05):
            if self.aborted.is_set():
                raise _Aborted
        if name == _LOADER:
            self.load_has_it.set()
            self.load_may_go_on.wait(_SCENARIO_LIMIT + _UNWIND_LIMIT)

    def __exit__(self, *exc_info) -> None:
        self._inner.release()


@pytest.fixture(autouse=True)
def _own_settings_lock(monkeypatch):
    """A lock that a faulty version never gives back fails its own test and cannot freeze the next one."""
    monkeypatch.setattr(hermes_config, "_CONFIG_LOCK", threading.RLock())


@pytest.fixture
def cards(monkeypatch):
    """Two governed roles with one waiting owner card each. ``_ROLE`` is active and has a plugin that is not loaded."""
    kanban_db.init_db()
    cards = {}
    for role in (_OTHER_ROLE, _ROLE):
        home = get_profile_dir(role)
        home.mkdir(parents=True)
        settings = {**_route(role, _OLD_PROVIDER), **_OTHER_SETTINGS}
        (home / "config.yaml").write_text(yaml.safe_dump(settings), encoding="utf-8")
        model_policy.enroll_profile(role)
        with kanban_db.connect(board=kanban_db.DEFAULT_BOARD) as conn:
            cards[role] = kanban_db.create_task(conn, title="owner work", assignee=role, execution_tier="routine")
    monkeypatch.setattr(ow, "_owner_receipt_task_ids", lambda: {kanban_db.DEFAULT_BOARD: set(cards.values())})
    folder = get_profile_dir(_ROLE) / "plugins" / "listener"
    folder.mkdir(parents=True)
    (folder / "plugin.yaml").write_text("name: listener\nversion: 1.0.0\ndescription: test\n", encoding="utf-8")
    (folder / "__init__.py").write_text(_PLUGIN, encoding="utf-8")
    token = set_hermes_home_override(str(get_profile_dir(_ROLE)))
    try:
        assert plugins.get_plugin_manager()._discovered is False
        yield cards
    finally:
        reset_hermes_home_override(token)


def _route(role: str, provider: str) -> dict:
    """The route the model policy admits for this role and provider."""
    admitted = model_policy.assignment_for(role, provider)
    return {
        "model": {"provider": admitted.provider, "default": admitted.model},
        "agent": {"reasoning_effort": admitted.reasoning_effort},
        "fallback_providers": [],
    }


def _save(role: str, _payload=None) -> str:
    """The ordinary save of one role, in the form that a save of several roles calls for each of them."""
    route = _route(role, _NEW_PROVIDER)
    token = set_hermes_home_override(str(get_profile_dir(role)))
    try:
        config = hermes_config.load_config()
        config["model"] = route["model"]
        config["agent"]["reasoning_effort"] = route["agent"]["reasoning_effort"]
        hermes_config.save_config(config)
    finally:
        reset_hermes_home_override(token)
    return "saved"


def _save_several(*roles: str) -> None:
    hermes_config.apply_profile_route_batch([(role, None) for role in roles], apply_one=_save)


def _assert_saved_and_pinned(role: str, card: str) -> None:
    written = yaml.safe_load((get_profile_dir(role) / "config.yaml").read_text(encoding="utf-8"))
    expected = {**_route(role, _NEW_PROVIDER), **_OTHER_SETTINGS}
    assert {key: written.get(key) for key in expected} == expected
    with kanban_db.connect(board=kanban_db.DEFAULT_BOARD) as conn:
        pinned = kanban_db.get_task(conn, card)
    old = model_policy.assignment_for(role, _OLD_PROVIDER)
    assert (pinned.provider_override, pinned.model_override) == (old.provider, old.model)
    assert pinned.reasoning_effort == old.reasoning_effort
    assert pinned.model_policy_lock


def _heard(manager) -> list:
    return manager._plugins["listener"].module.heard


def _stacks(*threads: threading.Thread) -> str:
    frames = sys._current_frames()
    return "\n".join(
        f"thread {t.name}:\n" + "".join(traceback.format_stack(frames[t.ident])) for t in threads if t.ident in frames
    )


@pytest.mark.parametrize(
    ("save", "roles"),
    [(_save, [_ROLE]), (_save_several, [_OTHER_ROLE, _ROLE])],
    ids=["one-role", "several-roles"],
)
def test_plugin_load_and_role_save_finish_together(cards, monkeypatch, save, roles):
    """The load has the plugin lock and goes on to the settings only when the save, which then holds the settings lock,
    asks for the plugin lock (old code: both wait for good) or has finished (new code)."""
    manager = plugins.get_plugin_manager()
    lock = _PluginLock(manager._discovery_lock)
    monkeypatch.setattr(manager, "_discovery_lock", lock)
    outcomes: dict[str, BaseException | None] = {}

    def run(body, *args) -> None:
        name = threading.current_thread().name
        try:
            body(*args)
            outcomes[name] = None
        except BaseException as exc:
            outcomes[name] = exc
        finally:
            if name == _SAVER:
                lock.load_may_go_on.set()

    loader = threading.Thread(target=run, args=(manager.discover_and_load,), name=_LOADER, daemon=True)
    saver = threading.Thread(target=run, args=(save, *roles), name=_SAVER, daemon=True)
    loader.start()
    try:
        assert lock.load_has_it.wait(_SCENARIO_LIMIT), "the plugin load never took its lock"
        assert manager._discovered is False
        saver.start()
        deadline = time.monotonic() + _SCENARIO_LIMIT
        for thread in (saver, loader):
            thread.join(max(0.0, deadline - time.monotonic()))
        frozen = _stacks(saver, loader) if saver.is_alive() or loader.is_alive() else ""
    finally:
        lock.aborted.set()
        lock.load_may_go_on.set()
        for thread in (saver, loader):
            if thread.ident is not None:
                thread.join(_UNWIND_LIMIT)
    assert not [t.name for t in (saver, loader) if t.is_alive()], "a helper thread outlived the unwinding"
    assert not frozen, f"the plugin load and the role save wait for each other (ended with {outcomes}):\n{frozen}"
    assert outcomes == {_LOADER: None, _SAVER: None}

    for role in roles:
        _assert_saved_and_pinned(role, cards[role])
    assert manager._plugins["listener"].enabled and manager.has_hook("on_kanban_task_updated")


def test_a_role_save_does_not_load_plugins_and_a_later_load_is_complete(cards, monkeypatch):
    manager, card, awaited = plugins.get_plugin_manager(), cards[_ROLE], []
    # A background load that is still running, for example the one of another profile.
    running = SimpleNamespace(is_alive=lambda: True, join=lambda timeout: awaited.append(timeout))
    monkeypatch.setattr(plugins, "_background_discovery_thread", running)
    _save(_ROLE)
    _assert_saved_and_pinned(_ROLE, card)
    assert manager._discovered is False
    assert awaited == []
    # Outside a role save the first notice still awaits and loads the plugins, and it reaches them.
    with kanban_db.connect(board=kanban_db.DEFAULT_BOARD) as conn:
        kanban_db.notify_task_updated(conn, card, ["title"])
    assert awaited and manager._plugins["listener"].enabled
    assert _heard(manager) == [(card, ("title",))]


def test_loaded_plugins_still_hear_about_the_cards_a_role_save_pins(cards):
    plugins.discover_plugins()
    _save(_ROLE)
    _assert_saved_and_pinned(_ROLE, cards[_ROLE])
    heard = _heard(plugins.get_plugin_manager())
    assert heard == [(cards[_ROLE], ("model_override", "provider_override", "reasoning_effort"))]
