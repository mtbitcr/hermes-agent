"""The strict option of the native configuration loader and saver.

``load_config(strict=True)`` and ``save_config(..., strict=True)`` read the
user's own file and raise ``StrictConfigReadError`` for a read or parse error
instead of serving the last good copy or the defaults. A caller without the
option gets the released result and the released cache behaviour. The model
update's write uses the option; here it is compared with the released write
for each configuration input of the plan (I1 to I16), cold and warm.
"""

from __future__ import annotations

import asyncio
import contextlib
import copy
import errno
import io
import json
import os
import pathlib
import shutil
import sys
import time

import pytest
import yaml
from aiohttp.test_utils import TestClient, TestServer

from hermes_cli import config as hermes_config
from hermes_cli import managed_scope
from hermes_cli import owner_workspace as ow
from hermes_cli.config import get_config_path
from hermes_cli.profiles import get_profile_dir
from hermes_constants import (
    get_default_hermes_root,
    reset_hermes_home_override,
    set_hermes_home_override,
)
from tests.gateway.test_api_server_owner_model_updates import (  # noqa: F401  (fixtures)
    _CACHES,
    _CURRENT,
    _DONE,
    _EIO,
    _NEWER,
    _REFERENCES,
    _REFERRING,
    _ROUTES,
    _SUBJECT,
    _app,
    _clear,
    _code,
    _config_bytes,
    _decision,
    _event_kinds,
    _events,
    _failing_open,
    _project,
    _record_bytes,
    _refer_to_the_environment,
    _released_write,
    _revision,
    _stored_record,
    _suggestion,
    _update,
    _update_with,
    live_models,
    owner,
    roles,
)
from tests.hermes_cli.test_web_router_build_sign_in import dash  # noqa: F401  (fixture)
from tests.hermes_cli.test_web_router_model_updates import home  # noqa: F401  (fixture)

_DROP = object()
_ENVIRONMENT = {
    "REVIEW_MODEL_PROVIDER": "anthropic",
    "REVIEW_MODEL_EFFORT": "high",
    "REVIEW_AUX_KEY": "aux-placeholder",
}
_BASE = {
    "_config_version": hermes_config.DEFAULT_CONFIG["_config_version"],
    "model": {"provider": "anthropic", "default": "claude-sonnet-5-5"},
    "agent": {"reasoning_effort": "high"},
    "fallback_providers": [],
}
# The plan's configuration inputs: dotted changes over a role's file.
INPUTS = {
    "I01-plain": {},
    "I02-provider-reference": {"model.provider": "${REVIEW_MODEL_PROVIDER}"},
    "I03-effort-reference": {"agent.reasoning_effort": "${REVIEW_MODEL_EFFORT}"},
    "I04-auxiliary-key-reference": {"auxiliary": {"vision": {"api_key": "${REVIEW_AUX_KEY}"}}},
    "I05-root-max-turns": {"max_turns": 17},
    "I06-root-max-turns-nested-null": {"max_turns": 17, "agent.max_turns": None},
    "I07-root-and-nested-max-turns": {"max_turns": 17, "agent.max_turns": 30},
    "I08-null-section": {"terminal": None},
    "I09-root-provider-string-model": {"provider": "anthropic", "model": "claude-sonnet-5-5"},
    "I10-display": {"display": {"compact": False}},
    "I11-security-and-fallback-model": {
        "security": {"redact_secrets": False},
        "fallback_model": {"provider": "anthropic", "model": "claude-opus-5-5"},
    },
    "I12-context-length": {"model.context_length": 200000},
    "I13-no-model": {"model": _DROP},
    "I14-empty-file": None,
    "I15-no-config-version": {"_config_version": _DROP},
    "I16-managed-scope": {},
}


@pytest.fixture(autouse=True)
def _fresh_caches():
    _clear()
    managed_scope.invalidate_managed_cache()
    yield
    _clear()
    managed_scope.invalidate_managed_cache()


def _input_text(given: str, base: dict) -> str:
    changes = INPUTS[given]
    if changes is None:
        return ""
    config = copy.deepcopy(base)
    for dotted, value in changes.items():
        *parents, leaf = dotted.split(".")
        node = config
        for key in parents:
            node = node.setdefault(key, {})
        if value is _DROP:
            node.pop(leaf, None)
        else:
            node[leaf] = copy.deepcopy(value)
    return yaml.safe_dump(config, sort_keys=False)


def _given(monkeypatch, tmp_path, given: str) -> None:
    """The environment of the input: its references, and for I16 a managed file."""
    for variable, value in _ENVIRONMENT.items():
        monkeypatch.setenv(variable, value)
    if given == "I16-managed-scope":
        managed = tmp_path / "managed"
        managed.mkdir()
        (managed / "config.yaml").write_text(yaml.safe_dump({"display": {"compact": True}}), encoding="utf-8")
        monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
        managed_scope.invalidate_managed_cache()


def _written(text: str) -> pathlib.Path:
    """The user's file of the test's home, with ``text``."""
    path = get_config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


# T1: each read or parse error of the user's file raises; a missing file loads the defaults.
@pytest.mark.parametrize("fault", ["parse error", "string root", "open error", "stat error"])
def test_a_strict_load_raises_for_a_file_it_cannot_read_or_parse(monkeypatch, fault):
    texts = {"parse error": "model: [unclosed\n", "string root": "just some text\n"}
    path = _written(texts.get(fault, yaml.safe_dump(_BASE)))
    if fault == "open error":
        _failing_open(monkeypatch, "_load_config_impl", path)
    elif fault == "stat error":
        real_stat = pathlib.Path.stat

        def stat(self, *args, **kwargs):
            if os.fspath(self) == os.fspath(path) and sys._getframe(1).f_code.co_name == "_load_config_cache_sig":
                raise OSError(errno.EIO, _EIO)
            return real_stat(self, *args, **kwargs)

        monkeypatch.setattr(pathlib.Path, "stat", stat)

    with pytest.raises(hermes_config.StrictConfigReadError):
        hermes_config.load_config(strict=True)


def test_a_strict_load_of_a_missing_file_is_the_load_of_the_defaults():
    path = get_config_path()
    if path.exists():
        path.unlink()
    strict = hermes_config.load_config(strict=True)
    _clear()
    assert strict == hermes_config.load_config()


# T2: a strict load that fails leaves the no-flag load its last good copy and its cache.
def test_a_failed_strict_load_leaves_the_last_good_copy_to_the_load_without_the_option():
    path = _written(yaml.safe_dump(_BASE))
    good = hermes_config.load_config()
    entry = hermes_config._LOAD_CONFIG_CACHE[str(path)]
    path.write_text("model: [unclosed\n", encoding="utf-8")

    with pytest.raises(hermes_config.StrictConfigReadError):
        hermes_config.load_config(strict=True)

    assert hermes_config._LOAD_CONFIG_CACHE[str(path)] is entry
    assert hermes_config._LAST_EXPANDED_CONFIG_BY_PATH[str(path)] == good
    assert hermes_config.load_config() == good
    _user_sig, cache_sig = hermes_config._load_config_cache_sig(path)
    assert hermes_config._LOAD_CONFIG_CACHE[str(path)][:4] == cache_sig


# T3: with no last good copy, a failed strict load caches nothing.
def test_a_failed_strict_load_without_a_last_good_copy_caches_nothing():
    path = _written("model: [unclosed\n")

    with pytest.raises(hermes_config.StrictConfigReadError):
        hermes_config.load_config(strict=True)

    assert str(path) not in hermes_config._LOAD_CONFIG_CACHE
    assert str(path) not in hermes_config._LAST_EXPANDED_CONFIG_BY_PATH
    served = hermes_config.load_config()
    path.unlink()
    _clear()
    assert served == hermes_config.load_config()


# T4: a strict load reads the file, not the cached copy; it then caches what it read.
def test_a_strict_load_skips_the_cached_copy():
    path = _written(yaml.safe_dump(_BASE))
    hermes_config.load_config()
    entry = hermes_config._LOAD_CONFIG_CACHE[str(path)]
    sentinel = {"sentinel": True}
    hermes_config._LOAD_CONFIG_CACHE[str(path)] = (*entry[:4], sentinel, *entry[5:])
    assert hermes_config.load_config_readonly() is sentinel

    strict = hermes_config.load_config(strict=True)

    assert strict != sentinel and strict["model"]["default"] == "claude-sonnet-5-5"
    assert hermes_config.load_config_readonly() == strict


# Finding 2 of the second review (facts points 8 and 20 c): the role selection's
# authority reread (the private ``_UNCACHED_LOAD``) reads the file itself, sees
# a change the cached copy does not hold, and, read or failed, leaves the
# ordinary copies as they were: no last good copy dropped, no fallback kept.
def test_the_authority_reread_reads_the_file_itself_and_leaves_the_ordinary_copies(monkeypatch):
    path = _written(yaml.safe_dump(_BASE))
    hermes_config.load_config()
    entry = hermes_config._LOAD_CONFIG_CACHE[str(path)]
    sentinel = {"sentinel": True}
    hermes_config._LOAD_CONFIG_CACHE[str(path)] = cached = (*entry[:4], sentinel, *entry[5:])
    last_good = hermes_config._LAST_EXPANDED_CONFIG_BY_PATH[str(path)]

    token = hermes_config._UNCACHED_LOAD.set(True)
    try:
        fresh = hermes_config.load_config_readonly()
        _failing_open(monkeypatch, "_load_config_impl", path)
        failed = hermes_config.load_config_readonly()
    finally:
        hermes_config._UNCACHED_LOAD.reset(token)

    assert fresh is not sentinel and fresh["model"]["default"] == "claude-sonnet-5-5"
    assert not failed["model"]  # The defaults' empty route: the reader refuses the role.
    assert hermes_config._LOAD_CONFIG_CACHE[str(path)] is cached
    assert hermes_config._LAST_EXPANDED_CONFIG_BY_PATH[str(path)] is last_good
    assert hermes_config.load_config_readonly() is sentinel


# T5: the saver's own re-read of the file raises with the option and saves nothing.
@pytest.mark.parametrize("fault", ["open error", "parse error"])
@pytest.mark.parametrize("strict", [True, False], ids=["strict", "no-flag"])
def test_a_strict_save_saves_nothing_when_its_re_read_fails(monkeypatch, fault, strict):
    path = _written(yaml.safe_dump(_BASE))
    config = hermes_config.load_config()
    config["display"] = {"compact": True}
    before = path.read_bytes()
    _clear()
    if fault == "open error":
        _failing_open(monkeypatch, "_read_raw_config_impl", path)
    else:
        real_load = hermes_config.fast_safe_load

        def load(stream, *args, **kwargs):
            if sys._getframe(1).f_code.co_name == "_read_raw_config_impl":
                raise yaml.YAMLError("synthetic parse error")
            return real_load(stream, *args, **kwargs)

        monkeypatch.setattr(hermes_config, "fast_safe_load", load)

    if strict:
        with pytest.raises(hermes_config.StrictConfigReadError):
            hermes_config.save_config(config, strict=True)
        assert path.read_bytes() == before
    else:
        hermes_config.save_config(config)
        assert yaml.safe_load(path.read_bytes())["display"] == {"compact": True}


# T6: a file the saver's readability check refuses raises the strict error, a RuntimeError.
@pytest.mark.parametrize("strict", [True, False], ids=["strict", "no-flag"])
def test_a_strict_save_of_an_unreadable_file_raises_and_saves_nothing(strict):
    path = _written("model: [unclosed\n")
    before = path.read_bytes()
    config = copy.deepcopy(_BASE)

    with pytest.raises(RuntimeError) as raised:
        hermes_config.save_config(config, strict=strict)

    assert isinstance(raised.value, hermes_config.StrictConfigReadError) is strict
    assert path.read_bytes() == before


# T7: with no fault a strict load is the load without the option, for each input.
@pytest.mark.parametrize("given", sorted(INPUTS))
def test_a_strict_load_is_the_load_without_the_option(monkeypatch, tmp_path, given):
    _given(monkeypatch, tmp_path, given)
    _written(_input_text(given, _BASE))

    strict = hermes_config.load_config(strict=True)
    _clear()
    assert strict == hermes_config.load_config()


# The inputs the governed route policy refuses for the role, by the refusal
# both writers must give.
_REFUSED = {
    given: ("ValueError", "unadmitted Raphael model assignment")
    for given in ("I11-security-and-fallback-model", "I13-no-model", "I14-empty-file")
}


@pytest.fixture
def approved(owner, roles) -> None:
    """The approved update record, made as the served Update makes it before its route batch."""
    from hermes_cli import owner_model_updates as updates
    from plugins.dashboard_auth.raphael_workspace import model_policy

    update = updates.parse_subject(updates._KIND, _SUBJECT)
    native_id = _suggestion(_project(owner))
    model_policy.apply_model_update_record({
        "provider": update.provider,
        "from_model": update.from_model,
        "to_model": update.to_model,
        "decision_ref": ow._owner_decision_ref(owner, authority="recommendation", native_id=native_id),
        "approved_at": int(time.time()),
        "state": "active",
    })


# A1: the write of the model update saves the bytes and gives the answer the
# released write gives, for each input, cold and with the loader's cache warm.
@pytest.mark.parametrize("warm", [False, True], ids=["cold", "warm"])
@pytest.mark.parametrize("given", sorted(INPUTS))
def test_the_write_saves_the_file_and_gives_the_answer_of_the_released_write(
    approved, monkeypatch, tmp_path, given, warm
):
    from hermes_cli import owner_model_updates as updates

    _given(monkeypatch, tmp_path, given)
    home = get_profile_dir(_REFERRING)
    path = home / "config.yaml"
    text = _input_text(given, yaml.safe_load(path.read_bytes()))
    calls = []

    def written(write, spied=False):
        path.write_text(text, encoding="utf-8")
        _clear()
        expected = _revision(_REFERRING)
        _clear()
        if warm:
            token = set_hermes_home_override(str(home))
            try:
                hermes_config.load_config()
            finally:
                reset_hermes_home_override(token)
        writes = []
        with pytest.MonkeyPatch.context() as patch:
            real_write = hermes_config.atomic_yaml_write

            def observed(target, *args, **kwargs):
                writes.append(os.fspath(target))
                return real_write(target, *args, **kwargs)

            patch.setattr(hermes_config, "atomic_yaml_write", observed)
            if spied:
                for name in ("load_config", "save_config"):
                    real = getattr(hermes_config, name)

                    def spy(*args, _name=name, _real=real, **kwargs):
                        calls.append((_name, kwargs.get("strict", False)))
                        return _real(*args, **kwargs)

                    patch.setattr(hermes_config, name, spy)
            try:
                answer = write(_NEWER, _REFERRING, expected)
            except Exception as exc:  # The answer of a refused write is its error.
                answer = (type(exc).__name__, str(exc))
        saved = path.read_bytes()
        if given in _REFUSED:  # Refused by name, and nothing saved: never an equal write.
            assert (answer, writes, saved) == (_REFUSED[given], [], text.encode())
        else:  # A successful revision, the saved file's, after a real write of the new model.
            assert (answer, writes) == (_revision(_REFERRING), [os.fspath(path)]) and answer != expected
            assert saved != text.encode() and yaml.safe_load(saved)["model"]["default"] == _NEWER
        return answer, saved

    released = written(_released_write)
    strict = written(updates._write_model, spied=True)

    assert strict == released
    assert calls == [("load_config", True), ("save_config", True)]


# The fault sweep of the Update by call count (facts point 16), as the undo
# has, on roles that name their provider and effort by reference.


async def _released_update(saved) -> dict[str, bytes]:
    """Each role's file after one Update by the released write, with no fault; then ``saved`` again."""
    from hermes_cli import owner_model_updates as updates
    from tests.hermes_cli.test_web_router_model_updates import _restore_home

    status, body, _offered = await _update_with(
        lambda patch: patch.setattr(updates, "_write_model", _released_write)
    )
    assert status == 200, body
    released = _config_bytes()
    _restore_home(saved)
    hermes_config._RAW_CONFIG_CACHE.clear()
    return released


@contextlib.contextmanager
def _saver_rereads(calls):
    """The counted calls of the native saver's own re-read of a file, by the file's path."""
    rereads: dict[str, list[int]] = {}
    saving: list[bool] = []
    real_save, real_reread = hermes_config.save_config, hermes_config._read_raw_config_impl

    def save(*args, **kwargs):
        saving.append(True)
        try:
            return real_save(*args, **kwargs)
        finally:
            saving.pop()

    def reread(*args, **kwargs):
        first = len(calls.calls) + 1
        try:
            return real_reread(*args, **kwargs)
        finally:
            if saving:
                for call in range(first, len(calls.calls) + 1):
                    rereads.setdefault(calls.paths[call - 1], []).append(call)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(hermes_config, "save_config", save)
        patch.setattr(hermes_config, "_read_raw_config_impl", reread)
        yield rereads


def _referring_path(calls) -> str:
    """The referring role's file as the counter names it."""
    return os.path.relpath(os.fspath(get_profile_dir(_REFERRING) / "config.yaml"), calls.root)


@contextlib.contextmanager
def _counted_update(fault=0):
    """The undo's counter on one Update, with the loader and the authority reader as calls.

    With ``boards`` the counter counts the board's own tracked connections, so
    the decision commit and the receipt commit are counted calls. ``windows``
    gives the calls of the Update, of its role read, of its read of the
    account's model list, of its record and route batch and of its receipt.
    """
    from hermes_cli import owner_model_updates as updates
    from plugins.dashboard_auth.raphael_workspace import model_policy
    from tests.hermes_cli.test_web_router_model_updates import _Calls

    windows: dict[str, tuple[int, int]] = {}
    with _Calls(fault, boards=True) as calls, pytest.MonkeyPatch.context() as patch:

        def counted(kind, real, target):
            def call(*args, **kwargs):
                return calls.call(kind, target(*args, **kwargs), False, lambda: real(*args, **kwargs))
            return call

        def windowed(name, real):
            def call(*args, **kwargs):
                first = len(calls.calls) + 1
                try:
                    return real(*args, **kwargs)
                finally:
                    windows.setdefault(name, (first, len(calls.calls)))
            return call

        patch.setattr(hermes_config, "load_config", counted(
            "loader", hermes_config.load_config, lambda *args, **kwargs: get_config_path(),
        ))
        patch.setattr(model_policy, "configured_assignment_for", counted(
            "authority", model_policy.configured_assignment_for,
            lambda profile, *args, **kwargs: get_profile_dir(profile) / "config.yaml",
        ))
        for name in ("apply_model_update", "roles_on", "model_available", "_apply_routes", "_append_receipt"):
            patch.setattr(updates, name, windowed(name, getattr(updates, name)))
        yield calls, windows


# Owner decision 1 of review round one: a fault after the route batch
# committed, at the receipt. Each role of the set runs the new model, the
# record holds the update, the decision is accepted and no applied event
# exists. A released gap, not repaired by this card.
_MISSING_RECEIPT = "applied with a missing receipt"
_MISSING_RECEIPT_ANSWER = (500, "owner_workspace_unavailable")


def _record_entries(raw: bytes | None) -> list[tuple]:
    found = []

    def walk(node):
        if isinstance(node, dict):
            if "to_model" in node:
                found.append((node.get("from_model"), node.get("to_model"), node.get("state")))
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(json.loads(raw) if raw else None)
    return found


def _update_state(project, suggestion_id, before, released) -> str:
    """The whole state the stores hold after one Update, or what is not whole in them."""
    configs, record, pending, kinds = before
    saved, now = _config_bytes(), _record_bytes()
    applied = _events(project, suggestion_id, "model_update_applied")
    not_applied = _events(project, suggestion_id, "model_update_not_applied")
    decision = _decision(project, suggestion_id)
    if saved == configs and now == record:
        if decision == pending and _event_kinds(project, suggestion_id) == kinds:
            return "waiting"
        if decision["decision"] == "accepted" and not applied and len(not_applied) == 1:
            return "not applied"
    moved = saved == released and _record_entries(now) == [(_CURRENT, _NEWER, "active")]
    if moved and decision["decision"] == "accepted" and not not_applied:
        if len(applied) == 1 and sorted(applied[0].get("roles") or []) == sorted(
            role for role in _ROUTES if released[role] != configs[role]
        ):
            return "applied"
        if not applied:
            return _MISSING_RECEIPT
    return f"not whole: files {saved == configs}/{saved == released}, record {_record_entries(now)}, " \
        f"decision {decision['decision']}, events {len(applied)}/{len(not_applied)}"


def _answer_names(state: str, answer: tuple, call: int, windows: dict, committed=()) -> bool:
    def inside(name):
        first, last = windows.get(name, (0, -1))
        return first <= call <= last

    if state == _MISSING_RECEIPT:
        return call in committed and answer == _MISSING_RECEIPT_ANSWER
    if state == "applied":
        return answer == (200, _DONE)
    if state == "not applied":
        return answer == (409, "model_update_not_applied")
    if state == "waiting":
        if not inside("apply_model_update"):
            return answer[0] >= 400  # The route's own reads before the Update: a refusal, nothing changed.
        if inside("roles_on"):
            return answer == (503, "owner_workspace_unavailable")
        if inside("model_available"):
            return answer in {(409, "model_update_unavailable"), (503, "owner_workspace_unavailable")}
        return answer in {(503, "owner_workspace_unavailable"), (500, "owner_workspace_unavailable")}
    return False


async def _swept_update(owner, monkeypatch, tmp_path):
    """The home with both references, saved; the released files; one counted Update per call."""
    from tests.hermes_cli.test_web_router_model_updates import _restore_home

    for field in sorted(_REFERENCES):
        _refer_to_the_environment(monkeypatch, _REFERRING, field)
    project = _project(owner)
    suggestion_id = _suggestion(project)
    ref = ow._owner_decision_ref(owner, authority="recommendation", native_id=suggestion_id)
    saved = tmp_path / "saved-home"
    shutil.copytree(get_default_hermes_root(), saved, symlinks=True)
    released = await _released_update(saved)
    before = (_config_bytes(), _record_bytes(), _decision(project, suggestion_id),
              _event_kinds(project, suggestion_id))

    async def update(client, fault=0):
        with _counted_update(fault) as (calls, windows), _saver_rereads(calls) as rereads:
            resp = await _update(client, ref)
            body = await resp.json()
        answer = (resp.status, _code(body) or (body.get("data") or {}).get("message"))
        state = _update_state(project, suggestion_id, before, released)
        _restore_home(saved)
        hermes_config._RAW_CONFIG_CACHE.clear()
        return answer, state, calls, windows, rereads

    return update


@pytest.mark.asyncio
async def test_the_decision_commit_and_the_receipt_commit_advance_the_count(
    owner, roles, live_models, monkeypatch, tmp_path
):
    """Review finding of round one: the board's own tracked connections are counted calls."""
    update = await _swept_update(owner, monkeypatch, tmp_path)
    async with TestClient(TestServer(_app())) as client:
        answer, state, calls, windows, _rereads = await update(client)

    assert (answer, state) == ((200, _DONE), "applied")
    commits = [k for k, (kind, _w) in enumerate(calls.calls, 1) if kind == "commit"]
    batch, receipt = windows["_apply_routes"], windows["_append_receipt"]
    assert any(k < batch[0] for k in commits), commits  # the decision's commit
    assert any(receipt[0] <= k <= receipt[1] for k in commits), (commits, receipt)


@pytest.mark.asyncio
async def test_an_error_at_each_counted_call_of_the_update_ends_in_one_whole_state_its_answer_names(
    owner, roles, live_models, monkeypatch, tmp_path
):
    update = await _swept_update(owner, monkeypatch, tmp_path)
    async with TestClient(TestServer(_app())) as client:
        await update(client)  # The first run fills the process's memos; the faulted runs follow a run.
        clean = await update(client)
        again = await update(client)
        answer, state, calls, windows, rereads = clean
        assert (answer, state) == ((200, _DONE), "applied")
        assert [kind for kind, _w in again[2].calls] == [kind for kind, _w in calls.calls]
        total = len(calls.calls)
        committed = range(windows["_apply_routes"][1] + 1, total + 1)
        referring_rereads = rereads.get(_referring_path(calls), [])
        assert referring_rereads, rereads
        ends = {}
        for k in range(1, total + 1):
            answer, state, faulted, windows_k, _r = await update(client, k)
            assert len(faulted.calls) >= k, (k, faulted.calls[-3:])
            ends[k] = (state, answer)
            assert state in {"waiting", "not applied", "applied", _MISSING_RECEIPT}, (k, calls.calls[k - 1], state)
            assert _answer_names(state, answer, k, windows_k, committed), (k, calls.calls[k - 1], state, answer)

    for k in referring_rereads:
        assert ends[k] == ("not applied", (409, "model_update_not_applied")), (k, ends[k])
    first, last = windows["roles_on"]
    for k in range(first, last + 1):
        assert ends[k] == ("waiting", (503, "owner_workspace_unavailable")), (k, calls.calls[k - 1], ends[k])
    assert all(k in committed for k, end in ends.items() if end[0] == _MISSING_RECEIPT)


# The released undo sweeps cover routes named by value; this one runs the undo
# sweep on a role that names its provider and effort by reference, so the
# strict re-read of the saver is among the counted calls (facts point 18).
def test_an_error_at_each_counted_call_of_an_undo_with_references_ends_whole(
    dash, owner, roles, live_models, monkeypatch, tmp_path
):
    from hermes_cli import owner_model_updates as updates
    from tests.hermes_cli.test_web_router_model_updates import (
        MOVED,
        _apply,
        _Calls,
        _configs,
        _first_then_second,
        _restore_home,
        _slug,
        _stores,
        _Team,
        _undo,
        _whole,
    )

    monkeypatch.setattr(hermes_config, "_ROUTE_JOURNAL_BLOCKED", hermes_config._ROUTE_JOURNAL_BLOCKED)
    project = _project(owner)
    team = _Team(dash, owner, project, _slug(owner, project), live_models)
    suggestion_id = _apply(team)
    for field in sorted(_REFERENCES):
        _refer_to_the_environment(monkeypatch, _REFERRING, field)
    before = (_record_bytes(), _configs())
    saved = tmp_path / "saved-home"
    shutil.copytree(get_default_hermes_root(), saved, symlinks=True)

    def start():
        # The start again: the home's bytes, and no copy of any file in the process.
        _restore_home(saved)
        hermes_config._RAW_CONFIG_CACHE.clear()

    def files():
        return {role: _config_bytes()[role] for role in MOVED}

    # Each role's file after one undo by the released write, with no fault.
    start()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(updates, "_write_model", _released_write)
        assert _undo(team).json()["state"] == "undone"
    released = files()

    def counted_undo(fault=0):
        start()
        earlier = _stores(team, suggestion_id)
        with _Calls(fault, boards=True) as calls, _saver_rereads(calls) as rereads:
            try:
                resp = _undo(team)
            except Exception as exc:  # what escaped the app, as the test client raises it
                resp = exc
        return resp, calls, rereads, earlier

    counts = []
    for _ in range(2):
        first, calls, clean_rereads, earlier = counted_undo()
        assert (first.status_code, first.json()["state"]) == (200, "undone"), first.text
        assert _whole(team, suggestion_id, before) == "A"
        assert files() == released
        counts.append(calls.calls)
    assert counts[0], "a fault-free undo counted no call"
    assert counts[0] == counts[1], "the fault-free count differs on a repeat run"
    rereads = clean_rereads.get(_referring_path(calls), [])
    assert rereads, f"no counted call of the saver's own re-read of {_REFERRING}: {clean_rereads}"
    for call in range(1, len(counts[0]) + 1):
        first, calls, _rereads, earlier = counted_undo(call)
        assert len(calls.calls) >= call, f"call {call} was not reached"
        where = f"call {call} {calls.calls[call - 1]} {calls.paths[call - 1]}"
        undone = not isinstance(first, BaseException) and first.status_code == 200 and (
            first.json()["state"] == "undone"
        )
        if undone:
            assert files() == released, f"{where}: a role's file is not the released write's file"
        if call in rereads:
            # A strict read error in the write of the undo is an unclear case: 503, then settled.
            assert not undone and first.status_code == 503, f"{where}: {first.status_code} {first.text}"
        end = _first_then_second(team, suggestion_id, before, earlier, first, where)
        if end == "A":
            assert files() == released, f"{where}: a role's file is not the released write's file"


# Round-two sheet, decision (b): a role saved with a padded provider or current
# model runs the version the native authority admits, so it is in the set of
# the Update and of its undo. The control has no padding.
_PADDED = {
    "control": (_ROUTES[_REFERRING][0], _CURRENT),
    "padded provider": (f" {_ROUTES[_REFERRING][0]} ", _CURRENT),
    "padded current model": (_ROUTES[_REFERRING][0], f" {_CURRENT} "),
}


@pytest.mark.parametrize("padded", sorted(_PADDED))
def test_a_role_saved_with_a_padded_provider_or_model_is_in_the_update_and_in_its_undo(
    dash, owner, roles, live_models, monkeypatch, padded
):
    from tests.gateway.test_api_server_owner_model_updates import _receipts, _write_route
    from tests.hermes_cli.test_web_router_model_updates import MOVED, _model, _slug, _Team, _undo

    monkeypatch.setattr(hermes_config, "_ROUTE_JOURNAL_BLOCKED", hermes_config._ROUTE_JOURNAL_BLOCKED)
    _write_route(_REFERRING, *_PADDED[padded], _ROUTES[_REFERRING][2])
    _clear()
    project = _project(owner)
    suggestion_id = _suggestion(project)
    team = _Team(dash, owner, project, _slug(owner, project), live_models)

    status, body, _offered = asyncio.run(_update_with(lambda patch: None))

    assert (status, (body.get("data") or {}).get("message")) == (200, _DONE), body
    [receipt] = _receipts(project, suggestion_id)
    assert sorted(receipt["roles"]) == MOVED
    assert [_model(role) for role in MOVED] == [_NEWER, _NEWER]
    resp = _undo(team)
    assert resp.json() == {"state": "undone", "roles": MOVED, "from_model": _CURRENT, "to_model": _NEWER}
    assert [_model(role) for role in MOVED] == [_CURRENT, _CURRENT]


# Round-two sheet, decision (c): a parsed root that is not a mapping, seen only
# by one strict read of raphael-business's file, while the file stays valid.
_ROOTS = {"empty list": [], "false": False, "zero": 0, "quoted empty string": ""}


def _root_at_the_parse(patch, reader: str, root, path=None) -> None:
    """``root`` from the next parse of ``path`` (raphael-business's file) by the strict ``reader``.

    The fault of ``_failing_open`` and of T5's parse error, at the parse: the real parse runs.
    """
    path = os.fspath(path or get_profile_dir(_REFERRING) / "config.yaml")
    real_load, left = hermes_config.fast_safe_load, [1]

    def load(stream, *args, **kwargs):
        parsed = real_load(stream, *args, **kwargs)
        caller = sys._getframe(1)
        if left[0] and caller.f_code.co_name == reader and caller.f_locals.get("strict") and (
            str(getattr(stream, "name", "")) == path
        ):
            left[0] -= 1
            return copy.deepcopy(root)
        return parsed

    patch.setattr(hermes_config, "fast_safe_load", load)


def _root_text_at_the_open(patch, reader: str, text: str, path=None) -> None:
    """``text`` in the stream of the next open of ``path`` (raphael-business's file) by the strict ``reader``.

    The fault of ``_failing_open``, as the stream that the real parse reads; it keeps the file's name.
    """
    path = os.fspath(path or get_profile_dir(_REFERRING) / "config.yaml")
    left = [1]

    def opened(file, *args, **kwargs):
        caller = sys._getframe(1)
        if left[0] and isinstance(file, (str, os.PathLike)) and os.fspath(file) == path and (
            caller.f_code.co_name == reader and caller.f_locals.get("strict")
        ):
            left[0] -= 1
            stream = io.StringIO(text)
            stream.name = path
            return stream
        return open(file, *args, **kwargs)

    patch.setattr(hermes_config, "open", opened, raising=False)


def _root_at_the_saver_re_read(patch, root, at=_root_at_the_parse) -> None:
    """``root`` at the strict saver's re-read in the write of raphael-business, after its check passed."""
    from hermes_cli import owner_model_updates as updates

    real_write = updates._write_model

    def write(model, profile, expected_revision):
        if profile != _REFERRING:
            return real_write(model, profile, expected_revision)
        with pytest.MonkeyPatch.context() as inner:
            at(inner, "_read_raw_config_impl", root)
            return real_write(model, profile, expected_revision)

    patch.setattr(updates, "_write_model", write)


@pytest.mark.parametrize("root", sorted(_ROOTS))
@pytest.mark.asyncio
async def test_a_root_that_is_not_a_mapping_at_the_saver_re_read_fails_the_update_batch(
    owner, roles, live_models, monkeypatch, root
):
    from tests.gateway.test_api_server_owner_model_updates import _batch_not_applied

    project = _project(owner)
    suggestion_id = _suggestion(project)
    _refer_to_the_environment(monkeypatch, _REFERRING, "provider")
    configs, record = _config_bytes(), _record_bytes()

    answer = await _update_with(lambda patch: _root_at_the_saver_re_read(patch, _ROOTS[root]))

    _batch_not_applied(answer, project, suggestion_id, configs, record)


@pytest.mark.parametrize("root", sorted(_ROOTS))
def test_a_root_that_is_not_a_mapping_at_the_saver_re_read_leaves_the_undo_unclear_then_settled(
    dash, owner, roles, live_models, monkeypatch, root
):
    from tests.hermes_cli.test_web_router_model_updates import (
        _apply,
        _configs,
        _first_then_second,
        _slug,
        _stores,
        _Team,
        _undo,
    )

    monkeypatch.setattr(hermes_config, "_ROUTE_JOURNAL_BLOCKED", hermes_config._ROUTE_JOURNAL_BLOCKED)
    project = _project(owner)
    team = _Team(dash, owner, project, _slug(owner, project), live_models)
    suggestion_id = _apply(team)
    _refer_to_the_environment(monkeypatch, _REFERRING, "provider")
    before, earlier = (_record_bytes(), _configs()), _stores(team, suggestion_id)

    with pytest.MonkeyPatch.context() as patch:
        _root_at_the_saver_re_read(patch, _ROOTS[root])
        first = _undo(team)

    assert first.status_code == 503, first.text
    assert _first_then_second(team, suggestion_id, before, earlier, first, root) == "A"
    saved = yaml.safe_load((get_profile_dir(_REFERRING) / "config.yaml").read_bytes())
    assert saved["model"]["provider"] == "${REVIEW_MODEL_PROVIDER}"


@pytest.mark.parametrize("root", sorted(_ROOTS))
@pytest.mark.asyncio
async def test_a_root_that_is_not_a_mapping_at_the_role_read_stops_the_update_before_its_decision(
    owner, roles, live_models, root
):
    from hermes_cli import owner_model_updates as updates

    project = _project(owner)
    suggestion_id = _suggestion(project)
    configs, record = _config_bytes(), _record_bytes()
    kinds, pending = _event_kinds(project, suggestion_id), _decision(project, suggestion_id)
    real_roles_on = updates.roles_on

    def fault(patch):
        def roles_on(*args, **kwargs):
            with pytest.MonkeyPatch.context() as inner:
                _clear()
                _root_at_the_parse(inner, "_load_config_impl", _ROOTS[root])
                return real_roles_on(*args, **kwargs)

        patch.setattr(updates, "roles_on", roles_on)

    status, body, offered = await _update_with(fault)

    assert (status, _code(body)) == (503, "owner_workspace_unavailable"), body
    assert _config_bytes() == configs and _record_bytes() == record
    assert _event_kinds(project, suggestion_id) == kinds
    assert _decision(project, suggestion_id) == pending and len(offered) == 1


# Round-three sheet, points 4 and 6: a root that is the null value, as the text
# that the parser reads. Its parse is None, as the parse of an empty document is.
_NULL_ROOTS = ["null", "~"]


@pytest.mark.parametrize("root", _NULL_ROOTS)
@pytest.mark.asyncio
async def test_a_null_root_at_the_saver_re_read_fails_the_update_batch(
    owner, roles, live_models, monkeypatch, root
):
    from tests.gateway.test_api_server_owner_model_updates import _batch_not_applied

    project = _project(owner)
    suggestion_id = _suggestion(project)
    _refer_to_the_environment(monkeypatch, _REFERRING, "provider")
    configs, record = _config_bytes(), _record_bytes()

    answer = await _update_with(
        lambda patch: _root_at_the_saver_re_read(patch, f"{root}\n", _root_text_at_the_open)
    )

    _batch_not_applied(answer, project, suggestion_id, configs, record)


@pytest.mark.parametrize("root", _NULL_ROOTS)
def test_a_null_root_at_the_saver_re_read_leaves_the_undo_unclear_then_settled(
    dash, owner, roles, live_models, monkeypatch, root
):
    from tests.hermes_cli.test_web_router_model_updates import (
        _apply,
        _configs,
        _first_then_second,
        _slug,
        _stores,
        _Team,
        _undo,
    )

    monkeypatch.setattr(hermes_config, "_ROUTE_JOURNAL_BLOCKED", hermes_config._ROUTE_JOURNAL_BLOCKED)
    project = _project(owner)
    team = _Team(dash, owner, project, _slug(owner, project), live_models)
    suggestion_id = _apply(team)
    _refer_to_the_environment(monkeypatch, _REFERRING, "provider")
    before, earlier = (_record_bytes(), _configs()), _stores(team, suggestion_id)

    with pytest.MonkeyPatch.context() as patch:
        _root_at_the_saver_re_read(patch, f"{root}\n", _root_text_at_the_open)
        first = _undo(team)

    assert first.status_code == 503, first.text
    assert _first_then_second(team, suggestion_id, before, earlier, first, root) == "A"
    saved = yaml.safe_load((get_profile_dir(_REFERRING) / "config.yaml").read_bytes())
    assert saved["model"]["provider"] == "${REVIEW_MODEL_PROVIDER}"


@pytest.mark.parametrize("root", _NULL_ROOTS)
@pytest.mark.asyncio
async def test_a_null_root_on_disk_stops_the_update_before_its_decision(owner, roles, live_models, root):
    project = _project(owner)
    suggestion_id = _suggestion(project)
    (get_profile_dir(_REFERRING) / "config.yaml").write_text(f"{root}\n", encoding="utf-8")
    configs, record = _config_bytes(), _record_bytes()
    kinds, pending = _event_kinds(project, suggestion_id), _decision(project, suggestion_id)

    status, body, offered = await _update_with(lambda patch: None)

    assert (status, _code(body)) == (503, "owner_workspace_unavailable"), body
    assert _config_bytes() == configs and _record_bytes() == record
    assert _event_kinds(project, suggestion_id) == kinds
    assert _decision(project, suggestion_id) == pending and len(offered) == 1


# Round-five sheet, point 8: a null root written after a start marker is refused
# by both strict reads; without the option both read it as a zero-byte file.
@pytest.mark.parametrize("root", _NULL_ROOTS)
def test_a_null_root_after_a_start_marker_raises_on_both_strict_reads(root):
    def reads(text):
        _clear()
        _written(text)
        return hermes_config.load_config(), hermes_config._read_raw_config_impl(want_deepcopy=True)

    _written(f"--- {root}\n")
    with pytest.raises(hermes_config.StrictConfigReadError):
        hermes_config.load_config(strict=True)
    with pytest.raises(hermes_config.StrictConfigReadError):
        hermes_config._read_raw_config_impl(want_deepcopy=True, strict=True)
    assert reads(f"--- {root}\n") == reads("")


# Round-two sheet, point 8, round-three sheet, point 5, and round-five sheet,
# point 4: an empty document (also one written with document markers or a
# directive), a missing file and a file of only white space or only comments
# are read, loaded and saved with the option as they are without it.
_NO_DOCUMENT = {
    "empty document": "",
    "white space only": "\n   \n\n",
    "comments only": "# a comment\n  # another comment\n",
    "byte-order mark and comments": "\ufeff# a comment\n",
    "start marker": "---\n",
    "start and end markers": "---\n...\n",
    "start and end with comments": "---\n# a comment\n...\n",
    "directive and empty document": "%YAML 1.2\n---\n",
}


@pytest.mark.parametrize(
    "given",
    [
        "empty document",
        "missing file",
        "white space only",
        "comments only",
        "byte-order mark and comments",
        "start marker",
        "start and end markers",
        "start and end with comments",
        "directive and empty document",
    ],
)
def test_an_empty_document_or_a_missing_file_reads_and_saves_as_without_the_option(given):
    path = get_config_path()

    def run(**strict):
        _clear()
        if given == "missing file":
            path.unlink(missing_ok=True)
        else:
            _written(_NO_DOCUMENT[given])
        read = hermes_config._read_raw_config_impl(want_deepcopy=True, **strict)
        loaded = hermes_config.load_config(**strict)
        hermes_config.save_config(copy.deepcopy(_BASE), **strict)
        return read, loaded, path.read_bytes()

    assert run(strict=True) == run()


# The build card's remaining cases of the two strict reads (the load, and the
# saver's re-read of the explicit keys): bytes the UTF-8 decoder refuses, a NUL
# character and a root that is a negative number raise on both and save
# nothing; multibyte text reads, loads and saves with the option as without it.
_UNREADABLE = {
    "undecodable bytes": b"model:\n  provider: anthropic\n  default: claude-sonnet-5-5\xff\xfe\n",
    "NUL character": b"model:\n  provider: anthropic\n  default: claude-sonnet-5-5\x00\n",
    "negative number root": b"-1\n",
}


@pytest.mark.parametrize("given", sorted(_UNREADABLE))
def test_an_undecodable_a_nul_or_a_negative_number_file_raises_on_both_strict_reads(given):
    path = get_config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_UNREADABLE[given])

    with pytest.raises(hermes_config.StrictConfigReadError):
        hermes_config.load_config(strict=True)
    with pytest.raises(hermes_config.StrictConfigReadError):
        hermes_config._read_raw_config_impl(want_deepcopy=True, strict=True)
    with pytest.raises(hermes_config.StrictConfigReadError):
        hermes_config.save_config(copy.deepcopy(_BASE), strict=True)
    assert path.read_bytes() == _UNREADABLE[given]


def test_multibyte_text_reads_loads_and_saves_as_without_the_option():
    text = "# Grüße\n" + yaml.safe_dump({**_BASE, "notes": "héllo ✓ 日本語"}, allow_unicode=True, sort_keys=False)
    path = get_config_path()

    def run(**strict):
        _clear()
        _written(text)
        read = hermes_config._read_raw_config_impl(want_deepcopy=True, **strict)
        loaded = hermes_config.load_config(**strict)
        hermes_config.save_config(copy.deepcopy(read), **strict)
        return read, loaded, path.read_bytes()

    strict = run(strict=True)
    assert strict == run()
    assert strict[1]["notes"] == "héllo ✓ 日本語" and "日本語".encode() in strict[2]


# Facts point 16, second fault: the native authority and the strict read of a
# role disagree. The role is unknown, not absent, so the Update answers 503
# before its decision and writes nothing.
@pytest.mark.asyncio
async def test_an_authority_that_disagrees_with_the_strict_read_stops_the_update_before_its_decision(
    owner, roles, live_models
):
    import dataclasses

    from hermes_cli import owner_model_updates as updates
    from plugins.dashboard_auth.raphael_workspace import model_policy

    project = _project(owner)
    suggestion_id = _suggestion(project)
    configs, record = _config_bytes(), _record_bytes()
    kinds, pending = _event_kinds(project, suggestion_id), _decision(project, suggestion_id)
    real_roles_on, real_authority = updates.roles_on, model_policy.configured_assignment_for
    asked = []

    def fault(patch):
        def roles_on(*args, **kwargs):
            def authority(profile, *a, **kw):
                route = real_authority(profile, *a, **kw)
                asked.append(profile)
                return dataclasses.replace(route, model=_NEWER) if profile == _REFERRING else route

            with pytest.MonkeyPatch.context() as inner:
                inner.setattr(model_policy, "configured_assignment_for", authority)
                return real_roles_on(*args, **kwargs)

        patch.setattr(updates, "roles_on", roles_on)

    status, body, offered = await _update_with(fault)

    assert _REFERRING in asked
    assert (status, _code(body)) == (503, "owner_workspace_unavailable"), body
    assert _config_bytes() == configs and _record_bytes() == record
    assert _event_kinds(project, suggestion_id) == kinds
    assert _decision(project, suggestion_id) == pending and len(offered) == 1


# Finding 1 of the first review (facts point 24 a): one EIO at the open of an
# existing policy record inside the native authority read of the shared role
# selection. That read is strict, so the role is unknown, not admitted on the
# hard-coded matrix: the Update answers 503 before its decision and writes
# nothing, and the Undo prepares no new undo.
def _failing_record_open(patch, reached: list) -> None:
    """One EIO at the next open of the policy record; ``reached`` gets the functions it was opened in."""
    from plugins.dashboard_auth.raphael_workspace import model_policy

    real_open, record = io.open, os.fspath(model_policy._model_updates_path())

    def failing(file, *args, **kwargs):
        if not reached and isinstance(file, (str, os.PathLike)) and os.fspath(file) == record:
            frame, names = sys._getframe(1), []
            while frame is not None:
                names.append(frame.f_code.co_name)
                frame = frame.f_back
            reached.append(names)
            raise OSError(errno.EIO, _EIO)
        return real_open(file, *args, **kwargs)

    patch.setattr(io, "open", failing)


def _in_the_role_selection(patch, reached: list) -> None:
    """``_failing_record_open`` for the duration of the shared role selection only."""
    from hermes_cli import owner_model_updates as updates

    real_roles_on = updates.roles_on

    def roles_on(*args, **kwargs):
        with pytest.MonkeyPatch.context() as inner:
            _failing_record_open(inner, reached)
            return real_roles_on(*args, **kwargs)

    patch.setattr(updates, "roles_on", roles_on)


def _reached_in_the_authority(reached: list) -> None:
    assert len(reached) == 1, reached
    assert {"_load_model_updates", "configured_assignment_for", "roles_on"} <= set(reached[0]), reached[0]


@pytest.mark.asyncio
async def test_a_record_that_cannot_be_opened_in_the_authority_read_stops_the_update_before_its_decision(
    owner, roles, live_models
):
    project = _project(owner)
    suggestion_id = _suggestion(project)
    _stored_record()
    configs, record = _config_bytes(), _record_bytes()
    kinds, pending = _event_kinds(project, suggestion_id), _decision(project, suggestion_id)
    reached: list = []

    status, body, offered = await _update_with(lambda patch: _in_the_role_selection(patch, reached))

    _reached_in_the_authority(reached)
    assert (status, _code(body)) == (503, "owner_workspace_unavailable"), body
    assert record is not None and _config_bytes() == configs and _record_bytes() == record
    assert _event_kinds(project, suggestion_id) == kinds
    assert _decision(project, suggestion_id) == pending and len(offered) == 1


def test_a_record_that_cannot_be_opened_in_the_authority_read_prepares_no_new_undo(
    dash, owner, roles, live_models, monkeypatch
):
    from tests.hermes_cli.test_web_router_model_updates import (
        _apply,
        _configs,
        _first_then_second,
        _slug,
        _stores,
        _Team,
        _undo,
        _undo_state_path,
    )

    monkeypatch.setattr(hermes_config, "_ROUTE_JOURNAL_BLOCKED", hermes_config._ROUTE_JOURNAL_BLOCKED)
    project = _project(owner)
    team = _Team(dash, owner, project, _slug(owner, project), live_models)
    suggestion_id = _apply(team)
    before, earlier = (_record_bytes(), _configs()), _stores(team, suggestion_id)
    reached: list = []

    with pytest.MonkeyPatch.context() as patch:
        _in_the_role_selection(patch, reached)
        first = _undo(team)

    _reached_in_the_authority(reached)
    assert (first.status_code, first.json()) == (503, {"detail": "Service Unavailable"}), first.text
    assert not _undo_state_path().exists() and _stores(team, suggestion_id) == earlier
    # The result was unknown; the next undo, with no fault, ends whole.
    assert _first_then_second(team, suggestion_id, before, earlier, first, "record open") == "A"


# Finding 1 of the second review (facts points 10, 16, 20 b and 24 a): the same
# Undo with one ELOOP at the lookup of the existing record in the authority read.
def test_a_failed_lookup_of_the_record_in_the_authority_read_prepares_no_new_undo(
    dash, owner, roles, live_models, monkeypatch
):
    from tests.gateway.test_api_server_owner_model_updates import (
        _during_the_role_selection,
        _failing_record_lookup,
        _in_the_authority,
    )
    from tests.hermes_cli.test_web_router_model_updates import (
        _apply,
        _configs,
        _first_then_second,
        _slug,
        _stores,
        _Team,
        _undo,
        _undo_state_path,
    )

    monkeypatch.setattr(hermes_config, "_ROUTE_JOURNAL_BLOCKED", hermes_config._ROUTE_JOURNAL_BLOCKED)
    project = _project(owner)
    team = _Team(dash, owner, project, _slug(owner, project), live_models)
    suggestion_id = _apply(team)
    before, earlier = (_record_bytes(), _configs()), _stores(team, suggestion_id)
    reached: list = []

    with pytest.MonkeyPatch.context() as patch:
        _during_the_role_selection(patch, _failing_record_lookup, reached)
        first = _undo(team)

    assert len(reached) == 1 and _in_the_authority(reached[0]), reached
    assert (first.status_code, first.json()) == (503, {"detail": "Service Unavailable"}), first.text
    assert not _undo_state_path().exists() and _stores(team, suggestion_id) == earlier
    # The result was unknown; the next undo, with no fault, ends whole.
    assert _first_then_second(team, suggestion_id, before, earlier, first, "record lookup") == "A"
