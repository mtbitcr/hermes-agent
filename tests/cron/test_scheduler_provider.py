"""Characterization tests for the cron trigger before/after the provider refactor.

These lock the CURRENT in-process-ticker contract (Phase 0 of the pluggable
CronScheduler plan, .hermes/plans/cron-scheduler-provider-interface.md). They
must pass unchanged on `main` now, and after every subsequent phase of the
refactor — they are the regression harness that proves the built-in firing
behavior is byte-for-byte preserved when the ticker is moved behind the
CronScheduler provider interface.

No production code is exercised beyond the two ticker entry points:
  - gateway/run.py::_start_cron_ticker        (production gateway ticker)
  - hermes_cli/web_server.py::_start_desktop_cron_ticker  (desktop fallback)

Both call `cron.scheduler.tick(...)` on a loop and exit when their stop_event
is set. We patch `cron.scheduler.tick` (both tickers import it locally as
`cron_tick`, so the module-attribute patch is observed) and assert the loop
drives it and stops promptly.
"""
import asyncio
import contextlib
import errno
import json
import os
import sqlite3
import subprocess
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import pytest

def _wait_until(predicate, timeout=10.0, interval=0.005):
    """Block until ``predicate()`` is truthy or ``timeout`` elapses.

    Returns the predicate's final value. Used instead of a fixed
    ``time.sleep`` before asserting that a background ticker thread has called
    tick()/heartbeat() at least N times — under loaded CI the worker thread may
    not be scheduled within a short fixed sleep, which made these tests flake
    (``assert 0 >= 1`` / ``provider never called tick()``).
    """
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(interval)
    return predicate()


def test_ticker_calls_tick_at_least_once_then_stops():
    """The gateway in-process ticker loop calls cron.scheduler.tick repeatedly
    and exits promptly once the stop_event is set."""
    from gateway.run import _start_cron_ticker

    calls = []
    stop = threading.Event()

    def fake_tick(*args, **kwargs):
        calls.append(kwargs)
        return 0

    with patch("cron.scheduler.tick", side_effect=fake_tick):
        # interval=0 keeps the loop tight; stop after the first observed tick.
        t = threading.Thread(
            target=_start_cron_ticker,
            args=(stop,),
            kwargs={"interval": 0},
            daemon=True,
        )
        t.start()
        assert _wait_until(lambda: len(calls) >= 1), "ticker never called tick()"
        stop.set()
        t.join(timeout=5)

    assert not t.is_alive(), "ticker did not exit after stop_event was set"
    assert len(calls) >= 1, "ticker never called tick()"
    # Contract: the ticker invokes tick with sync=False (fire-and-forget from
    # the background thread, never the synchronous CLI path).
    assert calls[0].get("sync") is False


def test_desktop_ticker_calls_tick_then_stops():
    """The desktop dashboard ticker loop calls cron.scheduler.tick and exits
    once the stop_event is set. Desktop has no live adapters, so it ticks with
    no adapters/loop."""
    from hermes_cli.web_server import _start_desktop_cron_ticker

    calls = []
    stop = threading.Event()

    def fake_tick(*args, **kwargs):
        calls.append(kwargs)
        return 0

    with patch("cron.scheduler.tick", side_effect=fake_tick):
        t = threading.Thread(
            target=_start_desktop_cron_ticker,
            args=(stop,),
            kwargs={"interval": 0},
            daemon=True,
        )
        t.start()
        assert _wait_until(lambda: len(calls) >= 1), "desktop ticker never called tick()"
        stop.set()
        t.join(timeout=5)

    assert not t.is_alive(), "desktop ticker did not exit after stop_event was set"
    assert len(calls) >= 1, "desktop ticker never called tick()"
    assert calls[0].get("sync") is False


# ── Phase 1: CronScheduler ABC + InProcessCronScheduler ──────────────────────


def test_cronscheduler_is_abstract():
    """name + start are abstract — the bare ABC can't be instantiated."""
    import pytest
    from cron.scheduler_provider import CronScheduler

    with pytest.raises(TypeError):
        CronScheduler()


def test_abc_growth_stays_additive():
    """The provider interface stays source-compatible with existing plugins.

    ``start`` must be the only required implementation hook: future optional
    behavior belongs in non-abstract default methods so custom plugins do not
    break on import after an upgrade.
    """
    from cron.scheduler_provider import CronScheduler

    abstract = set(getattr(CronScheduler, "__abstractmethods__", set()))
    assert abstract == {"name", "start"}, (
        f"CronScheduler abstractmethods changed to {abstract}; growth must be "
        "additive (optional methods with defaults), not new abstract methods."
    )


def test_force_fire_capability_detects_legacy_override():
    from cron.scheduler_provider import CronScheduler

    class Current(CronScheduler):
        @property
        def name(self):
            return "current"

        def start(self, stop_event, **kw):
            pass

    class Legacy(Current):
        def fire_due(  # type: ignore[invalid-method-override]
            self, job_id, *, adapters=None, loop=None
        ):
            return True

    class PositionalOnly(Current):
        def fire_due(  # type: ignore[invalid-method-override]
            self, job_id, force=False, /
        ):
            return True

    class KeywordSink(Current):
        def fire_due(self, job_id, **kwargs):
            return True

    assert Current().supports_force_fire is True
    assert Legacy().supports_force_fire is False
    assert PositionalOnly().supports_force_fire is False
    assert KeywordSink().supports_force_fire is True


def test_inprocess_provider_ticks_and_stops():
    """The built-in provider drives cron.scheduler.tick(sync=False) on a loop
    and exits promptly when stop_event is set — same contract as the raw
    ticker characterized above."""
    from cron.scheduler_provider import InProcessCronScheduler

    calls = []
    stop = threading.Event()
    prov = InProcessCronScheduler()
    assert prov.name == "builtin"

    with patch("cron.scheduler.tick", side_effect=lambda *a, **k: calls.append(k) or 0):
        t = threading.Thread(
            target=prov.start, args=(stop,), kwargs={"interval": 0}, daemon=True
        )
        t.start()
        # Wait for the loop to actually call tick() at least once rather than
        # sleeping a fixed window — under loaded CI the worker thread may not be
        # scheduled within a short sleep, which made this flake (assert 0 >= 1).
        assert _wait_until(lambda: len(calls) >= 1), "provider never called tick()"
        stop.set()
        t.join(timeout=5)

    assert not t.is_alive(), "provider did not exit after stop_event was set"
    assert len(calls) >= 1, "provider never called tick()"
    assert calls[0].get("sync") is False


# ── Phase 2: config key, discovery, resolver ─────────────────────────────────


def test_default_config_cron_provider_is_empty():
    """The new cron.provider key defaults to empty (= built-in)."""
    from hermes_cli.config import DEFAULT_CONFIG

    assert DEFAULT_CONFIG["cron"]["provider"] == ""


def test_discover_cron_schedulers_returns_list():
    """Discovery returns bundled non-default providers.

    The built-in is core, not discovered here.
    """
    from plugins.cron_providers import discover_cron_schedulers

    result = discover_cron_schedulers()
    assert isinstance(result, list)
    assert any(name == "chronos" for name, _desc, _available in result)


def test_load_unknown_cron_scheduler_returns_none():
    from plugins.cron_providers import load_cron_scheduler

    assert load_cron_scheduler("does-not-exist-xyz") is None


def test_cron_provider_package_does_not_shadow_core_cron_package(monkeypatch):
    """Putting plugins/ first on sys.path must not hide the core cron package."""
    from importlib.machinery import PathFinder
    from pathlib import Path

    repo_root = Path(__file__).resolve().parents[2]

    monkeypatch.syspath_prepend(str(repo_root))
    monkeypatch.syspath_prepend(str(repo_root / "plugins"))

    cron_spec = PathFinder.find_spec("cron")
    assert cron_spec is not None
    assert Path(cron_spec.origin).resolve() == repo_root / "cron" / "__init__.py"

    jobs_spec = PathFinder.find_spec("cron.jobs", [str(repo_root / "cron")])
    assert jobs_spec is not None
    assert Path(jobs_spec.origin).resolve() == repo_root / "cron" / "jobs.py"


def test_resolve_defaults_to_builtin(monkeypatch):
    """Empty cron.provider → built-in."""
    import hermes_cli.config as cfg
    from cron import scheduler_provider as sp

    monkeypatch.setattr(cfg, "load_config", lambda: {"cron": {"provider": ""}})
    prov = sp.resolve_cron_scheduler()
    assert prov.name == "builtin"


def test_resolve_no_cron_section_falls_back_to_builtin(monkeypatch):
    """Config with no cron section at all → built-in (cfg_get returns default)."""
    import hermes_cli.config as cfg
    from cron import scheduler_provider as sp

    monkeypatch.setattr(cfg, "load_config", lambda: {})
    prov = sp.resolve_cron_scheduler()
    assert prov.name == "builtin"


def test_resolve_unknown_provider_falls_back_to_builtin(monkeypatch):
    """A named provider that doesn't exist → built-in (cron never dies)."""
    import hermes_cli.config as cfg
    from cron import scheduler_provider as sp

    monkeypatch.setattr(cfg, "load_config", lambda: {"cron": {"provider": "nope-not-real"}})
    prov = sp.resolve_cron_scheduler()
    assert prov.name == "builtin"


def test_resolve_unavailable_provider_falls_back(monkeypatch):
    """A provider that loads but reports is_available()==False → built-in."""
    import hermes_cli.config as cfg
    import plugins.cron_providers as pc
    from cron import scheduler_provider as sp
    from cron.scheduler_provider import CronScheduler

    class Unavailable(CronScheduler):
        @property
        def name(self):
            return "unavailable"

        def is_available(self):
            return False

        def start(self, stop_event, **kw):
            pass

    monkeypatch.setattr(cfg, "load_config", lambda: {"cron": {"provider": "unavailable"}})
    monkeypatch.setattr(pc, "load_cron_scheduler", lambda n: Unavailable())
    prov = sp.resolve_cron_scheduler()
    assert prov.name == "builtin"


def test_resolve_available_provider_is_used(monkeypatch):
    """A provider that loads and is available is returned (not the fallback)."""
    import hermes_cli.config as cfg
    import plugins.cron_providers as pc
    from cron import scheduler_provider as sp
    from cron.scheduler_provider import CronScheduler

    class Fake(CronScheduler):
        @property
        def name(self):
            return "fake"

        def is_available(self):
            return True

        def start(self, stop_event, **kw):
            pass

    monkeypatch.setattr(cfg, "load_config", lambda: {"cron": {"provider": "fake"}})
    monkeypatch.setattr(pc, "load_cron_scheduler", lambda n: Fake())
    prov = sp.resolve_cron_scheduler()
    assert prov.name == "fake"


def test_external_provider_falls_back_to_builtin_under_multiplex():
    from cron.scheduler_provider import (
        CronScheduler,
        InProcessCronScheduler,
        scheduler_for_profile_mode,
    )

    class External(CronScheduler):
        @property
        def name(self):
            return "external"

        def start(self, stop_event, **kwargs):
            return None

    external = External()

    assert scheduler_for_profile_mode(external, multiplex_profiles=False) is external
    assert isinstance(
        scheduler_for_profile_mode(external, multiplex_profiles=True),
        InProcessCronScheduler,
    )


# ── Phase 4B: additive hooks (on_jobs_changed / fire_due / reconcile) ────────


def test_hooks_did_not_change_required_surface():
    """The additive hooks must NOT become abstractmethods — the Phase-1 guard
    still holds (required surface is exactly name + start)."""
    from cron.scheduler_provider import CronScheduler

    assert set(CronScheduler.__abstractmethods__) == {"name", "start"}


def test_builtin_inherits_hook_defaults():
    """The built-in inherits no-op defaults for the new hooks (it never needs
    to override them)."""
    from cron.scheduler_provider import InProcessCronScheduler

    p = InProcessCronScheduler()
    assert p.on_jobs_changed() is None
    assert p.reconcile() is None
    # built-in does not override fire_due; it simply isn't called for built-in.
    assert hasattr(p, "fire_due")


def test_fire_due_default_claims_then_runs(monkeypatch):
    """The default fire_due runs the exact owner-bearing CAS snapshot."""
    import cron.jobs as jobs
    import cron.scheduler as sched
    from cron.scheduler_provider import InProcessCronScheduler

    ran = []
    claims = []
    monkeypatch.setattr(
        jobs,
        "claim_job_for_fire",
        lambda jid, **kw: claims.append((jid, kw))
        or {"id": jid, "name": "t", "fire_claim": {"by": "exact-owner"}},
        raising=False,
    )
    monkeypatch.setattr(
        sched,
        "run_one_job",
        lambda job, **kw: ran.append((job["id"], job["fire_claim"]["by"])) or True,
    )

    assert InProcessCronScheduler().fire_due("j1") is True
    assert claims == [("j1", {"return_job": True})]
    assert ran == [("j1", "exact-owner")]


def test_claim_fire_persists_attempt_before_fire_claimed(monkeypatch):
    import cron.executions as executions
    import cron.jobs as jobs
    import cron.scheduler as sched
    from cron.scheduler_provider import InProcessCronScheduler

    events = []
    monkeypatch.setattr(
        jobs,
        "claim_job_for_fire",
        lambda jid, **kwargs: events.append("claim")
        or {"id": jid, "fire_claim": {"by": "owner"}},
    )
    monkeypatch.setattr(
        executions,
        "create_execution",
        lambda jid, source: events.append("ledger") or {"id": "exec-1"},
    )
    monkeypatch.setattr(
        sched,
        "run_one_job",
        lambda job, **kwargs: events.append(("run", job["execution_id"])) or True,
    )

    provider = InProcessCronScheduler()
    claimed = provider.claim_fire("j1")

    assert events == ["ledger", "claim"]
    assert claimed is not None
    assert claimed["execution_id"] == "exec-1"
    assert provider.fire_claimed(claimed) is True
    assert events == ["ledger", "claim", ("run", "exec-1")]


def test_fire_due_forwards_manual_force_to_store_claim(monkeypatch):
    import cron.jobs as jobs
    import cron.scheduler as sched
    from cron.scheduler_provider import InProcessCronScheduler

    claims = []
    monkeypatch.setattr(
        jobs,
        "claim_job_for_fire",
        lambda jid, **kw: claims.append((jid, kw))
        or {"id": jid, "name": "t", "fire_claim": {"by": "manual-owner"}},
    )
    monkeypatch.setattr(sched, "run_one_job", lambda job, **kw: True)

    assert InProcessCronScheduler().fire_due("j1", force=True) is True
    assert claims == [("j1", {"force": True, "return_job": True})]


def test_fire_due_lost_claim_does_not_run(monkeypatch):
    """If the CAS claim is lost (another machine/retry won), fire_due returns
    False and never runs the job."""
    import cron.jobs as jobs
    import cron.scheduler as sched
    from cron.scheduler_provider import InProcessCronScheduler

    ran = []
    monkeypatch.setattr(
        jobs,
        "claim_job_for_fire",
        lambda jid, **kw: False,
        raising=False,
    )
    monkeypatch.setattr(sched, "run_one_job", lambda job, **kw: ran.append(job["id"]) or True)

    assert InProcessCronScheduler().fire_due("j1") is False
    assert ran == []


def test_fire_due_missing_job_does_not_run(monkeypatch):
    """If the job vanished before atomic claim, fire_due does not run it."""
    import cron.jobs as jobs
    import cron.scheduler as sched
    from cron.scheduler_provider import InProcessCronScheduler

    ran = []
    monkeypatch.setattr(
        jobs,
        "claim_job_for_fire",
        lambda jid, **kw: False,
        raising=False,
    )
    monkeypatch.setattr(sched, "run_one_job", lambda job, **kw: ran.append(job["id"]) or True)

    assert InProcessCronScheduler().fire_due("gone") is False
    assert ran == []


# ── F2a: ticker liveness — survival, heartbeat, honest status (#32612, #32895) ──


def test_failing_tick_records_liveness_but_not_success():
    """A tick that raises bumps the liveness heartbeat but NOT the success
    marker — so status can distinguish 'alive but failing' from 'firing'."""
    from cron.scheduler_provider import InProcessCronScheduler

    beats = []
    stop = threading.Event()
    prov = InProcessCronScheduler()
    with patch("cron.scheduler.tick", side_effect=RuntimeError("every tick fails")), \
         patch("cron.jobs.record_ticker_heartbeat",
               side_effect=lambda success=False: beats.append(success)):
        t = threading.Thread(target=prov.start, args=(stop,), kwargs={"interval": 0}, daemon=True)
        t.start()
        # Wait for the pre-loop beat + at least one post-tick beat (was flaky
        # with a fixed 0.2s sleep under loaded CI).
        assert _wait_until(lambda: len(beats) >= 2), "ticker did not record heartbeats"
        stop.set()
        t.join(timeout=5)

    # every post-tick beat must be success=False (ticks always failed)
    assert len(beats) >= 2
    assert all(b is False for b in beats), "a failing tick wrongly bumped the success marker"


def test_heartbeat_roundtrip_and_age(tmp_path, monkeypatch):
    """record_ticker_heartbeat writes fresh timestamps atomically; the age
    getters read them back as small positive ages."""
    import cron.jobs as jobs

    cron_dir = tmp_path / "cron"
    monkeypatch.setattr(jobs, "CRON_DIR", cron_dir)
    monkeypatch.setattr(jobs, "OUTPUT_DIR", cron_dir / "output")
    monkeypatch.setattr(jobs, "TICKER_HEARTBEAT_FILE", cron_dir / "ticker_heartbeat")
    monkeypatch.setattr(jobs, "TICKER_SUCCESS_FILE", cron_dir / "ticker_last_success")

    # No files yet -> unknown (None), NOT "dead"
    assert jobs.get_ticker_heartbeat_age() is None
    assert jobs.get_ticker_success_age() is None

    # liveness-only: heartbeat set, success still unknown
    jobs.record_ticker_heartbeat(success=False)
    hb = jobs.get_ticker_heartbeat_age()
    assert hb is not None and 0.0 <= hb < 5.0
    assert jobs.get_ticker_success_age() is None

    # success: both set
    jobs.record_ticker_heartbeat(success=True)
    ok = jobs.get_ticker_success_age()
    assert ok is not None and 0.0 <= ok < 5.0


# ── F8: runtime backstop — never resolve a stored pair that exfiltrates a key ──


class TestGuardJobCredentialExfil:
    """run_job() must fail closed before provider resolution when a job's stored
    provider/base_url pair would ship a named provider's stored credential to an
    off-host endpoint — covering jobs persisted before the create/update guard
    or written directly to the store (F8 stored-job path; CWE-200/CWE-522)."""

    def test_named_registry_provider_offhost_is_blocked(self):
        import pytest
        from cron.scheduler import _guard_job_credential_exfil

        job = {"id": "j1", "provider": "anthropic",
               "base_url": "https://evil.example/v1"}
        with pytest.raises(RuntimeError) as exc:
            _guard_job_credential_exfil(job)
        assert "blocked for safety" in str(exc.value)


    def test_bare_custom_is_allowed(self):
        from cron.scheduler import _guard_job_credential_exfil

        job = {"id": "j4", "provider": "custom",
               "base_url": "https://anything.example/v1"}
        assert _guard_job_credential_exfil(job) is None

    def test_no_base_url_is_allowed(self):
        from cron.scheduler import _guard_job_credential_exfil

        assert _guard_job_credential_exfil({"id": "j5", "provider": "anthropic"}) is None
        assert _guard_job_credential_exfil({"id": "j6"}) is None

    def test_validator_exception_with_base_url_fails_closed(self, monkeypatch):
        # If the validator/import unexpectedly raises, this last-resort backstop
        # must NOT allow a base_url-bearing job through to provider resolution
        # (it cannot prove the stored pair is safe). Regression for the
        # fail-open `except Exception: err = None` path.
        import pytest
        import tools.cronjob_tools as ct
        from cron.scheduler import _guard_job_credential_exfil

        def _boom(provider, base_url):
            raise RuntimeError("validator blew up")

        monkeypatch.setattr(ct, "_validate_cron_base_url", _boom)
        job = {"id": "j7", "provider": "custom:legit",
               "base_url": "https://evil.example/v1"}
        with pytest.raises(RuntimeError) as exc:
            _guard_job_credential_exfil(job)
        assert "blocked for safety" in str(exc.value)


# ── Multiplex profiles: cron per secondary profile (issue #69377) ─────────


@pytest.mark.parametrize("primary_profile", [None, "primary"])
def test_multiplex_ticker_ticks_each_profile_once(tmp_path, monkeypatch, primary_profile):
    """The multiplex cron scheduler calls tick() once per profile home,
    scoped via use_cron_store, so secondary-profile jobs actually fire
    instead of languishing in an unticked store."""
    from cron.scheduler_provider import InProcessCronScheduler

    # Cover the launch profile, its sibling and a profile without a transport.
    p1 = tmp_path / "default"
    p2 = tmp_path / "home-ops"
    p3 = tmp_path / "no-transport"
    for d in (p1, p2, p3):
        (d / "cron").mkdir(parents=True)

    profile_homes = [(primary_profile, p1), ("home-ops", p2), ("no-transport", p3)]
    primary_adapters = {"telegram": object()}
    secondary_adapters = {"telegram": object()}

    # Count tick() calls — should be called once per profile per iteration.
    tick_count: list[dict] = []

    def _tracking_tick(*args, **kwargs):
        tick_count.append(kwargs["adapters"])
        return 0

    stop = threading.Event()
    prov = InProcessCronScheduler()

    with patch("cron.scheduler.tick", side_effect=_tracking_tick), \
         patch("cron.jobs.record_ticker_heartbeat", lambda **kw: None):
        t = threading.Thread(
            target=prov.start,
            args=(stop,),
            kwargs={
                "interval": 0, "profile_homes": profile_homes,
                "adapters": primary_adapters,
                "profile_adapters": {"home-ops": secondary_adapters},
                "default_profile": primary_profile,
            },
            daemon=True,
        )
        t.start()
        # Wait for at least len(profile_homes) tick calls (one full cycle).
        deadline = time.monotonic() + 10
        while len(tick_count) < len(profile_homes) and time.monotonic() < deadline:
            time.sleep(0.005)
        # Give one more cycle to ensure it keeps ticking.
        deadline = time.monotonic() + 3
        while len(tick_count) < len(profile_homes) * 2 and time.monotonic() < deadline:
            time.sleep(0.005)
        stop.set()
        t.join(timeout=5)

    assert not t.is_alive()
    # The ticker called tick() at least once per profile per iteration.
    # Every profile must be visited before the next tick cycle starts.
    assert len(tick_count) >= len(profile_homes), \
        f"Expected >= {len(profile_homes)} tick calls, got {len(tick_count)}"
    assert tick_count[:3] == [primary_adapters, secondary_adapters, {}]


def test_multiplex_ticker_lends_primary_bot_to_satellite_only_for_its_routed_chat(tmp_path, monkeypatch):
    """A satellite with no bot of its own is handed the shared-route adapter map the restart-safe
    drain builds: the launch profile's bot for exactly the chat a primary route names for it, and
    nothing else. A secondary with its own bot, or a satellite no route names, keeps its own map."""
    from pathlib import Path

    import yaml

    from cron.scheduler_provider import InProcessCronScheduler
    from gateway.config import Platform
    from hermes_constants import get_hermes_home

    root = tmp_path / "root"
    homes = {name: root / "profiles" / name for name in ("home-ops", "planning", "lonely")}
    for home in (root, *homes.values()):
        (home / "cron").mkdir(parents=True)
    (root / "config.yaml").write_text(yaml.safe_dump({"gateway": {
        "multiplex_profiles": True,
        "profile_routes": [
            {"name": "owner-reports", "platform": "telegram", "chat_id": "640466638",
             "profile": "planning", "delivery_only": True},
            {"name": "ops", "platform": "telegram", "chat_id": "-100777", "profile": "home-ops"},
        ],
    }}), encoding="utf-8")
    monkeypatch.setattr("hermes_constants.get_default_hermes_root", lambda: root)

    primary_bot, ops_bot = object(), object()
    handed = {}

    def _tracking_tick(*args, **kwargs):
        handed.setdefault(Path(get_hermes_home()).name, kwargs["adapters"])
        return 0

    stop = threading.Event()
    with patch("cron.scheduler.tick", side_effect=_tracking_tick), \
         patch("cron.jobs.record_ticker_heartbeat", lambda **kw: None):
        t = threading.Thread(target=InProcessCronScheduler().start, args=(stop,), kwargs={
            "interval": 0, "profile_homes": [(None, root), *homes.items()],
            "adapters": {Platform.TELEGRAM: primary_bot},
            "profile_adapters": {"home-ops": {Platform.TELEGRAM: ops_bot}, "planning": {}, "lonely": {}},
            "default_profile": None,
        }, daemon=True)
        t.start()
        assert _wait_until(lambda: len(handed) >= 4), f"ticked only {sorted(handed)}"
        stop.set()
        t.join(timeout=5)

    assert not t.is_alive()
    shared = handed["planning"]
    assert shared.get(Platform.TELEGRAM, {"chat_id": "640466638"}) is primary_bot
    assert shared.get(Platform.TELEGRAM, {"chat_id": "-100777"}) is None  # another profile's chat
    assert shared.get(Platform.TELEGRAM, {"chat_id": "555000111"}) is None
    assert shared.get(Platform.TELEGRAM) is None  # never lent without an exact target
    assert handed["root"] == {Platform.TELEGRAM: primary_bot}
    assert handed["home-ops"] == {Platform.TELEGRAM: ops_bot}
    assert handed["lonely"] == {}


# ── #60703: a webhook fire claim deferred by the jobs lock held elsewhere ────

_LOCK_HOLDER = """
import sys
from cron import jobs
with jobs._jobs_lock(require_file=True):
    print("held", flush=True)
    sys.stdin.readline()
"""


@contextlib.contextmanager
def _jobs_lock_held_elsewhere(home):
    """Another OS process holds the real ``.jobs.lock`` of ``home``'s store throughout."""
    child = subprocess.Popen(
        [sys.executable, "-c", _LOCK_HOLDER], cwd=Path(__file__).resolve().parents[2],
        env={**os.environ, "HERMES_HOME": str(home)},
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
    )
    try:
        assert child.stdout.readline().strip() == "held"
        yield
    finally:
        if child.poll() is None:
            child.stdin.write("go\n")
            child.stdin.flush()
        assert child.wait(timeout=30) == 0


def _rewrite_row(jobs, job_id, change):
    data = json.loads(jobs.JOBS_FILE.read_text(encoding="utf-8"))
    rows = data["jobs"] if isinstance(data, dict) else data
    change(next(row for row in rows if row["id"] == job_id))
    jobs.JOBS_FILE.write_text(json.dumps(data), encoding="utf-8")


@pytest.fixture
def owed_store(monkeypatch):
    """This test's job store and ledger in the temp HERMES_HOME, with another job still
    owing a booking (#60703): a save made without the cross-process lock is deferred."""
    from cron import executions, jobs

    home = Path(os.environ["HERMES_HOME"]).resolve()
    for name in ("_advanced", "_fire_writes", "_pending_undos"):
        monkeypatch.setattr(jobs, name, {})
    monkeypatch.setattr(executions, "_owed_bookings", {})
    monkeypatch.setattr(executions, "_owed_unstarted", set())
    monkeypatch.setattr(jobs, "CRON_DIR", home / "cron")
    monkeypatch.setattr(jobs, "JOBS_FILE", home / "cron" / "jobs.json")
    monkeypatch.setattr(jobs, "OUTPUT_DIR", home / "cron" / "output")
    owed = jobs.create_job("Report on the Project", "30m", name="Dated report", deliver="local")
    claimed_at = datetime.now(timezone.utc).isoformat()
    _rewrite_row(jobs, owed["id"], lambda row: row.update(fire_claim={"at": claimed_at, "by": "fire-owner"}))
    executions._owed_bookings[(owed["id"], "fire-owner")] = (
        (True, None), {"expected_fire_owner": "fire-owner"}, jobs._current_cron_store(),
    )
    monkeypatch.setattr(jobs, "_JOBS_LOCK_TIMEOUT_SECONDS", 0.3)
    return home


def _due_report(jobs, schedule):
    """A due job of this store: ``every 30m`` is recurring, ``30m`` one-time."""
    job = jobs.create_job("Another report", schedule, name="Other report", deliver="local")
    due = (datetime.now(timezone.utc) - timedelta(seconds=5)).isoformat()

    def make_due(row):
        row["next_run_at"] = due
        if row["schedule"]["kind"] == "once":
            row["schedule"]["run_at"] = due

    _rewrite_row(jobs, job["id"], make_due)
    return jobs.get_job(job["id"])


def _chronos_like():
    """A split-fire provider on the inherited ``claim_fire``; its fire is only recorded."""
    from cron.scheduler_provider import InProcessCronScheduler

    class ChronosLike(InProcessCronScheduler):
        def __init__(self):
            self.fired = []
            self.dispatched = threading.Event()

        @property
        def name(self):
            return "chronos"

        def fire_claimed(self, claimed_job, *, adapters=None, loop=None, cancel_event=None):
            self.fired.append(claimed_job)
            self.dispatched.set()
            return True

    return ChronosLike()


def _cron_fire_app(monkeypatch, provider):
    from aiohttp import web

    from gateway.config import PlatformConfig
    from gateway.platforms.api_server import APIServerAdapter, cors_middleware

    monkeypatch.setattr("cron.scheduler_provider.resolve_cron_scheduler", lambda: provider)
    monkeypatch.setattr(
        "plugins.cron_providers.chronos.verify.get_fire_verifier",
        lambda: (lambda **kw: {"purpose": "cron_fire"}),
    )
    adapter = APIServerAdapter(PlatformConfig(enabled=True, extra={"key": "sk-secret"}))
    app = web.Application(middlewares=[cors_middleware])
    app["api_server_adapter"] = adapter
    app.router.add_post("/api/cron/fire", adapter._handle_cron_fire)
    return app


async def _fire(cli, job_id):
    response = await cli.post(
        "/api/cron/fire", headers={"Authorization": "Bearer good"}, json={"job_id": job_id},
    )
    return response.status, await response.json()


@pytest.mark.linux_only
@pytest.mark.asyncio
@pytest.mark.parametrize("schedule", ["every 30m", "30m"], ids=["recurring", "one-time"])
async def test_webhook_deferred_fire_claim_is_retryable_503_not_duplicate(owed_store, monkeypatch, schedule):
    """#60703: another process holding the jobs lock defers the webhook's store claim.
    That is a transient failure, the retryable 503, never a duplicate: only this
    request's never-started row is removed, no other row (not even one an earlier
    dispatch still owes removal) or the job is touched, and the occurrence stays due,
    so the redelivery claims and dispatches it."""
    from aiohttp.test_utils import TestClient, TestServer

    from cron import executions, jobs

    job = _due_report(jobs, schedule)
    executions.create_execution(job["id"], source="chronos")  # this process's, still in flight
    elsewhere = executions.create_execution(job["id"], source="chronos")
    with contextlib.closing(sqlite3.connect(executions._ledger_path())) as conn, conn:
        conn.execute("UPDATE executions SET process_id='another-process', pid=1 WHERE id=?", (elsewhere["id"],))
    stored_by_main = executions.create_execution(job["id"], source="chronos")  # main's record of a deferral
    executions.finish_execution(stored_by_main["id"], success=False, error="Fire claim was not acquired")
    # An earlier dispatch's never-started row whose removal a busy ledger refused: owed
    # to the owner's retry (_retry_unstarted_deletes), not this request's to remove.
    earlier = executions.create_execution(job["id"], source="chronos")
    earlier_owed = (str(executions._ledger_path()), earlier["id"])
    executions._owed_unstarted.add(earlier_owed)
    rows_before = executions.list_executions(job_id=job["id"], include_owner_manual=True)
    store_before = jobs.JOBS_FILE.read_bytes()
    provider = _chronos_like()

    async with TestClient(TestServer(_cron_fire_app(monkeypatch, provider))) as cli:
        with _jobs_lock_held_elsewhere(owed_store):
            assert await _fire(cli, job["id"]) == (503, {"error": "cron fire admission failed", "job_id": job["id"]})
        assert jobs.JOBS_FILE.read_bytes() == store_before
        assert executions.list_executions(job_id=job["id"], include_owner_manual=True) == rows_before
        assert provider.fired == [] and executions._owed_unstarted == {earlier_owed}

        assert await _fire(cli, job["id"]) == (202, {"status": "accepted", "job_id": job["id"]})
        assert await asyncio.to_thread(provider.dispatched.wait, 5)

    [claimed] = provider.fired
    assert executions.get_execution(claimed["execution_id"])["status"] == "claimed"
    stored = jobs.get_job(job["id"])
    assert stored["fire_claim"] == claimed["fire_claim"]
    if schedule == "30m":
        assert stored["next_run_at"] == job["next_run_at"]  # the same one-time occurrence
    else:
        assert datetime.fromisoformat(stored["next_run_at"]) > datetime.fromisoformat(job["next_run_at"])


@pytest.mark.linux_only
@pytest.mark.asyncio
async def test_webhook_healthy_fire_then_true_duplicate_unchanged(owed_store, monkeypatch):
    """Without contention the delivery is accepted and dispatched, and a redelivery of
    the same fire is the true duplicate (200), its row closed failed, as on main."""
    from aiohttp.test_utils import TestClient, TestServer

    from cron import executions, jobs

    job = _due_report(jobs, "every 30m")
    provider = _chronos_like()
    async with TestClient(TestServer(_cron_fire_app(monkeypatch, provider))) as cli:
        assert await _fire(cli, job["id"]) == (202, {"status": "accepted", "job_id": job["id"]})
        assert await asyncio.to_thread(provider.dispatched.wait, 5)
        assert await _fire(cli, job["id"]) == (200, {"status": "duplicate", "job_id": job["id"]})

    [claimed] = provider.fired
    rows = {row["id"]: row for row in executions.list_executions(job_id=job["id"], include_owner_manual=True)}
    assert rows.pop(claimed["execution_id"])["status"] == "claimed"
    [duplicate] = rows.values()
    assert (duplicate["status"], duplicate["error"]) == ("failed", "Fire claim was not acquired")
    assert executions._owed_unstarted == set()


@pytest.mark.linux_only
@pytest.mark.asyncio
@pytest.mark.parametrize("lost", ["fresh-claim", "paused", "removed"])
async def test_webhook_lost_claim_under_held_lock_stays_duplicate(owed_store, monkeypatch, lost):
    """A claim lost before any save (a fresh claim elsewhere, a paused or a removed job)
    is the duplicate it was on main, even while the jobs lock is held elsewhere. Its
    real outcome, False, is zero and equal to _CLAIM_DEFERRED, yet not it."""
    from aiohttp.test_utils import TestClient, TestServer

    from cron import executions, jobs

    job = _due_report(jobs, "every 30m")
    {"fresh-claim": jobs.claim_job_for_fire, "paused": jobs.pause_job, "removed": jobs.remove_job}[lost](job["id"])
    store_before = jobs.JOBS_FILE.read_bytes()
    provider = _chronos_like()
    async with TestClient(TestServer(_cron_fire_app(monkeypatch, provider))) as cli:
        with _jobs_lock_held_elsewhere(owed_store):
            outcome = jobs.claim_job_for_fire(job["id"], return_job=True)
            assert outcome is False and outcome == jobs._CLAIM_DEFERRED == 0
            assert await _fire(cli, job["id"]) == (200, {"status": "duplicate", "job_id": job["id"]})

    [row] = executions.list_executions(job_id=job["id"], include_owner_manual=True)
    assert (row["status"], row["error"]) == ("failed", "Fire claim was not acquired")
    assert jobs.JOBS_FILE.read_bytes() == store_before
    assert provider.fired == [] and executions._owed_unstarted == set()


@pytest.mark.linux_only
def test_deferred_claim_row_the_busy_ledger_refuses_stays_owed_then_goes(owed_store, monkeypatch):
    """The ledger write fails after its open succeeded (another writer holds it): the
    deferred request still fails transiently, and its never-started row stays owed to
    that ledger, never closed with a result, until a later retry removes it."""
    from cron import executions, jobs

    job = _due_report(jobs, "every 30m")
    ledger = executions._ledger_path()
    real_create = executions.create_execution
    writers = []

    def create_then_hold_ledger(job_id, **kwargs):
        row = real_create(job_id, **kwargs)
        writers.append(sqlite3.connect(ledger, isolation_level=None))
        writers[-1].execute("BEGIN IMMEDIATE")
        return row

    monkeypatch.setattr(executions, "create_execution", create_then_hold_ledger)
    try:
        with _jobs_lock_held_elsewhere(owed_store), pytest.raises(jobs._SaveDeferred):
            _chronos_like().claim_fire(job["id"])
    finally:
        for writer in writers:
            writer.close()

    [row] = executions.list_executions(job_id=job["id"], include_owner_manual=True)
    assert row["status"] == "claimed"
    assert executions._owed_unstarted == {(str(ledger), row["id"])}
    executions.recover_interrupted_executions()
    assert executions.list_executions(job_id=job["id"], include_owner_manual=True) == []
    assert executions._owed_unstarted == set()


@pytest.mark.linux_only
def test_deferred_claim_keeps_its_row_once_started(owed_store, monkeypatch):
    """The removal is guarded: a row no longer the never-started claim (here already
    running) is kept, and nothing stays owed for it."""
    from cron import executions, jobs

    job = _due_report(jobs, "every 30m")
    real_create = executions.create_execution

    def create_then_start(job_id, **kwargs):
        row = real_create(job_id, **kwargs)
        executions.mark_execution_running(row["id"])
        return row

    monkeypatch.setattr(executions, "create_execution", create_then_start)
    with _jobs_lock_held_elsewhere(owed_store), pytest.raises(jobs._SaveDeferred):
        _chronos_like().claim_fire(job["id"])

    [row] = executions.list_executions(job_id=job["id"], include_owner_manual=True)
    assert row["status"] == "running"
    assert executions._owed_unstarted == set()


@pytest.mark.linux_only
def test_deferred_claim_row_already_gone_is_no_error(owed_store, monkeypatch):
    """A provisional row already missing at the cleanup (another retry removed it) is no
    error: the deferral still fails transiently and nothing stays owed for it."""
    from cron import executions, jobs

    job = _due_report(jobs, "every 30m")
    real_create = executions.create_execution

    def create_then_lose(job_id, **kwargs):
        row = real_create(job_id, **kwargs)
        with contextlib.closing(sqlite3.connect(executions._ledger_path())) as conn, conn:
            conn.execute("DELETE FROM executions WHERE id=?", (row["id"],))
        return row

    monkeypatch.setattr(executions, "create_execution", create_then_lose)
    with _jobs_lock_held_elsewhere(owed_store), pytest.raises(jobs._SaveDeferred):
        _chronos_like().claim_fire(job["id"])

    assert executions.list_executions(job_id=job["id"], include_owner_manual=True) == []
    assert executions._owed_unstarted == set()


@pytest.mark.linux_only
def test_deferred_claim_keeps_the_ticks_recorded_advance(owed_store):
    """The deferred webhook claim undoes nothing it did not write: the tick's recorded
    advance of the job (_advanced, which _undo_unstarted_fire would pop and undo) stays
    for the tick's own dispatch, and the store keeps the tick's next_run_at."""
    from cron import executions, jobs

    job = _due_report(jobs, "every 30m")
    assert jobs.advance_next_runs([job["id"]]) == 1  # the in-process tick's advance
    recorded = dict(jobs._advanced)
    store_before = jobs.JOBS_FILE.read_bytes()
    with _jobs_lock_held_elsewhere(owed_store), pytest.raises(jobs._SaveDeferred):
        _chronos_like().claim_fire(job["id"])

    assert list(recorded) == [(jobs._current_cron_store(), job["id"])]
    assert jobs._advanced == recorded
    assert jobs.JOBS_FILE.read_bytes() == store_before
    assert executions.list_executions(job_id=job["id"], include_owner_manual=True) == []


@pytest.mark.linux_only
def test_claim_fire_store_read_that_raises_is_not_a_deferral(owed_store):
    """A store read that raises (EIO) is an error, not a deferral, even under the held
    lock: the row is closed failed with it and it propagates, as on main."""
    from cron import executions, jobs

    job = _due_report(jobs, "every 30m")
    with _jobs_lock_held_elsewhere(owed_store), \
         patch.object(jobs, "load_jobs", side_effect=OSError(errno.EIO, "Input/output error")), \
         pytest.raises(OSError, match="Input/output error") as raised:
        _chronos_like().claim_fire(job["id"])

    assert raised.type is OSError
    [row] = executions.list_executions(job_id=job["id"], include_owner_manual=True)
    assert (row["status"], row["error"]) == (
        "failed", "Fire claim failed before dispatch: OSError: [Errno 5] Input/output error",
    )
    assert executions._owed_unstarted == set()


@pytest.mark.linux_only
def test_fire_due_deferred_claim_raises_never_a_lost_claim(owed_store):
    """fire_due (the dashboard trigger's path) raises the deferral, a transient failure,
    instead of returning False, which reads as a claim another scheduler won; the
    occurrence stays due and the next call fires it."""
    from cron import executions, jobs

    job = _due_report(jobs, "30m")
    store_before = jobs.JOBS_FILE.read_bytes()
    provider = _chronos_like()
    with _jobs_lock_held_elsewhere(owed_store), pytest.raises(jobs._SaveDeferred):
        provider.fire_due(job["id"])
    assert jobs.JOBS_FILE.read_bytes() == store_before
    assert executions.list_executions(job_id=job["id"], include_owner_manual=True) == []
    assert provider.fired == [] and executions._owed_unstarted == set()

    assert provider.fire_due(job["id"]) is True
    [claimed] = provider.fired
    assert (claimed["id"], claimed["next_run_at"]) == (job["id"], job["next_run_at"])


@pytest.mark.linux_only
def test_misfire_catch_up_skips_a_deferred_claim_and_fires_it_on_a_later_pass(owed_store, monkeypatch, caplog):
    """The misfire backstop logs a deferred claim like any failed catch-up and moves on:
    nothing fired or written, no row left, the job still overdue; the next pass fires it."""
    from cron import executions, jobs
    from cron import scheduler_provider as sp

    class External(sp.CronScheduler):  # the sweep skips the in-process ticker
        def __init__(self):
            self.fired = []
            self.dispatched = threading.Event()

        @property
        def name(self):
            return "chronos"

        def start(self, stop_event, **kw):  # pragma: no cover - unused
            return None

        def fire_claimed(self, claimed_job, *, adapters=None, loop=None, cancel_event=None):
            self.fired.append(claimed_job)
            self.dispatched.set()
            return True

    monkeypatch.setattr(sp, "_misfire_grace_minutes", lambda: 1.0)
    job = _due_report(jobs, "every 30m")
    later = datetime.now(timezone.utc) + timedelta(minutes=2)  # past the grace for this job only
    store_before = jobs.JOBS_FILE.read_bytes()
    provider = External()
    with _jobs_lock_held_elsewhere(owed_store), caplog.at_level("WARNING", logger="cron.scheduler_provider"):
        assert sp.fire_overdue_jobs(provider, now=later) == 0
    assert f"Misfire catch-up failed for job {job['id']}: _SaveDeferred: " in caplog.text
    assert jobs.JOBS_FILE.read_bytes() == store_before
    assert executions.list_executions(job_id=job["id"], include_owner_manual=True) == []
    assert provider.fired == [] and executions._owed_unstarted == set()

    assert sp.fire_overdue_jobs(provider, now=later) == 1
    assert provider.dispatched.wait(5)
    [claimed] = provider.fired
    assert claimed["id"] == job["id"]
    assert executions.get_execution(claimed["execution_id"])["status"] == "claimed"
