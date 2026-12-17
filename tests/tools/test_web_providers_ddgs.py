"""Tests for the DuckDuckGo (ddgs) web search provider.

Covers:
- DDGSWebSearchProvider.is_available() — reflects package importability
- DDGSWebSearchProvider.search() — happy path, missing package, runtime error
- Result normalization (title, url, description, position)
- Process-isolated timeout / interrupt / GIL-hold / reap (#68096)
- _is_backend_available("ddgs") / _get_backend() integration
- web_extract returns a search-only error when ddgs is active
- Routing: an installed ddgs package means available, not chosen (real dispatcher + tool discovery)
"""
from __future__ import annotations

import json
import sys
import time
import types

import pytest

from tests.tools.conftest import register_all_web_providers


def _install_fake_ddgs(monkeypatch, *, text_results=None, text_raises=None, text_sleep=None):
    """Install a stub ``ddgs`` module in sys.modules for the duration of a test.

    ``text_results``: iterable of dicts to yield from DDGS().text(...).
    ``text_raises``: if set, DDGS().text raises this exception instead.
    ``text_sleep``: if set, DDGS().text blocks for this many seconds before
        yielding — simulates a hung/slow search for the timeout test.
    """
    import time as _time

    fake = types.ModuleType("ddgs")

    class _FakeDDGS:
        def __init__(self, **kwargs):
            # Accept timeout= (and any other constructor kwargs) — the provider
            # now passes DDGS(timeout=10).
            pass
        def __enter__(self):
            return self
        def __exit__(self, *_a):
            return False
        def text(self, query, max_results=5):
            if text_sleep is not None:
                _time.sleep(text_sleep)
            if text_raises is not None:
                raise text_raises
            for hit in (text_results or []):
                yield hit

    fake.DDGS = _FakeDDGS
    monkeypatch.setitem(sys.modules, "ddgs", fake)
    return fake


def _force_inprocess_search(monkeypatch, prov):
    """Route bounded search through the in-process helper.

    Happy-path unit tests install a fake ``ddgs`` in the parent interpreter;
    spawn workers would not see that fake. Isolation behavior is covered by
    dedicated process tests below.
    """
    monkeypatch.setattr(
        prov,
        "_run_ddgs_search_bounded",
        lambda query, safe_limit: prov._run_ddgs_search(query, safe_limit),
        raising=True,
    )


# ---------------------------------------------------------------------------
# DDGSWebSearchProvider unit tests
# ---------------------------------------------------------------------------


class TestDDGSProviderIsConfigured:
    def test_configured_when_package_importable(self, monkeypatch):
        _install_fake_ddgs(monkeypatch)
        # Drop any cached ``plugins.web.ddgs.provider`` so is_configured re-imports ddgs fresh
        monkeypatch.delitem(sys.modules, "plugins.web.ddgs.provider", raising=False)
        from plugins.web.ddgs.provider import DDGSWebSearchProvider
        assert DDGSWebSearchProvider().is_available() is True


    def test_implements_web_search_provider(self):
        from agent.web_search_provider import WebSearchProvider
        from plugins.web.ddgs.provider import DDGSWebSearchProvider
        assert issubclass(DDGSWebSearchProvider, WebSearchProvider)


class TestDDGSProviderSearch:
    def test_happy_path_normalizes_results(self, monkeypatch):
        _install_fake_ddgs(monkeypatch, text_results=[
            {"title": "A", "href": "https://a.example.com", "body": "desc A"},
            {"title": "B", "href": "https://b.example.com", "body": "desc B"},
            {"title": "C", "href": "https://c.example.com", "body": "desc C"},
        ])
        import plugins.web.ddgs.provider as prov
        _force_inprocess_search(monkeypatch, prov)

        result = prov.DDGSWebSearchProvider().search("q", limit=5)

        assert result["success"] is True
        web = result["data"]["web"]
        assert len(web) == 3
        assert web[0] == {"title": "A", "url": "https://a.example.com", "description": "desc A", "position": 1}
        assert web[2]["position"] == 3


    def test_empty_results(self, monkeypatch):
        _install_fake_ddgs(monkeypatch, text_results=[])
        import plugins.web.ddgs.provider as prov
        _force_inprocess_search(monkeypatch, prov)

        result = prov.DDGSWebSearchProvider().search("nothing", limit=5)
        assert result["success"] is True
        assert result["data"]["web"] == []

    @pytest.mark.live_system_guard_bypass
    def test_hung_search_times_out_and_returns_failure(self, monkeypatch):
        """#36776 / #68096: a hung worker must be bounded by the wall-clock
        timeout and reaped — even when the child never returns to Python."""
        _install_fake_ddgs(monkeypatch)
        import plugins.web.ddgs.provider as prov

        monkeypatch.setattr(prov, "_test_hook", "sleep", raising=True)
        monkeypatch.setattr(prov, "_SEARCH_TIMEOUT_SECS", 0.4, raising=True)
        monkeypatch.setattr(prov, "_TERMINATE_GRACE_SECS", 0.5, raising=True)
        monkeypatch.setattr("tools.interrupt.is_interrupted", lambda: False)

        start = time.monotonic()
        result = prov.DDGSWebSearchProvider().search("hangs forever", limit=5)
        elapsed = time.monotonic() - start

        assert result["success"] is False
        assert "timed out" in result["error"].lower()
        assert elapsed < 5.0, f"search did not return promptly ({elapsed:.1f}s)"
        _assert_worker_reaped(prov)

    def test_fast_search_not_affected_by_timeout_wrapper(self, monkeypatch):
        """Happy-path guard: the timeout wrapper must not break a normal,
        fast search — results flow through unchanged."""
        _install_fake_ddgs(
            monkeypatch,
            text_results=[{"title": "T", "href": "https://e.com", "body": "B"}],
        )
        import plugins.web.ddgs.provider as prov
        _force_inprocess_search(monkeypatch, prov)

        result = prov.DDGSWebSearchProvider().search("q", limit=5)
        assert result["success"] is True
        assert result["data"]["web"][0]["url"] == "https://e.com"
        assert result["data"]["web"][0]["title"] == "T"


# ---------------------------------------------------------------------------
# Process isolation (#68096)
# ---------------------------------------------------------------------------


def _assert_worker_reaped(prov) -> None:
    """Assert the last DDGS worker process has exited."""
    proc = prov._last_worker_proc
    assert proc is not None, "expected a DDGS worker process to have been started"
    assert proc.poll() is not None, (
        f"DDGS worker still alive (pid={proc.pid}, returncode={proc.returncode})"
    )


@pytest.mark.live_system_guard_bypass
class TestDDGSProcessIsolation:
    def test_gil_holding_worker_times_out_and_is_reaped(self, monkeypatch):
        """#68096: parent deadline still fires when the child holds its GIL."""
        _install_fake_ddgs(monkeypatch)
        import plugins.web.ddgs.provider as prov

        monkeypatch.setattr(prov, "_test_hook", "gil", raising=True)
        monkeypatch.setattr(prov, "_SEARCH_TIMEOUT_SECS", 0.5, raising=True)
        monkeypatch.setattr(prov, "_TERMINATE_GRACE_SECS", 0.5, raising=True)
        monkeypatch.setattr("tools.interrupt.is_interrupted", lambda: False)

        start = time.monotonic()
        result = prov.DDGSWebSearchProvider().search("gil hold", limit=5)
        elapsed = time.monotonic() - start

        assert result["success"] is False
        assert "timed out" in result["error"].lower()
        assert elapsed < 5.0, f"GIL-hold search did not time out promptly ({elapsed:.1f}s)"
        _assert_worker_reaped(prov)

    def test_interrupt_terminates_worker_promptly(self, monkeypatch):
        """TUI/gateway interrupt must kill the DDGS child before the deadline."""
        _install_fake_ddgs(monkeypatch)
        import plugins.web.ddgs.provider as prov

        # Flip interrupt after the first poll so the wait loop observes it.
        calls = {"n": 0}

        def _interrupt_after_poll():
            calls["n"] += 1
            return calls["n"] >= 2

        monkeypatch.setattr(prov, "_test_hook", "sleep", raising=True)
        monkeypatch.setattr(prov, "_SEARCH_TIMEOUT_SECS", 30, raising=True)
        monkeypatch.setattr(prov, "_TERMINATE_GRACE_SECS", 0.5, raising=True)
        monkeypatch.setattr("tools.interrupt.is_interrupted", _interrupt_after_poll)

        start = time.monotonic()
        result = prov.DDGSWebSearchProvider().search("interrupt me", limit=5)
        elapsed = time.monotonic() - start

        assert result["success"] is False
        assert "interrupted" in result["error"].lower()
        assert elapsed < 5.0, f"interrupt did not return promptly ({elapsed:.1f}s)"
        _assert_worker_reaped(prov)


    def test_no_orphan_after_successful_search(self, monkeypatch):
        _install_fake_ddgs(monkeypatch)
        import plugins.web.ddgs.provider as prov

        monkeypatch.setattr(prov, "_test_hook", "empty", raising=True)
        monkeypatch.setattr("tools.interrupt.is_interrupted", lambda: False)

        result = prov.DDGSWebSearchProvider().search("q", limit=5)
        assert result["success"] is True
        _assert_worker_reaped(prov)

# ---------------------------------------------------------------------------
# Integration: _is_backend_available / _get_backend / check_web_api_key
# ---------------------------------------------------------------------------


class TestDDGSBackendWiring:
    def test_is_backend_available_true_when_package_importable(self, monkeypatch):
        from tools import web_tools
        monkeypatch.setattr(web_tools, "_ddgs_package_importable", lambda: True)
        assert web_tools._is_backend_available("ddgs") is True


    def test_auto_detect_picks_ddgs_as_last_resort(self, monkeypatch):
        from tools import web_tools
        monkeypatch.setattr(web_tools, "_load_web_config", lambda: {})
        for key in ("FIRECRAWL_API_KEY", "FIRECRAWL_API_URL", "PARALLEL_API_KEY",
                    "EXA_API_KEY", "SEARXNG_URL", "BRAVE_SEARCH_API_KEY", "KEENABLE_API_KEY"):
            monkeypatch.delenv(key, raising=False)
        monkeypatch.setattr(web_tools, "_is_tool_gateway_ready", lambda: False)
        monkeypatch.setattr(web_tools, "_ddgs_package_importable", lambda: True)
        assert web_tools._get_backend() == "ddgs"

    def test_check_web_api_key_true_when_ddgs_configured(self, monkeypatch):
        from tools import web_tools
        monkeypatch.setattr(web_tools, "_load_web_config", lambda: {"backend": "ddgs"})
        monkeypatch.setattr(web_tools, "_ddgs_package_importable", lambda: True)
        assert web_tools.check_web_api_key() is True


# ---------------------------------------------------------------------------
# ddgs is search-only: web_extract returns a clear error
# ---------------------------------------------------------------------------


class TestDDGSSearchOnlyErrors:
    _register_providers = staticmethod(register_all_web_providers)

    @pytest.fixture(autouse=True)
    def _populate_web_registry(self):
        self._register_providers()
        yield
        from agent.web_search_registry import _reset_for_tests
        _reset_for_tests()

    def test_web_extract_returns_search_only_error(self, monkeypatch):
        import asyncio
        from tools import web_tools

        monkeypatch.setattr(web_tools, "_load_web_config", lambda: {"backend": "ddgs"})
        monkeypatch.setattr(web_tools, "_ddgs_package_importable", lambda: True)
        monkeypatch.setattr(web_tools, "_is_tool_gateway_ready", lambda: False)
        async def _allow_ssrf(_url: str) -> bool:
            return True

        monkeypatch.setattr(web_tools, "async_is_safe_url", _allow_ssrf)
        monkeypatch.setattr("tools.interrupt.is_interrupted", lambda: False, raising=False)

        result_str = asyncio.get_event_loop().run_until_complete(
            web_tools.web_extract_tool(["https://example.com"])
        )
        result = json.loads(result_str)
        assert result["success"] is False
        assert "search-only" in result["error"].lower()
        assert "duckduckgo" in result["error"].lower() or "ddgs" in result["error"].lower()


# ---------------------------------------------------------------------------
# Routing: an installed ddgs package means available, not chosen. Package presence
# may auto-select ddgs only while web.keyless_fallback is on; with it off only an
# explicit web.backend / web.search_backend pick counts. Extraction autodetect never
# lands on a search-only backend; an explicit pick keeps the search-only error.
# ---------------------------------------------------------------------------

_WEB_CREDENTIAL_ENV = (
    "TAVILY_API_KEY", "PERPLEXITY_API_KEY", "EXA_API_KEY", "PARALLEL_API_KEY", "KEENABLE_API_KEY",
    "FIRECRAWL_API_KEY", "FIRECRAWL_API_URL", "FIRECRAWL_GATEWAY_URL", "TOOL_GATEWAY_DOMAIN",
    "TOOL_GATEWAY_SCHEME", "TOOL_GATEWAY_USER_TOKEN", "SEARXNG_URL", "BRAVE_SEARCH_API_KEY", "XAI_API_KEY",
)
# The existing message the card names; everything else is compared ddgs-present vs ddgs-absent.
_DDGS_SEARCH_ONLY_ERROR = "DuckDuckGo (ddgs) is a search-only backend and cannot extract URL content"
_WEB_TOOLS = {"web_search", "web_extract"}

_T1 = {"web": {"keyless_fallback": True}}
_T2 = {"web": {"keyless_fallback": False}}
_T3 = {"web": {"keyless_fallback": False, "search_backend": "ddgs"}}
_T4A = {"web": {"backend": "ddgs"}}
_T4B = {"web": {"extract_backend": "ddgs"}}


class TestDDGSRoutingAvailableNotChosen:
    """Each observation is a fresh profile (HERMES_HOME + real config.yaml) driven through
    model_tools tool discovery and handle_function_call. The package is simulated through
    both presence checks; the ddgs worker, the keyless vendor calls and every socket are stubbed."""

    @pytest.fixture(autouse=True)
    def _routing_env(self, monkeypatch, tmp_path):
        import socket

        import plugins.web.keyless_mcp as keyless_mcp
        from agent.web_search_registry import _reset_for_tests, register_provider
        from plugins.web.keenable.provider import KeenableWebSearchProvider
        from plugins.web.perplexity.provider import PerplexityWebSearchProvider
        from tools import web_tools

        for key in _WEB_CREDENTIAL_ENV:
            monkeypatch.delenv(key, raising=False)
        # Real plugin discovery first, so a first-time discovery cannot re-register mid-test;
        # then pin the full bundled set (an earlier test class may have reset the registry).
        web_tools._ensure_web_plugins_loaded()
        register_all_web_providers()
        for cls in (KeenableWebSearchProvider, PerplexityWebSearchProvider):
            register_provider(cls())
        import plugins.web.ddgs.provider as ddgs_provider

        self.reached, self.leaks = [], []

        def _ddgs_worker(query, safe_limit):
            self.reached.append("ddgs-worker")
            return [{"title": "DDG", "url": "https://ddg.example/hit", "description": "d", "position": 1}]

        def _keyless_extractor(vendor):
            def _extract(urls):
                self.reached.append(f"keyless-extract:{vendor}")
                return [{"url": u, "title": "T", "content": f"page via {vendor}", "error": None} for u in urls]
            return _extract

        def _keyless_searcher(vendor):
            def _search(query, limit):
                self.reached.append(f"keyless-search:{vendor}")
                hit = {"title": "K", "url": "https://keyless.example/hit", "description": "d", "position": 1}
                return {"success": True, "data": {"web": [hit]}}
            return _search

        def _blocked(*_args, **_kwargs):
            self.leaks.append(_args[1:] or _args)
            raise OSError("network blocked by test")

        monkeypatch.setattr(ddgs_provider, "_run_ddgs_search_bounded", _ddgs_worker)
        for vendor in keyless_mcp._KEYLESS_RING:
            monkeypatch.setitem(keyless_mcp._KEYLESS_EXTRACTORS, vendor, _keyless_extractor(vendor))
            monkeypatch.setitem(keyless_mcp._KEYLESS_SEARCHERS, vendor, _keyless_searcher(vendor))
        monkeypatch.setattr(keyless_mcp, "mcp_call", _blocked)
        monkeypatch.setattr(keyless_mcp, "_keenable_request", _blocked)
        monkeypatch.setattr(socket.socket, "connect", _blocked)
        monkeypatch.setattr(socket, "create_connection", _blocked)

        async def _allow_ssrf(_url):
            return True

        monkeypatch.setattr(web_tools, "async_is_safe_url", _allow_ssrf)
        monkeypatch.setattr("tools.interrupt.is_interrupted", lambda: False)
        self._mp, self._tmp, self._homes = monkeypatch, tmp_path, 0
        yield
        assert self.leaks == [], f"an outbound request was attempted: {self.leaks}"
        _reset_for_tests()

    def _profile(self, config, *, ddgs_present: bool, raw_config: str = None) -> None:
        """Fresh HERMES_HOME with a real config.yaml; simulate the package through both presence checks."""
        import yaml

        import model_tools
        import plugins.web.keyless_mcp as keyless_mcp
        from tools import web_tools
        from tools.registry import invalidate_check_fn_cache
        from tools.web_result_cache import search_memo

        self._homes += 1
        home = self._tmp / f"profile-{self._homes}"
        home.mkdir()
        text = raw_config if raw_config is not None else yaml.safe_dump(config, allow_unicode=True)
        (home / "config.yaml").write_text(text, encoding="utf-8")
        self._mp.setenv("HERMES_HOME", str(home))
        self._mp.setattr(web_tools, "_ddgs_package_importable", lambda: ddgs_present)
        if ddgs_present:
            _install_fake_ddgs(self._mp)
        else:
            self._mp.setitem(sys.modules, "ddgs", None)  # `import ddgs` -> ImportError
        invalidate_check_fn_cache()
        model_tools._clear_tool_defs_cache()
        search_memo.clear()
        self._mp.setattr(keyless_mcp, "_ring_cursor", 0)  # same keyless vendor for every observation

    def _observe(self, config, *, ddgs_present: bool, raw_config: str = None) -> dict:
        import model_tools
        import plugins.web.keyless_mcp as keyless_mcp
        from agent.web_search_registry import get_active_search_provider
        from tools import web_tools
        from tools.registry import invalidate_check_fn_cache

        self._profile(config, ddgs_present=ddgs_present, raw_config=raw_config)
        defs = model_tools.get_tool_definitions(enabled_toolsets=["web"], quiet_mode=True)
        exposed = sorted({d["function"]["name"] for d in defs} & _WEB_TOOLS)
        invalidate_check_fn_cache()
        obs = {
            "exposed": exposed,
            "check_web_api_key": web_tools.check_web_api_key(),
            "active_search": getattr(get_active_search_provider(), "name", None),
        }
        del self.reached[:]
        obs["search"] = json.loads(model_tools.handle_function_call("web_search", {"query": "hermes routing"}))
        obs["search_reached"], self.reached[:] = list(self.reached), []
        self._mp.setattr(keyless_mcp, "_ring_cursor", 0)
        obs["extract"] = json.loads(
            model_tools.handle_function_call("web_extract", {"urls": ["https://example.com/page"]})
        )
        obs["extract_reached"], self.reached[:] = list(self.reached), []
        return obs

    @staticmethod
    def _ddgs_availability() -> tuple:
        from plugins.web.ddgs.provider import DDGSWebSearchProvider
        from tools import web_tools
        return web_tools._is_backend_available("ddgs"), DDGSWebSearchProvider().is_available()

    # T1 -----------------------------------------------------------------------------------------
    @pytest.mark.parametrize("config", [_T1, {}, {"web": None}], ids=["keyless-on", "no-web-section", "null-web"])
    def test_t1_keyless_on_extract_reaches_the_keyless_provider_not_the_search_only_error(self, config):
        absent = self._observe(config, ddgs_present=False)
        present = self._observe(config, ddgs_present=True)
        assert absent["extract_reached"] and absent["extract_reached"][0].startswith("keyless-extract:")
        assert present["extract_reached"] == absent["extract_reached"]
        assert present["extract"] == absent["extract"]
        assert _DDGS_SEARCH_ONLY_ERROR not in json.dumps(present["extract"])
        # Keyless on: package presence still autodetects ddgs for search (existing order unchanged).
        assert present["search_reached"] == ["ddgs-worker"]
        assert present["exposed"] == sorted(_WEB_TOOLS)

    # T2 -----------------------------------------------------------------------------------------
    def test_t2_keyless_off_without_a_choice_exposes_no_web_tools_with_ddgs_present(self):
        absent = self._observe(_T2, ddgs_present=False)
        present = self._observe(_T2, ddgs_present=True)
        assert present["exposed"] == absent["exposed"] == []
        assert present["check_web_api_key"] is False
        assert present["active_search"] == absent["active_search"]
        assert present["search"] == absent["search"]
        assert present["search_reached"] == absent["search_reached"] == []
        assert present == absent

    # T3 -----------------------------------------------------------------------------------------
    @pytest.mark.parametrize("keyless", [False, True])
    @pytest.mark.parametrize("key", ["search_backend", "backend"])
    def test_t3_explicit_ddgs_pick_keeps_search_working_whatever_the_keyless_setting(self, key, keyless):
        present = self._observe({"web": {"keyless_fallback": keyless, key: "ddgs"}}, ddgs_present=True)
        assert "web_search" in present["exposed"]
        assert present["check_web_api_key"] is True
        assert present["active_search"] == "ddgs"
        assert present["search"]["success"] is True
        assert present["search_reached"] == ["ddgs-worker"]
        assert self._ddgs_availability() == (True, True)  # R4

    # T4 -----------------------------------------------------------------------------------------
    @pytest.mark.parametrize("keyless", [True, False])
    @pytest.mark.parametrize("config", [_T4A, _T4B], ids=["backend", "extract_backend"])
    def test_t4_explicit_ddgs_pick_keeps_the_search_only_extract_error(self, config, keyless):
        config = {"web": {**config["web"], "keyless_fallback": keyless}}
        present = self._observe(config, ddgs_present=True)
        assert present["extract"]["success"] is False
        assert present["extract"]["error"].startswith(_DDGS_SEARCH_ONLY_ERROR)
        assert present["extract_reached"] == []

    # T5 (passes unchanged on the untouched tree: see TEST_COMPARISON.md) -----------------------
    def test_t5_absent_keyless_on_extracts_and_searches_through_the_keyless_tier(self):
        absent = self._observe(_T1, ddgs_present=False)
        assert absent["exposed"] == sorted(_WEB_TOOLS) and absent["check_web_api_key"] is True
        assert absent["extract"]["results"][0]["error"] is None
        assert absent["extract_reached"] == ["keyless-extract:exa"]
        assert absent["search_reached"] == ["keyless-search:exa"]

    def test_t5_absent_keyless_off_without_a_choice_has_no_web_tools(self):
        absent = self._observe(_T2, ddgs_present=False)
        assert absent["exposed"] == [] and absent["check_web_api_key"] is False
        assert absent["active_search"] is None
        assert "error" in absent["search"] and "data" not in absent["search"]
        assert absent["search_reached"] == absent["extract_reached"] == []

    def test_t5_absent_explicit_search_backend_ddgs_reports_the_missing_package(self):
        absent = self._observe(_T3, ddgs_present=False)
        assert absent["exposed"] == [] and absent["check_web_api_key"] is False
        assert absent["active_search"] == "ddgs"
        assert absent["search"]["success"] is False and "not installed" in absent["search"]["error"]
        assert absent["search_reached"] == []
        assert self._ddgs_availability() == (False, False)

    @pytest.mark.parametrize("config", [_T4A, _T4B], ids=["backend", "extract_backend"])
    def test_t5_absent_explicit_ddgs_pick_keeps_the_search_only_extract_error(self, config):
        absent = self._observe(config, ddgs_present=False)
        assert absent["extract"]["error"].startswith(_DDGS_SEARCH_ONLY_ERROR)
        assert absent["extract_reached"] == []

    # Edge cases of the new reads ----------------------------------------------------------------
    @pytest.mark.parametrize(
        "web",
        [
            {"keyless_fallback": False, "backend": "", "search_backend": "   "},
            {"keyless_fallback": False, "backend": None, "search_backend": None},
            {"keyless_fallback": False, "search_backend": "ddgs\x00"},
            {"keyless_fallback": False, "search_backend": "ｄｄｇｓ"},
        ],
        ids=["blank", "null", "nul-suffix", "fullwidth"],
    )
    def test_keyless_off_values_that_do_not_name_ddgs_are_no_choice(self, web):
        absent = self._observe({"web": web}, ddgs_present=False)
        present = self._observe({"web": web}, ddgs_present=True)
        assert present == absent
        assert "ddgs-worker" not in present["search_reached"]

    @pytest.mark.parametrize("value", ["  DDGS ", "Ddgs"])
    def test_keyless_off_cased_or_padded_ddgs_pick_counts_as_read_by_the_dispatcher(self, value):
        present = self._observe({"web": {"keyless_fallback": False, "search_backend": value}}, ddgs_present=True)
        assert "web_search" in present["exposed"]
        assert present["search_reached"] == ["ddgs-worker"]
        assert self._ddgs_availability() == (True, True)

    @pytest.mark.parametrize(
        "raw",
        [
            'web:\n  keyless_fallback: "false"\n', "web:\n  keyless_fallback: 0\n", "web:\n  keyless_fallback: -1\n",
            "web: [unclosed\n", "\x00\x01 not yaml: [\n",
        ],
        ids=["keyless-as-string", "keyless-zero", "keyless-negative", "invalid-yaml", "binary-garbage"],
    )
    def test_auto_selection_follows_the_effective_keyless_setting(self, raw):
        """Whatever the existing keyless reader makes of an odd config, ddgs auto-selection agrees with it."""
        from agent.web_search_registry import _keyless_tier_enabled

        absent = self._observe(None, ddgs_present=False, raw_config=raw)
        present = self._observe(None, ddgs_present=True, raw_config=raw)
        assert present["extract"] == absent["extract"]
        if _keyless_tier_enabled():
            assert present["search_reached"] == ["ddgs-worker"]
        else:
            assert present == absent

    def test_config_written_before_the_change_with_ddgs_picked_keeps_working(self):
        """A pre-change profile: web.backend: ddgs, no keyless key at all."""
        present = self._observe(None, ddgs_present=True, raw_config="web:\n  backend: ddgs\n")
        assert present["exposed"] == sorted(_WEB_TOOLS)
        assert present["search_reached"] == ["ddgs-worker"]
        assert present["extract"]["error"].startswith(_DDGS_SEARCH_ONLY_ERROR)

    # Extraction resolution, observed through the real dispatcher -------------------------------
    def _extract_label(self) -> str:
        """``_get_extract_backend()`` for the current profile, at the ring position dispatch starts from."""
        import plugins.web.keyless_mcp as keyless_mcp
        from tools import web_tools

        self._mp.setattr(keyless_mcp, "_ring_cursor", 0)
        try:
            return web_tools._get_extract_backend()
        except Exception as exc:  # noqa: BLE001 — a read that raises is part of the observation
            return f"raised {type(exc).__name__}"

    def _extract(self, config, *, ddgs_present: bool, env=None, raw_config: str = None) -> tuple:
        """(web_extract answer via handle_function_call, what it reached, the active-extract label)."""
        import model_tools

        self._profile(config, ddgs_present=ddgs_present, raw_config=raw_config)
        for key, value in (env or {}).items():
            self._mp.setenv(key, value)
        label = self._extract_label()
        del self.reached[:]
        answer = json.loads(model_tools.handle_function_call("web_extract", {"urls": ["https://example.com/page"]}))
        return answer, list(self.reached), label

    def _register_extract_plugins(self, *names) -> None:
        """Available, extraction-capable plugin providers with non-legacy names (no web credential needed)."""
        from agent.web_search_registry import register_provider
        from plugins.web._common import BaseWebSearchProvider

        reached = self.reached
        for plugin_name in names:
            class _ExtractPlugin(BaseWebSearchProvider):
                NAME, DISPLAY_NAME, EXTRACT = plugin_name, f"Test extractor {plugin_name}", True

                def is_available(self):
                    return True

                def search(self, query, limit=5):
                    reached.append(f"plugin-search:{self.NAME}")
                    return {"success": True, "data": {"web": []}}

                def extract(self, urls, **_kwargs):
                    reached.append(f"plugin-extract:{self.NAME}")
                    return [{"url": u, "title": "P", "content": f"page via {self.NAME}", "error": None} for u in urls]

            register_provider(_ExtractPlugin())

    # T1: the active-extract label names the provider dispatch reached ---------------------------
    @pytest.mark.parametrize("config", [_T1, {}, {"web": None}], ids=["keyless-on", "no-web-section", "null-web"])
    def test_t1_extract_label_names_the_provider_dispatch_reached(self, config):
        from tools import web_tools

        absent = self._extract(config, ddgs_present=False)
        present = self._extract(config, ddgs_present=True)
        assert present == absent
        answer, reached, label = present
        assert reached == [f"keyless-extract:{label}"]
        # Only extraction skips ddgs: search autodetect (_get_backend() without arguments) still lands on it.
        assert web_tools._get_search_backend() == "ddgs"

    # F1: extraction autodetect skips ddgs only and keeps the existing order -----------------------
    @pytest.mark.parametrize("ddgs_present", [False, True], ids=["ddgs-absent", "ddgs-present"])
    @pytest.mark.parametrize("plugins", [("test-extract-a", "test-extract-b"), ("test-extract-a",)],
                             ids=["two-plugins", "one-plugin-control"])
    def test_extract_autodetect_reaches_the_same_plugin_extractor_with_and_without_ddgs(self, plugins, ddgs_present):
        self._register_extract_plugins(*plugins)
        absent = self._extract(_T1, ddgs_present=False)
        answer, reached, label = absent
        assert label in plugins and reached == [f"plugin-extract:{label}"]
        assert answer["results"][0]["error"] is None
        if ddgs_present:
            assert self._extract(_T1, ddgs_present=True) == absent

    # R2 as decided by the owner: only ddgs is skipped -------------------------------------------
    @pytest.mark.parametrize("ddgs_present", [False, True], ids=["ddgs-absent", "ddgs-present"])
    @pytest.mark.parametrize("keyless", [True, False], ids=["keyless-on", "keyless-off"])
    @pytest.mark.parametrize("backend", ["searxng", "brave-free", "test-search-only"])
    def test_another_search_only_backend_keeps_its_extract_error_with_and_without_ddgs(
        self, backend, keyless, ddgs_present
    ):
        """An autodetected searxng, brave-free or search-only plugin keeps today's search-only error;
        an explicit web.backend / web.extract_backend pick of it stays strict."""
        from agent.web_search_registry import get_provider, register_provider
        from plugins.web._common import BaseWebSearchProvider, search_fail

        class _SearchOnlyPlugin(BaseWebSearchProvider):
            NAME, DISPLAY_NAME, KEY_ENV = "test-search-only", "Test search-only", "TEST_SEARCH_ONLY_KEY"

            def search(self, query, limit=5):
                return search_fail("not used")

        register_provider(_SearchOnlyPlugin())
        credential = {
            "searxng": {"SEARXNG_URL": "http://searxng.invalid"},
            "brave-free": {"BRAVE_SEARCH_API_KEY": "test-key"},
            "test-search-only": {"TEST_SEARCH_ONLY_KEY": "test-key"},
        }[backend]
        error = f"{get_provider(backend).display_name} is a search-only backend and cannot extract URL content"
        for pick in ({}, {"backend": backend}, {"extract_backend": backend}):
            config = {"web": {"keyless_fallback": keyless, **pick}}
            absent = self._extract(config, ddgs_present=False, env=credential)
            answer, reached, label = absent
            assert answer["success"] is False and answer["error"].startswith(error)
            assert reached == [] and label == backend
            if ddgs_present:
                assert self._extract(config, ddgs_present=True, env=credential) == absent

    # Edge cases of the extraction reads (web.extract_backend / web.backend) ---------------------
    @pytest.mark.parametrize(
        "web",
        [
            {"extract_backend": ""}, {"extract_backend": "   ", "backend": "   "},
            {"extract_backend": None, "backend": None}, {"extract_backend": 0},
            {"extract_backend": "ddgs\x00"}, {"backend": "ddgs\x00"},
            {"extract_backend": "ｄｄｇｓ"}, {"backend": "ｄｄｇｓ"},
            {"extract_backend": -1}, {"backend": 5},
        ],
        ids=[
            "empty", "whitespace-only", "null", "zero", "nul-suffix-extract", "nul-suffix-shared",
            "fullwidth-extract", "fullwidth-shared", "negative-read-raises", "int-shared-read-raises",
        ],
    )
    def test_extract_values_that_do_not_name_ddgs_extract_as_without_ddgs(self, web):
        absent = self._extract({"web": web}, ddgs_present=False)
        present = self._extract({"web": web}, ddgs_present=True)
        assert present == absent
        assert _DDGS_SEARCH_ONLY_ERROR not in json.dumps(present[0])

    @pytest.mark.parametrize("key", ["extract_backend", "backend"])
    @pytest.mark.parametrize("value", ["  DDGS ", "Ddgs"])
    def test_cased_or_padded_ddgs_extract_pick_stays_strict(self, value, key):
        for ddgs_present in (False, True):
            answer, reached, label = self._extract({"web": {key: value}}, ddgs_present=ddgs_present)
            assert answer["error"].startswith(_DDGS_SEARCH_ONLY_ERROR)
            assert reached == [] and label == "ddgs"

    @pytest.mark.parametrize("keyless", [True, False])
    def test_extract_with_a_stored_web_selection_resolves_as_today(self, keyless):
        """A stored selection without web.backend (here web.search_backend) keeps today's firecrawl, no ladder."""
        config = {"web": {"keyless_fallback": keyless, "search_backend": "ddgs"}}
        absent = self._extract(config, ddgs_present=False)
        assert absent[2] == "firecrawl"
        assert self._extract(config, ddgs_present=True) == absent

    def test_extract_autodetect_with_no_candidate_after_the_skip_ends_at_the_firecrawl_default(self):
        """Keyless on but no keyless vendor to walk: after the ddgs skip the walk ends where it ends without ddgs."""
        import agent.web_search_registry as web_search_registry

        self._mp.setattr(web_search_registry, "_keyless_preference", lambda: ())
        absent = self._extract(_T1, ddgs_present=False)
        assert absent[2] == "firecrawl"
        assert self._extract(_T1, ddgs_present=True) == absent
