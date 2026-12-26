"""The text of a model update card names the team roles it changes.

Two kinds of test. The unit tests give ``feed_item`` a role set and read the exact
text of each row of the wording table. The real-path tests run the Decisions
route over a real board, real role files and the real model policy in a
temporary home; only the provider's live model list is stubbed.
"""

from __future__ import annotations

import contextlib
import hashlib
import re

import pytest
import yaml
from aiohttp.test_utils import TestClient, TestServer

from hermes_cli import config as hermes_config
from hermes_cli import kanban_db, owner_workspace as ow
from hermes_cli import owner_model_updates as updates
from hermes_cli.owner_text import check_owner_text
from hermes_cli.profiles import get_profile_dir
from hermes_constants import get_default_hermes_root, get_hermes_home
from plugins.dashboard_auth.raphael_workspace import model_policy

# The fixtures and helpers of the existing gateway tests: a real owner, board and Decisions route.
from tests.gateway.test_api_server_owner_model_updates import (  # noqa: F401
    _CAPABLE_FEED,
    _FEED,
    _PROVIDER,
    _app,
    _clear,
    _config_bytes,
    _configured_model,
    _decision,
    _feed,
    _project,
    _record_bytes,
    _suggestion,
    _update,
    _write_route,
    live_models,
    owner,
)

REASON = (
    "Raphael checked that your account can use it, that it works with Raphael, "
    "and that it did one sample piece of work correctly. Update uses it for new "
    "work only. Work already started or waiting keeps its current setting. You "
    "can undo it in Settings."
)
PRACTICE = "This is a practice run. Clicking Update changes nothing."
NO_ROLE_DETAILS = (
    "Update changes nothing now, because no team role has the earlier version as its main version."
)
UNREADABLE_DETAILS = "Raphael could not read which team roles this update changes. " + REASON

ALL = tuple(model_policy.admitted_profile_ids())
CEO, PLANNER, BUSINESS, DESIGNER, WORKER, BUILDER, VERIFIER = ALL
NAMES = {
    CEO: "Raphael CEO",
    PLANNER: "Planning and architecture",
    BUSINESS: "Business operations",
    DESIGNER: "Product design",
    WORKER: "Software engineering",
    BUILDER: "Delivery and infrastructure",
    VERIFIER: "Independent verification",
}

OPUS, OPUS_NEXT = "claude-opus-5-5", "claude-opus-5-6"
SONNET, SONNET_NEXT = "claude-sonnet-5-5", "claude-sonnet-5-6"


def subject(from_model: str, to_model: str, month: str = "2026-11", provider: str = "anthropic") -> str:
    return f"model-update:{provider}:{from_model}:{to_model}:{month}"


REAL = subject(SONNET, SONNET_NEXT)
PRACTICE_SUBJECT = subject(SONNET, SONNET)
KIND = "provider_model_policy"


def card(subject_text: str = REAL) -> dict:
    item = updates.feed_item("ref", KIND, subject_text)
    assert item is not None
    return item


def with_roles(monkeypatch, main=(), demanding=()):
    """``roles_on`` and the demanding-work read answer these role ids."""
    monkeypatch.setattr(updates, "roles_on", lambda provider, model: {role: "r" for role in main})
    monkeypatch.setattr(updates, "_demanding_roles", lambda update, main_roles: list(demanding))


def unreadable(monkeypatch, exc: Exception | None = None):
    def fail(provider, model):
        raise exc or updates.Unavailable()

    monkeypatch.setattr(updates, "roles_on", fail)


def names(*roles: str) -> str:
    return ", ".join(NAMES[role] for role in roles)


def a_title(roles_text: str, versions: str = "(5.6 instead of 5.5) ") -> str:
    return f"A newer AI model version {versions}is ready for: {roles_text}."


# ---------------------------------------------------------------------------
# Rows of the wording table "All cases"
# ---------------------------------------------------------------------------


def test_row_one_role(monkeypatch):
    with_roles(monkeypatch, main=[VERIFIER])
    item = card(subject("gpt-6.1-sol", "gpt-6.2-sol", provider="openai-codex"))
    assert item["title"] == (
        "A newer AI model version (6.2 instead of 6.1) is ready for: Independent verification."
    )
    assert item["reason"] == REASON


def test_row_several_roles_cards_a_and_b(monkeypatch):
    with_roles(monkeypatch, main=[CEO, PLANNER, DESIGNER], demanding=[BUSINESS, WORKER, BUILDER])
    a = card(subject(OPUS, OPUS_NEXT))
    with_roles(monkeypatch, main=[BUSINESS, WORKER, BUILDER])
    b = card(subject(SONNET, SONNET_NEXT))
    assert a["title"] == (
        "A newer AI model version (5.6 instead of 5.5) is ready for: "
        "Raphael CEO, Planning and architecture, Product design."
    )
    assert a["reason"] == REASON + (
        " It also changes the most demanding work of: "
        "Business operations, Software engineering, Delivery and infrastructure."
    )
    assert b["title"] == (
        "A newer AI model version (5.6 instead of 5.5) is ready for: "
        "Business operations, Software engineering, Delivery and infrastructure."
    )
    assert b["reason"] == REASON
    assert a["title"] != b["title"]


def test_row_all_roles(monkeypatch):
    with_roles(monkeypatch, main=ALL)
    item = card()
    assert item["title"] == "A newer AI model version (5.6 instead of 5.5) is ready for your whole team."
    assert item["reason"] == REASON


def test_row_same_roles_different_new_versions(monkeypatch):
    with_roles(monkeypatch, main=[PLANNER, DESIGNER])
    first, second = card(subject(SONNET, "claude-sonnet-5-6")), card(subject(SONNET, "claude-sonnet-5-7"))
    assert first["title"] == (
        "A newer AI model version (5.6 instead of 5.5) is ready for: Planning and architecture, Product design."
    )
    assert second["title"] == (
        "A newer AI model version (5.7 instead of 5.5) is ready for: Planning and architecture, Product design."
    )
    assert first["reason"] == second["reason"] == REASON


def test_row_titles_still_equal_are_numbered(monkeypatch):
    with_roles(monkeypatch, main=[PLANNER])
    items = [
        {**updates.feed_item(ref, KIND, subject(SONNET, SONNET_NEXT, month)), "kind": "model_update"}
        for ref, month in (("b-ref", "2026-12"), ("a-ref", "2026-11"))
    ]
    base = items[0]["title"]
    assert items[0]["title"] == items[1]["title"]
    updates.number_equal_titles(items)
    assert [(item["decision_ref"], item["title"]) for item in items] == [
        ("b-ref", f"{base} (Offer 2 of 2)"),
        ("a-ref", f"{base} (Offer 1 of 2)"),
    ]
    assert items[0]["reason"] == items[1]["reason"] == REASON


def test_row_one_role_with_no_friendly_name(monkeypatch):
    with_roles(monkeypatch, main=[CEO, "raphael-future-role"])
    item = card()
    assert item["title"] == "A newer AI model version (5.6 instead of 5.5) is ready for: Raphael CEO, another team role."
    assert item["reason"] == REASON
    assert "raphael-future-role" not in repr(item)


def test_row_several_with_no_friendly_name(monkeypatch):
    with_roles(monkeypatch, main=[CEO, "raphael-one", "raphael-two"])
    item = card()
    assert item["title"] == "A newer AI model version (5.6 instead of 5.5) is ready for: Raphael CEO, 2 other team roles."
    assert "raphael-" not in repr(item)


def test_a_role_with_no_friendly_name_in_the_demanding_sentence(monkeypatch):
    with_roles(monkeypatch, main=[CEO], demanding=["raphael-one", "raphael-two", BUILDER])
    reason = card()["reason"]
    assert reason == REASON + (
        " It also changes the most demanding work of: Delivery and infrastructure, 2 other team roles."
    )


def test_row_roles_cannot_be_read(monkeypatch):
    unreadable(monkeypatch)
    item = card()
    assert item["title"] == (
        "A newer AI model version (5.6 instead of 5.5) is ready, but its team roles cannot be shown now."
    )
    assert item["reason"] == UNREADABLE_DETAILS


def test_row_no_role_has_the_earlier_version(monkeypatch):
    with_roles(monkeypatch, main=[], demanding=[BUILDER])
    item = card(subject("claude-sonnet-5-4", SONNET))
    assert item["title"] == (
        "A newer AI model version (5.5 instead of 5.4) was offered, but it is not the main version "
        "of any team role now."
    )
    assert item["reason"] == NO_ROLE_DETAILS
    assert BUILDER not in repr(item) and NAMES[BUILDER] not in repr(item)


def test_row_practice_with_roles(monkeypatch):
    with_roles(monkeypatch, main=[BUSINESS, BUILDER], demanding=[WORKER])
    item = card(PRACTICE_SUBJECT)
    assert item["title"] == (
        "This is a practice model update for: Business operations, Delivery and infrastructure. "
        "It changes no team role."
    )
    assert item["reason"] == PRACTICE
    assert item["practice"] is True


def test_row_practice_with_no_roles(monkeypatch):
    with_roles(monkeypatch, main=[])
    item = card(PRACTICE_SUBJECT)
    assert item["title"] == "This is a practice model update. It changes no team role."
    assert item["reason"] == PRACTICE


def test_row_practice_with_roles_not_readable(monkeypatch):
    unreadable(monkeypatch)
    item = card(PRACTICE_SUBJECT)
    assert item["title"] == "This is a practice model update. It changes no team role."
    assert item["reason"] == PRACTICE


def test_the_item_keeps_its_keys(monkeypatch):
    with_roles(monkeypatch, main=[BUILDER])
    assert set(card()) == {"decision_ref", "kind", "title", "reason", "actions", "practice"}
    assert card()["actions"] == ["update", "later", "keep_current"]
    assert card()["kind"] == "model_update"


def test_a_subject_that_is_no_model_update_gives_no_card(monkeypatch):
    with_roles(monkeypatch, main=[BUILDER])
    assert updates.feed_item("ref", "skill", REAL) is None
    assert updates.feed_item("ref", KIND, "something-else") is None
    assert updates.feed_item("ref", KIND, "model-update:anthropic:only:three") is None
    assert updates.feed_item("ref", KIND, "model-update:anthropic::x:2026-11") is None
    assert updates.feed_item("ref", KIND, None) is None
    assert updates.feed_item("ref", None, REAL) is None


# ---------------------------------------------------------------------------
# Versions (rule 7)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("old", "new", "versions"),
    [
        ("gpt-6.1-sol", "gpt-6.2-sol", "(6.2 instead of 6.1) "),
        ("claude-sonnet-5", "claude-sonnet-6", "(6 instead of 5) "),
        ("claude-opus-5-5", "claude-opus-5-6-1", "(5.6.1 instead of 5.5) "),
        ("claude-x-100", "claude-x-101", "(101 instead of 100) "),
        ("claude-x-0", "claude-x-1", "(1 instead of 0) "),
        ("claude-haiku", "claude-haiku-5", ""),
        ("claude-haiku-4", "claude-haiku", ""),
        ("claude-haiku", "claude-sonnet", ""),
        ("claude-sonnet-4-5-20250929", "claude-sonnet-4-6-20251101", ""),
        ("claude-sonnet-4-5", "claude-sonnet-4-6-20251101", ""),
        ("claude-sonnet-4-5-20250929", "claude-sonnet-4-6", ""),
        ("claude-x-1000", "claude-x-1001", ""),
        ("claude-x-1-2-3-4-5", "claude-x-1-2-3-4-6", ""),
        ("model-4o", "model-5o", ""),
    ],
)
def test_version_numbers_are_the_version_parts_of_both_ids(monkeypatch, old, new, versions):
    with_roles(monkeypatch, main=[BUILDER])
    title = card(subject(old, new))["title"]
    assert title == f"A newer AI model version {versions}is ready for: Delivery and infrastructure."
    assert check_owner_text(title, "title") == title


def test_the_brackets_are_left_out_of_every_kind_of_title(monkeypatch):
    for main in ([], [BUILDER], ALL):
        with_roles(monkeypatch, main=main)
        assert "(" not in card(subject("claude-sonnet", "claude-sonnet-5"))["title"]
    unreadable(monkeypatch)
    assert "(" not in card(subject("claude-sonnet", "claude-sonnet-5"))["title"]


# ---------------------------------------------------------------------------
# Reads and failures (rules 4 and 5)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "error", [RuntimeError("x"), OSError(5, "io"), ValueError("v"), KeyError("k"), updates.Unavailable()]
)
def test_any_error_of_the_role_read_gives_the_cannot_be_read_text(monkeypatch, error):
    unreadable(monkeypatch, error)
    item = card()
    assert item["title"].endswith("is ready, but its team roles cannot be shown now.")
    assert item["reason"] == UNREADABLE_DETAILS


def test_an_error_of_the_demanding_read_gives_the_cannot_be_read_text_and_names_no_role(monkeypatch):
    monkeypatch.setattr(updates, "roles_on", lambda provider, model: {BUILDER: "r"})

    def fail(update, main):
        raise OSError(5, "io")

    monkeypatch.setattr(updates, "_demanding_roles", fail)
    item = card()
    assert item["title"].endswith("is ready, but its team roles cannot be shown now.")
    assert NAMES[BUILDER] not in repr(item)


def test_the_update_record_is_read_before_the_roles(monkeypatch):
    calls = []
    real = model_policy.read_model_updates

    def read():
        calls.append("record")
        return real()

    monkeypatch.setattr(model_policy, "read_model_updates", read)
    monkeypatch.setattr(updates, "roles_on", lambda provider, model: calls.append("roles") or {BUILDER: "r"})
    monkeypatch.setattr(updates, "_demanding_roles", lambda update, main: calls.append("demanding") or [])
    card()
    assert calls == ["record", "roles", "demanding"]


def test_an_unreadable_update_record_counts_as_unreadable_roles(monkeypatch):
    calls = []

    def read():
        raise model_policy.EnrollmentUnavailable("synthetic")

    monkeypatch.setattr(model_policy, "read_model_updates", read)
    monkeypatch.setattr(updates, "roles_on", lambda provider, model: calls.append("roles") or {BUILDER: "r"})
    item = card()
    assert item["title"].endswith("is ready, but its team roles cannot be shown now.")
    assert item["reason"] == UNREADABLE_DETAILS
    assert calls == []


def test_an_offer_with_no_main_role_reads_no_demanding_work(monkeypatch):
    monkeypatch.setattr(updates, "roles_on", lambda provider, model: {})

    def fail(update, main):
        raise AssertionError("demanding work is not read without a main role")

    monkeypatch.setattr(updates, "_demanding_roles", fail)
    assert card()["reason"] == NO_ROLE_DETAILS


def test_the_roles_come_in_the_order_of_the_policy_not_of_the_answer(monkeypatch):
    with_roles(monkeypatch, main=[BUILDER, CEO, VERIFIER, PLANNER], demanding=[WORKER, BUSINESS])
    item = card()
    assert item["title"] == a_title(names(CEO, PLANNER, BUILDER, VERIFIER))
    assert item["reason"].endswith("of: Business operations, Software engineering.")


def test_multibyte_and_nul_text_in_the_subject_never_reaches_the_card(monkeypatch):
    with_roles(monkeypatch, main=[BUILDER])
    for provider, old, new in (
        ("anthropic", "modél-5-5ü", "modél-5-6ü"),
        ("anthröpic\u0000", "claude-5-5", "claude-5-6"),
        ("anthropic", "claude-٥-5\x00", "claude-6-6\x00"),
        ("☃", "☃-5", "☃-6"),
    ):
        item = card(subject(old, new, provider=provider))
        assert item["title"].isascii() and item["reason"].isascii()
        assert "\x00" not in repr(item)
        assert check_owner_text(item["title"], "title") == item["title"]
        assert check_owner_text(item["reason"], "stop_reason_decision") == item["reason"]


# ---------------------------------------------------------------------------
# The numbering function
# ---------------------------------------------------------------------------


def _model_update(ref: str, title: str) -> dict:
    return {"decision_ref": ref, "kind": "model_update", "title": title, "reason": REASON}


def test_equal_titles_are_numbered_in_decision_key_order_and_unequal_ones_are_not():
    items = [
        _model_update("c", "Same."),
        _model_update("a", "Same."),
        _model_update("z", "Other."),
        _model_update("b", "Same."),
    ]
    updates.number_equal_titles(items)
    assert [(item["decision_ref"], item["title"]) for item in items] == [
        ("c", "Same. (Offer 3 of 3)"),
        ("a", "Same. (Offer 1 of 3)"),
        ("z", "Other."),
        ("b", "Same. (Offer 2 of 3)"),
    ]


def test_numbering_leaves_other_kinds_and_a_lone_title_alone():
    items = [
        {"decision_ref": "a", "kind": "capability", "title": "Same."},
        {"decision_ref": "b", "kind": "capability", "title": "Same."},
        _model_update("c", "Same."),
    ]
    updates.number_equal_titles(items)
    assert [item["title"] for item in items] == ["Same.", "Same.", "Same."]
    updates.number_equal_titles([])


def test_a_title_that_would_pass_the_limit_is_left_unnumbered():
    base = "x" * 235
    items = [_model_update("a", base), _model_update("b", base)]
    updates.number_equal_titles(items)
    assert [item["title"] for item in items] == [base, base]


def test_numbered_titles_pass_the_text_checks(monkeypatch):
    with_roles(monkeypatch, main=[PLANNER])
    items = [_model_update(f"ref-{n:04d}", card()["title"]) for n in range(1000)]
    updates.number_equal_titles(items)
    assert len({item["title"] for item in items}) == 1000
    last = items[-1]["title"]
    assert last.endswith("(Offer 1000 of 1000)")
    assert len(last) <= 240 and check_owner_text(last, "title") == last and ow.owner_title(last) == last


# ---------------------------------------------------------------------------
# Name table (rule 6, check 8) and limits (check 9)
# ---------------------------------------------------------------------------


def test_the_name_table_equals_the_release_names_and_covers_every_role():
    from hermes_cli import release_cmd

    assert updates._ROLE_NAMES == release_cmd._ROLE_NAMES
    assert set(model_policy.admitted_profile_ids()) <= set(updates._ROLE_NAMES)
    assert updates._ROLE_NAMES == NAMES


def test_product_code_does_not_import_the_release_system():
    import inspect

    source = inspect.getsource(updates)
    assert "import release_cmd" not in source and "from hermes_cli.release_cmd" not in source
    assert "release_cmd import" not in source


def _forbidden(text: str) -> list[str]:
    lowered = text.lower()
    found = [word for word in ("claude", "sonnet", "opus", "gpt", "anthropic", "openai", "codex", "haiku") if word in lowered]
    found += [role for role in ALL if role != CEO and role in text]
    return found


def test_the_longest_texts_stay_within_the_limits_and_pass_the_checks(monkeypatch):
    six = [role for role in ALL if role != CEO]
    cases = []
    for main, demanding in ((six, [CEO]), ([CEO], six), ([CEO, "raphael-x", "raphael-y"], six), ([], [])):
        with_roles(monkeypatch, main=main, demanding=demanding)
        for text in (
            subject("x-123-123-123", "x-124-124-124"),
            subject("x-1-1-1", "x-2-2-2"),
            PRACTICE_SUBJECT,
            subject("x-1", "x-2", provider="openai-codex"),
        ):
            cases.append(card(text))
    unreadable(monkeypatch)
    cases.append(card())
    longest_title = max(len(item["title"]) for item in cases)
    assert longest_title <= 240 - len(" (Offer 1000 of 1000)")
    for item in cases:
        assert len(item["title"]) <= 240 and len(item["reason"]) <= 500
        assert check_owner_text(item["title"], "title") == item["title"]
        assert check_owner_text(item["title"], "planner_prose") == item["title"]
        assert check_owner_text(item["title"], "stop_reason_decision") == item["title"]
        assert check_owner_text(item["reason"], "stop_reason_decision") == item["reason"]
        assert check_owner_text(item["reason"], "planner_prose") == item["reason"]
        assert ow.owner_title(item["title"]) == item["title"]
        assert _forbidden(item["title"] + item["reason"]) == []


def test_the_longest_reason_names_all_six_demanding_roles_and_fits(monkeypatch):
    six = [role for role in ALL if role != CEO]
    with_roles(monkeypatch, main=[CEO], demanding=six)
    reason = card()["reason"]
    assert len(reason) <= 500 and check_owner_text(reason, "stop_reason_decision") == reason


# ---------------------------------------------------------------------------
# Real path: real role files, record and boards in a temporary home
# ---------------------------------------------------------------------------

TEAM = {
    CEO: ("anthropic", OPUS, "max"),
    PLANNER: ("anthropic", OPUS, "max"),
    DESIGNER: ("anthropic", OPUS, "max"),
    BUSINESS: ("anthropic", SONNET, "high"),
    WORKER: ("anthropic", SONNET, "max"),
    BUILDER: ("anthropic", SONNET, "max"),
    VERIFIER: ("openai-codex", "gpt-6.3-astra", "xhigh"),
}


def _write_default_route(provider: str, model: str, effort: str) -> None:
    """The default role lives in the home that holds the gateway settings; keep those."""
    path = hermes_config.get_config_path()
    config = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    config.update({
        "model": {"provider": provider, "default": model},
        "agent": {"reasoning_effort": effort},
        "fallback_providers": [],
    })
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    _clear()


@pytest.fixture
def team(owner, live_models):
    live_models[_PROVIDER] = [OPUS, OPUS_NEXT, SONNET, SONNET_NEXT, "claude-sonnet-5-7"]
    for role, route in TEAM.items():
        if role == CEO:
            _write_default_route(*route)
        else:
            _write_route(role, *route)
        model_policy.enroll_profile(role)
    _clear()
    return dict(TEAM)


async def _cards(client: TestClient) -> list[dict]:
    return [item for item in await _feed(client) if item["kind"] == "model_update"]


def _by_title(items: list[dict]) -> dict[str, dict]:
    return {item["title"]: item for item in items}


def _tree() -> dict[str, str]:
    seen = {}
    for root in {get_hermes_home(), get_default_hermes_root()}:
        for path in sorted(root.rglob("*")):
            if path.is_file():
                seen[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    return seen


TITLE_A = a_title(names(CEO, PLANNER, DESIGNER), "(5.6 instead of 5.5) ")
TITLE_B = a_title(names(BUSINESS, WORKER, BUILDER), "(5.6 instead of 5.5) ")
OFFER_A, OFFER_B = subject(OPUS, OPUS_NEXT), subject(SONNET, SONNET_NEXT)
DEMANDING_A = " It also changes the most demanding work of: " + names(BUSINESS, WORKER, BUILDER) + "."


@pytest.mark.asyncio
async def test_check_1_and_4_two_open_offers_for_different_roles_read_differently(team, owner):
    project = _project(owner)
    _suggestion(project, OFFER_A)
    _suggestion(project, OFFER_B)
    async with TestClient(TestServer(_app())) as client:
        items = await _cards(client)
    by_title = _by_title(items)
    assert set(by_title) == {TITLE_A, TITLE_B}
    # Each title names exactly the roles roles_on returns for the offer.
    assert list(updates.roles_on(_PROVIDER, OPUS)) == [CEO, PLANNER, DESIGNER]
    assert list(updates.roles_on(_PROVIDER, SONNET)) == [BUSINESS, WORKER, BUILDER]
    # A role outside the offer is never named; one named for demanding work only is not in the title.
    assert NAMES[VERIFIER] not in repr(items)
    for name in (NAMES[BUSINESS], NAMES[WORKER], NAMES[BUILDER]):
        assert name not in TITLE_A and name not in by_title[TITLE_A]["title"]
    assert by_title[TITLE_A]["reason"] == REASON + DEMANDING_A
    assert by_title[TITLE_B]["reason"] == REASON


@pytest.mark.asyncio
async def test_check_2_same_roles_with_different_new_versions_read_differently(team, owner):
    project = _project(owner)
    _suggestion(project, subject(SONNET, SONNET_NEXT))
    _suggestion(project, subject(SONNET, "claude-sonnet-5-7"))
    async with TestClient(TestServer(_app())) as client:
        titles = sorted(item["title"] for item in await _cards(client))
    assert titles == [
        a_title(names(BUSINESS, WORKER, BUILDER), "(5.6 instead of 5.5) "),
        a_title(names(BUSINESS, WORKER, BUILDER), "(5.7 instead of 5.5) "),
    ]


@pytest.mark.asyncio
async def test_check_2_equal_version_numbers_are_numbered_also_in_two_projects(team, owner):
    first, second = _project(owner, "First"), _project(owner, "Second")
    _suggestion(first, subject(SONNET, SONNET_NEXT, "2026-11"))
    _suggestion(first, subject(SONNET, SONNET_NEXT, "2026-12"))
    _suggestion(second, subject(SONNET, SONNET_NEXT, "2027-01"))
    async with TestClient(TestServer(_app())) as client:
        items = await _cards(client)
        generic = await _feed(client, _FEED)
    base = TITLE_B
    assert sorted(item["title"] for item in items) == [
        f"{base} (Offer {n} of 3)" for n in (1, 2, 3)
    ]
    # In decision key order, whatever the Project.
    by_ref = sorted(items, key=lambda item: item["decision_ref"])
    assert [item["title"] for item in by_ref] == [f"{base} (Offer {n} of 3)" for n in (1, 2, 3)]
    assert len({item["reason"] for item in items}) == 1
    assert {item["kind"] for item in generic} == {"capability"}


@pytest.mark.asyncio
async def test_the_number_goes_when_one_of_the_two_cards_is_answered(team, owner):
    project = _project(owner)
    _suggestion(project, subject(SONNET, SONNET_NEXT, "2026-11"))
    _suggestion(project, subject(SONNET, SONNET_NEXT, "2026-12"))
    async with TestClient(TestServer(_app())) as client:
        first, second = sorted(await _cards(client), key=lambda item: item["decision_ref"])
        assert first["title"].endswith("(Offer 1 of 2)") and second["title"].endswith("(Offer 2 of 2)")
        kept = await client.post(
            f"/v1/owner-workspace/decisions/{first['decision_ref']}/reject", json={"reason": "Keep current"}
        )
        assert kept.status == 200
        [left] = await _cards(client)
    assert left["decision_ref"] == second["decision_ref"] and left["title"] == TITLE_B


@pytest.mark.asyncio
async def test_numbering_comes_before_the_cut_of_the_page(team, owner, monkeypatch):
    first, second = _project(owner, "First"), _project(owner, "Second")
    _suggestion(first, subject(SONNET, SONNET_NEXT, "2026-11"))
    _suggestion(second, subject(SONNET, SONNET_NEXT, "2026-12"))
    monkeypatch.setattr(ow, "_OWNER_DECISIONS_LIMIT", 1)
    async with TestClient(TestServer(_app())) as client:
        resp = await client.get(_CAPABLE_FEED)
        body = await resp.json()
    assert resp.status == 200 and body["truncated"] is True
    [only] = body["data"]
    assert only["title"] == f"{TITLE_B} (Offer 1 of 2)"


@pytest.mark.asyncio
async def test_without_the_capability_no_card_is_numbered_and_no_role_is_read(team, owner, monkeypatch):
    project = _project(owner)
    _suggestion(project, subject(SONNET, SONNET_NEXT, "2026-11"))
    _suggestion(project, subject(SONNET, SONNET_NEXT, "2026-12"))

    def forbidden(*args, **kwargs):
        raise AssertionError("a reader without model_update_v1 reads no role")

    monkeypatch.setattr(updates, "roles_on", forbidden)
    monkeypatch.setattr(model_policy, "read_model_updates", forbidden)
    async with TestClient(TestServer(_app())) as client:
        generic = await _feed(client, _FEED)
    label = "Use the newer version for part of the team"
    assert [(item["kind"], item["title"]) for item in generic] == [("capability", label)] * 2
    assert all(set(item) == {
        "decision_ref", "authority", "kind", "project_slug", "project_name", "title", "reason", "created_at"
    } for item in generic)
    assert {item["reason"] for item in generic} == {"It passed the account, fit and sample checks."}


@pytest.mark.asyncio
async def test_check_11_an_offer_stored_before_the_change_shows_new_text_with_its_old_key_and_record(team, owner):
    project = _project(owner)
    suggestion_id = _suggestion(project, OFFER_B)
    with contextlib.closing(kanban_db.connect(board=project["board"])) as conn:
        stored = tuple(conn.execute(
            "SELECT recommendation_label, recommendation_rationale, recommendation_subject_id FROM tasks WHERE id = ?",
            (suggestion_id,),
        ).fetchone())
    key = ow._owner_decision_ref(owner, authority="recommendation", native_id=suggestion_id)
    async with TestClient(TestServer(_app())) as client:
        [item] = await _cards(client)
        [generic] = await _feed(client, _FEED)
    with contextlib.closing(kanban_db.connect(board=project["board"])) as conn:
        again = tuple(conn.execute(
            "SELECT recommendation_label, recommendation_rationale, recommendation_subject_id FROM tasks WHERE id = ?",
            (suggestion_id,),
        ).fetchone())
    assert item["decision_ref"] == generic["decision_ref"] == key
    assert item["title"] == TITLE_B and item["title"] != generic["title"]
    assert stored == again
    assert stored[0] == "Use the newer version for part of the team"
    assert generic["title"] == stored[0] and generic["reason"] == stored[1]


@pytest.mark.asyncio
async def test_check_6_a_role_file_that_cannot_be_read_names_no_role_and_keeps_the_buttons(team, owner):
    project = _project(owner)
    _suggestion(project, OFFER_B)
    (get_profile_dir(BUILDER) / "config.yaml").write_text("model: [unclosed\n  - : :\n", encoding="utf-8")
    _clear()
    async with TestClient(TestServer(_app())) as client:
        resp = await client.get(_CAPABLE_FEED)
        body = await resp.json()
    assert resp.status == 200
    [item] = [item for item in body["data"] if item["kind"] == "model_update"]
    assert item["title"] == (
        "A newer AI model version (5.6 instead of 5.5) is ready, but its team roles cannot be shown now."
    )
    assert item["reason"] == UNREADABLE_DETAILS
    assert item["actions"] == ["update", "later", "keep_current"]
    for name in NAMES.values():
        assert name not in repr(item)


@pytest.mark.asyncio
@pytest.mark.parametrize("content", ["{ not json", '{"version": 99, "updates": []}', "[]"])
async def test_check_6_an_update_record_that_cannot_be_read_names_no_role_and_keeps_the_buttons(
    team, owner, content
):
    project = _project(owner)
    _suggestion(project, OFFER_B)
    path = get_default_hermes_root() / "raphael" / "model_policy_updates.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    async with TestClient(TestServer(_app())) as client:
        resp = await client.get(_CAPABLE_FEED)
        body = await resp.json()
    assert resp.status == 200
    [item] = [item for item in body["data"] if item["kind"] == "model_update"]
    assert item["title"].endswith("is ready, but its team roles cannot be shown now.")
    assert item["reason"] == UNREADABLE_DETAILS
    assert item["actions"] == ["update", "later", "keep_current"]
    assert path.read_text(encoding="utf-8") == content


@pytest.mark.asyncio
async def test_a_record_that_is_a_directory_gives_the_cannot_be_read_text(team, owner):
    project = _project(owner)
    _suggestion(project, OFFER_B)
    path = get_default_hermes_root() / "raphael" / "model_policy_updates.json"
    path.mkdir(parents=True)
    async with TestClient(TestServer(_app())) as client:
        [item] = await _cards(client)
    assert item["title"].endswith("is ready, but its team roles cannot be shown now.")


@pytest.mark.asyncio
async def test_check_7_reading_the_feed_changes_no_byte(team, owner):
    project = _project(owner)
    _suggestion(project, OFFER_A)
    _suggestion(project, OFFER_B)
    _suggestion(project, subject(SONNET, SONNET))
    async with TestClient(TestServer(_app())) as client:
        await _feed(client, _FEED)  # Once, so lazy files exist before the snapshot.
        before = _tree()
        configs, record = _config_bytes(), _record_bytes()
        await _cards(client)
        await _cards(client)
        await _feed(client, _FEED)
    assert _tree() == before
    assert _config_bytes() == configs and _record_bytes() == record == None  # noqa: E711


@pytest.mark.asyncio
async def test_check_5_a_real_update_moves_exactly_the_roles_the_card_named(team, owner):
    project = _project(owner)
    _suggestion(project, OFFER_A)
    _suggestion(project, OFFER_B)

    def state() -> dict[str, tuple[str, str]]:
        _clear()
        return {
            role: (_configured_model(role), model_policy.resolve_task_assignment(role, "deep").model)
            for role in ALL
        }

    before = state()
    async with TestClient(TestServer(_app())) as client:
        a = _by_title(await _cards(client))[TITLE_A]
        resp = await _update(client, a["decision_ref"])
        assert resp.status == 200
        after_cards = await _cards(client)
    after = state()
    main_changed = [role for role in ALL if before[role][0] != after[role][0]]
    deep_only = [role for role in ALL if before[role][0] == after[role][0] and before[role][1] != after[role][1]]
    assert main_changed == [CEO, PLANNER, DESIGNER]
    assert deep_only == [BUSINESS, WORKER, BUILDER]
    assert a["title"] == a_title(names(*main_changed))
    assert a["reason"] == REASON + " It also changes the most demanding work of: " + names(*deep_only) + "."
    assert [role for role in ALL if after[role] == before[role]] == [VERIFIER]
    # The other card now reads from the new state: its main roles are unchanged.
    [other] = after_cards
    assert other["title"] == TITLE_B


def _codex_account_lists(monkeypatch, model: str) -> None:
    """Only the provider's reply and the sign-in are stubbed; the account reader above them runs as deployed."""
    class Reply:
        status_code = 200

        def json(self):
            return {"models": [{"slug": model, "priority": 1}]}

    monkeypatch.setattr("hermes_cli.auth.resolve_codex_runtime_credentials", lambda **_: {"api_key": "test"})
    monkeypatch.setattr("httpx.get", lambda url, **_: Reply())


@pytest.mark.asyncio
@pytest.mark.parametrize("versions", [
    ("gpt-6.1-sol", "gpt-6.2-sol", "gpt-6.2.1-sol"),
    ("gpt-6.1-sol", "gpt-6.2-sol", "gpt-6.2.1-sol", "gpt-6.2.2-sol"),
], ids=["saved-on-6.2", "saved-on-6.2.1"])
async def test_a_sol_update_waits_until_the_reviewer_is_saved_on_astra(team, owner, monkeypatch, versions):
    """Right after the release the reviewer is still saved on a Sol version. That
    route can be read but not saved again, so the team's Sol update, and its
    undo, change nothing until the operator saves the reviewer on Astra."""
    from tests.hermes_cli.test_kanban_risk_tier_pins import _sealed
    from tests.hermes_cli.test_owner_model_updates_removed_board import _audit

    *_, saved_on, newer = versions
    for previous, current in zip(versions[:-2], versions[1:-1]):
        model_policy.apply_model_update_record({
            "provider": "openai-codex", "from_model": previous, "to_model": current,
            "decision_ref": current, "approved_at": "2026-12-01T00:00:00Z", "state": "active",
        })
    _write_default_route("openai-codex", saved_on, "max")
    _write_route(PLANNER, "openai-codex", saved_on, "max")
    # The role guard refuses this save now, so the file is written as the old release left it.
    (get_profile_dir(VERIFIER) / "config.yaml").write_text(yaml.safe_dump({
        "model": {"provider": "openai-codex", "default": saved_on},
        "agent": {"reasoning_effort": "max"},
        "fallback_providers": [],
    }), encoding="utf-8")
    _clear()
    _codex_account_lists(monkeypatch, newer)
    project = _project(owner)

    def stored() -> tuple[dict[str, bytes], bytes | None]:
        return {role: (get_profile_dir(role) / "config.yaml").read_bytes() for role in ALL}, _record_bytes()

    before = stored()
    async with TestClient(TestServer(_app())) as client:
        _suggestion(project, subject(saved_on, newer, "2026-12", "openai-codex"))
        [item] = await _cards(client)
        refused = await _update(client, item["decision_ref"])
        assert (refused.status, (await refused.json())["error"]["code"]) == (409, "model_update_not_applied")
        assert updates.undo_last_model_update(audit=_audit) == {"state": "not_applied"}
        assert stored() == before
        _clear()
        for read in (model_policy.configured_assignment_for, model_policy.strict_configured_assignment_for):
            route = read(VERIFIER)
            assert (route.model, route.reasoning_effort, route.recommended) == (saved_on, "max", False)

        _write_route(VERIFIER, "openai-codex", "gpt-6.3-astra", "xhigh")
        _clear()
        _suggestion(project, subject(saved_on, newer, "2027-01", "openai-codex"))
        [item] = await _cards(client)
        assert (await _update(client, item["decision_ref"])).status == 200

    _clear()
    assert [_configured_model(role) for role in (CEO, PLANNER, VERIFIER)] == [newer, newer, "gpt-6.3-astra"]
    for effort in ("high", "max"):
        check = (VERIFIER, "openai-codex", saved_on, effort, "deep")
        assert model_policy.policy_lock_error(_sealed(*check), *check) is None


@pytest.mark.asyncio
async def test_a_second_card_after_a_real_update_reads_the_record_of_the_first(team, owner):
    project = _project(owner)
    _suggestion(project, OFFER_A)
    async with TestClient(TestServer(_app())) as client:
        [a] = await _cards(client)
        assert (await _update(client, a["decision_ref"])).status == 200
        _suggestion(project, subject(OPUS_NEXT, "claude-opus-5-7", "2026-12"))
        [second] = await _cards(client)
    # The roles now run the version the first update brought; the demanding work moved with it.
    assert second["title"] == a_title(names(CEO, PLANNER, DESIGNER), "(5.7 instead of 5.6) ")
    assert second["reason"] == REASON + DEMANDING_A


@pytest.mark.asyncio
async def test_demanding_work_leaves_out_roles_the_policy_gives_no_new_work_and_other_providers(team, owner):
    # The worker runs a version the policy does not admit: it is no main role of this offer, and
    # resolve_task_assignment(role, "deep") raises ValueError for it, so it is left out, not unreadable.
    # The role guard of save_config refuses such a route, so the file is written as an old release left it.
    (get_profile_dir(WORKER) / "config.yaml").write_text(yaml.safe_dump({
        "model": {"provider": "anthropic", "default": "claude-sonnet-5-3"},
        "agent": {"reasoning_effort": "max"},
        "fallback_providers": [],
    }), encoding="utf-8")
    # The verifier is on another provider: never named for an Anthropic offer.
    _clear()
    project = _project(owner)
    _suggestion(project, OFFER_A)
    async with TestClient(TestServer(_app())) as client:
        [item] = await _cards(client)
    assert item["title"] == TITLE_A
    assert item["reason"] == REASON + " It also changes the most demanding work of: " + names(BUSINESS, BUILDER) + "."


@pytest.mark.asyncio
async def test_a_role_with_no_live_home_is_named_nowhere(team, owner):
    import shutil

    shutil.rmtree(get_profile_dir(BUILDER))
    _clear()
    project = _project(owner)
    _suggestion(project, OFFER_A)
    _suggestion(project, OFFER_B)
    async with TestClient(TestServer(_app())) as client:
        items = _by_title(await _cards(client))
    assert set(items) == {TITLE_A, a_title(names(BUSINESS, WORKER))}
    assert items[TITLE_A]["reason"] == REASON + " It also changes the most demanding work of: " + names(BUSINESS, WORKER) + "."


@pytest.mark.asyncio
async def test_a_practice_offer_on_the_real_path_names_its_roles_and_changes_nothing(team, owner):
    project = _project(owner)
    suggestion_id = _suggestion(project, PRACTICE_SUBJECT)
    configs = _config_bytes()
    async with TestClient(TestServer(_app())) as client:
        [item] = await _cards(client)
        assert (await _update(client, item["decision_ref"])).status == 200
    assert item["title"] == (
        f"This is a practice model update for: {names(BUSINESS, WORKER, BUILDER)}. It changes no team role."
    )
    assert item["reason"] == PRACTICE
    assert _config_bytes() == configs and _record_bytes() is None
    assert _decision(project, suggestion_id)["decision"] == "accepted"


@pytest.mark.asyncio
async def test_a_real_offer_no_role_runs_says_so_on_the_real_path(team, owner):
    project = _project(owner)
    _suggestion(project, subject("claude-sonnet-5-4", SONNET))
    async with TestClient(TestServer(_app())) as client:
        [item] = await _cards(client)
    assert item["title"] == (
        "A newer AI model version (5.5 instead of 5.4) was offered, but it is not the main version "
        "of any team role now."
    )
    assert item["reason"] == NO_ROLE_DETAILS
    assert re.search(r"raphael-|Raphael CEO", item["title"]) is None


@pytest.mark.asyncio
async def test_check_12_a_reader_without_the_capability_gets_the_same_answer_as_before(team, owner):
    project = _project(owner)
    _suggestion(project, OFFER_A)
    async with TestClient(TestServer(_app())) as client:
        plain = await _feed(client, _FEED)
        named_other = await _feed(client, _FEED + "?capabilities=something_else")
    [item] = plain
    assert named_other == plain
    assert (item["kind"], item["title"], item["reason"]) == (
        "capability",
        "Use the newer version for part of the team",
        "It passed the account, fit and sample checks.",
    )
    assert "actions" not in item and "practice" not in item
