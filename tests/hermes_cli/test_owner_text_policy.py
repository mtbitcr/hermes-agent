"""The one owner-text policy and its shared checker (plan section F, card 1).

hermes_cli/owner_text.py holds the policy as one constant: the detection
rules, the fixed sentences of plan section D and the shared cases. The owner
app's copy is the module's canonical JSON output. These tests hold the
platform's checker and its owner-facing wrappers to that constant and to the
section D sentences, word for word.
"""

import contextlib
import functools
import json
import re
import time
from pathlib import Path

import pytest

from agent.redact import redact_sensitive_text
from hermes_cli import owner_text, owner_workspace as ow
from hermes_cli.owner_text import (
    OWNER_TEXT_POLICY,
    _with_word_stand_ins,
    check_owner_text,
    owner_text_policy_json,
)
from tests.hermes_cli.test_owner_suggestion_titles import _suggestion_title

_SENTENCES = {
    "title": "This piece of work has a title Raphael cannot show here.",
    "project_name": "This project has a name Raphael cannot show here.",
    "stop_reason_decision": "Raphael needs your answer before this work can continue.",
    "stop_reason_receipt": "Work stopped and needs attention.",
    "planner_prose": (
        "Raphael wrote part of this in a way it cannot show you. "
        "Ask Raphael to say it again in plain words."
    ),
    "stored_failure": (
        "Something went wrong inside Raphael while doing this work. "
        "Nothing you did caused it."
    ),
    "retry_reason": "Raphael could not try this work again.",
    "browser_network_error": (
        "Raphael could not be reached. Check your connection, then try again."
    ),
    "automation_start": "That start time has already passed. Tell Raphael a new time.",
}


def test_each_kind_falls_back_to_its_section_d_sentence():
    assert OWNER_TEXT_POLICY["sentences"] == _SENTENCES
    for kind, sentence in _SENTENCES.items():
        assert check_owner_text(None, kind) == sentence


@pytest.mark.parametrize("word", ["Passwort", "KENNWORT", "Paßwort", "PAẞWORT", "Пароль", "пАрОлЬ"])
def test_password_labels_follow_the_english_policy(word):
    for kind, sentence in _SENTENCES.items():
        for label in (word, "WLAN " + word, "WLAN-" + word, "E-Mail-" + word):
            for suffix in (": Violet42!", "='Violet42!'", ':\n"Violet42!"'):
                assert check_owner_text(label + suffix, kind) == sentence
        for template in ('{"%s": "Violet42!"}', "db_%s = Violet42!", "%s: new page"):
            text = template % word
            english = template % "Password"
            expected = text if check_owner_text(english, kind) == english else sentence
            assert check_owner_text(text, kind) == expected
        wrapped = word[:2] + "\n" + word[2:] + ": Violet42!"
        assert check_owner_text(wrapped, kind) == (wrapped if kind.startswith("stop_reason_") else sentence)


@pytest.mark.parametrize("text", [
    "Seite über Passwort-Sicherheit schreiben", "Passwort vergessen: neue Seite",
    "Kennwort ändern", "Страница про пароль", "Passwort ist Sommer2026",
    "Passworthilfe: neu", "Hauptpasswort: neu", "суперпароль: текст", "Привет: текст",
])
def test_password_prose_stays_readable(text):
    for kind in _SENTENCES.keys() - {"browser_network_error"}:
        assert check_owner_text(text, kind) == text
    assert redact_sensitive_text(text) == text


def test_uppercase_password_inside_a_longer_word_is_not_a_label():
    for text in ("SUPERPASSWORD=page", "HAUPTPASSWORT=page", "СУПЕРПАРОЛЬ=page"):
        for kind in ("title", "project_name"):
            assert check_owner_text(text, kind) == text
        assert redact_sensitive_text(text) == text


# Each word for a password with the English word in the same letter case.
_PASSWORD_WORDS = [
    ("passwort", "password"), ("Passwort", "Password"), ("PASSWORT", "PASSWORD"),
    ("kennwort", "password"), ("Kennwort", "Password"), ("KENNWORT", "PASSWORD"),
    ("paßwort", "password"), ("Paßwort", "Password"), ("PAẞWORT", "PASSWORD"),
    ("пароль", "password"), ("Пароль", "Password"), ("ПАРОЛЬ", "PASSWORD"),
    # The capital first letter starts a new word directly after another Russian word.
    ("МойПароль", "МойPassword"),
]
_PASSWORD_FORMS = [
    # Signs, quotation marks, breaks, two values and a JSON field.
    "{}: Violet42!", "{} : Violet42!", "{}:Violet42!", "{}=Violet42!", "{} = Violet42!", "{}='Violet42!'",
    '{}: "Violet42!"', "{}:\nViolet42!", "{}: Violet\n42!", "{}\n= Violet42!", "{} Violet42!", "{} - Violet42!", "({}): Violet42!",
    "„{}“: Violet42!", "Kasse: 7, {}: Violet42!", "{0}: Violet42! {0}: Other43!", '{{"{}": "Violet42!"}}',
    # What stands before the word or directly after it.
    "WLAN {}: Violet42!", "WLAN-{}: Violet42!", "WLAN_{}=Violet42!", "E-Mail-{}: Violet42!", "E-Mail-{} = Violet42!",
    "app.{}=Violet42!", "db_{} = Violet42!", "Büro-{}: Violet42!", "кафе-{}: Violet42!", "3{}: Violet42!",
    "٣{}: Violet42!", "٣{} = Violet42!", "{}s: Violet42!", "{}2: Violet42!", "{}2=Violet42!", "{}hilfe: neu",
    # Empty, zero, negative, NUL, multibyte and masked values.
    "{}", "{}:", "{}=", "{}: ", "{}: 0", "{}: -5", "{}: \x00", "{}: Vio\x00let42", "{}: пример 🌷", "{}: ***",
    "{}=*** neu",
    # Sentences and names.
    "Seite über {}-Sicherheit schreiben", "{} vergessen: neue Seite", "{} ändern", "Страница про {}",
    "{} ist Sommer2026", "Write a page about {} safety", "{}@bakery.at", "{}.bakery.at", "{}.рф", "@{}",
    "{}Hash 1234567", "{} Violet42! bakery.at", "bakery.at {}", "{} 0660 1234567",
]


def _answers(text):
    """Every kind of owner text and every wrapper: is ``text`` refused?"""
    wrappers = {
        "owner_title": (ow.owner_title, _SENTENCES["title"]),
        "owner_project_name": (ow.owner_project_name, _SENTENCES["project_name"]),
        "owner_stop_reason": (lambda value: ow.owner_stop_reason(value, fallback="refused"), "refused"),
    }
    return {
        **{kind: check_owner_text(text, kind) == sentence for kind, sentence in _SENTENCES.items()},
        **{name: shown(text) == sentence for name, (shown, sentence) in wrappers.items()},
    }


@pytest.mark.parametrize(("word", "english"), _PASSWORD_WORDS)
def test_each_password_word_gives_the_answers_of_the_english_word(word, english):
    wrong = [
        form for form in _PASSWORD_FORMS if _answers(form.format(word)) != _answers(form.format(english))
    ]
    assert wrong == []


@pytest.mark.parametrize(
    ("text", "english"),
    [
        ("Menüpasswort: Violet42!", "Menüpassword: Violet42!"),
        ("Cafékennwort=Violet42!", "Cafépassword=Violet42!"),
        ("Menüpaßwort: Violet42!", "Menüpassword: Violet42!"),
        ("dbPasswort=Violet42!", "dbPassword=Violet42!"),
        ("dbПароль=Violet42!", "dbPassword=Violet42!"),
        ("Hauptkennwort: neu", "Mainpassword: neu"),
        # The capital first letter starts a new word, also directly after a letter outside ASCII.
        # The checked text keeps the "р" of СуперПароль, because it is a letter of the word itself.
        ("МойПароль: Violet42!", "МойPassword: Violet42!"),
        ("ВайфайПароль=Violet42!", "ВайфайPassword=Violet42!"),
        ("MenüПароль: Violet42!", "MenüPassword: Violet42!"),
        ("СуперПароль: Violet42!", "СуперPassword: Violet42!"),
        # The Russian word in a longer Russian word is like the English word in an English one.
        ("суперпароль: текст", "superpassword: text"),
        ("СУПЕРПАРОЛЬ = page", "SUPERPASSWORD = page"),
        ("СуперПАРОЛЬ=page", "SuperPASSWORD=page"),
        ("Суперпароль Violet42! bakery.at", "Superpassword Violet42! bakery.at"),
        ("суперпароль@bakery.at", "superpassword@bakery.at"),
        # Glued to Latin letters it is no label (an accepted limit).
        ("myпароль: Violet42!", "mypassword: Violet42!"),
    ],
)
def test_a_password_word_in_a_longer_word_gives_the_answers_of_the_english_word(text, english):
    assert _answers(text) == _answers(english)


@pytest.mark.parametrize("word", ["paſſword", "Paſſwort", "PAſſWORT", "\u212aennwort"])
def test_stop_reasons_fold_the_same_letters_in_every_password_word(word):
    # Case-insensitive Python decided these kinds: there U+017F is an "s" and U+212A a "k".
    for kind in ("stop_reason_decision", "stop_reason_receipt"):
        assert check_owner_text(word + ": Violet42!", kind) == _SENTENCES[kind]


@functools.cache
def _is_shown(text, kind):
    return check_owner_text(text, kind) == text


@pytest.mark.parametrize("letter", list("ßẞпарольПАРОЛЬ"))
def test_a_letter_of_the_password_words_counts_like_any_other_letter(letter):
    # "ж" is in none of the words, so it stands for every other letter outside ASCII.
    texts = [(case["kind"], case["text"]) for case in OWNER_TEXT_POLICY["cases"] if case["text"]]
    texts += [
        (kind, text)
        for kind in ("title", "stop_reason_receipt")
        for text in (
            "Passwжrter bakery.at", "Schlжssel 1234567", "Bestжtigungscode bakery.at", "contraseжa bakery.at",
            "Paжwort bakery.at", "жжжжжж bakery.at", "жжжжжж@bakery.at", "жPIN bakery.at", "PINж bakery.at",
            "ж/tmp/shop", "жt_0000abcd", "t_0000abcdж", "жж@bakery.at", "@жжж", "bakery.жж", "Tisch ж1234567",
        )
    ]
    wrong = []
    for kind, text in texts:
        for form in (text, "ж" + text, text + "ж", text.replace(" ", " ж"), text.replace(" ", "ж")):
            form = re.sub(r"[^\W\d_a-zA-Z]", "ж", form)
            other = form.replace("ж", letter)
            if re.search("(?i)pa[ßẞ]wort", other):
                continue  # Here the letter completes the label itself.
            if _is_shown(form, kind) != _is_shown(other, kind):
                wrong.append((kind, other))
    assert wrong == []


@pytest.mark.parametrize("word", ["Password", "Passwort", "Kennwort", "Paßwort", "Пароль"])
def test_a_password_the_previous_version_stored_or_showed_is_hidden(word):
    for text in (f"{word}: Violet42!", f"WLAN {word}: Violet42!", f"Neue Kasse, {word}=Violet42!"):
        assert ow.owner_title(text) == _SENTENCES["title"]
        assert ow.owner_project_name(text) == _SENTENCES["project_name"]
        assert ow.owner_stop_reason(text, fallback="refused") == "refused"
        with contextlib.suppress(ow.OwnerWorkspaceError):  # The writer may also refuse the title.
            assert "Violet42" not in ow._native_owner_title(text, "title")


@pytest.mark.parametrize("text", ["МойПароль: Violet42!", "ВайфайПароль=Violet42!", "MenüПароль: Violet42!"])
def test_a_stored_password_after_a_capital_letter_inside_a_word_is_hidden(text):
    # The previous version stored such titles and names and showed them as they are.
    assert ow.owner_title(text) == _SENTENCES["title"]
    assert ow.owner_project_name(text) == _SENTENCES["project_name"]
    for kind in ("planner_prose", "stored_failure"):
        assert check_owner_text(text, kind) == _SENTENCES[kind]


def test_a_missing_or_empty_text_gives_the_sentence_of_its_kind():
    for kind, sentence in _SENTENCES.items():
        assert check_owner_text(None, kind) == check_owner_text("", kind) == sentence


def test_every_shared_case_holds():
    cases = OWNER_TEXT_POLICY["cases"]
    assert {case["kind"] for case in cases} == set(_SENTENCES)
    wrong = [
        case
        for case in cases
        if check_owner_text(case["text"], case["kind"]) != case["expected"]
    ]
    assert wrong == []


@pytest.mark.parametrize(
    "text",
    [
        "Cannot open /srv/place\nholder for reading",
        "Cannot open /srv/\nplaceholder for reading",
    ],
    ids=["break-inside-a-segment", "break-after-a-slash"],
)
def test_wrapped_path_falls_back(text):
    decision = _SENTENCES["stop_reason_decision"]
    receipt = _SENTENCES["stop_reason_receipt"]
    assert check_owner_text(text, "stop_reason_decision") == decision
    assert check_owner_text(text, "stop_reason_receipt") == receipt
    assert ow.owner_stop_reason(text) == decision
    assert ow.owner_stop_reason(text, fallback=receipt) == receipt


@pytest.mark.parametrize(
    "text",
    [
        "Failed to fetch",
        "Traceback (most recent call last):",
        "[Errno 111] Connection refused",
        "KeyError: 'name'",
    ],
)
def test_exception_text_falls_back(text):
    assert check_owner_text(text, "stored_failure") == _SENTENCES["stored_failure"]


@pytest.mark.parametrize(
    "text",
    [
        "I sent the plan to owner@example.test this morning.",
        "I asked @placeholder_owner to confirm the room.",
        "I posted the plan in chat -1001234567890 for you.",
    ],
    ids=["e-mail", "chat-handle", "chat-id"],
)
def test_addresses_fall_back(text):
    assert check_owner_text(text, "planner_prose") == _SENTENCES["planner_prose"]


@pytest.mark.parametrize(
    "text",
    [
        "Claude Opus drafted the plan for you.",
        "I checked the dates with GPT-5 first.",
        "Anthropic wrote the first draft.",
    ],
)
def test_model_and_provider_names_fall_back(text):
    assert check_owner_text(text, "planner_prose") == _SENTENCES["planner_prose"]


def test_owner_title_hides_a_leaking_title():
    title = "Follow up on t_0000abcd before Friday"
    assert ow.owner_title(title) == _SENTENCES["title"]
    assert check_owner_text(title, "title") == _SENTENCES["title"]
    name = "Archive /srv/placeholder"
    assert check_owner_text(name, "project_name") == _SENTENCES["project_name"]
    assert ow.owner_project_name(name) == _SENTENCES["project_name"]


@pytest.mark.parametrize(
    "title",
    ["Ship the thing", "Café naïve 日本語", "Ship the thing \U0001F680"],
    ids=["plain", "accented", "emoji"],
)
def test_plain_accented_and_emoji_titles_come_back_unchanged(title):
    assert ow.owner_title(title) == title
    assert ow.owner_project_name(title) == title
    assert check_owner_text(title, "title") == title
    assert check_owner_text(title, "project_name") == title


_PAST_THE_TITLE_BOUND = "Plan the shop " + "x" * 240 + " t_0000abcd"
_PAST_THE_NAME_BOUND = "Shoe Shop " + "z" * 160 + " t_0000abcd"


@pytest.mark.parametrize(
    "text",
    [
        "Archive /srv/place\nholder",
        "Archive /srv/\nplaceholder",
        "Follow up on t_0000\nabcd before Friday",
        "Rebuild 0a1b\n2c3 tonight",
        _PAST_THE_TITLE_BOUND,
    ],
    ids=[
        "path-break-inside-a-segment",
        "path-break-after-a-slash",
        "wrapped-kernel-id",
        "wrapped-commit-id",
        "id-past-the-bound",
    ],
)
def test_owner_title_checks_the_whole_input(text):
    assert ow.owner_title(text) == _SENTENCES["title"]


@pytest.mark.parametrize(
    "text",
    [
        "Archive /srv/place\nholder",
        "Archive /srv/\nplaceholder",
        "Notes t_0000\nabcd",
        _PAST_THE_NAME_BOUND,
    ],
    ids=[
        "path-break-inside-a-segment",
        "path-break-after-a-slash",
        "wrapped-kernel-id",
        "id-past-the-bound",
    ],
)
def test_owner_project_name_checks_the_whole_input(text):
    assert ow.owner_project_name(text) == _SENTENCES["project_name"]


@pytest.mark.parametrize(
    "title",
    [
        "Archive /srv/placeholder",
        "Check run_12345678 tonight",
        "Check 123e4567-e89b-12d3-a456-426614174000",
        "Ask Anthropic for the draft",
        "Fix password: placeholder",
    ],
    ids=["path", "run-id", "uuid", "provider", "secret"],
)
def test_owner_title_private_pattern_matches_get_the_title_sentence(title):
    assert ow.owner_title(title) == _SENTENCES["title"]


def test_wrappers_keep_their_blank_answers_and_dispatcher_prefix_rules():
    assert ow.owner_title("   ") == "Untitled work item"
    assert ow.owner_title(None) == "Untitled work item"
    assert ow.owner_project_name("") == "Untitled Project"
    assert ow.owner_title("B03 — Shoe Shop") == "Shoe Shop"
    assert ow.owner_project_name("B03 — Shoe Shop") == "B03 — Shoe Shop"
    assert ow.owner_title("B03 — Free Samples") == "Free Samples"
    assert ow.owner_project_name("B03 — Free Samples") == "B03 — Free Samples"


def _texts_around(bound):
    """Texts of ``bound - 1`` to ``bound + 2`` code points, and far over it."""
    for length in (bound - 1, bound, bound + 1, bound + 2, bound * 2):
        yield "x" * length
        yield "Plan the shop " + "x" * (length - 14)
        yield "\xe9" * length
        yield "\U0001F680" * length
        yield "e\u0301" * (length // 2) + "x" * (length % 2)
        yield " " + "y" * (length - 2) + " "


@pytest.mark.parametrize(
    "kind, wrapper, bound",
    [("title", ow.owner_title, 240), ("project_name", ow.owner_project_name, 160)],
    ids=["title", "project-name"],
)
def test_wrappers_agree_with_the_checker_at_and_above_the_bound(kind, wrapper, bound):
    assert OWNER_TEXT_POLICY["rules"]["kinds"][kind]["max_length"] == bound
    for text in _texts_around(bound):
        expected = check_owner_text(text, kind)
        assert (expected == _SENTENCES[kind]) == (len(text) > bound), text
        assert wrapper(text) == (expected if len(text) > bound else expected.strip())


def test_the_checker_takes_no_length_bypass():
    with pytest.raises(TypeError):
        check_owner_text("x" * 241, "title", bounded=False)


@pytest.mark.parametrize(
    "text",
    [
        "Preisliste 2026/27",
        "Set up 24/7 phone booking",
        "Write texts for A/B test",
        "Send invoice 2026001 to Anna",
        "Rechnung 20261223",
        "Call Anna: +43 660 1234567",
        "Call 06601234567",
        "Call +43-660-1234567",
        "Mail info+news@my-shop.at",
        "Publish the page on bakery-wien.at",
        "Write to office@bakery.at",
        "Post on Instagram @bakerywien",
        "Paket-Nr. 1234567 suchen",
        "Prüfe Dr.Müller",
        "Sell the gift box on Amazon",
        "Order 1234567890123456789",
        "Call +15550100 about the room",
        "Rechnung 8545550", "Wien/Berlin.", "Кофе/чай.", "Help desk 24/7.", "Termin:Mai", "Titel: Angebot", "Tel:0664 1234567", "Raum:7",
        "Review Claude Design",
        "Meet at 12:30",
        "Use 1234567xyz",
        "Visit www.example.test today",
        "Read example.test today",
    ],
)
def test_business_names_are_shown(text):
    _shown_in_titles_and_names(text)


@pytest.mark.parametrize(
    "text",
    [
        "Fix password: placeholder",
        "See task_123456",
        "Commit cdaadcc",
        "Commit 8545550",
        "Publish revision abcdefa",
        "SHA: 1111111",
        "See t_0000\nabcd",
        "Revision 123456a",
        "Revision ABCDEF1",
        "Revision 0a1b\n2c3",
        "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        "11111111111111111111",
        "Visit https://bakery.at",
        "mailto:office@bakery.at",
        "bakery.at/menu",
        "bakery.at:443",
        "bakery.at?item=1",
        "bakery.at#menu",
        "user:pass@bakery.at",
        "localhost",
        "user@dev-server",
        "bakery.internal",
        "staff.local",
        "Use Amazon Web Services",
        "Use Amazon2",
        "192.0.2.1",
        "Open /tmp",
        "Open (/tmp)",
        "Open ~/notes",
        "Open C:notes",
        "Open src/lib/main",
        "Open src\\main",
        "Open src∕main",
        "Open src/main.py",
        "Open ./main",
        "Send to -1234567",
        "Ping <@U012AB3CD>",
        "Fix KeyError: 'name'",
        "Ask AWS",
        "Use bedrock",
        "Use amazon-bedrock",
        "Use amazon.nova",
        "Use Amazon Titan",
        "Use Amazon/preview",
        "Use GPT-5",
        "Call @bakerywien about p_0000abcd",
        "Use eyJplaceholder.placeholder",
    ],
)
def test_private_details_override_readable_names(text):
    for kind in ("title", "project_name"):
        assert check_owner_text(text, kind) == _SENTENCES[kind]
    assert ow.owner_title(text) == _SENTENCES["title"]
    assert ow.owner_project_name(text) == _SENTENCES["project_name"]


@pytest.mark.parametrize(
    "text",
    [
        "Open config/settings.py",
        "Open (/srv/placeholder)",
        "Open config∕settings.py",
        "Open config＼settings.py",
        "Use https://example.test/help",
        "Publish revision 0a1b2c3",
    ],
    ids=[
        "relative-path",
        "bracketed-path",
        "division-slash",
        "fullwidth-backslash",
        "web-address",
        "short-commit-id",
    ],
)
def test_titles_and_project_names_refuse_paths_addresses_and_commit_ids(text):
    assert check_owner_text(text, "title") == _SENTENCES["title"]
    assert check_owner_text(text, "project_name") == _SENTENCES["project_name"]
    assert ow.owner_title(text) == _SENTENCES["title"]
    assert ow.owner_project_name(text) == _SENTENCES["project_name"]


@pytest.mark.parametrize(
    "text",
    [
        "Use Azure for the draft.",
        "Ask OpenRouter for the draft.",
        "OpenAIで確認した。",
        "確認はClaudeで。",
        "Plan it with Together AI.",
        "Draft it with gemma-2.",
    ],
    ids=["azure", "openrouter", "before-japanese", "after-japanese", "qualified", "versioned"],
)
def test_provider_and_model_names_are_hidden_next_to_any_text(text):
    assert check_owner_text(text, "planner_prose") == _SENTENCES["planner_prose"]
    assert check_owner_text(text, "title") == _SENTENCES["title"]
    assert ow.owner_title(text) == _SENTENCES["title"]
    assert ow.owner_project_name(text) == _SENTENCES["project_name"]


@pytest.mark.parametrize(
    "text",
    [
        "Plan the trip together",
        "Book the fireworks",
        "Fireworks for the shop",
        "Order a custom cake",
        "Check the actual cost",
        "Reset the router",
        "Mark the vertex of the roof",
        "Find a local shop",
        "Next step: book the room",
        "Free lunch or dinner",
        "Go to the shop",
        "Build a ramp for the van",
        "Buy a kilo of flour",
        "Add solar panels",
        "Sketch a meta plan",
        "Nous avons r\xe9serv\xe9 la salle",
        "Find your muse",
        "Ask the team to upstage nobody",
        "Find the zen garden",
        "Book a moonshot venue",
        "Fw: budget for the shop",
        "Gluten-Free Bread",
        "Shop \u2014 Free Delivery",
    ],
)
def test_everyday_words_that_name_a_provider_stay_readable(text):
    assert ow.owner_title(text) == text
    assert ow.owner_project_name(text) == text
    assert check_owner_text(text, "title") == text
    assert check_owner_text(text, "project_name") == text
    assert check_owner_text(text, "planner_prose") == text


def test_lowercase_bedrock_is_refused_by_the_checker_and_both_wrappers_alike():
    # The old private title pattern refuses it in any case; the policy agrees.
    _refused_everywhere("Fix the bedrock of the plan")


def _refused_everywhere(text):
    assert check_owner_text(text, "title") == _SENTENCES["title"], text
    assert check_owner_text(text, "project_name") == _SENTENCES["project_name"], text
    assert check_owner_text(text, "planner_prose") == _SENTENCES["planner_prose"], text
    assert ow.owner_title(text) == _SENTENCES["title"], text
    assert ow.owner_project_name(text) == _SENTENCES["project_name"], text


def _shown_in_titles_and_names(text):
    assert check_owner_text(text, "title") == text, text
    assert check_owner_text(text, "project_name") == text, text
    assert ow.owner_title(text) == text, text
    assert ow.owner_project_name(text) == text, text


_REGISTERED_NAMES = [
    "ZAI", "Zhipu", "GLM", "Z.AI", "z-ai", "GMI", "Copilot", "Kimi", "Codex",
    "Nemotron", "Moonshot AI", "Gemini", "Vertex AI",
    "Amazon Bedrock", "AWS", "Azure", "OpenRouter", "Anthropic", "Claude",
    "OpenAI", "ChatGPT", "GPT", "DeepSeek", "Qwen", "Grok", "xAI", "x.ai",
    "MiniMax", "Mini-Max", "StepFun", "Xiaomi", "MiMo", "Nous Research",
    "NousResearch", "Novita", "NVIDIA", "Ollama", "vLLM", "llama.cpp", "Llama",
    "Mistral", "Gemma", "Hugging Face", "HuggingFace", "Arcee", "DeepInfra",
    "Kilo Code", "KiloCode", "OpenCode", "CommandCode", "Nebius",
    "Upstage Solar", "Fireworks AI", "Together AI", "Actual Computer",
    "Ramp Router", "Meta AI", "Muse Spark", "Vercel", "DashScope", "Alibaba",
    "Sonnet", "Opus", "Haiku",
]


@pytest.mark.parametrize("name", _REGISTERED_NAMES)
def test_registered_model_and_provider_names_are_hidden_in_any_form(name):
    for text in (
        f"Use {name} for the draft.",
        f"Ask {name} for the draft.",
        f"Use {name.upper()} for the draft.",
        f"Use **{name}** for the draft.",
        f"Use `{name}` for the draft.",
        f"Use ({name}) for the draft.",
        f"Use “{name}”, then send it.",
        f"用{name}写稿。",
        f"{name}で確認した。",
        f"Проверь в {name}.",
        f"{name}",
        f"{name}s are slow today",
        f"Use {name}4 for the draft.",
        f"Use {name}-3.5 for the draft.",
    ):
        _refused_everywhere(text)


@pytest.mark.parametrize(
    "name",
    ["zai", "zhipu", "glm", "gmi", "copilot", "kimi", "codex", "nemotron", "gemini",
     "claude", "openai", "gpt", "qwen", "deepseek", "grok", "minimax",
     "bedrock"],
)
def test_names_are_hidden_in_lowercase_too(name):
    _refused_everywhere(f"ask {name} for the draft")
    _refused_everywhere(f"ask {name}2 for the draft")


# The owner connects GitHub and Claude Design themselves, so both read
# (owner decision of 2026-10-26).
@pytest.mark.parametrize("name", ["GitHub", "github", "GITHUB"])
def test_github_is_readable_in_planner_prose(name):
    text = f"I opened the pull request on {name} for you."
    assert check_owner_text(text, "planner_prose") == text


@pytest.mark.parametrize("name", ["Claude Design", "claude design", "CLAUDE DESIGN"])
def test_claude_design_is_readable(name):
    text = f"I drew the first screens in {name} for you."
    assert check_owner_text(text, "planner_prose") == text


@pytest.mark.parametrize(
    "name",
    ["Claude", "Claude 4", "Claude Opus", "Claude  Design", "Claude Designer"],
    ids=["alone", "version", "model-family", "two-spaces", "longer-word"],
)
def test_claude_in_every_other_form_stays_hidden(name):
    text = f"I drew the first screens in {name} for you."
    assert check_owner_text(text, "planner_prose") == _SENTENCES["planner_prose"]
    # The same sentence naming Claude Design reads, so the form alone hides it.
    shown = text.replace(name, "Claude Design")
    assert check_owner_text(shown, "planner_prose") == shown


# GitHub reads, but the GitHub Models provider aliases
# (plugins/model-providers/copilot) stay hidden.
@pytest.mark.parametrize(
    "alias",
    ["github-models", "github-model", "GitHub Models", "GitHub Model",
     "GITHUB-MODELS", "github-models4"],
)
def test_github_models_provider_aliases_stay_hidden(alias):
    text = f"I used {alias} for your draft."
    _refused_everywhere(text)
    # The same sentence naming GitHub alone reads, so the alias alone hides it.
    shown = text.replace(alias, "GitHub")
    for kind in ("title", "project_name", "planner_prose"):
        assert check_owner_text(shown, kind) == shown, kind


# The owner connects Google services such as Gmail, Calendar and Drive
# themselves, so Google reads in any letter case.
@pytest.mark.parametrize(
    "name",
    ["Google", "google", "GOOGLE", "gOoGlE", "Google Drive", "Google Calendar",
     "Gmail on Google"],
)
def test_google_is_readable_in_planner_prose_and_titles(name):
    text = f"Check {name} for the invite."
    for kind in ("planner_prose", "title"):
        assert check_owner_text(text, kind) == text, kind
    assert ow.owner_title(text) == text


# Google's own model families and its AI platform stay hidden.
@pytest.mark.parametrize(
    "name",
    ["Gemini", "gemini", "GEMINI", "Gemini 2.5 Pro", "Gemma", "gemma", "gemma-3",
     "GCP", "gcp", "Vertex AI"],
)
def test_google_model_families_and_ai_platform_stay_hidden(name):
    _refused_everywhere(f"Draft the invite with {name}.")


# A model named through Google stays hidden: google in any letter case, then
# a colon or a slash, with or without a space, then the model.
@pytest.mark.parametrize(
    "text",
    [
        "Draft it with google/gemini-2.5-pro.",
        "Draft it with Google / Gemma 3.",
        "Draft it with GOOGLE/GEMINI.",
        "Draft it with google:gemini-2.5-flash.",
        "Draft it with Google: Gemma 3.",
        "Draft it with GOOGLE : GEMINI.",
    ],
    ids=["slash", "slash-spaced", "slash-upper", "colon", "colon-spaced", "colon-upper"],
)
def test_a_model_named_through_google_stays_hidden(text):
    _refused_everywhere(text)


# A model named through Google stays hidden whatever it is called, also when
# its name is listed nowhere.
_GOOGLE_JOINTS = {
    "colon": ":", "colon-space-after": ": ", "colon-space-before": " :",
    "colon-spaced": " : ", "slash": "/", "slash-space-after": "/ ",
    "slash-space-before": " /", "slash-spaced": " / ",
}


@pytest.mark.parametrize(
    "joint", list(_GOOGLE_JOINTS.values()), ids=list(_GOOGLE_JOINTS)
)
@pytest.mark.parametrize(
    "model",
    ["palm-2", "codegemma-7b", "text-bison", "imagen-4", "veo-3",
     "learnlm-1.5-pro-experimental"],
)
def test_any_model_named_through_google_stays_hidden(model, joint):
    for google in ("google", "Google", "GOOGLE", "gOoGlE"):
        _refused_everywhere(f"Draft it with {google}{joint}{model}.")


# Google's AI provider and platform names stay hidden though Google reads:
# Google AI Studio and Google Vertex, also as the provider aliases
# google-ai-studio and google-vertex, and Google Cloud.
@pytest.mark.parametrize(
    "name",
    ["Google AI Studio", "google-ai-studio", "Google Cloud", "Google Cloud Platform",
     "google-vertex"],
)
def test_google_ai_provider_and_platform_names_stay_hidden(name):
    for written in (name, name.upper(), name.lower()):
        _refused_everywhere(f"I used {written} for your draft.")


# Every line break the checker knows: the policy's "line_break".
_LINE_BREAKS = {
    "lf": "\n", "cr": "\r", "crlf": "\r\n", "vertical-tab": "\u000b",
    "form-feed": "\u000c", "next-line": "\u0085", "line-separator": "\u2028",
    "paragraph-separator": "\u2029",
}


def test_the_line_breaks_are_every_one_the_checker_knows():
    every_character = "".join(map(chr, range(0x110000)))
    line_break = OWNER_TEXT_POLICY["rules"]["line_break"]
    assert set(re.findall(line_break, every_character)) | {"\r\n"} == set(
        _LINE_BREAKS.values()
    )


# Claude Design reads only where the text as given joins its two words with
# one space; a line break in that place, alone or beside a space, hides it.
@pytest.mark.parametrize(
    "joint", ["{}", " {}", "{} "], ids=["alone", "space-before", "space-after"]
)
@pytest.mark.parametrize(
    "line_break", list(_LINE_BREAKS.values()), ids=list(_LINE_BREAKS)
)
def test_a_line_break_between_claude_and_design_keeps_it_hidden(line_break, joint):
    text = "I drew the first screens in Claude{}Design for you."
    _refused_everywhere(text.format(joint.format(line_break)))
    # In the same sentence one space reads and two spaces stay hidden.
    one_space = text.format(" ")
    for kind in ("title", "project_name", "planner_prose"):
        assert check_owner_text(one_space, kind) == one_space, kind
    _refused_everywhere(text.format("  "))


# Which Claude Design reads is decided once, from the text as given, before
# any line-break form is made (owner rule, round 2): a form never takes it
# away and never grants it.
_JOINTS = {"alone": "{}", "space-before": " {}", "space-after": "{} "}
_CHECKED_KINDS = ["planner_prose", "title", "project_name"]


@pytest.mark.parametrize("kind", _CHECKED_KINDS)
@pytest.mark.parametrize("joint", list(_JOINTS.values()), ids=list(_JOINTS))
@pytest.mark.parametrize(
    "line_break", list(_LINE_BREAKS.values()), ids=list(_LINE_BREAKS)
)
def test_claude_design_at_the_end_of_a_line_reads(line_break, joint, kind):
    text = "I drew the screens in Claude Design{}for you."
    at_the_end = text.format(joint.format(line_break))
    assert check_owner_text(at_the_end, kind) == at_the_end
    # The same break between the two words keeps Claude hidden.
    between = "I drew the screens in Claude{}Design for you.".format(
        joint.format(line_break)
    )
    assert check_owner_text(between, kind) == _SENTENCES[kind]


@pytest.mark.parametrize("kind", _CHECKED_KINDS)
@pytest.mark.parametrize("joint", list(_JOINTS.values()), ids=list(_JOINTS))
@pytest.mark.parametrize(
    "line_break", list(_LINE_BREAKS.values()), ids=list(_LINE_BREAKS)
)
def test_a_claude_design_only_a_line_break_form_makes_stays_hidden(
    line_break, joint, kind
):
    # Closed up, this reads "Claude Design", but the text as given holds no
    # Claude Design.
    text = "I drew the screens in Clau{}de Design for you.".format(
        joint.format(line_break)
    )
    assert check_owner_text(text, kind) == _SENTENCES[kind]


# A letter, digit or mark of any script right after Design or right before
# Claude is no boundary.
_LETTERS_AND_DIGITS = {
    "ascii-letters": "er", "ascii-digit": "2", "accented-letter": "\u00e9",
    "cjk-letter": "\u65e5", "dotless-i": "\u0131", "arabic-indic-digit": "\u0663",
    "fullwidth-digit": "\uff12", "superscript-digit": "\u00b2",
    "combining-mark": "\u0301",
}


@pytest.mark.parametrize("kind", _CHECKED_KINDS)
@pytest.mark.parametrize(
    "after", list(_LETTERS_AND_DIGITS.values()), ids=list(_LETTERS_AND_DIGITS)
)
def test_a_letter_or_digit_right_after_design_keeps_claude_hidden(after, kind):
    text = f"I drew the screens in Claude Design{after}{{}}for you."
    for rest in [" ", *_LINE_BREAKS.values()]:
        assert check_owner_text(text.format(rest), kind) == _SENTENCES[kind], rest


@pytest.mark.parametrize("kind", _CHECKED_KINDS)
@pytest.mark.parametrize(
    "before",
    ["\u00e9", "e\u0301", "\u65e5\u672c", "\u0663"],
    ids=["accented-letter", "letter-and-mark", "cjk-letters", "arabic-indic-digit"],
)
def test_a_letter_or_digit_right_before_claude_keeps_it_hidden(before, kind):
    text = f"I drew the screens in {before}Claude Design for you."
    assert check_owner_text(text, kind) == _SENTENCES[kind]


@pytest.mark.parametrize(
    "word",
    ["Fireworks", "Vertex", "Router", "Custom", "Actual", "Local",
     "Step", "Solar", "Meta", "Muse", "Ramp", "Kilo", "Moonshot", "Nous",
     "Upstage", "Zen", "Free", "Go", "Or"],
)
def test_everyday_words_are_hidden_in_their_product_forms(word):
    for text in (
        f"Use {word} for the draft.",
        f"Use **{word}** for the draft.",
        f"Use {word.upper()} for the draft.",
        f"用{word}写稿",
        f"{word}で確認",
        f"Use {word.lower()}3 for the draft.",
        f"Use {word.lower()}-2.5 for the draft.",
        f"Use {word.lower()}:auto for the draft.",
    ):
        _refused_everywhere(text)


@pytest.mark.parametrize(
    "text",
    [
        "Read example.fr today", "Read example.at today", "Read example.cz today",
        "Read EXAMPLE.FR today", "Read example.co.uk today", "Read my-site.shop today",
        "Read **example.fr** today", "Read (example.fr) today", "Read example.fr.",
        "Read example.fr, then reply", "Read 1example.io today",
        "Read пример.рф today",
        "Read b\xfccher.de today", "Read 例え.jp today",
        "Read 例子.中国 today",
        "Read github.com today", "Read googleapis.com today",
        "Ask **@placeholder_owner** to confirm.", "Ask .@placeholder_owner to confirm.",
        "Ask @\xe9quipe to confirm.", "Ask @Иван to confirm.",
        "Ask иван@почта.рф to confirm.",
        "Ask @1234 to confirm.", "Ask @_owner to confirm.",
        "Ask (@owner) to confirm.", "Ask @小明 to confirm.",
    ],
)
def test_only_prose_refuses_public_names_and_contacts(text):
    _shown_in_titles_and_names(text)
    assert check_owner_text(text, "planner_prose") == _SENTENCES["planner_prose"]


@pytest.mark.parametrize(
    "text",
    [
        "Open https://github.com/example/shop today",
        "Open https://www.googleapis.com/calendar/v3 today",
        "Read example。com today", "Read example．com today",
        "Read example｡com today", "Read example․com today",
        "Read example﹒com today",
        "Ask ＠placeholder_owner to confirm.", "Ask ﹫placeholder_owner to confirm.",
        "Ask x@y to confirm.", "Ask owner@@x",
    ],
)
def test_links_lookalikes_and_malformed_contacts_stay_hidden(text):
    _refused_everywhere(text)


@pytest.mark.parametrize(
    "text",
    [
        "Bring snacks, e.g. chips", "Bring snacks, i.e. chips", "Book 3.5 hours",
        "Ship v2.1 of the menu", "Done. Next we book the room",
        "确认了。明天见",
        "確認した。次へ進む",
        "Meet @ 5pm", "Ship the thing", "Caf\xe9 na\xefve 日本語",
        "Ship the thing \U0001F680", "Wait... then book it",
    ],
)
def test_ordinary_dotted_and_at_sign_text_is_shown(text):
    _shown_in_titles_and_names(text)


# The hidden list of the owner's decision, kind by kind. A made-up key stands in
# parts, so that a scanner for secrets does not stop at this file.
_LETTERS = "abcdefghijklmnopqrstuvwxyz"
_STAYS_HIDDEN = [
    # Keys, passwords and access codes.
    "Discord MTIzNDU2Nzg5MDEyMzQ1Njc4" + ".GabcdE." + _LETTERS + "0123456789AB",
    "Twilio SK" + "0123456789abcdef0123456789abcdef",
    "SG." + "abcdefghijklmnopqrstuv" + "." + _LETTERS + "0123456789ABCDEFG",
    "API key: " + "abc123def456ghi789",
    "token=" + "abcdef123456xyz",
    "Telegram bot 123456789:" + "AAHdqTcvCH1vGWJxfSeofSAs0K5PALDsaw8",
    "Stripe sk_live_" + "0123456789abcdefghijABCD",
    "Google AIza" + "SyA1234567890abcdefghijklmnopqrstuvw",
    "npm_" + _LETTERS + "0123456789",
    "npm_" + _LETTERS,
    "Stripe sk_live_" + _LETTERS,
    "Google AIza" + _LETTERS + "ABCDEFGHI",
    "Token eyJ" + "hbGciOiJIUzI1NiJ9" + ".eyJ" + "zdWIiOiIxMjM0In0" + "." + _LETTERS,
    "Passwort 12345678", "WLAN-Passwort: 12345678", "Passwort ist 12345678",
    "Password for the shop 12345678", "Kennwort 7654321", "PIN 12345678", "PIN: 12345678",
    "PIN12345678", "PIN-Code 12345678", "12345678 ist die PIN", "TAN 1234567", "PUK 12345678",
    "Code 12345678", "Zugangscode 12345678", "Sicherheitscode: 1234567", "access code 12345678",
    "Key 12345678", "Schlüssel 12345678", "Token 12345678", "Passwort bakery/2026",
    "Password abc@def.at", "Passwort sommer.haus", "Kreditkarte 4111111111111111",
    "Passwörter 1234567", "Visa 4111 1111 1111 1111 12/27",
    "eyJ" + "hbGciOiJIUzI1NiIsInR5cCI",
    # Internal ids.
    "Session 20261224_203012_a1b2c3", "Session 20261224_203012_123456",
    "Session 20261224_203012_abcdef", "proc_123456789012", "deleg_12345678",
    "deleg_abcdefab", "work-12345678", "file_12345678", "h_0123456789",
    "cron_20261224_203012", "msg_1234567890", "WORK-12345678", "Session-ID 12345678",
    "session_id=12345678", "550e8400-e29b-41d4-a716-446655440000",
    # File names and paths with a sign.
    "$HOME/notes", "notes.txt", "main.py", "config.yaml", "report.pdf", "Fix main.rs",
    "README.md", "run.sh", "logo.ai", "script.pl", "%APPDATA%/hermes", "@scope/pkg",
    # Links with a scheme.
    "tel:+436601234567", "sms:+436601234567", "data:text/html,hello", "Tel:+436601234567",
    "sip:anna@bakery.at", "xmpp:anna@bakery.at", "git@host:owner/repo",
    # Names of computers in a network.
    "fritz.box", "nas.home", "nas.home.arpa", "server.corp", "server1.intern",
    "server.private", "kubernetes.default.svc", "laptop.tail1234.ts.net",
    "nas.intern.bakery.at", "abc123.myfritz.net", "root@nas.local",
    # Chat ids.
    "telegram:123456789", "discord:123456789012345678", "chat_id=123456789",
    "chat_id: 123456789", "Chat-ID 123456789", "signal:+436601234567",
    "43660123456@s.whatsapp.net", "123456789-1612345678@g.us", "120363012345678901@g.us",
    "@anna:matrix.org", "!abcdefGHIJ:matrix.org", "Telegram 123456789",
    "Telegram-Gruppe 123456789", "Chat #123456789", "Chat „123456789“", "Slack U01234567",
    "Discord channel 123456789012345678", "WhatsApp 436601234567", "user id 123456789",
    "@123456789", "user 123456789012345678", "room 123456789012",
    # Error names.
    "sqlite3.OperationalError", "java.lang.NullPointerException",
    "requests.exceptions.ConnectionError", "System.IO.IOException", "socket.timeout",
    # Model and product names.
    "Amazon Q", "Amazon SageMaker", "Amazon Q Developer", "Amazon Lex", "amazon-q",
    # Commit numbers.
    "v2.1.0-14-g0a1b2c3", "commit `cdaadcc`", "commit (8545550)", 'commit "cdaadcc"',
    "commit/cdaadcc", "Commit id 8545550", "Commit-ID cdaadcc", "Commit no. 8545550",
    "Commit in 8545550", "Commits cdaadcc", "SHA-1 cdaadcc", "SHA-256 cdaadcc",
    "Build number 1234567", "Build-Nr. 8545550", "build_8545550", "build8545550",
    "cherry-pick cdaadcc", "merge cdaadcc", "HEAD cdaadcc", "Release 8545550",
    "Version 8545550", "changeset 8545550", "Commit    8545550", "Buildnummer 8545550",
    "commit/8545550", "HEAD is now at 8545550", "Commit mit der Nummer 8545550",
    "0a1b2c3", "main@0a1b2c3", "v 8545550", "reset to 8545550", "rebase onto 8545550",
    "branch 8545550", "Deploy 8545550", "HEAD~1 8545550", "PR 8545550", "merged 8545550",
    "git show 8545550", "V8545550", "Pipeline 8545550", "Session.corp@",
    # A password, a code or a key next to an address, a phone number or a long number.
    "Login office@bakery.at Sommer2026!", "FTP bakery.at user anna pass Sommer2026!",
    "Türcode 4711, Anna 0660 1234567", "whsec_" + _LETTERS + "012345 bakery.at",
    "bakery.at whsec_" + _LETTERS + "012345", "Amazon Passwort Sommer2026!",
    "Code der Kasse 12345678", "Paßwort Sommer2026! bakery.at", "contraseña Sommer2026! bakery.at",
    "пароль Sommer2026! bakery.at", "bakery.at пароль Sommer2026!", "WLAN-пароль Sommer2026! bakery.at",
    "glpat-" + "abc123 bakery.at", "bakery.at sk-" + "abc123", "pk_live_" + "abcd1234 bakery.at",
    "GOCSPX-" + "abcdEFGH bakery.at", "Schluessel 12345678", "CODE12345", "SAFE1234",
    # A key without a known prefix, also with the address or the number inside it.
    "bakery.at v7Kq" + "Zr2mXw9TbL4pHs8N", "3aB" + "cdefghijklmnop bakery.at",
    "3aB/" + "abcdefghijklm", "1234567xY-" + "cdefghi", "aB/1x" + "cdefghijklmn", "GR1348941" + "xyzw",
    # File names and computers after a dot, in upper case and with a hyphen.
    ".env.production", "Edit .env.production", ".gitlab-ci.yml", "No proxy .bakery.internal",
    ".fritz.box", ".kubernetes.default.svc", ".sqlite3.OperationalError",
    "Laptop.Tail1234.TS.net", "abc123.MyFritz.net", "Bakery.DuckDNS.org",
    "43660123456@S.WhatsApp.net", "120363012345678901@G.us",
    "db-prod.bakery.at", "app-server.bakery.at", "nas-wien.bakery.at", "web-db-01.bakery.at",
    "static.12.34.56.78.clients.your-server.de", "12-34-56-78.adsl.bakery.at",
    # Any words between a word for a chat, a commit or a card and its number.
    "Telegram Anna 123456789", "Telegram chat with Anna 123456789",
    "Discord user anna 123456789012345678", "Slack Anna U01234567", "user anna 123456789",
    "Telegram für Rechnung 2026001, Anna 123456789", "WhatsApp Anna 0660 1234567, Chat 123456789",
    "Commit from Anna 8545550", "Build failed 8545550", "Release candidate 8545550",
    "Version 2.1 (8545550)", "Build 12 8545550", "cherry-picked 8545550", "cherry picked 8545550",
    "Pull request 8545550", "pull-request 8545550", "Hotfix 8545550", "ref 8545550",
    "checksum 8545550", "v1.2.3-8545550", "2.1.0-8545550", "2.1 (8545550)", "2.1.0+8545550",
    "Release Party 20261224", "Karte von Anna 4111" + "111111111111",
    # A date, a time or a version before the number makes it no phone number.
    "Telegram um 10:30 123456789", "Telegram um 10:05 123456789", "Telegram am 24.12.2026 123456789",
    "Chat 24.12. 987654321", "Telegram 2026-12-24 123456789", "Discord v1.0 123456789012345678",
    "Release 05.12. 8545550", "Release 01.02.2026 8545550", "Build 2026-01-05 8545550",
    "Release 2.0 8545550", "Release 2.1.0 8545550", "Commit um 10:05 8545550",
    "Karte am 05.12. 4111" + "111111111111",
    "Karte von Anna Nr. 4111" + "111111111111",
    # A key, a password or a code directly after another sign.
    "Shop-glpat-" + "abc123 bakery.at", "Rechnung 2026001 Kasse-sk-" + "abc123def456",
    "Shop/passwd Sommer2026! bakery.at", "etc/passwd Sommer2026! bakery.at",
    "@пароль Sommer2026! bakery.at", "кафе.пароль Sommer2026! bakery.at",
    # A letter and its mark can be stored as two signs, which look like one.
    "Schlu\u0308ssel Sommer2026! bakery.at", "Passwo\u0308rter Sommer2026! office@bakery.at",
    "Zuga\u0308nge anna Sommer2026! bakery.at", "SCHLU\u0308SSEL Sommer2026! bakery.at",
    "Besta\u0308tigungscode 4711, Anna 0660 1234567", "Codewo\u0308rter Sommer2026! bakery.at",
    "Paßwo\u0308rter Sommer2026! bakery.at", "contrasen\u0303a Sommer2026! bakery.at",
    "таи\u0306ник Sommer2026! bakery.at",
    # The cost of that: these look like a short key or a word of another script.
    "Filiale-sk-risk bakery.at", "@москва", "кафе.москва",
    # A word for a computer as a piece of its own, with a number and one letter.
    "server1-wien.bakery.at", "Neustart srv01-wien.bakery.at", "nas2-lager.bakery.at",
    "web-db1-wien.bakery.at", "web-server-wien.bakery.at", "server1a.bakery.at",
    "server1.bakery.at", "server-wien.bakery.at", "wien-server1.bakery.at",
    "srv1-wien.bakery.at", "srv12345-wien.bakery.at", "srv12345.bakery.at",
    # A phone number has at most 15 digits. What follows is one more number.
    "Telegram Anna 0660 1234567 123456789", "Commit Anna 0660 1234567 8545550",
    "Karte Anna 0660 1234567 4111" + "111111111111", "Discord Tisch 12 123456789012345678",
    "Telegram Anna 0123456789012345678", "Commit Anna 0123456789012345678",
    "Karte Anna 0123456789012345", "user anna 0123456789012345",
    "Tag 01 5123456 2026001", "WhatsApp Anna 0660 1234567 0664 7654321",
    # A year starts no phone number, and neither does a month or a number next to it.
    "Telegram Dezember 2026 123456789", "Discord Server 2026 123456789012345678",
    "Telegram 12/2026 123456789", "Telegram 05/2026 123456789", "Telegram 12.2026 123456789",
    "Telegram 12-2026 123456789", "Telegram 2026/27 123456789", "Telegram 2026/07 123456789",
    "Telegram 2026-27 123456789", "Telegram Anna 0660 1234567 12/2026 123456789",
    "Release 05/2026 8545550", "Release 05.2026 8545550", "Release 05-2026 8545550",
    "Release 2026/07 8545550", "Release 2026/27 8545550", "Release 12/2026 8545550",
    "Karte 05/2026 4111" + "111111111111", "Karte 2026/07 4111" + "111111111111",
    "Release 05/12/2026 8545550", "Telegram 24/12/2026 1234567", "Release 05-12-2026 8545550",
    "Telegram 24-12-2026 1234567", "WhatsApp 2026 1234567",
]


@pytest.mark.parametrize("kind", ["title", "project_name"])
@pytest.mark.parametrize("text", _STAYS_HIDDEN)
def test_private_details_stay_hidden_as_a_whole(text, kind):
    shown = {"title": ow.owner_title, "project_name": ow.owner_project_name}[kind]
    assert shown(text) == _SENTENCES[kind]
    # The app has only the list, without the masking of the platform.
    assert check_owner_text(text, kind) == _SENTENCES[kind]


@pytest.mark.parametrize(
    "text",
    [
        # Readable before the names had rules of their own.
        "Order#12345", "Maßstab 1:100", "ISO 9001:2015", "PLZ:1010 Wien", "Budget:5000",
        "Jahr:2026", "server1:8080", "worker:8080", "123:8080", "2001:db8::1", "[::1]",
        "2001:db8:0:1:2:3:4:5", "Use AmazonBedrock", "Open file:notes", "Was?Wann?",
        "Chat mit Anna um 10:30", "Release 2027", "Version 2", "Build a website",
        "Passwort ändern", "API key besorgen", "PIN 1234", "Home office", "Intern: Teamessen",
        "File taxes", "RE-2026-0012", "4111 1111 1111 1111",
        # The limits the owner accepted.
        "123456789", "123456789012345678", "1234567890123456789", "bakery.at",
        "www.bakery.at", "office@bakery.at", "src/main", "docs/plan", "etc/passwd",
        # Everyday names next to the hidden kinds.
        "Tel: +43 660 1234567", "WhatsApp 0660 1234567", "Signal +43 660 1234567",
        "Call +436601234567", "0660/1234567", "0660-1234567", "Error in invoice 2026001",
        "Amazon Bestellung 1234567", "Amazon Q4 Bericht", "shop.bakery.co.uk",
        "cafe-mozart.wien", "tischlerei-huber.tirol", "BAKERY.AT", "müller.at", "пример.рф",
        "(bakery.at)", "Texte für bakery.at, dann Fotos", "www.bakery.app",
        "RE-20260012", "RE20260012", "ATU12345678", "Rechnung #20260012", "Nr.1234567",
        "Rechnung:2026001", "Umsatz 1000000EUR", "Barcode 4006381333931", "Kd.Nr. 1234567",
        "Follow @cakes_london", "Post für @anna.huber", "Instagram @bakery.wien",
        "Kaffee/Tee", "Café/Küche", "E-Mail/Telefon", "YouTube/TikTok", "$20/hour helper",
        "Q1/Q2 Bericht", "1.Quartal planen", "QR-Code für bakery.at",
        # Next to the words for secrets, computers, chats and commits.
        "Budget:5000", "пример.рф", "www.пример.рф", "anna@пример.рф", "пример@bakery.at",
        "пример-кафе.рф", "кафе-пример.рф", "Zugang zum Keller", "WLAN im Laden", "Safe kaufen",
        "Login einrichten", "Amazon Konto prüfen", "pc-doktor.at", "www.pc-doktor.at",
        "server-verkauf.de", "1-2-3-4-Spiel", "Telegram für Rechnung 2026001",
        "Telegram Rechnung: 2026001", "Telegram Rechnung Nr. 2026001", "WhatsApp Order #1234567",
        "Telegram Anna RE-20260012", "Telegram für RE2026001", "Release RE-20260012",
        "WhatsApp Anna 0660 1234567", "WhatsApp Anna 0660/1234567", "WhatsApp Anna 0660-1234567",
        "WhatsApp Anna (0660) 1234567", "WhatsApp Anna +43 660 1234567",
        "WhatsApp Anna +43 (0)660 1234567", "WhatsApp Anna +43 1 5123456", "WhatsApp Anna 01 5123456",
        "WhatsApp Anna 06601234567", "WhatsApp Anna +436601234567", "WhatsApp 660 1234567",
        "Release am 05.12., Anna 0660 1234567", "Release 05.12. 0660 1234567", "Release 2.0 0660 1234567",
        "WhatsApp Anna 8:00-12:00, 0660 1234567", "Signal 24/7 0660 1234567", "Chat 24.12. 660 1234567",
        "Telegram 10:30 Anna 01 5123456", "Release 05.12. Rechnung 2026001", "Chat 01.5123456",
        "Release flyer, call 0660 1234567", "Release flyer, call 0660/1234567",
        "Release flyer, call 0660-1234567", "Release flyer, call (0660) 1234567",
        "Release flyer, call +43 660 1234567", "Release flyer, call +43 (0)660 1234567",
        "Release flyer, call +43 1 5123456", "Release flyer, call 01 5123456",
        "Release flyer, call 06601234567", "Release flyer, call +436601234567",
        "Karte für Anna, Rechnung 4006381333931", "Build a website for www.bakery.at",
        "24.12.2026 (1234567)", "24.12.2026-1234567",
        # Next to a short key, a separate mark, a computer, a long phone number and a year.
        "Risk-Analyse bakery.at", "Postcode 1010, bakery.at", "Tu\u0308ren und Schlo\u0308sser 1234567",
        "stage2-wien.at", "serverwien.bakery.at", "observer1-wien.bakery.at",
        "WhatsApp Anna 660 1234567", "WhatsApp Anna 0660 1234567 24.12.2026",
        "WhatsApp Anna 0660 1234567 Rechnung 2026001", "WhatsApp Anna 0660 123 45 67",
        "WhatsApp Anna 0043 660 1234567", "WhatsApp Anna 0660 1234567, 0664 7654321",
        "WhatsApp Anna 0660 1234567 +43 664 7654321", "WhatsApp Anna 0660 1234567 06647654321",
        "Release 05.12.2026, Anna 0660 1234567", "Release 05/2026, Anna 0660 1234567",
        "Telegram 2026/27", "Telegram 12/2026", "WhatsApp Dezember 2026, Anna 0660 1234567",
        "WhatsApp 12/2026 0660 1234567", "WhatsApp 2026/27 0660 1234567",
        "WhatsApp Dezember 2026 0660 1234567", "WhatsApp 0660 2026123", "WhatsApp +2026 1234567",
        "Telegram Rechnung 0123456789012345", "Telegram Tisch 12 123456789",
    ],
)
def test_everyday_names_and_accepted_limits_are_readable(text):
    _shown_in_titles_and_names(text)


# Every sign of a secret: a word, a card number in groups, a known key prefix with
# four characters after it, and a run of 16 characters with the two pairs of a key.
_SECRET_SIGNS = [
    "Passwort", "Passwörter", "password", "Kennwort", "passwd", "passphrase", "Passcode", "Kennzahl",
    "credential", "Zugangsdaten", "Geheimzahl", "Geheimnummer", "Zugangscode", "Zugriffscode",
    "Sicherheitscode", "Geheimcode", "Freischaltcode", "Aktivierungscode", "Entsperrcode",
    "Netzwerkschlüssel", "Lizenzschlüssel", "WLAN-Schlüssel", "Wifi-Code", "Bestätigungscode",
    "API key", "access code", "private key", "secret key", "security code", "verification code",
    "activation code", "license key", "licence key", "wifi key", "wlan key", "access token",
    "pwd", "PIN", "pins", "PUK", "TAN", "tans", "OTP", "CVV", "CVC", "secret", "secrets", "token", "tokens",
    "Code", "codes", "Türcode", "key", "keys", "pass", "pw", "login", "Schlüssel", "logins", "log in",
    "log-in", "Logindaten", "Zugang", "Zugänge", "Codewort", "Codewörter", "2FA", "user", "users",
    "Benutzer", "account", "accounts", "Paßwort", "Paßwörter", "mot de passe", "mots de passe",
    "contraseña", "contraseñas", "пароль", "пароли", "WLAN", "Safe", "Safes", "Recovery",
    "Schluessel", "4111 1111 1111 1111", "4111-1111-1111-1111",
    # The same words with the letter and its mark as two signs.
    "Passwo\u0308rter", "PASSWO\u0308RTER", "Kennwo\u0308rter", "Schlu\u0308ssel", "SCHLU\u0308SSEL",
    "Netzwerkschlu\u0308ssel", "Lizenzschlu\u0308ssel", "WLAN-Schlu\u0308ssel",
    "Besta\u0308tigungscode", "BESTA\u0308TIGUNGSCODE", "Zuga\u0308nge", "ZUGA\u0308NGE",
    "Codewo\u0308rter", "CODEWO\u0308RTER", "Paßwo\u0308rter", "contrasen\u0303a", "CONTRASEN\u0303AS",
    "таи\u0306ник",
    # A key directly after a word and another sign.
    "Shop-glpat-" + "abc123", "Kasse-sk-" + "ab1z", "Shop_whsec_" + "ab1z",
] + [
    prefix + "ab1" + "z"
    for prefix in (
        "sk-", "fal_", "bb_live_", "am_", "pypi-", "glpat-", "gloas-", "gldt-", "glcbt-", "glptt-",
        "glft-", "glimt-", "glagent-", "glsoat-", "glffct-", "glwt-", "glrt-", "glrtr-", "GR1348941",
        "gho_", "ghp_", "ghr_", "ghs_", "ghu_", "sk_live_", "sk_test_", "rk_live_", "pplx-", "fc-",
        "tvly-", "hsk-", "hf_", "r8_", "npm_", "dop_v1_", "doo_v1_", "exa_", "gsk_", "syt_",
        "retaindb_", "mem0_", "brv_", "ntn_", "github_pat_", "sk_", "xoxa-", "xoxb-", "xoxp-", "xoxr-",
        "xoxs-", "xapp-1-", "AIza", "xai-", "fw-", "fw_", "fpk_", "SG.", "gAAAA", "AKIA", "pk-lf-", "eyJ",
        "whsec_", "sq0atp-", "sq0csp-", "GOCSPX-", "shpat_", "lin_api_", "figd_", "nfp_", "sbp_",
        "live_", "test_", "pk_live_", "pk_test_", "ASIA",
    )
] + [
    "3aB" + "xyzxyzxyzxyzx", "xyz3x" + "yzxyZxyzxyz", "xYz" + "xyzxyzxyzxy3z", "xy+z3x_" + "yz-xyZxyzxy",
]
_DETAILS_OF_NAMES = [
    "bakery.at", "www.bakery.at", "www.1a", "office@bakery.at", "@bakerywien", "0660 1234567",
    "0660/1234567", "+43 660 1234567", "+43 (0)660 1234567", "+436601234567", "06601234567", "1234567",
    "4006381333931", "Kaffee/Tee", "defaced", "Amazon",
]


@pytest.mark.parametrize("kind", ["title", "project_name"])
@pytest.mark.parametrize("detail", _DETAILS_OF_NAMES)
def test_a_secret_never_becomes_readable_next_to_another_detail(detail, kind):
    shown = {"title": ow.owner_title, "project_name": ow.owner_project_name}[kind]
    names = [name for sign in _SECRET_SIGNS for name in (f"{sign} {detail}", f"{detail} {sign}")]
    assert [name for name in names if shown(name) != _SENTENCES[kind]] == []
    # The app has only the list, without the masking of the platform. There a word of
    # the letters a to f is hidden by a rule of its own.
    groups = OWNER_TEXT_POLICY["rules"]["groups"]
    rule = groups["name_secrets"]["secret_word"]
    if detail == "defaced":
        rule = groups["name_commit_ids"]["letters_only"]
    assert [name for name in names if not re.search(rule["pattern"], _with_word_stand_ins(name))] == []


@pytest.mark.parametrize("mark", list("-_/.:(\"+#,;=@&*"))
def test_a_sign_of_a_secret_counts_after_every_sign_but_a_letter_or_a_digit(mark):
    secret_word = OWNER_TEXT_POLICY["rules"]["groups"]["name_secrets"]["secret_word"]["pattern"]
    names = [
        name
        for sign in _SECRET_SIGNS
        for name in (f"Shop{mark}{sign} bakery.at", f"bakery.at Shop{mark}{sign}", f"{mark}{sign} 1234567")
    ]
    # The rule itself has to find the sign, so no other rule can cover for it.
    assert [name for name in names if not re.search(secret_word, _with_word_stand_ins(name))] == []
    for kind in ("title", "project_name"):
        assert [name for name in names if check_owner_text(name, kind) != _SENTENCES[kind]] == []


def test_a_sign_of_a_secret_alone_hides_no_name():
    secret_word = OWNER_TEXT_POLICY["rules"]["groups"]["name_secrets"]["secret_word"]["pattern"]
    # These three prefixes hold a long number, the letters of one or a dot themselves.
    signs = [sign for sign in _SECRET_SIGNS if not sign.startswith(("GR1348941", "gAAAA", "SG."))]
    for text in signs + [f"Anna {sign} neu, 10:30" for sign in signs]:
        assert re.search(secret_word, _with_word_stand_ins(text)) is None, text


_COMPUTER_WORDS = [
    "ad", "backend", "cluster", "corp", "db", "dc", "dev", "exchange", "gateway", "gw", "host", "intern",
    "internal", "intra", "intranet", "k8s", "lan", "ldap", "local", "localdomain", "localhost", "nas",
    "node", "pc", "pod", "preprod", "priv", "private", "privat", "prod", "proxy", "redis", "router",
    "server", "sql", "srv", "stage", "staging", "svc", "vm", "vpn", "worker",
]


@pytest.mark.parametrize("number", ["", "1", "01", "12345", "1a", "01b"])
def test_a_computer_word_counts_as_a_piece_of_its_own_in_an_address(number):
    pieces = [f"{word}{number}" for word in [*_COMPUTER_WORDS, "Server", "NAS"]]
    names = [
        name
        for piece in pieces
        for part in (piece, f"{piece}-wien", f"web-{piece}", f"web-{piece}-wien")
        for name in (f"{part}.bakery.at", f"Neustart {part}.bakery.at", f"www.{part}.bakery.at")
    ]
    for kind in ("title", "project_name"):
        assert [name for name in names if check_owner_text(name, kind) != _SENTENCES[kind]] == []
    # Two more parts have to follow. A word joined to another word is no such piece.
    for piece in ("pc", "server", "stage2", "nas01b"):
        _shown_in_titles_and_names(f"{piece}-wien.at")
        _shown_in_titles_and_names(f"{piece}wien.bakery.at")


# The usual forms of a phone number, each with at most 13 digits.
_PHONE_NUMBERS = [
    "0660 1234567", "0660/1234567", "0660-1234567", "0660.1234567", "(0660) 1234567",
    "06601234567", "0660 123 45 67", "0660 123 4567", "0660 - 1234567", "01 5123456", "01/512 34 56",
    "01 512-34-56", "0043 660 1234567", "0043 1 5123456", "+43 660 1234567", "+43 (0)660 1234567",
    "+43 (0) 660 1234567", "+43 1 5123456", "+43-660-1234567", "+436601234567",
    "+43 660 123 45 67", "+49 151 23456789",
]
_WORDS_BEFORE_AN_ID = [
    (["Telegram", "Chat", "WhatsApp mit", "Discord-Gruppe", "Session"], ["123456789", "123456789012345678"]),
    (["Raum", "Gruppe", "member"], ["123456789", "123456789012345678"]),
    (["Commit", "Release", "Build von", "Hotfix"], ["8545550"]),
    (["Karte", "Visa von"], ["4111" + "111111111111"]),
]


@pytest.mark.parametrize(("words", "ids"), _WORDS_BEFORE_AN_ID)
def test_a_number_behind_a_phone_number_is_judged_by_the_word_before_it(words, ids):
    alone = [
        f"{word}{name}{phone}"
        for word in words for name in (" Anna ", " Anna, Tel. ") for phone in _PHONE_NUMBERS
    ]
    direct = [f"{word} {phone}" for word in words for phone in _PHONE_NUMBERS]
    names = [f"{name} {number}" for name in alone + direct for number in ids]
    for kind in ("title", "project_name"):
        assert [name for name in names if check_owner_text(name, kind) != _SENTENCES[kind]] == []
        # The phone number itself is no such number.
        assert [name for name in alone if check_owner_text(name, kind) != name] == []


@pytest.mark.parametrize(
    ("readable", "hidden"),
    [
        # 15 digits together are a phone number, 16 are one and another number.
        ("Telegram Anna 01 5123456 123456", "Telegram Anna 01 5123456 1234567"),
        ("Telegram Anna +43 1 51234 1234567", "Telegram Anna +43 1 512345 1234567"),
        ("Telegram Tisch 12 1234567890123", "Telegram Tisch 12 12345678901234"),
        ("Commit Anna 0660 1234 8545550", "Commit Anna 0660 12345 8545550"),
        ("Karte 01 4111" + "111111111", "Karte 01 4111" + "1111111111"),
        # The same for one group with a 0 in front.
        ("Telegram Anna 012345678901234", "Telegram Anna 0123456789012345"),
        ("Commit Anna 012345678901234", "Commit Anna 0123456789012345"),
        ("Karte Anna 012345678901234", "Karte Anna 0123456789012345"),
        ("Raum Anna 012345678901234", "Raum Anna 0123456789012345"),
        # A year from 1900 to 2039 starts no phone number.
        ("Telegram 1899 123456789", "Telegram 1900 123456789"),
        ("Telegram 2040 123456789", "Telegram 2039 123456789"),
        ("Telegram 12/1899 123456789", "Telegram 12/1900 123456789"),
        ("Telegram 12/2040 123456789", "Telegram 12/2039 123456789"),
        ("Telegram 1899/27 123456789", "Telegram 1900/27 123456789"),
        ("Telegram 2040/27 123456789", "Telegram 2039/27 123456789"),
        ("Release 05/1899 8545550", "Release 05/1900 8545550"),
        ("Release 05/2040 8545550", "Release 05/2039 8545550"),
        ("Release 1899/07 8545550", "Release 1900/07 8545550"),
        ("Release 2040/07 8545550", "Release 2039/07 8545550"),
        # With a 0 or + in front the same digits are no year.
        ("Telegram 02026 123456789", "Telegram 2026 123456789"),
        ("Telegram +2026 123456789", "Telegram Mai 2026 123456789"),
    ],
)
def test_the_edges_of_a_phone_number_and_of_a_year(readable, hidden):
    _shown_in_titles_and_names(readable)
    for kind in ("title", "project_name"):
        assert check_owner_text(hidden, kind) == _SENTENCES[kind]


def _joined_names():
    """Everyday and private words in every order, with and without a space."""
    words = [
        "", "Order", "order", "Tel", "tel", "file", "Commit", "build", "Release", "PIN", "Code",
        "Passwort", "Chat", "telegram", "user id", "Amazon", "http", "RE", "work", "Q", "Müller",
        "東京", "x", "$", "@", "#", "~", "Token", "API key", "My secret", "Secretary", "db_pw", "KEY",
        "clientSecret", "TOKENIZER", "author", "Authorization", "Login", "2FA", "user", "WLAN", "пароль",
        "whsec_", "test_", "sk-", "Hotfix", "pull request", "ref", "v1.2.3", "2.1", "Karte von Anna",
        "db-prod", ".env", "1-2-3-4", "Release 05.12.", "Chat 10:30",
    ]
    joints = ["", " ", ":", ": ", "#", " #", "-", "_", "/", ".", "?", "=", "@", "::"]
    values = [
        "7", "2026", "12345", "123456", "1234567", "20260012", "abcdef", "abcdefa", "0a1b2c3",
        "8080", "Mai", "bakery.at", "notes.txt", "Q", "Nova", "Anna", "+436601234567", "ts.net",
        "", "%", "東京", "::1", "abc123", "3aB" + "cdefghijklmnop", "a.b.at", "Anna 123456789",
        "4111" + "111111111111",
    ]
    return [
        f"{word}{joint}{value}"
        for word in words for joint in joints for value in values
        if f"{word}{joint}{value}".strip()
    ]


def test_a_rule_for_names_only_hides_what_the_rules_for_prose_hide():
    # The names had the prose rules before, and the platform masked their keys.
    # So this relation keeps every name readable that was readable then.
    groups = OWNER_TEXT_POLICY["rules"]["groups"]
    prose = [
        re.compile(rule["pattern"])
        for group in OWNER_TEXT_POLICY["rules"]["kinds"]["planner_prose"]["groups"]
        for rule in groups[group].values()
    ]
    wrong = [
        text
        for text in _joined_names()
        if check_owner_text(text, "title") != text
        and not any(pattern.search(_with_word_stand_ins(text)) for pattern in prose)
        and redact_sensitive_text(text, force=True, redact_phones=False) == text
    ]
    assert wrong == []


@pytest.mark.parametrize("shown", [ow.owner_title, ow.owner_project_name])
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Key sk-" + "ABCDEFGHIJ rotated", "Key *** rotated"),
        ("Key ghp_" + "ABCDEFGHIJ neu", "Key *** neu"),
        ("Key (sk-" + "ABCDEFGHIJ), dann", "Key (***), dann"),
        ("Key sk-" + "ABCDEFGHIJ's owner", "Key ***'s owner"),
        ("API key: " + "abcdefgh", "API key: ***"),
        ("client_secret=" + "abcdefgh", "client_secret=***"),
        # Long, but the last step of the masking replaces it completely.
        ("client_secret=" + "abcdefghijklmnopqrst", "client_secret=***"),
        ("clientSecret: " + "abcdefgh", "clientSecret: ***"),
        ("DB_PW = " + "abcdefgh", "DB_PW=***"),
        ("KEY='" + "abcdefgh'", "KEY='***'"),
        ("token=" + "abcdefgh&user=anna", "token=***&user=anna"),
        ("Authorization: Basic " + "abcdefgh", "Authorization: Basic ***"),
        ('"password": "' + 'abcdefgh"', '"password": "***"'),
        ("token=" + 'abc"defgh', "token=***"),
        ("API key: " + "abcdefgh\nneu", "API key: *** neu"),
    ],
)
def test_a_name_reads_around_a_secret_that_is_masked_completely(shown, text, expected):
    assert shown(text) == expected
    # A name that was stored after the masking reads the same.
    assert shown(expected) == expected


@pytest.mark.parametrize("kind", ["title", "project_name"])
@pytest.mark.parametrize(
    "text",
    [
        "Key sk-" + "ABCDEFGHIJ rotated", "API key: " + "abcdefgh", "client_secret=" + "abcdefgh",
        "clientSecret: " + "abcdefgh", "DB_PW = " + "abcdefgh", "Authorization: Basic " + "abcdefgh",
    ],
)
def test_the_list_alone_hides_a_secret_that_the_platform_masks_completely(text, kind):
    # The app has only the list, without the masking of the platform.
    assert check_owner_text(text, kind) == _SENTENCES[kind]


@pytest.mark.parametrize(
    ("label", "expected"),
    [
        ("KEY='" + "abcdefgh'", "KEY='***'"),
        ("token=" + "abcdefgh&user=anna", "token=***&user=anna"),
        ("Token: " + "abcdefghijklmnopqrstuvwx neu", "Token: *** neu"),
    ],
)
def test_a_suggestion_reads_around_a_secret_that_is_masked_completely(label, expected):
    ctx = ow.OwnerContext(actor="default", profile="default", session="run_labels")
    assert _suggestion_title(ctx, kind="skill", label=label) == expected


@pytest.mark.parametrize("kind", ["title", "project_name"])
@pytest.mark.parametrize(
    "text",
    [
        # The masking keeps the first and last characters of a long secret.
        "Token: " + "abcdefghijklmnopqrstuvwx neu", "npm_" + _LETTERS,
        '"password": "' + 'correct horse battery staple"', "sk-" + "ABCDEFGHIJ\tKLMNOP",
        # The masking stops inside the secret.
        "Key sk-" + "ABCDEFGHIJ+KLMNOP neu", "token=" + "abc&defgh neu",
        'token="' + 'abc def" neu', "Key sk-" + 'ABCDEFGHIJ"KLMNOP', "Key sk-" + "ABCDEFGHIJéKLMNOP",
        # The masking does not reach the secret.
        "Token:\n" + "abcdefgh", "token=\n" + "abcdefgh\nsk-" + "ABCDEFGHIJ",
    ],
)
def test_a_name_that_would_show_a_part_of_a_secret_is_hidden_whole(text, kind):
    shown = {"title": ow.owner_title, "project_name": ow.owner_project_name}[kind]
    assert shown(text) == _SENTENCES[kind]


def test_a_name_stored_with_stars_for_a_secret_reads_as_before():
    # The previous version stored these names after the masking.
    for text in ("token=*** neu", "Token: ***", "Key *** rotated"):
        _shown_in_titles_and_names(text)


@pytest.mark.parametrize("text", ["0", "-1", "-12", "00000000", "Müllers Café 東京 🎂 1234567"])
def test_zero_negative_and_multibyte_names_are_shown(text):
    _shown_in_titles_and_names(text)


def test_missing_blank_and_nul_names():
    for missing in (None, "", "   "):
        assert ow.owner_title(missing) == "Untitled work item"
        assert ow.owner_project_name(missing) == "Untitled Project"
    assert ow.owner_title("Rechnung\x00 1234567") == "Rechnung 1234567"
    # A NUL inside a private detail does not take the detail apart.
    assert ow.owner_title("server.co\x00rp") == _SENTENCES["title"]
    assert ow.owner_project_name("telegram:1234\x0056789") == _SENTENCES["project_name"]


def test_storing_a_title_refuses_the_same_secrets_as_before():
    with pytest.raises(ow.OwnerWorkspaceError, match="private operational detail"):
        ow._native_owner_title("password: " + "placeholder", "title")
    for text in ("Claude Design, Tel: +43 660 1234567", "Mail office@bakery.at"):
        assert ow._native_owner_title(text, "title") == text
        assert ow._native_owner_project_name(text, "project_name") == text


def test_a_name_the_previous_version_replaced_stays_its_sentence():
    assert ow.owner_title(_SENTENCES["title"]) == _SENTENCES["title"]
    assert ow.owner_project_name(_SENTENCES["project_name"]) == _SENTENCES["project_name"]


@pytest.mark.parametrize(
    "piece",
    ["a", "1", "é", "/", ".", "a.", "a-", "a/", "1-", "@", "@a.", "Aa", "PIN ", "code ", "commit ",
     "commit id ", "chat  ", " ", "1 ", "a1", "www.", "a@a.", "amazon ", "Nr.", "eyJ", "npm_", "(\"", "1/",
     "1a", "aA", "1aA", "1234567 ", "a/a ", "a.at ", "@a ", "0 ", "+1 ", "chat 1 ", "commit 12 ", "v1.2 ",
     "Karte 0660 ", "Rechnung 1234567 ", "RE-1234567 ", "chat A-1 ", "db-", "db-a.", "1-", "1.1-", "test_", "user ",
     "é" * 6 + " ", "é-", "1a-", "2.1 (", "abcdef1/", "v1 ", "chat 05.12. ", "chat 1.2.", "commit 10:05 ",
     "-sk-", "u\u0308", "passwo\u0308", "schlu\u0308ssel ", "é\u0306", "@" + "é" * 6, "etc/passwd ", "server1-",
     "web-db1a-", "srv12345", "chat 0660 1234567 ", "chat 0 0 0 ", "chat 12 ", "12 ", "0-", "0   ", "+1 2 ",
     "chat 2026 ", "2026 ", "2026/27 ", "chat 12/2026 ", "commit 05/2026 ", "commit 2026/07 ", "05-12-2026 ",
     "Karte 0" + "1" * 15 + " ", "user 0660 12345678901 ", "chat 0" + "1" * 14 + " ",
     "Passwort", "Paßwort ", "пароль", "пароль ", "db_Kennwort", "парол", "ПАРОЛЬ ", "Paß", "WLAN-пароль "],
)
def test_the_rules_for_names_stay_fast_on_a_long_name(piece):
    text = _with_word_stand_ins((piece * 10_000)[:10_000])
    kinds = OWNER_TEXT_POLICY["rules"]["kinds"]
    started = time.perf_counter()
    for group in kinds["title"]["groups"]:
        for rule in OWNER_TEXT_POLICY["rules"]["groups"][group].values():
            re.search(rule["pattern"], text)
            re.search(rule["pattern"], text + "!")
    assert time.perf_counter() - started < 3


def test_policy_json_is_canonical_and_loads_back_to_the_constant():
    text = owner_text_policy_json()
    assert json.loads(text) == OWNER_TEXT_POLICY
    assert owner_text_policy_json() == text
    assert text == json.dumps(
        OWNER_TEXT_POLICY, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    assert not Path(ow.__file__).with_name("owner_text_policy.json").exists()


def _policy_patterns():
    rules = OWNER_TEXT_POLICY["rules"]
    yield "line_break", {"pattern": rules["line_break"], "flags": "u"}
    yield "wrapped_line_break", {"pattern": rules["wrapped_line_break"], "flags": "u"}
    yield "claude_design", rules["claude_design"]
    for group, group_rules in rules["groups"].items():
        for name, rule in group_rules.items():
            yield f"{group}.{name}", rule


def _portability_problems(pattern):
    """What in ``pattern`` Python's re and JavaScript's RegExp (u flag) could
    read differently."""
    from re import _constants as sre
    from re import _parser

    problems = []
    if re.search(r"\(\?(?![:=!]|<[=!])", pattern):
        problems.append("group other than (?: (?= (?! (?<= (?<!")
    for escape in re.finditer(r"\\(u[0-9a-f]{4}|.)", pattern):
        if escape.group(1)[0] != "u" and escape.group(1) not in "tnr\\.[](){}*+?|^$/":
            problems.append(f"escape \\{escape.group(1)}")
    parsed = _parser.parse(pattern)
    if parsed.state.flags & ~sre.SRE_FLAG_UNICODE or parsed.state.groupdict:
        problems.append("flags or named groups")

    def walk(subpattern):
        for op, av in subpattern:
            if op in (
                sre.AT, sre.ANY, sre.CATEGORY, sre.GROUPREF, sre.GROUPREF_EXISTS,
                sre.ATOMIC_GROUP, sre.POSSESSIVE_REPEAT,
            ):
                problems.append(str(op))
            elif op is sre.IN:
                problems.extend(str(item) for item, _ in av if item is sre.CATEGORY)
            elif op is sre.SUBPATTERN:
                if av[1] or av[2]:
                    problems.append("inline flags")
                walk(av[3])
            elif op in (sre.ASSERT, sre.ASSERT_NOT):
                low, high = av[1].getwidth()
                if low != high:
                    problems.append("lookaround of varying length")
                walk(av[1])
            elif op in (sre.MAX_REPEAT, sre.MIN_REPEAT):
                walk(av[2])
            elif op is sre.BRANCH:
                for branch in av[1]:
                    walk(branch)

    walk(parsed)
    return problems


def test_policy_patterns_use_only_portable_constructs():
    found = {
        name: problems
        for name, rule in _policy_patterns()
        if (problems := _portability_problems(rule["pattern"]) + (
            [] if rule["flags"] == "u" else [f"flags {rule['flags']!r}"]
        ))
    }
    assert found == {}


# --- check_owner_text remembers its answer for a short text -------------------------
# The count is of full checks (the rules run on a text), never of clock time.

_REMEMBERED_BORDER = 300
_REMEMBERED_LIMIT = 4096


@pytest.fixture
def full_checks(monkeypatch):
    """The texts the rules ran on, one entry per full check, from an empty cache."""
    owner_text._remembered.cache_clear()
    ran = []
    real = owner_text._claude_designs
    monkeypatch.setattr(owner_text, "_claude_designs", lambda text: ran.append(text) or real(text))
    yield ran
    owner_text._remembered.cache_clear()


def _kept() -> int:
    return owner_text._remembered.cache_info().currsize


def test_a_short_text_checked_several_times_is_fully_checked_once(full_checks):
    name = "Plan the summer party for 37 guests"
    for _ in range(5):
        assert check_owner_text(name, "title") == name
    assert full_checks == [name]


@pytest.mark.parametrize(
    "text",
    [
        "Plan the summer party for 37 guests",  # the rules leave it as it is
        "Plan the A/B test",  # planner_prose changes it to its sentence
        "Order 12345678 for the shop",
        "Ship the thing \U0001f680",
        "Plan the caf\u00e9 party \u2014 \u65e5\u672c\u8a9e",  # multibyte
        "Plan\x00the party",  # NUL
        "",  # empty
        "   \n\t ",  # blank
    ],
)
@pytest.mark.parametrize("kind", sorted(_SENTENCES))
def test_each_repeated_answer_equals_the_first_and_the_answer_of_the_rules(text, kind, full_checks):
    fresh = owner_text._check(text, kind, None)
    answers = [check_owner_text(text, kind) for _ in range(3)]
    assert answers == [fresh] * 3
    assert answers[0] in (text, _SENTENCES[kind])
    assert full_checks.count(text) <= 2  # one by _check above, at most one behind the cache


def test_a_remembered_answer_is_the_answer_of_the_rules_for_each_saved_case(full_checks):
    for case in OWNER_TEXT_POLICY["cases"]:
        for kind in _SENTENCES:
            fresh = owner_text._check(case["text"], kind, None)
            assert [check_owner_text(case["text"], kind) for _ in range(2)] == [fresh, fresh]


def test_a_refused_text_comes_back_as_the_sentence_every_time(full_checks):
    text = "Plan the A/B test"
    sentence = _SENTENCES["planner_prose"]
    assert [check_owner_text(text, "planner_prose") for _ in range(3)] == [sentence] * 3
    assert full_checks == [text]


def test_other_options_never_get_the_answer_of_the_first_options(full_checks):
    text = "Plan the A/B test"  # title lets it pass, planner_prose refuses it
    options_asked = [
        ("title", None),
        ("planner_prose", None),
        ("title", "planner_prose"),
        ("planner_prose", "title"),
    ]
    # The expected answers come from the uncached rules.
    own = {options: owner_text._check(text, *options) for options in options_asked}
    assert own[("title", None)] != own[("planner_prose", None)]
    assert own[("title", None)] != own[("title", "planner_prose")]
    for options in (list(own), list(reversed(own))):
        owner_text._remembered.cache_clear()
        for _ in range(2):
            for kind, rules_of in options:
                assert check_owner_text(text, kind, rules_of=rules_of) == own[(kind, rules_of)]


def test_a_text_of_the_border_is_kept_and_a_longer_text_is_not(full_checks):
    at_border = ("ab " * 200)[:_REMEMBERED_BORDER]
    past_border = ("ab " * 200)[: _REMEMBERED_BORDER + 1]
    assert len(at_border) == _REMEMBERED_BORDER and len(past_border) == _REMEMBERED_BORDER + 1
    before = _kept()
    for _ in range(3):
        assert check_owner_text(at_border, "planner_prose") == at_border
    assert (_kept(), full_checks) == (before + 1, [at_border])
    full_checks.clear()
    for _ in range(3):
        assert check_owner_text(past_border, "planner_prose") == past_border
    assert (_kept(), full_checks) == (before + 1, [past_border] * 3)


def test_a_long_text_is_not_remembered_and_is_fully_checked_each_time(full_checks):
    ok, refused = "word " * 100, "word " * 99 + "sk-" + "a1B2" * 12
    assert len(ok) > _REMEMBERED_BORDER
    for text, expected in ((ok, ok), (refused, _SENTENCES["planner_prose"])):
        assert [check_owner_text(text, "planner_prose") for _ in range(3)] == [expected] * 3
    assert _kept() == 0
    assert full_checks == [ok] * 3 + [refused] * 3
    assert owner_text._remembered.cache_info().hits == 0


def test_the_number_of_remembered_answers_has_an_upper_limit():
    owner_text._remembered.cache_clear()
    try:
        # A fixed kind keeps this quick; the cache sits in front of every kind.
        for number in range(_REMEMBERED_LIMIT + 50):
            check_owner_text(f"name {number}", "browser_network_error")
        info = owner_text._remembered.cache_info()
        assert info.maxsize == _REMEMBERED_LIMIT
        assert info.currsize <= _REMEMBERED_LIMIT
        assert info.misses == _REMEMBERED_LIMIT + 50
    finally:
        owner_text._remembered.cache_clear()


@pytest.mark.parametrize("text", [None, 0, -1, 7, 3.5, True, b"Plan the party", bytearray(b"x"), [], ["a"], {"a": 1}, ("a",)])
@pytest.mark.parametrize("kind", ["title", "browser_network_error"])
def test_a_text_that_is_not_a_string_is_answered_as_before_and_never_reaches_the_cache(text, kind, full_checks):
    before = owner_text._remembered.cache_info()
    assert check_owner_text(text, kind) == _SENTENCES[kind]
    assert check_owner_text(text, kind, rules_of="planner_prose") == _SENTENCES[kind]
    assert owner_text._remembered.cache_info() == before


def test_a_str_subclass_does_not_use_the_cache(full_checks):
    class Loud(str):
        def __hash__(self):
            raise AssertionError("a str subclass must not be hashed by the cache")

    before = owner_text._remembered.cache_info()
    assert check_owner_text(Loud("Plan the party"), "title") == "Plan the party"
    assert owner_text._remembered.cache_info() == before


def test_an_unknown_kind_still_raises_and_is_not_remembered(full_checks):
    for _ in range(2):
        with pytest.raises(KeyError):
            check_owner_text("Plan the party", "no such kind")
        with pytest.raises(KeyError):
            check_owner_text("Plan the party", "title", rules_of="no such kind")
        with pytest.raises(KeyError):
            check_owner_text("Plan the party", "no such kind", rules_of="title")
        with pytest.raises(KeyError):
            check_owner_text(None, "no such kind")
        with pytest.raises(KeyError):
            check_owner_text("Plan the party", None)
    assert _kept() == 0
    assert check_owner_text("Plan the party", "title") == "Plan the party"


def test_a_kind_or_rules_of_that_cannot_be_hashed_behaves_as_before(full_checks):
    with pytest.raises(TypeError):
        check_owner_text("Plan the party", [])
    # An empty rules_of is "no other rules" today, whatever its type.
    for empty in ("", [], {}, 0):
        assert check_owner_text("Plan the A/B test", "title", rules_of=empty) == "Plan the A/B test"
    with pytest.raises(TypeError):
        check_owner_text("Plan the party", "title", rules_of=["title"])
    assert _kept() == 1  # only the call with rules_of=\"\" is kept; the unhashable ones are not


def test_a_project_page_read_checks_each_name_once(full_checks):
    names = [f"Plan the summer party for {number} guests" for number in range(176)]
    asked = [names[index % len(names)] for index in range(606)]
    assert len(asked) == 606 and len(set(asked)) == 176

    # Before: every ask ran the rules.
    uncached = [owner_text._check(name, "title", None) for name in asked]
    assert len(full_checks) == 606

    full_checks.clear()
    remembered = [check_owner_text(name, "title") for name in asked]
    assert len(full_checks) == 176
    assert remembered == uncached == names * 3 + names[:78]
