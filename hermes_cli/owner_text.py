"""The one owner-text policy and its checker.

:data:`OWNER_TEXT_POLICY` is the policy: the detection rules, the fixed
sentences of plan section D and the shared cases that pin both.
:func:`owner_text_policy_json` returns it as canonical JSON text; the owner
app's copy is that output, and its CI compares the copy with the output at
the pinned platform commit. :func:`check_owner_text` is the one way to apply
the policy.

Every pattern gives the same answer in Python's ``re`` (compiled with no
flag) and in JavaScript's ``RegExp`` (compiled with the ``u`` flag): it uses
explicit ASCII character classes and fixed-length lookarounds instead of
``\\b``, ``\\w``, ``\\d``, ``\\s``, their negations and ``.``, and no inline
flag, named group, ``^``, ``$``, possessive or atomic form. A word matched in
either case is spelt one class per letter.
"""

from __future__ import annotations

import json
import re
import unicodedata
from functools import lru_cache
from typing import Any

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


def _cased(word: str, folds: dict[str, str] | None = None) -> str:
    """``word`` with each ASCII letter spelt as a class of both its cases,
    plus whatever ``folds`` adds for that letter."""
    return "".join(
        f"[{char.upper()}{char.lower()}{(folds or {}).get(char.lower(), '')}]"
        if char.isascii() and char.isalpha()
        else char
        for char in word
    )


def _any_of(words: list[str], folds: dict[str, str] | None = None) -> str:
    return "|".join(_cased(word, folds) for word in words)


_SPACE_CHARS = (
    r"\t\n\u000b\u000c\r\u001c-\u001f \u0085\u00a0\u1680\u2000-\u200a"
    r"\u2028\u2029\u202f\u205f\u3000"
)
_SPACE = f"[{_SPACE_CHARS}]"
_NOT_SPACE = f"[^{_SPACE_CHARS}]"
_HEX = "[0-9A-Fa-f]"
_ALNUM = "[0-9A-Za-z]"
_WORD = "[0-9A-Z_a-z]"

# Keep these letters distinct so that the rules can recognize the exact labels.
# Other rules must still treat them like the letter stand-in.
_PASSWORD_LETTERS = "ßẞпарольПАРОЛЬ"
_OTHER_LETTER = rf"[\u00aa{_PASSWORD_LETTERS}]"
_RUSSIAN_LABEL = "[Пп][Аа][Рр][Оо][Лл][Ьь]"


def _german_labels(folds: dict[str, str] | None = None) -> str:
    return f"{_any_of(['passwort', 'kennwort'], folds)}|{_cased('pa')}[ßẞ]{_cased('wort')}"


_PASSWORD_LABELS = f"{_german_labels()}|{_RUSSIAN_LABEL}"

# Stop reasons keep the answers they had before this policy (plan C3), which
# Python's Unicode-aware \b, \w, \d and \s and its re.IGNORECASE decided. The
# word stand-ins (see "word_stand_ins" below) reduce every letter and digit
# outside ASCII to one letter or one digit first, so these few classes give
# exactly those answers in both engines. Case-insensitive Python also lets
# U+0130 and U+0131 match "i", U+017F "s" and U+212A "k".
_LEGACY_FOLDS = {"i": r"\u0130\u0131", "k": r"\u212a", "s": r"\u017f"}
_LEGACY_WORD = rf"[0-9A-Z_a-z{_PASSWORD_LETTERS}\u00aa\u0130\u0131\u0660\u017f\u212a]"
_LEGACY_ALNUM = rf"[0-9A-Za-z{_PASSWORD_LETTERS}\u00aa\u0130\u0131\u0660\u017f\u212a]"
_LEGACY_DIGIT = r"[0-9\u0660]"
_LEGACY_LETTER = r"[A-Za-z\u0130\u0131\u017f\u212a]"
_LEGACY_LETTER_OR_DIGIT = r"[0-9A-Za-z\u0130\u0131\u017f\u212a]"
_LEGACY_TOKEN = r"[.0-9A-Z_a-z\u0130\u0131\u017f\u212a-]"
_LEGACY_START = f"(?<!{_LEGACY_WORD})"
_LEGACY_END = f"(?!{_LEGACY_WORD})"
_LEGACY_EDGE = (
    f"(?:(?<={_LEGACY_WORD})(?!{_LEGACY_WORD})|(?<!{_LEGACY_WORD})(?={_LEGACY_WORD}))"
)
_LEGACY_SECRET_NAMES = (
    f"(?:{_cased('api', _LEGACY_FOLDS)}[_-]?{_cased('key', _LEGACY_FOLDS)}"
    f"|{_any_of(['secret', 'password', 'passwd'], _LEGACY_FOLDS)}"
    f"|{_german_labels(_LEGACY_FOLDS)}|{_RUSSIAN_LABEL}"
    f"|{_cased('access', _LEGACY_FOLDS)}[_-]?{_cased('token', _LEGACY_FOLDS)})"
)
_LEGACY_MODEL_FAMILIES = _any_of(
    ["gpt", "claude", "gemini", "llama", "mistral", "deepseek", "qwen", "grok"],
    _LEGACY_FOLDS,
)
_LEGACY_PROVIDERS = _any_of(
    ["openai", "anthropic", "google", "aws", "azure", "bedrock"], _LEGACY_FOLDS
)
_LEGACY_NAMES = _any_of(
    [
        "openai", "anthropic", "claude", "gpt", "gemini", "llama", "mistral",
        "deepseek", "qwen", "grok", "bedrock", "opus", "sonnet", "haiku",
    ],
    _LEGACY_FOLDS,
)

# Model and provider names hidden from every other kind (plan C1.6 and the
# owner decision of 2026-10-14): every provider under plugins/model-providers
# (id, aliases, display names) and every model family of the catalogs. Each
# name is refused in any letter case, bare, with version digits attached and
# with a plural ending; any character other than an ASCII letter or digit is a
# boundary. A name made of several words is also refused written as one word
# or joined by a space, dot, hyphen or underscore. "bedrock" stays a name, not
# an everyday word, because owner titles have always refused it in any case.
# "github" is left out because the owner connects GitHub themselves (owner
# decision of 2026-10-26); the provider aliases github-model and github-models
# stay compound names. "google" is left out because the owner connects Google
# services such as Gmail, Calendar and Drive themselves; gemini, gemma and gcp
# stay names, and a model named through Google, as in google:palm-2, stays
# hidden by the "google_as_prefix" rule below. Work names also allow the
# company name Amazon. Prose still refuses that provider alias.
_NAMES = [
    "aci", "actualcomputer", "alibaba", "amazon", "anthropic", "arcee", "aws",
    "azure", "bedrock", "chatgpt", "claude", "codex", "commandcode", "copilot", "dashscope",
    "deepinfra", "deepseek", "devstral", "doubao", "gcp", "gemini", "gemma",
    "glm", "gmi", "gpt", "grok", "haiku", "hermes", "hf",
    "huggingface", "kilocode", "kimi", "llama", "llamacpp", "mimo", "minimax",
    "mistral", "mixtral", "msl", "nebius", "nemotron", "novita", "nvidia",
    "o1", "o3", "o4", "ollama", "openai", "opencode", "openrouter", "opus",
    "palmyra", "qwen", "qwq", "sakana", "sonnet", "stepfun", "tencent",
    "unsloth", "vercel", "vllm", "voxtral", "xai", "xiaomi", "zai", "zhipu",
]
_COMPOUND_NAMES = [
    ["actual", "computer"], ["ai", "gateway"], ["arcee", "ai"], ["command", "code"],
    ["deep", "infra"], ["deep", "seek"], ["fireworks", "ai"], ["github", "model"],
    ["github", "models"], ["gmi", "cloud"], ["google", "ai", "studio"],
    ["google", "cloud"], ["google", "vertex"],
    ["hugging", "face"], ["kilo", "code"], ["kilo", "gateway"], ["llama", "cpp"],
    ["meta", "ai"], ["mini", "max"], ["minimax", "ai"], ["model", "api"],
    ["moonshot", "ai"], ["muse", "spark"], ["nous", "portal"], ["nous", "research"],
    ["novita", "ai"], ["open", "ai"], ["ox", "alpha"], ["ramp", "router"],
    ["thinking", "machines"], ["together", "ai"], ["token", "factory"],
    ["upstage", "solar"], ["vertex", "ai"], ["x", "ai"], ["xiaomi", "mimo"],
    ["z", "ai"],
]
# Names that are also everyday words stay readable in their ordinary
# lowercase use only. Their product forms are refused: capitalized after a
# word or next to another script, with a version, or before a colon or slash.
_EVERYDAY_WORDS = {
    "actual": "English adjective (provider Actual Computer)",
    "big pickle": "English idiom, a big pickle (catalog model Big Pickle)",
    "custom": "English adjective (provider id custom)",
    "elephant": "English noun (catalog model Elephant)",
    "fable": "English noun (model family Fable)",
    "fireworks": "English noun (provider Fireworks AI)",
    "free": "English adjective (provider OpenCode Free)",
    "fugu": "the dish (catalog model family Fugu)",
    "fw": "the forwarded-mail mark Fw: (Fireworks alias fw)",
    "go": "English verb (provider OpenCode Go)",
    "hy": "Afrikaans pronoun and part of names (model family Hy)",
    "inkling": "English noun (catalog model Inkling)",
    "kilo": "unit, a kilo of flour (Kilo Code alias kilo)",
    "laguna": "Spanish noun and place names (catalog model Laguna)",
    "local": "English adjective (custom-provider alias local)",
    "meta": "English prefix and adjective (provider Meta AI)",
    "moonshot": "English noun (provider Moonshot AI)",
    "muse": "English noun and verb (Meta model Muse)",
    "nous": "French pronoun, we (provider Nous Research)",
    "nova": "English noun (model family Amazon Nova)",
    "or": "English conjunction (OpenRouter alias or)",
    "pareto": "the Pareto principle (catalog model Pareto)",
    "phi": "Greek letter (model family Phi)",
    "poolside": "English noun (vendor Poolside)",
    "ramp": "English noun (provider Ramp Router)",
    "router": "English noun (provider Router)",
    "solar": "English adjective (Upstage Solar)",
    "step": "English noun (StepFun alias and model family Step)",
    "syn": "Polish and Czech noun, son (Upstage model Syn)",
    "titan": "English noun (model family Amazon Titan)",
    "trinity": "English noun (Arcee model Trinity)",
    "upstage": "English verb (provider Upstage)",
    "vertex": "English noun (provider Vertex AI)",
    "zen": "English noun (provider OpenCode Zen)",
}


def _rule(pattern: str) -> dict[str, str]:
    return {"pattern": pattern, "flags": "u"}


# The word stand-ins ("word_stand_ins" below) turn every other letter and
# digit into U+00AA or U+0660, so these classes reach letters of any script.
_STAND_IN_LETTER = rf"{_PASSWORD_LETTERS}\u00aa\u0130\u0131\u017f\u212a"
_STAND_IN = f"[{_STAND_IN_LETTER}\\u0660]"
# The Russian word at the end of a longer Russian word is no label, like the English
# word at the end of an English one. A capital first letter starts a new word, so there
# the word is a label: key_value_secret takes Пароль without this check.
_NO_RUSSIAN_WORD_BEFORE = f"(?<![{_STAND_IN_LETTER}])"
_ANY_LETTER = f"[A-Za-z{_STAND_IN_LETTER}]"
_LOOK_ALIKE_DOTS = r"\u2024\u3002\ufe12\ufe52\uff0e\uff61"
_NAME_JOINER = f"[{_SPACE_CHARS}._-]*"
# After a name may come version digits, or a plural ending and then a boundary.
_NAME_END = "(?:[0-9]|(?:[Ee]?[Ss])?(?![0-9A-Za-z]))"
_WORD_END = "(?:[0-9]|(?![0-9A-Za-z]))"
# What may stand between a word and a capitalized everyday word after it:
# spaces, markup, quotes, brackets, commas and semicolons, but no sentence
# end and no dash or bar, so "Gluten-Free" and "Shop - Free Delivery" stay
# readable.
_GAP = (
    f"[{_SPACE_CHARS}*_~`\"'\\u00ab\\u00bb\\u2018\\u2019\\u201c\\u201d()\\[\\]{{}}"
    "<>,;]"
)


def _joined(words: list[str], capitalized: bool = False) -> str:
    """``words`` in either case, written together or joined; with
    ``capitalized`` the first letter is upper case only."""
    pattern = _NAME_JOINER.join(_cased(word) for word in words)
    return f"{words[0][0].upper()}{pattern[4:]}" if capitalized else pattern


_EVERYDAY = "|".join(_joined(word.split()) for word in _EVERYDAY_WORDS)
_CAPITALIZED_EVERYDAY = "|".join(
    _joined(word.split(), capitalized=True) for word in _EVERYDAY_WORDS
)


_GROUPS = {
    "secrets": {
        "private_key": _rule("-----BEGIN [A-Z ]*PRIVATE KEY-----"),
        "aws_access_key": _rule(f"(?<!{_WORD})AKIA[0-9A-Z]{{16}}"),
        "repository_token": _rule(f"(?<!{_WORD})gh[opsu]_[0-9A-Za-z]{{20}}"),
        "chat_token": _rule(f"(?<!{_WORD})xox[abprs]-[0-9A-Za-z-]{{10}}"),
        "secret_key_prefix": _rule(f"(?<!{_WORD})sk-[0-9A-Z_a-z-]{{16}}"),
        "bearer_token": _rule(
            f"(?<!{_WORD}){_cased('bearer')}{_SPACE}+[.0-9A-Z_a-z-]{{16}}"
        ),
        "key_value_secret": _rule(
            f"(?<!{_WORD})(?:{_cased('api')}[_-]?{_cased('key')}"
            f"|{_any_of(['secret', 'password', 'passwd'])}"
            f"|{_german_labels()}|{_NO_RUSSIAN_WORD_BEFORE}{_RUSSIAN_LABEL}|Пароль"
            f"|{_cased('access')}[_-]?{_cased('token')})"
            f"{_SPACE}*[:=]{_SPACE}*{_NOT_SPACE}"
        ),
    },
    "native_ids": {
        "uuid": _rule(f"{_HEX}{{8}}-{_HEX}{{4}}-{_HEX}{{4}}-{_HEX}{{4}}-{_HEX}{{12}}"),
        "task_run_response_claim_id": _rule(
            f"(?<!{_ALNUM})(?:{_any_of(['task', 'run', 'resp', 'claim'])})[_-]"
            f"(?={_ALNUM}{{6}})[A-Za-z]*[0-9]"
        ),
        "profile_name": _rule(
            f"(?<!{_ALNUM}){_cased('raphael')}-{_ALNUM}[0-9A-Z_a-z-]{{2}}"
        ),
        "kernel_card_id": _rule(f"[Tt]_{_HEX}{{8}}"),
        "project_id": _rule(f"[Pp]_{_HEX}{{8}}"),
    },
    "commit_ids": {
        "full_commit_id": _rule(f"{_HEX}{{40}}"),
        "hex_run_with_digit": _rule(f"(?<!{_HEX})(?={_HEX}{{7}})[A-Fa-f]*[0-9]"),
        "hex_word": _rule(f"(?<!{_ALNUM}){_HEX}{{7}}(?!{_ALNUM})|(?<!{_ALNUM}){_HEX}{{8,}}(?!{_ALNUM})"),
    },
    "host_paths": {
        "separator": _rule(
            r"[/\\\u2044\u2215\u2216\u2571\u2572\u27cb\u27cd\u29f5\u29f6\u29f7"
            r"\u29f8\u29f9\u2afb\u2afd\u2e4a\ufe68\uff0f\uff3c\u0337\u0338"
            r"\u20e5\u20eb]"
        ),
        "drive_letter": _rule(f"(?<!{_WORD})[A-Za-z]:(?={_NOT_SPACE})"),
    },
    "web_addresses": {
        "www_host": _rule(f"(?<!{_ALNUM}){_cased('www')}\\.{_ALNUM}"),
        "mail_link": _rule(f"(?<!{_ALNUM}){_cased('mailto')}:"),
        # A bare host, label.label with a last label of two or more letters,
        # whatever its ending; labels may hold letters of any script.
        "host_name": _rule(f"[-0-9A-Za-z{_STAND_IN_LETTER}\\u0660]\\.{_ANY_LETTER}{{2}}"),
        "host_name_look_alike_dot": _rule(
            f"[-0-9A-Za-z][{_LOOK_ALIKE_DOTS}][A-Za-z]{{2}}"
        ),
        "ip_address": _rule(
            "(?<![.0-9])[0-9]{1,3}\\.[0-9]{1,3}\\.[0-9]{1,3}\\.[0-9]{1,3}"
        ),
        "localhost": _rule(f"(?<!{_ALNUM}){_cased('localhost')}"),
    },
    "addresses": {
        "email": _rule("[%+.0-9A-Z_a-z-]@[0-9A-Za-z-]+\\.[0-9A-Za-z-]"),
        # Any at-sign or look-alike directly before something other than a space.
        "at_sign": _rule(f"[@\\ufe6b\\uff20](?={_NOT_SPACE})"),
        "chat_mention": _rule("<[!#@][!&]?[0-9A-Za-z]"),
        "chat_id_or_phone": _rule(f"(?<!{_ALNUM})[+-][0-9]{{7}}"),
    },
    "exception_text": {
        "traceback": _rule("Traceback"),
        "file_line": _rule('"[^"]+", line [0-9]'),
        "error_word": _rule("(?:Error|Exception):"),
        "error_number": _rule("\\[Errno"),
        "browser_error": _rule(
            "Failed to fetch|NetworkError|Load failed|Unexpected token"
            "|JSON\\.parse|is not valid JSON"
        ),
        "stack_frame": _rule(f"(?<!{_WORD})at [^ ()]+ \\([^()]*:[0-9]+:[0-9]+\\)"),
        "connection_error": _rule(
            "E(?:CONNREFUSED|CONNRESET|CONNABORTED|TIMEDOUT|HOSTUNREACH"
            "|NETUNREACH|NOTFOUND|AI_AGAIN)"
        ),
        "process_id": _rule(f"(?<!{_WORD}){_cased('pid')}[ :=]+[0-9]"),
    },
    "model_names": {
        "name": _rule(
            f"(?<!{_ALNUM})(?:{_any_of([name for name in _NAMES if name != 'amazon'])}){_NAME_END}"
        ),
        "compound_name": _rule(
            f"(?<!{_ALNUM})(?:{'|'.join(_joined(words) for words in _COMPOUND_NAMES)})"
            f"{_NAME_END}"
        ),
        "google_as_prefix": _rule(
            f"(?<!{_ALNUM}){_cased('google')}{_SPACE}*[/:]{_SPACE}*"
            f"(?=[0-9A-Za-z{_STAND_IN_LETTER}\\u0660])"
        ),
        "everyday_word_capitalized_after_a_word": _rule(
            f"(?:[0-9A-Za-z{_STAND_IN_LETTER}\\u0660]{_GAP}+|{_STAND_IN})"
            f"(?:{_CAPITALIZED_EVERYDAY}){_WORD_END}"
        ),
        "everyday_word_capitalized_before_another_script": _rule(
            f"(?<!{_ALNUM})(?:{_CAPITALIZED_EVERYDAY}){_STAND_IN}"
        ),
        "everyday_word_with_version": _rule(
            f"(?<!{_ALNUM})(?:{_EVERYDAY})[._-]?[0-9\\u0660]"
        ),
        "everyday_word_as_prefix": _rule(
            f"(?<!{_ALNUM})(?:{_EVERYDAY})[/:](?=[0-9A-Za-z{_STAND_IN_LETTER}\\u0660])"
        ),
    },
    # The stop-reason rules as they stood before this policy, one for one,
    # plus the commit-id rule. They run on the word stand-in form of the text.
    "stop_reason_compatibility": {
        "private_key": _rule("-----BEGIN [A-Z ]*PRIVATE KEY-----"),
        "aws_access_key": _rule(f"{_LEGACY_START}AKIA[0-9A-Z]{{16}}{_LEGACY_END}"),
        "repository_token": _rule(
            f"{_LEGACY_START}gh[opsu]_[0-9A-Za-z]{{20,}}{_LEGACY_END}"
        ),
        "chat_token": _rule(f"{_LEGACY_START}xox[abprs]-[0-9A-Za-z-]{{10,}}{_LEGACY_EDGE}"),
        "secret_key_prefix": _rule(
            f"{_LEGACY_START}sk-[0-9A-Z_a-z-]{{16,}}{_LEGACY_EDGE}"
        ),
        "bearer_token": _rule(
            f"{_LEGACY_START}{_cased('bearer', _LEGACY_FOLDS)}{_SPACE}+{_LEGACY_TOKEN}{{16,}}"
        ),
        "key_value_secret": _rule(
            f"{_LEGACY_START}{_LEGACY_SECRET_NAMES}{_SPACE}*[:=]{_SPACE}*{_NOT_SPACE}"
        ),
        "hex_64": _rule(f"{_LEGACY_START}{_HEX}{{64}}{_LEGACY_END}"),
        "uuid": _rule(
            f"{_LEGACY_START}{_HEX}{{8}}-{_HEX}{{4}}-{_HEX}{{4}}-{_HEX}{{4}}-{_HEX}{{12}}"
            f"{_LEGACY_END}"
        ),
        "task_run_response_claim_id": _rule(
            f"{_LEGACY_START}(?:{_any_of(['task', 'run', 'resp', 'claim'], _LEGACY_FOLDS)})"
            f"[_-](?={_LEGACY_LETTER_OR_DIGIT}{{6}}){_LEGACY_LETTER}*[0-9]"
            f"{_LEGACY_LETTER_OR_DIGIT}*{_LEGACY_END}"
        ),
        "profile_name": _rule(
            f"{_LEGACY_START}{_cased('raphael', _LEGACY_FOLDS)}-{_LEGACY_LETTER_OR_DIGIT}"
            f"[0-9A-Z_a-z\\u0130\\u0131\\u017f\\u212a-]{{2,}}{_LEGACY_EDGE}"
        ),
        "absolute_path": _rule(
            f"(?<!{_NOT_SPACE})(?:/[.0-9A-Z_a-z-]+){{2,}}(?!{_NOT_SPACE})"
        ),
        "windows_path": _rule(
            f"{_LEGACY_START}[A-Za-z]:\\\\(?:[^\\\\{_SPACE_CHARS}]+\\\\)+"
            f"[^\\\\{_SPACE_CHARS}]+"
        ),
        "claude_model": _rule(
            f"{_LEGACY_START}{_cased('claude', _LEGACY_FOLDS)}{_SPACE}+"
            f"(?:{_any_of(['opus', 'sonnet', 'haiku'], _LEGACY_FOLDS)})"
            f"(?:{_SPACE}*{_LEGACY_DIGIT}+(?:\\.{_LEGACY_DIGIT}+)*)?{_LEGACY_END}"
        ),
        "gpt_model": _rule(
            f"{_LEGACY_START}{_cased('gpt', _LEGACY_FOLDS)}"
            f"[{_SPACE_CHARS}-]?{_LEGACY_DIGIT}{_LEGACY_TOKEN}*{_LEGACY_EDGE}"
        ),
        "versioned_model": _rule(
            f"{_LEGACY_START}(?:{_LEGACY_MODEL_FAMILIES})-{_LEGACY_TOKEN}*"
            f"{_LEGACY_DIGIT}{_LEGACY_TOKEN}*{_LEGACY_EDGE}"
        ),
        "provider_model": _rule(
            f"{_LEGACY_START}(?:{_LEGACY_PROVIDERS}){_SPACE}*[:/]{_SPACE}*"
            f"{_LEGACY_TOKEN}+{_LEGACY_EDGE}"
        ),
        "model_or_provider_name": _rule(
            f"{_LEGACY_START}(?:{_LEGACY_NAMES}){_LEGACY_END}"
        ),
        "kernel_card_id": _rule(f"[Tt]_{_HEX}{{8}}"),
        "full_commit_id": _rule(f"{_HEX}{{40}}"),
        "file_link": _rule(f"{_LEGACY_START}{_cased('file', _LEGACY_FOLDS)}:/"),
        "drive_relative_path": _rule(f"{_LEGACY_START}[A-Za-z]:(?={_NOT_SPACE})"),
        "project_id": _rule(f"[Pp]_{_HEX}{{8}}"),
        "commit_id_with_digit": _rule(f"(?<!{_HEX})(?={_HEX}{{7}})[A-Fa-f]*[0-9]"),
        "commit_id_word": _rule(
            f"(?<!{_LEGACY_ALNUM}){_HEX}{{7,}}(?!{_LEGACY_ALNUM})"
        ),
    },
}

# Owner decision 332 (2026-12-23) fixes false refusals in the owner app.
# Work names can include business contacts, order numbers and short choices.
# Both engines apply the Claude Design exception only to "model_names".
# Keep that group common and check the Amazon alias separately in prose.
#
# The rules for names open the prose rules for commit ids, "/", host names,
# at-signs and phone numbers, but only for the everyday forms. The rules are
# closed: they name what an everyday form may hold, and any other sign, ending
# or prefix keeps a name hidden. Each of them holds a match of a prose rule (or
# a key that the platform masks), so none hides a name that was readable before.
_LETTERS = f"A-Za-z{_STAND_IN_LETTER}"
_NAME_CHARS = f"0-9{_LETTERS}\\u0660"
_LOWER = f"a-z{_STAND_IN_LETTER}"
_NO_LETTER = f"(?![{_LETTERS}])"
_ANY = f"(?:{_SPACE}|{_NOT_SPACE})"
# A name of more than 240 characters is refused, so no rule has to look further.
_WORD_PART = f"{_NOT_SPACE}{{0,240}}"
_OPENING_MARKS = "\"'(\\[*\\u00ab\\u00bb\\u2018-\\u201f"
_CLOSING_MARKS = "\"'()\\],;:!?*\\u2026\\u00ab\\u00bb\\u2018-\\u201f"
_CURRENCY = "$\\u00a3\\u20ac"
_BEFORE_ENDING = f"(?<=[-{_NAME_CHARS}])"
_TWO_LETTERS = f"{_ANY_LETTER}{{2}}"

# Endings of public web addresses. An ending that is missing keeps the address
# hidden, so endings that are also file, code or computer names (.py, .md, .ai,
# .box, .dev) stand apart: they need "www." or a mail address before them.
_PUBLIC_ENDINGS = (
    "com net org eu info biz ac ae af ag al am ao ar at au aw ax az ba bb bd be bf bg bh bi bj bm "
    "bn bo bs bt bw by bz ca cg ch ci ck cm cn co cu cv cw cy cz de dj dk dm dz ee eg es et fi fj "
    "fk fo fr ga ge gf gg gh gi gl gm gn gp gq gr gt gu gw gy hk hm hn hr ht hu ie il im io iq ir is "
    "it je jm jo jp ke kg kh ki km kn kp kr kw ky kz lb li lk lr ls lt lu lv ma mc me mg mh mn mp "
    "mq mr mt mu mv mw mx my mz na ne nf ng ni nl no nr nu nz om pa pe pf pg ph pk pn pr pt pw qa "
    "ro ru rw sa sb sd se sg si sk sl sn sr su sx sy sz tg th tj tl tn to tr tt tv tw tz ua ug uk "
    "uy uz va ve vg vn vu wf ye yt za zm zw us "
    "academy accountants agency alsace amsterdam apartments archi art asia auction auto autos baby "
    "barcelona bayern beauty beer berlin bike bio boutique brussels builders bzh cab cafe camp "
    "capetown capital cards care careers cars cat catering center charity church city cleaning "
    "clinic clothing club coach coffee cologne community company construction consulting "
    "contractors cooking corsica courses creditcard cruises dance dental dentist design diamonds "
    "diet doctor dubai durban earth eco education energy engineer engineering enterprises "
    "equipment estate eus events expert farm fashion film finance fish fishing fit fitness "
    "flights florist flowers football foundation frl fun furniture gal gallery garden gent gifts "
    "glass gmbh golf gratis green guitars hamburg haus health healthcare hockey holiday homes "
    "horse hospital hotel house immo immobilien industries ink institute insure international irish "
    "istanbul jetzt jewelry joburg juegos kaufen kim kitchen kiwi koeln land lawyer legal life "
    "limo london love ltd luxury madrid market marketing mba melbourne memorial miami moda mom "
    "moscow museum music nagoya nrw nyc online organic osaka paris parts party pet photo "
    "photography photos physio pizza place plumbing plus poker pub quebec radio realty recipes "
    "rehab reise reisen rent rentals repair rest restaurant rio rocks ruhr saarland salon sarl "
    "school schule scot shoes shop shopping singles ski soccer solar solutions store storage "
    "studio supplies supply surf surgery swiss sydney taipei tattoo tax taxi tennis theater "
    "theatre tienda tips tires tirol tokyo tours town toys training travel university vacations "
    "vegas versicherung vet viajes villas vin vlaanderen vodka voyage wales wedding wien wine "
    "world yachts yoga yokohama zuerich"
).split()
_AMBIGUOUS_ENDINGS = (
    "ai app as bar blog br cc cd cf cl cloud cr dev digital do ec email gd group gs id in la lc "
    "link live ly mc md media mk ml mm mo mobi ms nc news np page pl pm pro ps py re rs sc sh site "
    "sm so social software space ss st sv tc td team tech tf tk tm today vc vi website work ws"
).split()
_SERVICE_HOSTS = (
    "ts.net myfritz.net fritz.net ddns.net dyndns.org dyndns.info duckdns.org dynv6.net no-ip.org "
    "no-ip.com noip.com hopto.org zapto.org sytes.net synology.me myds.me diskstation.me "
    "quickconnect.to myqnapcloud.com spdns.de selfhost.eu selfhost.de feste-ip.net nip.io sslip.io "
    "ngrok.io ngrok.com amazonaws.com cloudfront.net azurewebsites.net windows.net cloudapp.net "
    "googleusercontent.com herokuapp.com trycloudflare.com whatsapp.net g.us c.us "
    "group.calendar.google.com"
).split()
# Labels that name a computer or an inner network, also below a public ending.
_COMPUTER_LABELS = [
    "ad", "backend", "cluster", "corp", "db", "dc", "dev", "exchange", "gateway", "gw", "host", "intern",
    "internal", "intra", "intranet", "k8s", "lan", "ldap", "local", "localdomain", "localhost", "nas",
    "node", "pc", "pod", "preprod", "priv", "private", "privat", "prod", "proxy", "redis", "router",
    "server", "sql", "srv", "stage", "staging", "svc", "vm", "vpn", "worker",
]


def _each_length(words: list[str], before: str, after: str) -> str:
    """``words`` in one lookaround for each length: a lookaround of varying
    length is not portable."""
    return "".join(
        f"{before}(?:{'|'.join(word for word in words if len(word) == length)}){after}"
        for length in sorted({len(word) for word in words})
    )


def _not_after(words: list[str], boundary: str) -> str:
    """Not directly after one of ``words``, in either case, as a whole word."""
    return "".join(
        f"(?<!(?<![{boundary}])(?:{_any_of([word for word in words if len(word) == length])}))"
        for length in sorted({len(word) for word in words})
    )


def _no_ending(endings: list[str]) -> str:
    """After a dot: the last label is none of ``endings``, in lower case or, after
    upper case, in upper case. An address in another script has its own ending."""
    end = f"(?![_{_NAME_CHARS}-]))"
    return (
        _each_length(endings, "(?!", end)
        + f"(?:(?<![0-9A-Z-]\\.)|{_each_length([word.upper() for word in endings], '(?!', end)})"
        + f"(?:(?<![{_STAND_IN_LETTER}\\u0660-]\\.)|(?![{_STAND_IN_LETTER}]))"
    )


_NO_PUBLIC_ENDING = _no_ending(_PUBLIC_ENDINGS)
_NO_ENDING = _no_ending(_PUBLIC_ENDINGS + _AMBIGUOUS_ENDINGS)
# A dot may stand before it, as in .env.production.
_HOST_START = f"(?<![_{_NAME_CHARS}@-])(?<![_{_NAME_CHARS}-]\\.)"
_LAST_LABEL = f"[_{_NAME_CHARS}-]+(?!\\.[{_NAME_CHARS}])(?![_{_NAME_CHARS}-])"
_HOST_PART = f"[._{_NAME_CHARS}-]{{0,240}}"
_LOCAL_PART = f"[%+_{_NAME_CHARS}-]\\.?"
# A title, an initial or an ordinal before a name: Dr.Müller, A.Huber, 1.Quartal.
_ABBREVIATIONS = [
    "co", "dipl", "dr", "fa", "fam", "fr", "hr", "ing", "kd", "mag", "mr", "mrs", "ms", "nr", "prof",
    "st", "tel",
]
_NO_ABBREVIATION = _not_after(_ABBREVIATIONS, f"_{_NAME_CHARS}@.-") + "".join(
    f"(?<!{_HOST_START}{part})" for part in ("[A-Z]", "[0-9]", "[0-9]{2}", "[0-9]{3}")
)
_POSSESSIVE = f"(?!['\\u2019]s(?![{_NAME_CHARS}]))"
# A handle may end as a public address does, but not as a file or a computer.
_NO_HANDLE_ENDINGS = _COMPUTER_LABELS + [
    "arpa", "box", "cfg", "conf", "csv", "doc", "docx", "env", "go", "home", "htm", "html", "ini", "jpeg",
    "jpg", "js", "json", "key", "log", "md", "net", "p12", "pdf", "pem", "png", "ps1", "py", "rs", "sh",
    "toml", "ts", "tsx", "txt", "xls", "xlsx", "xml", "yaml", "yml", "zip",
]
# A number may follow one of these words directly: Nr.1234567, Rechnung:2026001.
_NUMBER_WORDS = [
    "nr", "no", "nummer", "number", "rechnung", "invoice", "order", "bestellung", "auftrag",
    "angebot", "lieferschein", "kunde", "budget", "kosten", "preis", "umsatz",
]
_NO_NUMBER_WORD = _not_after(_NUMBER_WORDS, _LETTERS)
_ID_PREFIXES = "CALL|CHAT|CRON|DELEG|FILE|HOOK|PROC|ROOM|RUN|SESS|TASK|USER|WORK"

# Between a word and the number it names: marks, spaces and up to four of these.
_NOT_NAME_CHAR = f"[^{_NAME_CHARS}]"
_FILLER_WORDS = [
    "a", "am", "an", "are", "as", "at", "auf", "aus", "bin", "bot", "by", "channel", "chat", "code",
    "das", "der", "die", "for", "from", "group", "gruppe", "hash", "id", "ids", "im", "in", "is",
    "ist", "kanal", "lautet", "mit", "neu", "new", "no", "now", "nr", "num", "number", "nummer", "of",
    "on", "onto", "server", "sha", "the", "to", "user", "vom", "von", "war", "was", "with", "zu", "zum",
]
_UP_TO_THE_NUMBER = (
    f"(?:{_NOT_NAME_CHAR}+(?:{_any_of(_FILLER_WORDS)})(?![{_NAME_CHARS}])){{0,4}}{_NOT_NAME_CHAR}*"
)


_YEAR = "(?:19[0-9]{2}|20[0-3][0-9])"
# One group of 16 digits with a 0 in front is too long for a phone number.
_NO_PHONE_NUMBER = "0[0-9]{15}"


def _any_text(
    document_words: list[str], phone_start: str = "(?=0)", other_digits: str = "[1-9][0-9]{0,240}"
) -> str:
    """Any text between a word and a number further on. The number of a document and a
    phone number are stepped over as a whole, so neither is taken for that number."""
    sign, gap = f"[^{_NAME_CHARS}+]", f"[{_SPACE_CHARS}()/.-]"
    # 16 digits with a 0 in front are no phone number, so they can be that of a document.
    first = "(?:[1-9]|0(?=[0-9]{15}))"
    no_number = "".join(f"(?!{sign}{{{count}}}{first})" for count in range(4))
    chain_ends = "".join(f"(?!{gap}{{{count}}}[0-9])" for count in (1, 2, 3))
    # A phone number has at most 15 digits. It ends where the next group would bring it
    # above, and not earlier: its own last group is not the number that is looked for.
    next_group = f"{gap}{{1,3}}(?=[0-9])"
    for count in range(14, 0, -1):
        next_group = f"{gap}{{0,3}}(?:(?<![0-9])(?=[0-9]{{{16 - count}}})|[0-9]{next_group})"
    phone = f"[0-9](?:(?:{gap}{{0,3}}[0-9]){{0,14}}(?![0-9]){chain_ends}|{next_group})"
    no_document = _each_length([_cased(word) for word in document_words], "(?!", f"{_NO_LETTER})")
    # The parts of a date, a time or a version are no phone number, also with a 0 in front.
    # A year belongs to them, with the month before it and the number after it (2026/27).
    dates = [f"[0-9]{{{day}}}\\.[0-9]{{{month}}}\\." for day in (1, 2) for month in (1, 2)]
    dates.append("[0-9]{4}-[0-9]{2}-")
    dates += [f"{_YEAR}(?![0-9])", *(f"[0-9]{{{month}}}[/.-]{_YEAR}(?![0-9])" for month in (1, 2))]
    dates += [f"[0-9]{{{day}}}-[0-9]{{{month}}}-{_YEAR}(?![0-9])" for day in (1, 2) for month in (1, 2)]
    after_year = f"(?<![0-9+]){_YEAR}/"
    no_part = f"(?<![0-9][:.-])(?<!{after_year})"
    is_part = (
        f"(?:(?<=[0-9][:.-])|(?<={after_year})|{no_part}(?:{'|'.join(f'(?={date})' for date in dates)}))"
    )
    no_part += "".join(f"(?!{date})" for date in dates)
    return (
        f"(?:{sign}|\\+(?![0-9])|{no_document}[{_LETTERS}\\u0660][{_NAME_CHARS}]{{0,240}}(?![{_NAME_CHARS}])"
        f"|(?:{_any_of(document_words)}){_NO_LETTER}(?:{sign}{{0,3}}{first}[0-9]{{0,240}}(?![0-9])|{no_number})"
        f"|(?=[0-9+])(?:{is_part}[0-9]{{1,240}}(?![0-9])|(?:\\+|{phone_start}{no_part}){phone}"
        f"|(?=[1-9]){no_part}(?:{other_digits})(?![0-9]))){{0,240}}?(?<![{_NAME_CHARS}])(?<![A-Z]-)"
    )


def _whole_words(words: list[str]) -> str:
    return f"(?<![{_LETTERS}])(?:{_any_of(words)}){_NO_LETTER}"


def _marked(letter: str, mark: str = "\\u0308") -> str:
    """A letter with a mark. A name holds it as one sign or as the letter and the mark."""
    return f"(?:{_OTHER_LETTER}|{_cased(letter)}{mark})"


_KEY_IN_GERMAN = f"{_cased('schl')}(?:{_marked('u')}|{_cased('ue')}){_cased('ssel')}"
_SECRET_WORDS = "|".join([
    # Passwort, Passw\u00f6rter, password, Kennwort
    f"(?:{_any_of(['passw', 'kennw'])})(?:{_cased('or')}|{_marked('o')}{_cased('r')})[DTdt]",
    _RUSSIAN_LABEL,
    # The path etc/passwd at the end of a name shows no password.
    f"{_cased('passwd')}(?:(?<!(?<!{_NOT_SPACE})etc/passwd)|(?={_ANY}))",
    _any_of([
        "passphrase", "passcode", "kennzahl", "credential", "zugangsdaten", "geheimzahl",
        "geheimnummer",
    ]),
    f"(?:{_any_of(['zugangs', 'zugriffs', 'sicherheits', 'geheim', 'freischalt', 'aktivierungs'])}"
    f"|{_any_of(['entsperr', 'netzwerk', 'lizenz', 'wlan-', 'wifi-'])}"
    f"|{_cased('best')}{_marked('a')}{_cased('tigungs')})"
    f"-?(?:{_any_of(['code', 'key'])}|{_KEY_IN_GERMAN})",
    f"(?:{_any_of(['api', 'access', 'private', 'secret', 'security', 'verification'])}"
    f"|{_any_of(['activation', 'license', 'licence', 'wifi', 'wlan'])})"
    f"[{_SPACE_CHARS}_-]?(?:{_any_of(['key', 'code', 'token'])})",
    _whole_words([
        "pwd", "pin", "pins", "puk", "tan", "tans", "otp", "cvv", "cvc", "secret", "secrets", "token",
        "tokens",
    ]),
])
# A bar code, a post code or the code of an article is no access code.
_CODE_WORDS = (
    "".join(
        f"(?<!{_cased(before)})"
        for before in ("bar", "strich", "post", "zip", "zip ", "artikel", "qr-", "qr ")
    )
    + f"(?:{_any_of(['code', 'codes'])}){_NO_LETTER}"
    f"|{_whole_words(['key', 'keys', 'pass', 'pw', 'user', 'users', 'benutzer', 'account', 'accounts'])}"
    f"|{_whole_words(['logindaten', 'codewort', '2fa', 'wlan', 'safe', 'safes', 'recovery'])}"
    f"|(?<![{_LETTERS}]){_cased('log')}[{_SPACE_CHARS}_-]{_cased('in')}{_NO_LETTER}"
    # Login, Zugang and Zug\u00e4nge, also at the end of a longer word.
    f"|{_cased('login')}[Ss]?{_NO_LETTER}"
    f"|{_cased('zug')}(?:{_cased('ang')}|{_marked('a')}{_cased('nge')}){_NO_LETTER}"
    f"|{_cased('codew')}{_marked('o')}{_cased('rter')}"
    # Pa\u00dfwort, Pa\u00dfw\u00f6rter, mot de passe, contrase\u00f1a
    f"|{_cased('pa')}{_OTHER_LETTER}{_cased('w')}(?:{_cased('or')}|{_marked('o')}{_cased('r')}){_cased('t')}"
    f"|{_cased('mot')}[Ss]?[{_SPACE_CHARS}_-]{_cased('de')}[{_SPACE_CHARS}_-]{_cased('passe')}"
    f"|{_cased('contrase')}{_marked('n', chr(92) + 'u0303')}[Aa]|{_KEY_IN_GERMAN}{_NO_LETTER}"
    # Six letters of another script, each with or without a mark of its own, can be a
    # word for a password, but not before an at sign or the next part of a host name.
    f"|(?<![{_LETTERS}])(?:{_OTHER_LETTER}[\\u0300-\\u036f]?){{6}}{_NO_LETTER}"
    f"[_{_NAME_CHARS}-]{{0,240}}(?![_{_NAME_CHARS}@-])(?!\\.[{_NAME_CHARS}])"
)
_CHAT_WORDS = "|".join([
    f"(?<![{_LETTERS}])(?:{_any_of(['chat', 'telegram', 'discord', 'slack', 'mattermost', 'matrix'])}"
    f"|{_any_of(['signal', 'whatsapp', 'wechat', 'viber', 'threema', 'messenger', 'channel'])}"
    f"|{_any_of(['kanal', 'guild', 'thread'])})[{_LETTERS}]{{0,12}}",
    _whole_words([
        "tg", "wa", "session", "sitzung", "sitzungs", "job", "proc", "process", "prozess",
    ]),
    f"(?<![{_LETTERS}])(?:{_any_of(['user', 'nutzer', 'benutzer', 'message', 'msg', 'nachrichten'])}"
    f"|{_any_of(['room', 'raum', 'server', 'group', 'gruppen', 'member', 'bot', 'worker', 'agent'])}"
    f"|{_any_of(['task', 'run', 'request', 'response', 'event', 'trace'])})"
    f"[{_SPACE_CHARS}_-]?{_cased('id')}[Ss]?{_NO_LETTER}",
])
_ACCOUNT_WORDS = _whole_words([
    "user", "nutzer", "benutzer", "room", "raum", "server", "group", "gruppe", "member", "bot",
    "account",
])
_TO_A_CHAT_ID = _any_text(
    _NUMBER_WORDS,
    "(?:(?=0)|(?<![A-Z]-)(?=[1-9][0-9])(?![0-9]{6}))",
    "[1-9](?:[0-9]{5,240})?|(?<=[A-Z]-)[1-9][0-9]{1,4}",
)
_COMMIT_WORD_END = f"(?:-?(?:{_any_of(['id', 'nr', 'nummer', 'number', 'hash'])}))?{_NO_LETTER}"
_COMMIT_WORDS = "|".join([
    f"(?<![{_LETTERS}])(?:{_any_of(['commit', 'commits', 'changeset', 'changelist', 'revision'])}"
    f"|{_any_of(['revisions', 'rev', 'release', 'releases', 'version', 'versions', 'build', 'builds'])}"
    f"|{_any_of(['hash', 'sha', 'head', 'merge', 'cherry-pick', 'cherry pick', 'checkout', 'rebase'])}"
    f"|{_any_of(['revert', 'reset', 'rollback', 'tag', 'branch', 'patch', 'diff', 'git', 'deploy'])}"
    f"|{_any_of(['deployed', 'deployment', 'merged', 'merges', 'reverted', 'reverts', 'squash'])}"
    f"|{_any_of(['pipeline', 'snapshot', 'backport', 'cherry-picked', 'cherry picked', 'pull request'])}"
    f"|{_any_of(['pull-request', 'hotfix', 'ref', 'checksum'])}|(?:{_any_of(['pr', 'ci'])})(?!-))"
    f"{_COMMIT_WORD_END}",
    f"(?<![{_LETTERS}])(?:{_cased('head')}[~\\^][0-9]{{0,3}}|{_cased('git')} [a-z-]{{2,16}}{_NO_LETTER})",
    f"(?<![{_LETTERS}]){_cased('sha')}-?(?:1|256|512)(?![0-9])",
    f"(?<![{_NAME_CHARS}])[Vv][0-9]{{1,3}}(?:\\.[0-9]{{1,3}}){{0,4}}(?![0-9])(?!\\.[0-9])",
])
# These count only directly before the number.
_COMMIT_LETTERS = f"(?<![{_LETTERS}])(?:[rv]|V(?=[0-9])){_COMMIT_WORD_END}"
# 2.1.0-8545550 or 2.1 (8545550), but no date with a full year and no phone number.
_VERSION_BEFORE_A_NUMBER = (
    f"(?<![{_NAME_CHARS}.+])(?!0[0-9])[0-9]{{1,3}}(?:\\.[0-9]{{1,3}}){{1,4}}(?:[+-]|{_SPACE}?\\()"
)
_CARD_WORDS = (
    f"(?:{_any_of(['karte', 'card', 'cards', 'kartennummer', 'visa', 'mastercard', 'maestro', 'amex'])})"
    f"{_NO_LETTER}"
)
_CARD_GROUPS = "[0-9]{4}(?:[ -][0-9]{4}){3}"
# The keys that the platform masks (agent/redact.py): what follows, and after which prefixes.
_KNOWN_KEYS = {
    "[0-9A-Z_a-z-]{10,}": [
        "sk-", "fal_", "bb_live_", "am_", "pypi-", "glpat-", "gloas-", "gldt-", "glcbt-", "glptt-",
        "glft-", "glimt-", "glagent-", "glsoat-", "glffct-", "glwt-", "GR1348941", "SG.",
    ],
    "[0-9A-Za-z]{10,}": [
        "gho_", "ghp_", "ghr_", "ghs_", "ghu_", "sk_live_", "sk_test_", "rk_live_", "pplx-", "fc-",
        "tvly-", "hsk-", "hf_", "r8_", "npm_", "dop_v1_", "doo_v1_", "exa_", "gsk_", "syt_",
        "retaindb_", "mem0_", "brv_", "ntn_",
    ],
    "[0-9A-Z_a-z]{10,}": ["github_pat_", "sk_"],
    "[0-9A-Za-z-]{10,}": ["xoxa-", "xoxb-", "xoxp-", "xoxr-", "xoxs-"],
    "[0-9]{1,9}-[0-9A-Za-z-]{10,}": ["xapp-"],
    "[0-9A-Z_a-z-]{30,}": ["AIza"],
    "[0-9A-Za-z]{30,}": ["xai-", "fw-", "fw_", "fpk_"],
    "[.0-9A-Z_a-z-]{10,}": ["glrt-", "glrtr-"],
    "[0-9=A-Z_a-z-]{20,}": ["gAAAA"],
    "[0-9A-Z]{16}": ["AKIA"],
    "[0-9A-Za-z-]{8,}": ["pk-lf-"],
}
# Other services, and a session token, which may stand anywhere.
_MORE_KEY_PREFIXES = [
    "eyJ", "whsec_", "GOCSPX-", "shpat_", "lin_api_", "figd_", "nfp_", "sbp_", "live_", "test_", "ASIA",
]


def _prefixes(words: list[str]) -> str:
    return "|".join(words).replace(".", "\\.")


# A short or cut key: a prefix and four signs. It is marked at its first sign,
# because an address or a number may lie inside the key.
_SHORT_KEY = f"(?<![{_NAME_CHARS}])(?:" + "|".join(
    f"(?=(?:{_prefixes(same)})[0-9A-Z_a-z-]{{4}})"
    for prefixes in [[*sum(_KNOWN_KEYS.values(), []), *_MORE_KEY_PREFIXES]]
    for length in sorted({len(prefix) for prefix in prefixes})
    for same in [[prefix for prefix in prefixes if len(prefix) == length]]
) + "|(?=sq0[a-z]{3}-[0-9A-Z_a-z-]{4}))"
# A key without a known prefix: 16 signs with a digit before a letter and a small
# letter before a capital one. Each part finds only the first such place.
_KEY_SIGN = "[+/0-9A-Z_a-z-]"
_KEY_RUN = f"(?<!{_KEY_SIGN})(?={_KEY_SIGN}{{16}})"
_TO_A_DIGIT = f"(?:(?![0-9][A-Za-z]){_KEY_SIGN}){{0,240}}[0-9](?=[A-Za-z])"
_TO_A_CAPITAL = f"(?:(?![a-z][A-Z]){_KEY_SIGN}){{0,240}}[a-z](?=[A-Z])"
_BOTH_PLACES = f"(?:{_TO_A_DIGIT}{_TO_A_CAPITAL}|{_TO_A_CAPITAL}{_TO_A_DIGIT})"
_SECRET_SIGNS = (
    f"(?:{_SECRET_WORDS}|{_CODE_WORDS}|(?<![0-9]{{4}}[ -])(?={_CARD_GROUPS})|{_SHORT_KEY}"
    f"|{_KEY_RUN}{_BOTH_PLACES})"
)
# The words agent/redact.py takes for the name of a secret before ":" or "=".
_ASSIGNED_NAMES = (
    f"(?:(?<![A-Za-z])(?:{_cased('api')}[ ._-]?{_cased('key')}"
    f"|{_any_of(['token', 'secret', 'passwd', 'password', 'credential'])}|{_PASSWORD_LABELS})"
    "|(?<=[a-z])(?:Token|Secret|Password|Passwort|Paßwort|Kennwort|Пароль|Credential)|(?<=api)Key)[Ss]?(?![A-Za-z])"
)
# "***" is what the platform left of a secret in a name that was stored before.
_NOT_MASKED = f"(?!\\*\\*\\*(?!{_NOT_SPACE}))"
_NOT_A_LOOKUP = f"(?!os\\.getenv)(?!os\\.environ)(?!process\\.env)(?!\\$ENV\\{{){_NOT_MASKED}"
# What the prose rules refuse and the rules for names may open. A run with seven
# digits or letters a to f counts at its first digit.
_OPENED_FOR_NAMES = [
    "/", f"{_BEFORE_ENDING}\\.{_TWO_LETTERS}", _GROUPS["addresses"]["at_sign"]["pattern"],
    f"(?<![0-9])[0-9]{_HEX}{{6}}",
    *(f"(?<=[A-Fa-f]{{{before}}})[0-9]{_HEX}{{{6 - before}}}" for before in range(1, 7)),
    _GROUPS["web_addresses"]["www_host"]["pattern"],
    *(
        f"(?<!{_ALNUM}){_cased('amazon')}{end}"
        for end in ("[0-9]", f"(?!{_ALNUM})", f"[Ss](?!{_ALNUM})", f"[Ee][Ss](?!{_ALNUM})")
    ),
]
# Only these signs start such a detail, so a search steps from one to the next.
_FIRST_SIGNS = "./0-9@AWaw\\ufe6b\\uff20"
_OPENED = f"(?=[{_FIRST_SIGNS}])(?:{'|'.join(f'(?={detail})' for detail in _OPENED_FOR_NAMES)})"
_NOT_OPENED = "".join(f"(?!{detail})" for detail in _OPENED_FOR_NAMES)
_ON_TO_AN_OPENED = (
    f"[^{_FIRST_SIGNS}]{{0,240}}(?:[{_FIRST_SIGNS}][^{_FIRST_SIGNS}]{{0,240}}){{0,240}}?{_OPENED}"
)
_TO_AN_OPENED = f"(?:{_NOT_OPENED}{_KEY_SIGN}){{0,240}}{_OPENED}"
_GROUPS.update({
    "prose_amazon": {
        "amazon": _rule(f"(?<!{_ALNUM}){_cased('amazon')}{_NAME_END}"),
    },
    "name_model_names": {
        "amazon_model": _rule(
            f"(?<!{_ALNUM}){_cased('amazon')}(?:(?:[Ee]?[Ss])?[/:_-]|[0-9]|[{_SPACE_CHARS}._-]+"
            f"(?:(?:{_any_of(['aws', 'bedrock', 'nova', 'titan', 's3', 'sagemaker', 'lex', 'polly'])}"
            f"|{_any_of(['rekognition', 'comprehend', 'textract', 'transcribe', 'codewhisperer'])}"
            f"|{_any_of(['kendra', 'ec2', 'rds', 'dynamodb', 'lambda', 'cloudfront'])}"
            f"|{_joined(['web', 'services'])}){_NAME_END}|[Qq](?!{_ALNUM})))"
        ),
    },
    "name_commit_ids": {
        "full_commit_id": _GROUPS["commit_ids"]["full_commit_id"],
        "letters_only": _rule(f"(?<!{_ALNUM})[A-Fa-f]{{7,240}}(?!{_ALNUM})"),
        # Letters and digits of a commit id in one run. A short unit after a
        # number (1000000EUR) and an upper-case prefix (RE20260012) stay.
        "mixed_hex_run": _rule(
            f"(?<!{_ALNUM})(?={_HEX}{{7}})(?:[A-Fa-f]+[0-9]|[0-9]{{1,6}}[A-Fa-f])"
            f"|(?<!{_ALNUM})[0-9]{{7,240}}(?:[A-Fa-f]{{1,240}}(?!{_ANY_LETTER})|[A-Za-z]{{5}}"
            "|[A-Za-z]{1,4}[0-9_])"
            f"|(?<=[G-Zg-z{_STAND_IN_LETTER}])(?={_HEX}{{7}})"
            "(?:[A-F]{0,240}[a-f][A-Fa-f]{0,240}[0-9]|[A-F]{0,240}[0-9]{1,240}[A-Fa-f])"
        ),
        # A number of seven digits can be a commit or an invoice. The word before it decides.
        "commit_number": _rule(
            f"(?:{_COMMIT_WORDS}|{_COMMIT_LETTERS}){_UP_TO_THE_NUMBER}(?:(?={_HEX}{{7}})[A-Fa-f]{{0,60}}[0-9]"
            f"|{_GROUPS['commit_ids']['hex_word']['pattern']})"
            f"|(?:{_COMMIT_WORDS}){_any_text(_NUMBER_WORDS)}(?:[1-9][0-9]{{6}}|{_NO_PHONE_NUMBER})"
            f"|{_VERSION_BEFORE_A_NUMBER}[0-9]{{7}}"
            f"|[0-9]{{7}}{_NOT_NAME_CHAR}+(?:{_any_of(['commit', 'changeset', 'sha'])}){_NO_LETTER}"
        ),
    },
    # A number of seven digits or more is readable alone, with a sign for money,
    # as a phone number and after a word or an upper-case prefix for a document.
    "name_numbers": {
        "too_long": _rule("[0-9]{20}|\\+[0-9]{16}|[A-Z]-?[0-9]{13}"),
        "after_letters": _rule(
            f"(?<=[{_LOWER}]){_NO_NUMBER_WORD}[0-9]{{7}}|[A-Z]{{6}}-?[0-9]{{7}}"
            f"|[_0-9{_LOWER}][A-Z]{{1,5}}-?(?:[0-9]{{1,4}}-){{0,2}}[0-9]{{7}}"
            f"|(?<!{_ALNUM})(?:{_ID_PREFIXES})-[0-9]{{7}}"
            f"|[^#{_NAME_CHARS}{_OPENING_MARKS}{_SPACE_CHARS}][A-Z]{{1,5}}-?[0-9]{{7}}"
        ),
        "after_letters_and_a_mark": _rule(
            f"(?<=[{_LETTERS}]){_NO_NUMBER_WORD}[.:#][.:#-]?[0-9]{{7}}"
            f"|(?<=[{_LOWER}]){_NO_NUMBER_WORD}-[.:#-]?[0-9]{{7}}"
            f"|[_{_LETTERS}][0-9]{{1,6}}-[0-9]{{7}}|[{_NAME_CHARS}][{_OPENING_MARKS}]{{1,3}}[0-9]{{7}}"
        ),
        "after_another_mark": _rule(
            f"[^#.:+/{_CURRENCY}{_NAME_CHARS}{_OPENING_MARKS}{_SPACE_CHARS}-][0-9]{{7}}"
            f"|(?<![{_NAME_CHARS}])[.:-]{{1,3}}[0-9]{{7}}|[0-9][:#][0-9]{{7}}|[0-9]{{6}}-[0-9]{{7}}"
            f"|[^{_OPENING_MARKS}{_SPACE_CHARS}]\\+[0-9]{{7}}|[^0-9]/[0-9]{{7}}"
            f"|[^{_LETTERS}{_OPENING_MARKS}{_SPACE_CHARS}][#{_CURRENCY}][0-9]{{7}}"
            f"|[{_LETTERS}][{_CURRENCY}][0-9]{{7}}|(?<=[0-9])"
            + "".join(f"(?<!(?<![{_NAME_CHARS}])0[0-9]{{{count}}})" for count in range(1, 5))
            + "\\.[0-9]{7}"
        ),
        "before_another_mark": _rule(
            f"[0-9]{{7}}(?:[^.@/%{_CURRENCY}{_NAME_CHARS}{_CLOSING_MARKS}{_SPACE_CHARS}-]"
            f"|[^,.@/%{_CURRENCY}{_NAME_CHARS}{_SPACE_CHARS}-][.{_CLOSING_MARKS}]{{0,3}}[_{_NAME_CHARS}]"
            f"|[.,](?:[_{_LETTERS}]|[0-9]{{3}})|-(?:[_{_LETTERS}]|[0-9]{{5}}|[0-9]{{1,4}}[_{_LETTERS}-])"
            f"|/(?![0-9])|[%{_CURRENCY}][^.{_CLOSING_MARKS}{_SPACE_CHARS}])"
        ),
        "in_a_word_with_a_code_sign": _rule(
            f"[_=~&<>|{{}}\\\\^`]{_WORD_PART}[0-9]{{7}}|[0-9]{{7}}{_WORD_PART}[_=~&<>|{{}}\\\\^`]"
        ),
    },
    "name_paths": {
        "drive_letter": _GROUPS["host_paths"]["drive_letter"],
        "other_separator": _rule(_GROUPS["host_paths"]["separator"]["pattern"].replace("/", "")),
        # One slash between two words, two numbers or a price and its unit stays.
        "slash_outside_words": _rule(f"(?<![{_NAME_CHARS}])/|/(?![{_NAME_CHARS}])"),
        "two_slashes": _rule(f"/[^/{_SPACE_CHARS}]{{0,240}}/"),
        "another_sign_before_a_slash": _rule(
            f"[^{_NAME_CHARS}{_OPENING_MARKS}{_CURRENCY}{_SPACE_CHARS}-]{_WORD_PART}/"
            f"|[{_CURRENCY}](?![0-9]){_WORD_PART}/"
            f"|[{_NAME_CHARS}-][{_OPENING_MARKS}{_CURRENCY}]{_WORD_PART}/"
        ),
        "another_sign_after_a_slash": _rule(
            f"/{_WORD_PART}(?:[^.{_NAME_CHARS}{_CLOSING_MARKS}{_SPACE_CHARS}-]"
            f"|[.{_CLOSING_MARKS}][_{_NAME_CHARS}-])"
        ),
        # Long parts, letters mixed with digits or random case are no words.
        "slash_in_a_code": _rule(
            f"[{_NAME_CHARS}-]{{31}}/|/[{_NAME_CHARS}-]{{31}}"
            f"|(?:[{_LOWER}]{{1,30}}[A-Z]{{1,30}}){{4}}[{_NAME_CHARS}-]{{0,60}}/"
            f"|/[{_NAME_CHARS}-]{{0,60}}(?:[{_LOWER}]{{1,30}}[A-Z]{{1,30}}){{4}}"
            f"|(?<![{_NAME_CHARS}-])(?=[{_NAME_CHARS}-]{{7}})"
            f"(?:[{_LETTERS}-]{{1,60}}[0-9\\u0660]|[0-9\\u0660]{{1,60}}[{_LETTERS}])[{_NAME_CHARS}-]{{0,60}}/"
            f"|/(?=[{_NAME_CHARS}-]{{7}})(?:[{_LETTERS}-]{{1,60}}[0-9\\u0660]|[0-9\\u0660]{{1,60}}[{_LETTERS}])"
        ),
    },
    "name_web_addresses": {
        "mail_link": _GROUPS["web_addresses"]["mail_link"],
        "host_name_look_alike_dot": _GROUPS["web_addresses"]["host_name_look_alike_dot"],
        "ip_address": _GROUPS["web_addresses"]["ip_address"],
        "localhost": _GROUPS["web_addresses"]["localhost"],
        # A word with dots is a web address only with a known public ending:
        # notes.txt, nas.home and sqlite3.OperationalError have none.
        "no_public_ending": _rule(
            f"{_HOST_START}(?!{_cased('www')}\\.)[_{_NAME_CHARS}-]+(?:\\.[_{_NAME_CHARS}-]+)*?{_BEFORE_ENDING}"
            f"(?:{_NO_ABBREVIATION}\\.|\\.(?![A-Z{_STAND_IN_LETTER}]))(?={_TWO_LETTERS}){_NO_PUBLIC_ENDING}"
            # The product writes this reserved name in its own examples.
            f"(?:(?<!{_HOST_START}example\\.)|(?!test(?![_{_NAME_CHARS}-]))){_LAST_LABEL}(?!@{_NOT_SPACE})"
            f"|{_BEFORE_ENDING}\\.{_TWO_LETTERS}[_{_NAME_CHARS}-]{{0,62}}(?:\\.[_{_NAME_CHARS}-]+){{0,8}}?"
            f"\\.(?!{_TWO_LETTERS}){_LAST_LABEL}(?!@{_NOT_SPACE})"
        ),
        "no_public_ending_after_www": _rule(
            f"{_HOST_START}{_cased('www')}\\.(?:(?={_ALNUM})|(?={_TWO_LETTERS}))(?:[_{_NAME_CHARS}-]+\\.)*?"
            f"{_NO_ENDING}(?:(?<!example\\.)|(?!test(?![_{_NAME_CHARS}-]))){_LAST_LABEL}(?!@{_NOT_SPACE})"
        ),
        # When two more parts follow, a word for a computer also counts between hyphens,
        # with a number and one letter after it. A provider names a line after its four numbers.
        "computer_name": _rule(
            f"(?<![{_NAME_CHARS}-])(?:{_any_of(_COMPUTER_LABELS)})[0-9-]{{0,4}}\\.{_TWO_LETTERS}"
            f"|(?<![{_NAME_CHARS}])(?:{_any_of(_COMPUTER_LABELS)})(?:[0-9\\u0660]{{1,63}}[{_LETTERS}]?)?"
            f"(?:-[_{_NAME_CHARS}-]{{0,62}})?\\.[_{_NAME_CHARS}-]{{1,63}}\\.{_TWO_LETTERS}"
            f"|(?<![{_NAME_CHARS}-])(?:{_any_of(_SERVICE_HOSTS).replace('.', chr(92) + '.')})(?![{_NAME_CHARS}-])"
            f"|[0-9]{{7}}[{_NAME_CHARS}-]{{0,60}}\\.{_TWO_LETTERS}"
            f"|(?<![0-9])[0-9]{{1,3}}(?:[.-][0-9]{{1,3}}){{3}}(?![0-9]){_HOST_PART}\\.{_TWO_LETTERS}"
        ),
        # The name of a program part starts with the ending: com.example.shop.
        "program_name": _rule(
            f"{_HOST_START}(?:com|org|net|io|edu|gov|java|javax|sun)\\.{_TWO_LETTERS}"
        ),
        "another_sign_next_to_a_host": _rule(
            f"[^._@{_NAME_CHARS}{_OPENING_MARKS}{_SPACE_CHARS}-]{_HOST_PART}{_BEFORE_ENDING}\\.{_TWO_LETTERS}"
            f"|[{_NAME_CHARS}][{_OPENING_MARKS}]{{1,3}}{_HOST_PART}{_BEFORE_ENDING}\\.{_TWO_LETTERS}"
            f"|{_HOST_START}[{_NAME_CHARS}.-]{{0,240}}_{_HOST_PART}{_BEFORE_ENDING}\\."
            f"(?={_TWO_LETTERS}){_LAST_LABEL}(?!@{_NOT_SPACE})"
            f"|{_BEFORE_ENDING}\\.{_TWO_LETTERS}{_HOST_PART}(?:[^._@{_NAME_CHARS}{_CLOSING_MARKS}{_SPACE_CHARS}-]"
            f"|{_POSSESSIVE}[{_CLOSING_MARKS}][.{_CLOSING_MARKS}]{{0,3}}[_{_NAME_CHARS}])"
        ),
    },
    "name_addresses": {
        "chat_mention": _GROUPS["addresses"]["chat_mention"],
        # A handle (@bakerywien) and a mail address with a known ending stay.
        "another_at_sign": _rule(
            f"[\\ufe6b\\uff20](?={_NOT_SPACE})|@(?={_NOT_SPACE})(?![_{_NAME_CHARS}])"
            f"|@{_HOST_PART}(?:[^._{_NAME_CHARS}{_CLOSING_MARKS}{_SPACE_CHARS}-]"
            f"|{_POSSESSIVE}[{_CLOSING_MARKS}][.{_CLOSING_MARKS}]{{0,3}}[_{_NAME_CHARS}])"
            f"|[^%+._{_NAME_CHARS}{_OPENING_MARKS}{_SPACE_CHARS}-][%+._{_NAME_CHARS}-]{{0,240}}@(?={_NOT_SPACE})"
            f"|[{_NAME_CHARS}][{_OPENING_MARKS}][%+._{_NAME_CHARS}{_OPENING_MARKS}-]{{0,240}}@(?={_NOT_SPACE})"
        ),
        "mail_without_a_public_ending": _rule(
            f"{_LOCAL_PART}@(?:[_{_NAME_CHARS}-]+(?![_{_NAME_CHARS}-])(?!\\.[{_NAME_CHARS}])"
            f"|[{_NAME_CHARS}.-]{{0,240}}_"
            f"|{_HOST_PART}\\.{_NO_ENDING}(?:(?<!example\\.)|(?!test(?![_{_NAME_CHARS}-]))){_LAST_LABEL})"
        ),
        "handle_of_a_file_or_a_chat": _rule(
            f"(?<![%+_{_NAME_CHARS}-])@{_HOST_PART}(?:[0-9]{{7}}"
            f"|\\.(?:{_any_of(_NO_HANDLE_ENDINGS)})(?![_{_NAME_CHARS}-]))"
        ),
        # Phone numbers start with 0 or +, numbers of a chat or a session do not.
        # Further on, a short group of digits before the number makes it a phone number too.
        "chat_number": _rule(
            f"(?:{_CHAT_WORDS}){_UP_TO_THE_NUMBER}(?<!\\+)(?:[1-9][0-9]{{6}}|[A-Z]{{1,2}}[0-9]{{7}})"
            f"|{_ACCOUNT_WORDS}{_UP_TO_THE_NUMBER}(?<!\\+)[1-9][0-9]{{8}}"
            f"|(?:{_CHAT_WORDS}){_NO_LETTER}{_TO_A_CHAT_ID}"
            f"(?:[1-9][0-9]{{6}}|[A-Z][0-9]{{7}}|{_NO_PHONE_NUMBER})"
            f"|{_ACCOUNT_WORDS}{_TO_A_CHAT_ID}(?:[1-9][0-9]{{8}}|{_NO_PHONE_NUMBER})"
        ),
    },
    "name_secrets": {
        # The keys that the platform masks (agent/redact.py), hidden here as a
        # whole: a masked key still shows its first and last characters.
        "known_key": _rule(
            "(?<![0-9A-Z_a-z-])(?:"
            + "|".join(f"(?:{_prefixes(words)}){signs}" for signs, words in _KNOWN_KEYS.items())
            + ")(?![0-9A-Z_a-z-])"
            "|eyJ[0-9A-Z_a-z-]{10}"
        ),
        # "token=..." and "API key: ...", where the platform masks the value.
        "assigned_secret": _rule(
            f"(?<![^\\n])[ \\t]*(?:export[ \\t]+)?[-.0-9A-Z_a-z]{{0,60}}?{_ASSIGNED_NAMES}"
            f"[-.0-9_]{{0,20}}(?:=|:[ \\t]*(?![\"'])){_NOT_A_LOOKUP}[^&{_SPACE_CHARS}]"
            f"|[0-9A-Za-z]_(?:{_any_of(['key', 'pass', 'pw', 'token', 'secret', 'password'])}"
            f"|{_any_of(['passwd', 'credential', 'auth'])}|{_PASSWORD_LABELS})"
            f"{_SPACE}*={_SPACE}*{_NOT_A_LOOKUP}{_NOT_SPACE}"
            "|(?<![0-9A-Z_a-z])(?:API_?KEY|KEY|TOKEN|SECRET|PASSWORD|PASSWD|PASS|PW|CREDENTIAL|AUTH"
            f"|PASSWORT|PA[ßẞ]WORT|KENNWORT|{_NO_RUSSIAN_WORD_BEFORE}ПАРОЛЬ)"
            f"{_SPACE}*={_SPACE}*{_NOT_A_LOOKUP}{_NOT_SPACE}"
            f"|(?:[Aa]uthorization|AUTHORIZATION):{_SPACE}*{_NOT_MASKED}[^\"'{_SPACE_CHARS}]"
        ),
        # Next to a word for a secret, a card number or a key every other detail
        # may be part of the secret. It can also lie inside the key.
        "secret_word": _rule(
            f"(?<!{_ANY})(?:{_NOT_OPENED}{_ANY}){{0,240}}?(?:{_SECRET_SIGNS}{_ON_TO_AN_OPENED}"
            f"|{_OPENED}{_ANY}{{0,240}}?{_SECRET_SIGNS}|{_KEY_RUN}(?:{_TO_AN_OPENED}{_BOTH_PLACES}"
            f"|{_TO_A_DIGIT}{_TO_AN_OPENED}{_TO_A_CAPITAL}|{_TO_A_CAPITAL}{_TO_AN_OPENED}{_TO_A_DIGIT}))"
        ),
        # A card number may follow the word Nr. or number.
        "payment_card_number": _rule(
            f"{_CARD_WORDS}{_UP_TO_THE_NUMBER}[0-9]{{13}}"
            f"|{_CARD_WORDS}{_any_text(_NUMBER_WORDS[4:])}(?:[1-9][0-9]{{12}}|{_NO_PHONE_NUMBER})"
        ),
    },
})

_NAME_GROUPS = [
    "secrets", "native_ids", "name_commit_ids", "name_numbers", "name_paths", "name_web_addresses",
    "name_addresses", "name_secrets", "exception_text", "model_names", "name_model_names",
]
_TEXT_GROUPS = [
    "secrets", "native_ids", "commit_ids", "host_paths", "web_addresses",
    "addresses", "exception_text", "model_names", "prose_amazon",
]


def _kind(groups, *, characters, join_wrapped_lines, word_stand_ins=False, max_length=None):
    return {
        "groups": groups,
        "characters": characters,
        "join_wrapped_lines": join_wrapped_lines,
        "word_stand_ins": word_stand_ins,
        "max_length": max_length,
        "fixed": False,
    }


_STOP_REASON = _kind(
    ["stop_reason_compatibility"], characters=True, join_wrapped_lines=False,
    word_stand_ins=True,
)
_PROSE = _kind(
    _TEXT_GROUPS, characters=True, join_wrapped_lines=True, word_stand_ins=True
)

# (kind, text, whether the text passes); a refused text expects its kind's sentence.
_CASES = [
    ("title", "Ship the thing", True),
    ("title", "WLAN Passwort: Violet42!", False),
    ("project_name", "E-Mail-Kennwort=Violet42!", False),
    ("stop_reason_decision", "Paßwort: Violet42!", False),
    ("stop_reason_receipt", "ПАРОЛЬ: Violet42!", False),
    ("planner_prose", "Пароль: Violet42!", False),
    ("stored_failure", "WLAN-Passwort: Violet42!", False),
    ("retry_reason", "Passwort vergessen: neue Seite", True),
    ("automation_start", "Страница про пароль", True),
    ("title", "Привет: текст", True),
    ("title", "Menüpasswort: Violet42!", False),
    ("title", "пароль@bakery.at", False),
    ("stop_reason_receipt", "Paſſwort: Violet42!", False),
    ("planner_prose", "суперпароль: текст", True),
    ("title", "Caf\xe9 na\xefve \u65e5\u672c\u8a9e", True),
    ("title", "Ship the thing \U0001f680", True),
    ("title", "Plan the A/B test", True),
    ("title", "Order 12345678 for the shop", True),
    ("title", "Retry https://api.example.com/v1/sync?token=***&page=2", False),
    ("title", "Mirror https://***@git.example.com/repo.git", False),
    ("title", "x" * 240, True),
    ("title", "x" * 241, False),
    ("title", "Follow up on t_0000abcd before Friday", False),
    ("title", "Follow up on t_0000\nabcd before Friday", False),
    ("title", "Move p_0000abcd0000 into the archive", False),
    ("title", "Archive /srv/placeholder", False),
    ("title", "Archive /srv/\nplaceholder", False),
    ("title", "Open ~/notes.txt", False),
    ("title", "Email owner@example.test the plan", True),
    ("title", "Ask @placeholder_owner about the room", True),
    ("title", "Call +15550100 about the room", True),
    ("title", "Fix KeyError: 'name' in the importer", False),
    ("title", "Use Claude Opus for the draft", False),
    ("title", "   ", False),
    ("title", None, False),
    ("project_name", "Shoe Shop", True),
    ("project_name", "Caf\xe9 \U0001f680", True),
    ("project_name", "z" * 160, True),
    ("project_name", "z" * 161, False),
    ("project_name", "Archive /srv/placeholder", False),
    ("project_name", "Project p_0000abcd", False),
    ("project_name", "Use OpenAI for review", False),
    ("stop_reason_decision", "Please connect the placeholder calendar account so I can book the room.", True),
    ("stop_reason_decision", "Please confirm the placeholder plan. " * 30, True),
    ("stop_reason_decision", "Need the deploy key sk-aaaaaaaaaaaaaaaaaaaaaaaa to continue", False),
    ("stop_reason_decision", "Cannot open /srv/placeholder/config.yaml for reading", False),
    ("stop_reason_decision", "Waiting on task_1234abcd before continuing", False),
    ("stop_reason_decision", "", False),
    ("stop_reason_decision", None, False),
    ("stop_reason_decision", "Waiting for the owner to approve t_0000abcd before booking", False),
    ("stop_reason_decision", "Cannot read /srv/placeholder/config.yaml: permission denied", False),
    ("stop_reason_decision", "[Errno 2] No such file or directory: '/srv/placeholder/x'", False),
    ("stop_reason_decision", "Cannot open ~/notes.txt for reading", False),
    ("stop_reason_decision", "Should I publish the draft at commit 0000abcd0000abcd0000abcd0000abcd0000abcd?", False),
    ("stop_reason_decision", "Cannot open file:///srv/placeholder/index.html: the browser is not available", False),
    ("stop_reason_decision", "Should I move this into p_0000abcd first?", False),
    ("stop_reason_decision", "Waiting for _t_0000abcd_ to finish first", False),
    ("stop_reason_decision", "Please check notes\u29f5draft.md", False),
    ("stop_reason_decision", "Cannot open //srv/placeholder/x for reading", False),
    ("stop_reason_decision", "The upload failed (see /srv//placeholder/x)", False),
    ("stop_reason_decision", "Saved the list to srv/placeholder/list.txt, please check it", False),
    ("stop_reason_decision", "Please check config/settings.py", False),
    ("stop_reason_decision", "Cannot read config\\settings.py", False),
    ("stop_reason_decision", "Please check config/application.properties", False),
    ("stop_reason_decision", "Please check config/.sample", False),
    ("stop_reason_decision", "Please check config/archive.7z", False),
    ("stop_reason_decision", "Please check config/my notes.py", False),
    ("stop_reason_decision", "Cannot open A/B: permission denied", False),
    ("stop_reason_decision", "Rebased onto 1234567 first", False),
    ("stop_reason_decision", "Rebased onto abcdefa first", False),
    ("stop_reason_decision", "Please confirm the placeholder plan. " * 14 + "Then open /srv/placeholder/x", False),
    ("stop_reason_decision", "Cannot open A\u20e5B: permission denied", False),
    ("stop_reason_decision", "Cannot open A\u20ebB: permission denied", False),
    ("stop_reason_decision", "Cannot read C:placeholder.txt", False),
    ("stop_reason_decision", "Please confirm 1\ufe0f.", False),
    ("stop_reason_decision", "Should we book it for the fifth or the nineteenth?", True),
    ("stop_reason_decision", "Which file: the first or the second?", True),
    ("stop_reason_decision", "Should we book it for next Monday or next Tuesday?", True),
    ("stop_reason_decision", "Should the placeholder room be booked for two hours?", True),
    ("stop_reason_decision", "Should the placeholder lunch start at noon?", True),
    ("stop_reason_decision", "Should the placeholder dinner start at seven?", True),
    ("stop_reason_decision", "Open ./settings.py first", False),
    ("stop_reason_decision", "The draft is in notes\\placeholder\\drafts", False),
    ("stop_reason_decision", "Saved it as 'notes/list.txt' for you", False),
    ("stop_reason_decision", "Look in \u043a\u043e\u043d\u0444\u0438\u0433/\u0444\u0430\u0439\u043b for it", False),
    ("stop_reason_decision", "See https://example.test/help/owner for the steps", False),
    ("stop_reason_decision", "Saved the placeholder list to ~/placeholder/list.txt, please check it", False),
    ("stop_reason_decision", "The upload failed (see /srv/placeholder/x)", False),
    ("stop_reason_decision", "Should I publish file:///srv/placeholder/draft.html as it is?", False),
    ("stop_reason_decision", "Project p_0000abcd0000abcd0000abcd has no repository configured", False),
    ("stop_reason_decision", "Should we book it for 12/05 or 19/05?", False),
    ("stop_reason_decision", "Book it for 12/05/2026.", False),
    ("stop_reason_decision", "Python 3.11/3.12 both work", False),
    ("stop_reason_decision", "Use v1.2/v1.3", False),
    ("stop_reason_decision", "Plan the A/B test", False),
    ("stop_reason_decision", "Is it yes/no.", False),
    ("stop_reason_decision", "Is it and/or.", False),
    ("stop_reason_decision", "Cannot open A\u2215B: permission denied", False),
    ("stop_reason_decision", "Cannot open A\uff0fB: permission denied", False),
    ("stop_reason_decision", "The draft is in notes\uff3cdrafts", False),
    ("stop_reason_decision", "Cannot open A\u2afdB: permission denied", False),
    ("stop_reason_decision", "The draft is in notes\u27cddrafts", False),
    ("stop_reason_decision", "Cannot open A\u0338B: permission denied", False),
    ("stop_reason_decision", "Project _p_0000abcd_ has no repository", False),
    ("stop_reason_decision", "Rebuilt _0000abcd0000abcd0000abcd0000abcd0000abcd_ first", False),
    ("stop_reason_decision", "Rebased onto 0a1b2c3d first", False),
    ("stop_reason_decision", "Ask owner@example.test first", False),
    ("stop_reason_decision", "Should p_values be reported?", False),
    ("stop_reason_decision", "Waiting on ABCDEFA", False),
    ("stop_reason_decision", "Waiting on _abcdefa_", False),
    ("stop_reason_decision", "Cannot open A\u0335B: permission denied", False),
    ("stop_reason_decision", "Ask about A\u20dd first", False),
    ("stop_reason_decision", "Cannot open A\U0001d167B: permission denied", False),
    ("stop_reason_decision", "Cannot read d:notes first", False),
    ("stop_reason_decision", "Please confirm A\U000e0100.", False),
    ("stop_reason_decision", "Is it yes or no?", True),
    ("stop_reason_decision", "Book it for the fifth of December.", True),
    ("stop_reason_decision", "\u041c\u043e\u0436\u043d\u043e \u043b\u0438 \u043f\u0435\u0440\u0435\u043d\u0435\u0441\u0442\u0438 \u0432\u0441\u0442\u0440\u0435\u0447\u0443 \u2014 \xab\u043f\u043e\u0441\u043b\u0435 \u043e\u0431\u0435\u0434\u0430\xbb?", True),
    ("stop_reason_decision", "Ist der Termin f\xfcr Montag geplant?", True),
    ("stop_reason_decision", "Is 50% of the budget enough?", True),
    ("stop_reason_decision", "Should R&D approve it first?", True),
    ("stop_reason_decision", "Waiting for your feedback on the draft.", True),
    ("stop_reason_decision", "Is the Cafe\u0301 booked for noon?", True),
    ("stop_reason_decision", "Meet at 12:30 in room A.", True),
    ("stop_reason_decision", "Note: the placeholder plan is ready.", True),
    ("stop_reason_decision", "Is option A: yes or no?", True),
    ("stop_reason_decision", "\u0915\u094d\u092f\u093e \u092f\u0939 \u0920\u0940\u0915 \u0939\u0948?", True),
    ("stop_reason_decision", "Raphael needs your answer before this work can continue.", True),
    ("stop_reason_decision", "Work stopped and needs attention.", True),
    ("stop_reason_decision", "Please confirm\nthe placeholder plan.", True),
    ("stop_reason_decision", "Is sk-aaaaaaaaaaaaaaaaaaaaaaaa the right key?", False),
    ("stop_reason_decision", "Please connect the placeholder calendar account.", True),
    ("stop_reason_decision", "Tighten the placeholder section", True),
    ("stop_reason_decision", "Wait for the placeholder date", True),
    ("stop_reason_decision", "Next month", True),
    ("stop_reason_decision", "Later", True),
    ("stop_reason_decision", "Which placeholder venue should we book?", True),
    ("stop_reason_decision", "Which placeholder date?", True),
    ("stop_reason_decision", "Which placeholder menu?", True),
    ("stop_reason_decision", "Which placeholder venue?", True),
    ("stop_reason_decision", "Please connect the placeholder calendar.", True),
    ("stop_reason_decision", "Please connect the placeholder booking account.", True),
    ("stop_reason_decision", "Cannot open /srv/place\nholder for reading", False),
    ("stop_reason_decision", "Cannot open /srv/\nplaceholder for reading", False),
    ("stop_reason_decision", "Rebased onto abc\ndefa first", True),
    ("stop_reason_receipt", "Is sk-aaaaaaaaaaaaaaaaaaaaaaaa the right key?", False),
    ("stop_reason_receipt", "Please connect the placeholder calendar account.", True),
    ("stop_reason_receipt", "Cannot open /srv/place\nholder for reading", False),
    ("stop_reason_receipt", "Cannot open /srv/\nplaceholder for reading", False),
    ("stop_reason_receipt", "Please confirm\nthe placeholder plan.", True),
    ("stop_reason_receipt", "Waiting for _t_0000abcd_ to finish first", False),
    ("stop_reason_receipt", "Rebased onto abcdefa first", False),
    ("stop_reason_receipt", None, False),
    ("planner_prose", "I booked the room for Tuesday at noon.", True),
    ("planner_prose", "The plan has three steps:\nbook the room, invite the team, send the agenda.", True),
    ("planner_prose", "Ist der Termin f\xfcr Montag geplant?", True),
    ("planner_prose", "I sent the plan to owner@example.test this morning.", False),
    ("planner_prose", "I asked @placeholder_owner to confirm the room.", False),
    ("planner_prose", "I posted the plan in chat -1001234567890 for you.", False),
    ("planner_prose", "Call me on +15550100 tomorrow.", False),
    ("planner_prose", "Ping <@U012AB3CD> about the room.", False),
    ("planner_prose", "Claude Opus drafted the plan for you.", False),
    ("planner_prose", "I checked the dates with GPT-5 first.", False),
    ("planner_prose", "Anthropic wrote the first draft.", False),
    ("planner_prose", "I saved the plan to /srv/place\nholder for you.", False),
    ("planner_prose", "Ship it \U0001f680", False),
    ("stored_failure", "The calendar was busy, so the booking did not finish.", True),
    ("stored_failure", "Failed to fetch", False),
    ("stored_failure", "Traceback (most recent call last):", False),
    ("stored_failure", "[Errno 111] Connection refused", False),
    ("stored_failure", "KeyError: 'name'", False),
    ("stored_failure", 'File "main.py", line 3, in main', False),
    ("stored_failure", "at handler (server.js:10:5)", False),
    ("stored_failure", "connect ECONNREFUSED 127.0.0.1:5432", False),
    ("stored_failure", "The worker with pid 4242 stopped.", False),
    ("stored_failure", "NetworkError when attempting to fetch resource.", False),
    ("retry_reason", "Please try the booking again tomorrow.", True),
    ("retry_reason", "Retry after KeyError: 'name'", False),
    ("retry_reason", "Retry with gpt-4o", False),
    ("retry_reason", "Retry task_1234abcd tonight", False),
    ("browser_network_error", "Please try again.", False),
    ("browser_network_error", "Failed to fetch", False),
    ("browser_network_error", None, False),
    ("automation_start", "Start on Monday at nine.", True),
    ("automation_start", "Start when t_0000abcd finishes", False),
    ("automation_start", "Start at 09:00 on 2026/10/20", False),
    ("title", "Open config/settings.py", False),
    ("title", "Open (/srv/placeholder)", False),
    ("title", "Open config\u2215settings.py", False),
    ("title", "Open config\uff0fsettings.py", False),
    ("title", "Open D:notes.txt", False),
    ("title", "Use https://example.test/help", False),
    ("title", "Visit www.example.test today", True),
    ("title", "Read example.test today", True),
    ("title", "Publish revision 0a1b2c3", False),
    ("title", "Publish revision abcdefa", False),
    ("title", "Use Azure for the draft.", False),
    ("title", "Ask OpenRouter for the draft.", False),
    ("title", "OpenAI\u3067\u78ba\u8a8d\u3057\u305f\u3002", False),
    ("title", "\u78ba\u8a8dClaude\u3067", False),
    ("title", "Plan with Together AI", False),
    ("title", "Draft it with gemma-2", False),
    ("title", "Plan the trip together", True),
    ("title", "Update the Google Calendar", True),
    ("title", "Book the fireworks for Friday", True),
    ("title", "Clean the feedback list", True),
    ("title", "Meet at 12:30 in room A", True),
    ("project_name", "Open config/settings.py", False),
    ("project_name", "Archive (/srv/placeholder)", False),
    ("project_name", "Notes config\u2215settings.py", False),
    ("project_name", "https://example.test/help", False),
    ("project_name", "Revision 0a1b2c3", False),
    ("project_name", "Azure rollout", False),
    ("project_name", "OpenRouter trial", False),
    ("project_name", "OpenAI\u3067\u78ba\u8a8d", False),
    ("project_name", "Fireworks for the shop", True),
    ("project_name", "Caf\xe9 \u65e5\u672c\u8a9e", True),
    ("planner_prose", "Use Azure for the draft.", False),
    ("planner_prose", "Ask OpenRouter for the draft.", False),
    ("planner_prose", "OpenAI\u3067\u78ba\u8a8d\u3057\u305f\u3002", False),
    ("planner_prose", "Together AI wrote the first draft.", False),
    ("planner_prose", "See example.test for the steps.", False),
    ("planner_prose", "We will travel together.", True),
    ("stop_reason_decision", "OpenAI\u3067\u78ba\u8a8d\u3057\u305f\u3002", True),
    ("stop_reason_decision", "Use Azure for the draft.", True),
]
# The same text as each of title, project name and planner prose.
_CASES += [
    (kind, text, passes)
    for text, passes in (
        ("Ask ZAI for the draft.", False),
        ("Ask Zhipu for the draft.", False),
        ("Use GMI for the draft.", False),
        ("Use Copilot for the draft.", False),
        ("Use Kimi for the draft.", False),
        ("Use GLM for the draft.", False),
        ("Use Codex for the draft.", False),
        ("Use Nemotron for the draft.", False),
        ("ask glm4 for the draft", False),
        ("Kimis are slow today", False),
        ("\u7528Kimi\u5199\u7a3f\u3002", False),
        ("Codex\u3067\u78ba\u8a8d\u3057\u305f\u3002", False),
        ("Use Bedrock for the draft.", False),
        ("Plan it with Fireworks AI", False),
        ("Use or:auto for the draft.", False),
        ("Use router-2 for the draft.", False),
        ("Book the fireworks", True),
        ("Order a custom cake", True),
        ("Reset the router", True),
        ("Nous avons r\xe9serv\xe9 la salle", True),
        ("Ask \uff20placeholder_owner to confirm.", False),
        ("Ask \ufe6bplaceholder_owner to confirm.", False),
        ("Read example\u3002com today", False),
        ("Read example\uff0ecom today", False),
        ("Read example\uff61com today", False),
        ("Read example\u2024com today", False),
        ("Read example\ufe52com today", False),
        ("We booked the room.\nNext we order food.", True),
        ("We booked the room.\n\nNext we order food.", True),
        ("Ship the thing", True),
        ("Caf\xe9 na\xefve \u65e5\u672c\u8a9e", True),
        ("Bring snacks, e.g. chips", True),
        ("Bring snacks, i.e. chips", True),
        ("Book 3.5 hours", True),
        ("Ship v2.1 of the menu", True),
        ("Done. Next we book the room", True),
        ("\u786e\u8ba4\u4e86\u3002\u660e\u5929\u89c1", True),
        ("\u78ba\u8a8d\u3057\u305f\u3002\u6b21\u3078\u9032\u3080", True),
    )
    for kind in ("title", "project_name", "planner_prose")
]
# Prose still hides bare domains, mail and handles.
_CASES += [
    (kind, text, kind != "planner_prose")
    for text in (
        "Read example.fr today",
        "Read example.at today",
        "Read example.cz today",
        "Read \u043f\u0440\u0438\u043c\u0435\u0440.\u0440\u0444 today",
        "Read \u4f8b\u3048.jp today",
        "Ask **@placeholder_owner** to confirm.",
        "Ask .@placeholder_owner to confirm.",
        "Ask @\xe9quipe to confirm.",
        "Ask @\u0418\u0432\u0430\u043d to confirm.",
        "Ask \u0438\u0432\u0430\u043d@\u043f\u043e\u0447\u0442\u0430.\u0440\u0444 to confirm.",
        "Read example\n.fr today",
    )
    for kind in ("title", "project_name", "planner_prose")
]
# Title and project name only: planner prose refuses every at-sign and emoji.
_CASES += [
    (kind, text, passes)
    for text, passes in (
        ("Preisliste 2026/27", True),
        ("Set up 24/7 phone booking", True),
        ("Write texts for A/B test", True),
        ("Send invoice 2026001 to Anna", True),
        ("Rechnung 20261223", True),
        ("Call Anna: +43 660 1234567", True),
        ("Call 06601234567", True),
        ("Call +43-660-1234567", True),
        ("Mail info+news@my-shop.at", True),
        ("Publish the page on bakery-wien.at", True),
        ("Write to office@bakery.at", True),
        ("Post on Instagram @bakerywien", True),
        ("Paket-Nr. 1234567 suchen", True),
        ("Prüfe Dr.Müller", True),
        ("Sell the gift box on Amazon", True),
        ("Order 1234567890123456789", True),
        ("Call +15550100 about the room", True),
        ("Publish revision abcdefa", False),
        ("Commit cdaadcc", False),
        ("Commit 8545550", False),
        ("Rechnung 8545550", True),
        ("Wien/Berlin.", True),
        ("Help desk 24/7.", True),
        ("Termin:Mai", True),
        ("Tel:0664 1234567", True),
        ("server1:8080", True),
        ("Open file:notes", True),
        ("Review Claude Design", True),
        ("Meet at 12:30", True),
        ("Use 1234567xyz", True),
        ("Fix password: placeholder", False),
        ("See task_123456", False),
        ("See t_0000\nabcd", False),
        ("Revision 123456a", False),
        ("Revision ABCDEF1", False),
        ("Revision 0a1b\n2c3", False),
        ("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", False),
        ("11111111111111111111", False),
        ("Visit https://bakery.at", False),
        ("mailto:office@bakery.at", False),
        ("bakery.at/menu", False),
        ("bakery.at:443", False),
        ("bakery.at?item=1", False),
        ("bakery.at#menu", False),
        ("user:pass@bakery.at", False),
        ("localhost", False),
        ("worker:8080", True),
        ("123:8080", True),
        ("user@dev-server", False),
        ("bakery.internal", False),
        ("staff.local", False),
        ("Use Amazon Web Services", False),
        ("Use Amazon2", False),
        ("192.0.2.1", False),
        ("2001:db8::1", True),
        ("[::1]", True),
        ("2001:db8:0:1:2:3:4:5", True),
        ("Open /tmp", False),
        ("Open (/tmp)", False),
        ("Open ~/notes", False),
        ("Open C:notes", False),
        ("Open src/lib/main", False),
        ("Open src\\main", False),
        ("Open src∕main", False),
        ("Open src/main.py", False),
        ("Open ./main", False),
        ("Send to -1234567", False),
        ("Ping <@U012AB3CD>", False),
        ("Fix KeyError: 'name'", False),
        ("Ask AWS", False),
        ("Use bedrock", False),
        ("Use amazon-bedrock", False),
        ("Use AmazonBedrock", True),
        ("Use amazon.nova", False),
        ("Use Amazon Titan", False),
        ("Use Amazon/preview", False),
        ("Use GPT-5", False),
        ("Call @bakerywien about p_0000abcd", False),
        ("Use eyJplaceholder.placeholder", False),
        ("Meet @ 5pm", True),
        ("Ship the thing \U0001F680", True),
    )
    for kind in ("title", "project_name")
]
# The bounds count code points; longer text is refused, never cut.
_CASES += [
    (kind, char * length, length <= bound)
    for kind, bound in (("title", 240), ("project_name", 160))
    for char in ("x", "\U0001F680")
    for length in (bound, bound + 1)
]

OWNER_TEXT_POLICY: dict[str, Any] = {
    "engines": {
        "flags": (
            "Every pattern's flags are \"u\": JavaScript compiles it with "
            "new RegExp(pattern, \"u\"); Python compiles it with re.compile(pattern) "
            "and no flag."
        ),
    },
    "rules": {
        # A kind that checks characters lets through only letters, marks and
        # digits of any script, spaces and plain punctuation, so a slash, a
        # backslash, every look-alike of either and every other symbol (emoji
        # among them) makes the text fall back. Accents are composed into
        # their letters first; a mark that remains is refused when it encloses
        # what precedes it, when its Unicode name says COMBINING (every
        # overlay) or VARIATION SELECTOR, or when it has no name.
        "characters": {
            "normalization": "NFC",
            "allowed_categories": ["Ll", "Lm", "Lo", "Lt", "Lu", "Nd", "Nl", "No", "Zl", "Zp", "Zs"],
            "allowed_characters": (
                ".,;:!?'\"()-%&\u00ab\u00bb\u2013\u2014\u2018\u2019\u201c\u201d\u2026"
                "\u3001\u3002\uff01\uff08\uff09\uff0c\uff1a\uff1b\uff1f"
                "\t\n\u000b\f\r\u001c\u001d\u001e\u001f\u0085"
            ),
            "mark_categories": ["Mc", "Mn"],
            "refused_mark_names": ["COMBINING", "VARIATION SELECTOR"],
        },
        "line_break": "\\r\\n|[\\n\\r\\u000b\\u000c\\u0085\\u2028\\u2029]",
        # A break right after a dot or look-alike dot is not closed up, so a
        # sentence end before a line break does not read as a host name.
        "wrapped_line_break": (
            "(?<![.\\u2024\\u3002\\ufe12\\ufe52\\uff0e\\uff61])"
            "[ \\t\\u00ad]*(?:\\r\\n|[\\n\\r\\u000b\\u000c\\u0085\\u2028\\u2029])[ \\t\\u00ad]*"
        ),
        # The product name Claude Design, which the owner connects themselves
        # (owner decisions of 2026-10-26), reads where the text as given holds
        # it: a match of "pattern" with no letter or digit in the code point
        # right before it or right after it. A code point of one of
        # "letter_or_digit_categories" counts as one: a letter or number of
        # any script, a mark, which belongs to the letter before it, and an
        # unassigned, private-use or surrogate code point, which may be a
        # letter where the owner reads it.
        "claude_design": {
            "pattern": _cased("claude design"),
            "flags": "u",
            "letter_or_digit_categories": [
                "Cn", "Co", "Cs", "Ll", "Lm", "Lo", "Lt", "Lu", "Mc", "Me", "Mn",
                "Nd", "Nl", "No",
            ],
        },
        # A kind's "max_length" counts the code points of the text as given,
        # before any change: len(text) in Python, [...text].length in
        # JavaScript. Longer text is refused, never cut.
        "max_length": "code points of the input",
        # Before the patterns of a kind with "word_stand_ins" run, each
        # character outside ASCII and outside "kept" is replaced: one of the
        # "digit_categories" by "digit", one of the "letter_categories" by
        # "letter"; every other character stays. Only the check uses this form.
        "word_stand_ins": {
            "kept": "\u0130\u0131\u017f\u212a" + _PASSWORD_LETTERS,
            "digit": "\u0660",
            "digit_categories": ["Nd"],
            "letter": "\u00aa",
            "letter_categories": ["Ll", "Lm", "Lo", "Lt", "Lu", "Nl", "No"],
        },
        "groups": _GROUPS,
        "kinds": {
            "title": _kind(
                _NAME_GROUPS, characters=False, join_wrapped_lines=True,
                word_stand_ins=True, max_length=240,
            ),
            "project_name": _kind(
                _NAME_GROUPS, characters=False, join_wrapped_lines=True,
                word_stand_ins=True, max_length=160,
            ),
            "stop_reason_decision": _STOP_REASON,
            "stop_reason_receipt": _STOP_REASON,
            "planner_prose": _PROSE,
            "stored_failure": _PROSE,
            "retry_reason": _PROSE,
            "browser_network_error": {**_PROSE, "fixed": True},
            "automation_start": _PROSE,
        },
        "model_and_provider_names": {
            "names": _NAMES,
            "compound_names": _COMPOUND_NAMES,
            "everyday_words": _EVERYDAY_WORDS,
            "how": (
                "Titles and project names allow Amazon alone. Otherwise a name "
                "or compound name is refused in any letter case, bare, with "
                "version digits attached and with a plural ending; any character "
                "other than an ASCII letter or digit is a boundary. An everyday "
                "word stays readable in its ordinary lowercase use; it is refused "
                "capitalized after a word or next to another script, with a "
                "version, or before a colon or slash, and inside a compound name. "
                "The product name Claude Design reads in any letter case where "
                "the text as given holds it as \"claude_design\" says. Those "
                "occurrences are found once, before any line-break form is made; "
                "in every form, a match of a \"model_names\" rule that starts "
                "where one of them starts and ends within it is passed over, and "
                "an occurrence starts in a form where the same form of the text "
                "before it ends. So a line break between the two words, with or "
                "without a space, keeps Claude hidden, and one after Design does "
                "not."
            ),
        },
    },
    "sentences": _SENTENCES,
    "cases": [
        {"kind": kind, "text": text, "expected": text if passes else _SENTENCES[kind]}
        for kind, text, passes in _CASES
    ],
}

_RULES = OWNER_TEXT_POLICY["rules"]
_CHARACTERS = _RULES["characters"]
_ALLOWED_CATEGORIES = frozenset(_CHARACTERS["allowed_categories"])
_ALLOWED_CHARACTERS = frozenset(_CHARACTERS["allowed_characters"])
_MARK_CATEGORIES = frozenset(_CHARACTERS["mark_categories"])
_REFUSED_MARK_NAMES = tuple(_CHARACTERS["refused_mark_names"])
_STAND_INS = _RULES["word_stand_ins"]
_LINE_BREAK = re.compile(_RULES["line_break"])
_WRAPPED_LINE_BREAK = re.compile(_RULES["wrapped_line_break"])


def _compile(rule: dict[str, str]) -> re.Pattern[str]:
    if rule["flags"] != "u":
        raise ValueError(f"unsupported owner-text pattern flags: {rule['flags']!r}")
    return re.compile(rule["pattern"])


_KINDS = {
    kind: (
        spec,
        tuple(
            (_compile(rule), group == "model_names")
            for group in spec["groups"]
            for rule in _RULES["groups"][group].values()
        ),
    )
    for kind, spec in _RULES["kinds"].items()
}
_CLAUDE_DESIGN = _compile(_RULES["claude_design"])
_LETTER_OR_DIGIT = frozenset(_RULES["claude_design"]["letter_or_digit_categories"])


def owner_text_policy_json() -> str:
    """Return :data:`OWNER_TEXT_POLICY` as canonical JSON text: keys sorted,
    no spaces between items, characters written as themselves."""
    return json.dumps(
        OWNER_TEXT_POLICY, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )


def _plain_characters(text: str) -> bool:
    """Whether every character of ``text`` is one the policy lets through."""
    for char in unicodedata.normalize(_CHARACTERS["normalization"], text):
        category = unicodedata.category(char)
        if category in _ALLOWED_CATEGORIES or char in _ALLOWED_CHARACTERS:
            continue
        name = unicodedata.name(char, "")
        if (
            category in _MARK_CATEGORIES
            and name
            and not any(word in name for word in _REFUSED_MARK_NAMES)
        ):
            continue
        return False
    return True


def _with_word_stand_ins(text: str) -> str:
    """``text`` with the policy's word stand-ins in place."""
    return "".join(
        char
        if char.isascii() or char in _STAND_INS["kept"]
        else _STAND_INS["digit"]
        if unicodedata.category(char) in _STAND_INS["digit_categories"]
        else _STAND_INS["letter"]
        if unicodedata.category(char) in _STAND_INS["letter_categories"]
        else char
        for char in text
    )


def _claude_designs(text: str) -> list[tuple[int, int]]:
    """Where ``text`` holds the product name Claude Design that reads."""
    return [
        match.span()
        for match in _CLAUDE_DESIGN.finditer(text)
        if not any(
            unicodedata.category(char) in _LETTER_OR_DIGIT
            for char in text[max(match.start() - 1, 0) : match.start()]
            + text[match.end() : match.end() + 1]
        )
    ]


claude_designs = _claude_designs


def _line_break_form(
    text: str,
    line_break: re.Pattern[str],
    joint: str,
    names: list[tuple[int, int]],
) -> tuple[str, dict[int, int]]:
    """``text`` with each ``line_break`` replaced by ``joint``, and where the
    spans ``names`` start and end in it. A line break never touches one of
    them, so each only moves by what the line breaks before it change."""
    breaks = [
        (match.start(), len(joint) - len(match.group()))
        for match in line_break.finditer(text)
    ]
    moved, shift, index = {}, 0, 0
    for start, end in names:
        while index < len(breaks) and breaks[index][0] < start:
            shift += breaks[index][1]
            index += 1
        moved[start + shift] = end + shift
    return line_break.sub(joint, text), moved


def _matches(pattern: re.Pattern[str], form: str, passed: dict[int, int]) -> bool:
    """Whether ``pattern`` matches ``form`` other than within a span of
    ``passed``, which maps each start to its end, from that start."""
    match = pattern.search(form)
    while match and match.end() <= passed.get(match.start(), -1):
        match = pattern.search(form, match.start() + 1)
    return match is not None


def check_owner_text(text: Any, kind: str, *, rules_of: str | None = None) -> str:
    """Return ``text`` when the policy lets the owner see it as ``kind``.

    Otherwise return the kind's fixed sentence, whole: for text that is not a
    string or is blank, for every text of a ``fixed`` kind, and for text longer
    than the kind allows, holding a character the kind refuses or matching a
    rule in one of the kind's groups. A kind that joins wrapped lines checks the
    text as given, then with each line break closed up and again with each
    shown as a space, so a path or id split across lines is still caught. The
    occurrences of Claude Design that read are found once, in the text as
    given, and the model-name rules pass over exactly those in every form, so
    no form makes a line break pass for their one space or takes one of them
    away by joining the next line to Design. The length bound counts code
    points of ``text`` as given. ``rules_of`` names another kind whose rules are
    used instead. An unknown ``kind`` raises :class:`KeyError`.
    """
    if (
        type(text) is str
        and len(text) <= _REMEMBERED_LENGTH
        and type(kind) is str
        and (rules_of is None or type(rules_of) is str)
    ):
        return _remembered(text, kind, rules_of)
    return _check(text, kind, rules_of)


def _check(text: Any, kind: str, rules_of: str | None) -> str:
    spec, patterns = _KINDS[kind]
    if rules_of:
        patterns = _KINDS[rules_of][1]
    sentence = _SENTENCES[kind]
    if spec["fixed"] or not isinstance(text, str) or not text.strip():
        return sentence
    limit = spec["max_length"]
    if limit is not None and len(text) > limit:
        return sentence
    names = _claude_designs(text)
    forms = [(text, dict(names))]
    if spec["join_wrapped_lines"]:
        forms += [
            _line_break_form(text, _WRAPPED_LINE_BREAK, "", names),
            _line_break_form(text, _LINE_BREAK, " ", names),
        ]
    for form, passed in forms:
        if spec["characters"] and not _plain_characters(form):
            return sentence
        if spec["word_stand_ins"]:
            form = _with_word_stand_ins(form)
        if any(
            _matches(pattern, form, passed if model_names else {})
            for pattern, model_names in patterns
        ):
            return sentence
    return text


# A Project page asks for the same few hundred names at each read, several times each, and all rules on one
# name take 2 ms (measured 2026-12-25: 606 checks of 176 names). The answer depends only on the arguments and
# on tables built at import, never on the secret mask or config. A name has at most 240 characters; longer
# texts are not kept, so little is stored. Only exact str arguments reach the cache (no unhashable or
# look-alike value), and an exception is not remembered.
_REMEMBERED_LENGTH = 300
_remembered = lru_cache(maxsize=4096)(_check)
