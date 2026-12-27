"""The owner's current finished work, for the authorized Project snapshot.

A client that names ``owner_results_v1`` gets each finished task's own words,
its open printing questions and its limits. The words come from a worker, so
nothing in them is trusted: what the owner must not see is left out, and a
fixed sentence says so. No sentence here says that a work is safe to use.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import stat
import unicodedata
from bisect import bisect_left
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

from agent import redact
from hermes_cli import kanban_db, owner_named_inputs as inputs
from hermes_cli.kanban_work_items import work_item_keys
from hermes_cli.owner_project_summary import PLANNING_ROLE
from hermes_cli.owner_text import OWNER_TEXT_POLICY, check_owner_text
from hermes_cli.owner_workspace import (
    REVIEW_REQUIREMENT_REFUSED_ASSIGNEES,
    OwnerWorkspaceError,
    _listed_board_path,
    _open_read_only_sqlite,
    _owner_project_attachment_projection,
    _owner_timestamp,
    _OWNER_PROJECT_MAX_ATTACHMENTS,
    owner_title,
)
from tools.ansi_strip import sanitize_display_text, strip_default_ignorables
from tools.threat_patterns import INVISIBLE_CHARS

RESULT_FILES_CAPABILITY = "result_files_v1"
OWNER_RESULTS_CAPABILITY = "owner_results_v1"

NO_NOTE = "No note was saved with this finished work."
UNCONFIRMED_NOTE = "A note exists, but it could not be confirmed as the current one, so it is not shown."
CLOSING_NOTE = (
    "Other words were saved later, when this work was closed. "
    "It could not be confirmed whether they replace the text or only add to it."
)
HIDDEN_NOTE = (
    "The note is not shown in full, because part of it could not be shown safely. "
    "Ask Raphael to say it again in plain words."
)
LONG_NOTE = "The note is longer than what fits here, so it is not shown in full."
NO_CHECKS = (
    "No questions to check before printing were saved with this work. That does not mean it is ready to print."
)
PARTIAL_CHECKS = "Some questions to check before printing are not shown here. Ask Raphael about them."
NO_LIMITS = "No limits were saved with this work. There may be limits that nobody wrote down."
PARTIAL_LIMITS = "Some limits of this work are not shown here. Ask Raphael about them."
UNREADABLE_DETAILS = "The questions and limits saved with this work could not be read, so they are not shown."
# On every work: a completion has no field for a test, only what the worker
# says about one.
NO_TEST = "No complete test of this work is on record. Look at it yourself before you use it."

_MAX_RESULTS = 50
_MAX_BYTES = 500_000
# A longer text is not checked, so it is not shown.
_MAX_SOURCE_CHARACTERS = 60_000
_MAX_NOTE_CHARACTERS = 20_000
_MAX_METADATA_CHARACTERS = 200_000
_MAX_ENTRIES = 20
_MAX_ENTRY_CHARACTERS = 1_000
# The saved open questions and the saved limits.
_LISTS = ("owner_to_check_before_printing", "limits")
# A text above the source limit can still name a password. Do not scan it.
_UNREAD = "Password"

_FINISHED_TASKS = (
    "SELECT id, title, assignee, completed_at FROM tasks "
    "WHERE project_id = ? AND task_kind = 'work' AND status = 'done' AND assignee IS NOT ?"
)
# The cards that a returned review opened to track the rework.
_REVIEW_FOLLOWUPS = (
    "SELECT CASE WHEN json_valid(e.payload) THEN json_extract(e.payload, '$.followup_task_id') END "
    "FROM task_events e JOIN task_runs r ON r.id = e.run_id "
    "WHERE e.kind = 'review_followup_recorded' AND r.outcome = 'changes_requested'"
)
_RUNS = (
    "SELECT id, profile, outcome, ended_at FROM task_runs "
    "WHERE task_id = ? AND outcome IN ('completed', 'review_requested', 'changes_requested') ORDER BY id DESC"
)
# Read for the served works only: nothing bounds what a worker stores.
_RUN_TEXTS = "SELECT CAST(summary AS TEXT) AS summary, metadata FROM task_runs WHERE id = ? AND task_id = ?"
# What happened to a card, newest first. ``phase`` is the column in which a
# step leaves the card; a step that names none gives it back to a worker. A
# corrected title is stored as an edit that names no text, and changes none.
# ``words`` is a shortened event: it only proves that a text was saved. A card
# that the kernel itself pauses until its model route is approved stays, for
# whoever finishes or approves it, in the column where it was.
_STEP_QUERY = (
    "SELECT {extra}kind, run_id, created_at, json_extract(data, '$.result_len') AS length, "
    "json_extract(data, '$.summary') AS words, json_extract(data, '$.fields') AS fields, "
    "json_extract(data, '$.expected_status') AS origin, "
    "CASE WHEN kind IN ('completed', 'edited') THEN 'done' WHEN kind = 'review_requested' THEN 'review' "
    "WHEN kind IN ('blocked', 'gave_up') THEN 'blocked' WHEN kind IN ('changes_requested', 'review_reopened', "
    "'promoted_manual', 'specified', 'decomposed') THEN 'ready' "
    "WHEN json_extract(data, '$.action') = 'postpone' THEN 'scheduled' "
    "ELSE coalesce(json_extract(data, '$.to_status'), json_extract(data, '$.resume_status'), "
    "json_extract(data, '$.source_status'), json_extract(data, '$.status'), 'ready') END AS phase "
    "FROM (SELECT *, CASE WHEN json_valid(payload) THEN payload END AS data FROM task_events WHERE task_id {predicate}) "
    "WHERE json_extract(data, '$.reapproval_required') IS NULL AND (kind IN ('created', 'claimed', 'review_requested', 'changes_requested', 'review_reopened', 'promoted', "
    "'promoted_manual', 'blocked', 'gave_up', 'unblocked', 'specified', 'decomposed', 'status', "
    "'descendant_invalidated', 'owner_move', 'owner_project_plan_change', 'completed') "
    "OR kind = 'edited' AND json_extract(data, '$.result_len') IS NOT NULL) ORDER BY id DESC"
)
_STEPS = _STEP_QUERY.format(extra="", predicate="= ?")
_FILE_STEPS = _STEP_QUERY.format(
    extra="task_id, id, data IS NOT NULL AS valid, ", predicate="IN (SELECT value FROM json_each(?))")
# Columns in which finished work can wait. In every other one a worker has the card.
_WAITING = ("done", "review", "blocked", "scheduled", "triage")
# A text is on record, but nothing tells whether it is the current one.
_UNKNOWN = {"kind": "unknown", "run_id": None, "length": None, "words": UNCONFIRMED_NOTE, "fields": None}
# The length of a result whose own step the clean-up of old events took.
_UNRECORDED = -1

# The end of a sentence. A line that goes on in the next one is none.
_SENTENCE_END = re.compile(r"(?<=[.!?:;])(?<!\s\w\.)\s+|(?<!\s)\s+[–—]\s+|\n(?![a-zäöüß])")
# The same for the check of secrets, where "!" and "?" can be the last sign of a value: "Sommer2026! ist das Passwort".
_SECRET_SENTENCE_END = re.compile(
    r"(?<=[.:;])(?<!\s\w\.)\s+|(?<=[!?])\s+(?![a-zäöüß(\[])|(?<!\s)\s+[–—]\s+|\n(?![a-zäöüß])"
)

# What a person calls a credential, and the words in the place of its value
# that are none: "the password is missing", "mit dem Passwort anmelden".
_CREDENTIAL = (
    r"(?:pass(?:wor[dt]|phrase|code)s?\b|kennwort\b|code[- ]?wor[dt]\b|zugangs(?:code|daten)\b|geheimzahl\b"
    r"|\bpin(?:[- ]?(?:code|nummer))?\b|(?:tür|\btor|alarm|safe|tresor)[- ]?code\b"
    r"|\b(?:door|gate|entry|access)[- ]code\b"
    r"|\bcode\s+(?:für|for|zum|zur|of|to)\s+(?:(?:das|die|den|der|the|our|your)\s+)?"
    r"(?:\w*(?:tür|tor|safe|tresor)|door|gate|alarm\w*)\b"
    r"|(?:wlan|wi-?fi|netzwerk|network|sicherheits|security)[- ]?(?:schlüssel|key)\b|\blog-?in\b"
    r"|\bschlüssel\s+(?:für|fürs|zum|vom)\s+(?:(?:das|unser)\s+)?(?:wlan|wi-?fi)\b"
    r"|\bpwd?\b|\bpassw\b\.?|\bwpa[23]?\b)"
)
# Other names of a password, a code or a key, also for more than one of them. The check reads each of them as
# "password" or "passcode", so that its rules stay as fast as they are. Only its capitals tell a TAN from the colour "tan".
_OTHER_NAMES = re.compile(
    r"(?i)(?:(?:pass|kenn)wörtern?|paßw(?:ort|örtern?)|(?:tür|alarm|safe|tresor|zugangs)[- ]?codes)\b"
    r"|\b(?=[^\W\d_]{3})(?:(?:zugriffs|zutritts|eingangs|sicherheits|geheim|freischalt|aktivierungs|entsperr"
    r"|bestätigungs|verifizierungs|anmelde|einmal|wiederherstellungs|kassen|garagen|haus|schloss|lizenz|schließfach"
    r"|lager|karten|geräte|kopplungs|personal|master)[- ]?codes?|(?:tor[- ]?|(?:door|gate|entry|access)[- ])codes"
    r"|(?:security|verification|confirmation|activation|unlock|recovery|backup|one-time|login|garage|lock)[- ]codes?"
    r"|(?:zugangs|zugriffs|geheim|freischalt|aktivierungs|wiederherstellungs|lizenz|produkt|api)[- ]?schlüssel"
    r"|(?:api|access|private|secret|licen[cs]e|product|activation|recovery)[- ]keys?|(?:client|api|app)[- ]secret"
    r"|(?:zugriffs|zugangs|api[- ]|access[- ])?token|access[- ]tokens|(?:anmelde|login)[- ]?daten|credentials"
    r"|losungswort|(?:geheim|sicherheits|prüf|kartenprüf)nummer|(?-i:PINs|PUK|TAN|OTP|CVV|CVC))\b"
)
_LISTED = (
    r"not?|none|never|now|still|already|only|the|an?|your|our|my|in|on|at|for|from|to|of|by|and|or|if|that|which|when"
    r"|is|are|was|has|you|we|it|here|there|below|above|once|twice|again|first|page|field|form|box|prompt|hint|please|see|ask"
    r"|missing|unknown|known|secret|correct|wrong|right|empty|hidden|safe|private|optional|new|old|gone|lost|valid|invalid"
    r"|strong|weak|easy|simple|long|short|open|set|different|important|ready|necessary|available|mandatory|forgotten"
    r"|written|given|chosen|sent|shorter|longer|stronger|better|case-sensitive"
    r"|nicht|nie|noch|nur|schon|jetzt|bitte|siehe|frag|der|die|das|dem|den|ein|eine|kein|keine|dein|deine|mir|dir|ihr|uns|euch"
    r"|im|am|an|auf|aus|bei|für|von|vom|zum|zur|und|oder|wenn|wie|hier|dort|weg|seite|feld|abfrage|pflicht"
    r"|falsch|richtig|korrekt|neu|alt|geheim|sicher|leer|offen|lang|kurz|einfach|stark|schwach|gleich|unbekannt|bekannt"
    r"|fehlt|steht|liegt|gilt|geht|kommt|kommst|öffnet|wird|will"
)
_NO_VALUE = (
    rf"(?:{_LISTED}"
    # A form of a verb, but not "schmetterling", "abendbrot" or "erdbeeren", which only end like one.
    r"|(?-i:(?![a-zäöüß]*(?:brot|kunft|beeren|blumen|kuchen|garten|nicht|saft|geist|gespenst|seed|weed|bed|honig|könig"
    r"|nachbar)\b)(?:[a-zäöüß]+(?:ed|iert|bar|lich|ig)|(?:un)?(?:ge|ver|be|ent|er|hinter|an|auf|ein|aus|ab|vor|zu)"
    r"[a-zäöüß]+(?:t|en))|(?:pend|wait|work|fail|expir|chang|com|follow|load|runn|be|remain|exist|match|rotat|block"
    r"|confus|ask|us|need|go|show|hash|handl|shar|cach)ing|länger|kürzer|stärker|sicherer|besser|anders|bereit"
    r"|öffnen|starten|schützen|sichern|ändern))(?![\w-])"
)
_UNIT = (
    r"(?:uhr|h|am|pm|min\w*|sek\w*|sec\w*|cm|mm|m|ml|l|g|gramm|dag|kg|kb|mb|gb|px|pt|bytes?|zeichen|characters?|eur|euro|€|%"
    r"|x|mal|times|stück|kuchen|cakes|personen|people|pages|seiten|words|wörter|exemplare\w*|copies)\b"
)
_THINGS = (
    r"(?:lines?|rows?|tests?|tokens?|files?|times|errors?|entries|items|orders|users|guests|requests|changes|commits|cases"
    r"|zeilen|dateien|fehler|einträge|bestellungen|nutzer|gäste|aufrufe|treffer|flyers?|digits|ziffern)\b"
)
_CREDENTIAL_WORD = re.compile(rf"(?i){_CREDENTIAL}")
# The value of a credential in the same sentence: letters and digits in one
# word, or a number that is no date, price, year or amount. The quotes before it
# are never given back: each one that is would search the rest of the word again.
_NUMBER = (
    rf"(?<!\bin\s)(?<!\bim\s)(?<!\bseit\s)(?<!\bsince\s)(?<!\bab\s)(?<!\bvon\s)(?<!\bfrom\s)(?<!\bbis\s)"
    rf"(?<!\buntil\s)(?<!\bby\s)(?<!\bof\s)(?<!\bjahr\s)(?<!\byear\s)(?<!\bwurde\s)"
    rf"\d{{4,}}\b(?![.,:/-]\d)(?!\s*{_UNIT})"
)
_CREDENTIAL_VALUE = re.compile(
    rf"(?ix) (?<!\S)[\"'„“‚(]*+(?: (?!\d[\d.,:/×x-]*{_UNIT}) (?!wpa\d\b) (?=\S*\d)(?=\S*[^\W\d_])\S{{4,}} | {_NUMBER} )"
)
_CODE_VALUE = re.compile(
    rf"(?ix) (?<!\S)[\"'„“‚(*_`\[]*+ (?:(?<=\bto\s)|(?<=\bauf\s)|(?<=\bis\s)|(?<=\bist\s)|(?<=\bmit\s)|(?<=\bwith\s)"
    rf"|(?<=\bcode\s)|(?!(?:19|20)\d\d\b)) (?: {_NUMBER} (?!\s*{_THINGS})"
    # Capitals and digits in groups or well mixed: "A7B9-C3D4". The name of a standard is none.
    rf" | (?-i:(?!(?:ISO|RFC|CVE|SHA|HTTPS?|UTF|BASE|CRC|AES|RSA|WIN|ARM)[-\d])(?=[A-Z-]{{0,20}}\d)(?=[\d-]{{0,20}}[A-Z])"
    rf"(?:[A-Z0-9]{{3,8}}(?:-[A-Z0-9]{{3,8}})+|(?=(?:[A-Z]*\d){{2}})(?=(?:\d*[A-Z]){{2}})[A-Z0-9]{{6,12}}))(?![\w-]) )"
)
# Behind a label over several lines, and in a sentence as a word alone.
_SECRETS = [re.compile(rule["pattern"]) for rule in OWNER_TEXT_POLICY["rules"]["groups"]["secrets"].values()]
_CREDENTIAL_ASSIGNMENT = re.compile(
    rf"(?i){_CREDENTIAL}\s*(?:[:=]\s*(?!{_NO_VALUE})\S|(?:is|ist|lautet)\s+(?=\S*\d)\S)"
)
_SPOKEN_SECRETS = [
    re.compile(rf"(?ix) {pattern}")
    for pattern in (
        rf"{_CREDENTIAL}(?:[^\S\n]+(?!page\b|seite\b)[\w()-]+){{1,4}}\s*[:=]\s*(?!{_NO_VALUE})[\"'„“‚]*+"
        rf"(?:(?=\S*\d)\S{{3,}}|[\w-]{{3,}}[\"'“”’]*\s*(?:[.,;!\n]|$))",
        rf"(?!log-?in\b){_CREDENTIAL}(?!\s+(?:page|field|seite|feld)\b)(?:\s+[\w-]+){{0,6}}?\s+"
        rf"(?:(?:is|was|ist|war)\s+(?:(?:now|jetzt|nun)\s+)?(?!{_NO_VALUE})|(?:lautet|heißt)\s+(?!nicht\b|wie\b))"
        rf"[\"'„“‚]*+[^\W\d_][\w-]{{2,}}[\"'“”’]*\s*(?:[.,;!)]|$|(?:and|und)\b)",
        rf"\b(?:set|chang\w+|reset)\s+(?:[\w-]+\s+){{0,2}}?{_CREDENTIAL}\s+to\s+[\"'„“‚]*+(?!{_NO_VALUE})"
        rf"[\w-]{{3,}}[\"'“”’]*\s*(?:[.,;!)]|$)",
        rf"{_CREDENTIAL}\s+(?:\w+\s+){{0,3}}?auf\s+[\"'„“‚]*+(?!wunsch|anfrage)[\w-]{{3,}}[\"'“”’]*\s+"
        rf"(?:geändert|gesetzt|gestellt)\b",
        rf"\b(?:with|use|using|enter|type|mit|nutze|verwende|nimm)\s+(?:[\w-]+\s+){{0,2}}?[\w-]*?{_CREDENTIAL}\s+"
        rf"[\"'„“‚]*+(?!{_NO_VALUE})[^\W\d_][\w-]{{3,}}",
        rf"{_CREDENTIAL}[^.!?\n\"'„“‚]{{0,40}}[\"'„“‚][\w-]{{3,}}[\"'“”’‘]",
    )
]
# These rules can also match without a credential word.
_GIVES = r"(?:(?:is|ist|lautet|are|sind|lauten)(?:\s+(?:now|jetzt|nun))?|wurde\s+auf|(?:changed|set)\s+to)\b"
# Reuse both halves when a label and its value stand in different parts.
_ACCESS_LABEL = r"\b(?:keys?|pass|(?:schlüssel|w-?lan|wi-?fi|zugang)\b(?:[^\S\n]*+[\w-]{1,30})?)\s*+[:=]"
_ACCESS_VALUE = r"[\"'„“‚]*+(?:\d{8,}|(?=\S{0,200}\d)(?=\S{0,200}[^\W\d_])\S{4,})"
_ACCESS_END = re.compile(rf"(?ix){_ACCESS_LABEL}\Z")
_ACCESS_START = re.compile(rf"(?ix){_ACCESS_VALUE}")
_SPOKEN_CODES = [
    re.compile(rf"(?ix) {pattern}")
    for pattern in (
        # A code of digits that is no picture and no voucher.
        rf"(?<!\w)(?<!\bqr[-\s])(?<!rabatt[-\s])(?<!gutschein[-\s])(?<!discount[-\s])(?<!voucher[-\s])"
        # Up to five words can say where it belongs: "the code at the back door is".
        rf"(?:(?:zahlen)?codes?|alarmanlage)\b"
        rf"(?:(?:[^\S\n]{{1,8}}+[\w-]{{1,30}}+){{1,5}}?(?=[^\S\n]{{0,8}}+[:=]|[^\S\n]{{1,8}}+{_GIVES}))?"
        rf"[\s-]*(?:{_GIVES}\s*)?(?:[:=]\s*)?[\"'„“‚]*+\d(?:[^\S\n]?\d){{3,}}\b(?!\s*(?:{_UNIT}|{_THINGS}))",
        # The code before its name.
        r"\b\d{4,}+[\"'“”’]*+[^\S\n]{1,8}+(?:(?:is|ist)\s(?:der|the|your|our|dein|unser)|als|as(?:\sthe)?)\scode\b",
        # A key or an access that is given like a password, or as the digits of a Wi-Fi password. This rule
        # can start again and again inside one long word, so it looks ahead over a bounded length only, and
        # its gaps give nothing back: two of them can hold the same spaces.
        rf"(?:{_ACCESS_LABEL}\s*+|\b(?:keys?|schlüssel)[^\S\n]{{1,8}}+(?:is|ist|lautet|are|sind|lauten)[^\S\n]{{1,8}}+)"
        rf"{_ACCESS_VALUE}",
    )
]


def _any_of(words: str) -> str:
    """A pattern for each of the words. Grouped by its first letter, one look rules most of them out."""
    groups: dict[str, list[str]] = {}
    for word in words.split():
        groups.setdefault(word[0], []).append(word[1:])
    return "(?:" + "|".join(f"{letter}(?:{'|'.join(rest)})" for letter, rest in groups.items()) + ")"


# Only these can be an ordinary word. The value of a token, a PIN or a door code never is one.
_PASSWORD = (
    r"(?:pass(?:wor[dt]|phrase)s?\b|kennwort\b|code[- ]?wor[dt]\b|\bpwd?\b|\bpassw\b\.?"
    r"|(?:wlan|wi-?fi|netzwerk|network)[- ]?(?:schlüssel|key)\b)"
)
# A password can be an ordinary word. Then only its place tells that it is one, and these words, which also
# stand next to the name of a password, are none: a part of its name ("password manager"), a verb, a time.
_LISTED_TOO = _any_of(
    r"pass(?:word|wort|wörter)s? passcode[s]? kenn(?:wort|wörter) code[s]? key[s]? user[s]? username benutzer benutzername login name[ns]?"
    r" reset manager[s]? change[s]? policy policies rule[s]? protection strength length list[es]? sheet file[s]? stor(?:e|age)"
    r" vault generator[s]? recovery link[s]? mail[s]? email[s]? e-mail[s]? message[s]? dialog[s]? screen[s]? window[s]? input[s]?"
    r" entry entries button[s]? label[s]? text[s]? line[s]? column[s]? row[s]? table[s]? section[s]? setting[s]? option[s]?"
    r" update[s]? check[s]? test[s]? access request[s]? question[s]? problem[s]? issue[s]? error[s]? attempt[s]? expiry expiration"
    r" rotation hash(?:es)? encryption security card[s]? note[s]? reminder[s]? step[s]? process management function[s]? feature[s]?"
    r" support auth authentication verification confirmation validation requirement[s]? type[s]? value[s]? variable[s]? string[s]?"
    r" number[s]? digit[s]? letter[s]? character[s]? word[s]? sign[s]? grant[s]? flow[s]? gate[s]? mode[s]? prompts fields pages forms"
    r" can could may might must shall should would does did had have be been being needs belongs applies goes comes works opens expires"
    r" stays remains means looks appears contains gets got lies sits serves acts counts matters helps protects says fits"
    r" with without before after until because since while as but than then also too soon today tomorrow yesterday later every each"
    r" per via into onto over under between against about during where who whose why how what this these those such same other"
    r" another next last more less most very quite pretty really just even much well far back away down up out off along around"
    r" online offline together alone instead anyway either else any all both some something anything nothing everything someone"
    r" anyone everyone nobody them him her his their its"
    r" manager wechsel länge regel[n]? liste[n]? zettel karte[n]? hinweis[e]? eingabe[n]? anzeige schutz stärke änderung[en]*"
    r" soll(?:te|ten|test|st|en)? kann(?:st)? können könnte[n]? muss(?:t)? müssen müsste[n]? darf(?:st)? dürfen dürfte[n]? mag"
    r" ist wurde[n]? werden wirst habe[n]? hast hat hatte[n]? bin bist sind sein war waren bleibt bleiben lautet lauten heißt heißen"
    r" schick(?:e|en|st|t)? send(?:e|en|est|et)? geb(?:e|en|t)? gib(?:st|t)? nenn(?:e|en|st|t)? sag(?:e|en|st|t)? setz(?:e|en|t)?"
    r" lösch(?:e|en|t)? teil(?:e|en|st|t)? speicher[nt]? merk(?:e|en|st|t)? prüf(?:e|en|st|t)? test(?:e|en|et) wechsel[nt]?"
    r" tausch(?:e|en|t)? brauch(?:e|en|st|t)? kenn(?:e|en|st|t)? weiß wissen find(?:e|en|est|et)? les(?:e|en|t)? schreib(?:e|en|st|t)?"
    r" notier(?:e|en|st) hol(?:e|en|st|t)? such(?:e|en|st|t)? nutz(?:e|en|t)? nimm(?:st|t)? nehmen mach(?:e|en|st|t)? lass(?:e|en|t)?"
    r" zurücksetzen weitergeben mitteilen druck(?:e|en|st|t)? kopier(?:e|en|st) seh(?:e|en|t)? sieh(?:st|t)? zeig(?:e|en|st|t)?"
    r" tipp(?:e|en|st|t)? wähl(?:e|en|st|t)? folg(?:en|t) fehlen gelten passt passen stimmt stimmen reicht reichen gehen kommen stehen"
    r" liegen funktionier(?:t|en) dient zählt klebt hängt findet macht schützt läuft"
    r" morgen heute gestern bald später sofort dann danach vorher immer wieder weiter weiterhin auch sehr ganz ziemlich zu mehr"
    r" weniger als ob da dass damit weil denn doch mal hinten vorne oben unten drin raus selbst allein alle[mnrs]? jede[mnrs]?"
    r" diese[mnrs]? dies jene[mnrs]? welche[mnrs]? niemand(?:em|en)? jemand(?:em|en)? etwas nichts einige viele was wer wem wen wo"
    r" warum ihn ihm ihnen sie er es ich du wir man sich mich dich gegen ohne durch über unter zwischen während statt mit per"
    r" online sowie bzw buchstaben zahlen ziffern wörter sätze namen wunsch anfrage nachfrage anraten deutsch englisch"
    r" yes no none free ja nein bool boolean integer optional required hashing handling sharing caching typing provider[s]? channel[s]?"
    r" guide[s]? server[s]? client[s]? backend[s]? plugin[s]? module[s]? tab[s]? one two three four five six seven eight nine ten"
    r" ging gingen kam kamen lag lagen stand standen fiel blieb blieben capital[s]? großbuchstaben kleinbuchstaben once twice zwei drei vier fünf sechs sieben acht neun zehn einmal zweimal"
)
_NO_WORD = (
    rf"(?:{_NO_VALUE}|(?:[a-z]+(?:al|ul|re|fe|te|ar|on|ct|er|nt|ck|en)ly|{_LISTED_TOO})(?![\w-])"
    r"|(?-i:[A-Z]+\d?(?:_[A-Z]+\d?)+)\b)"
)
# The marks around a value. Those before it are never given back.
_OPEN = r"[\"'„“‚«»(\[*_`]*+"
_SHUT = r"[\"'“”’‘«»)\]*_`]*"
_WORD = rf"{_OPEN}(?=[^\W\d_])(?!{_NO_WORD})[^\W\d_][\w-]{{2,}}+"
_WORD_END = (
    rf"{_SHUT}(?:\s*(?:[.,;!?|)\]]|$)|\s+(?:now|until|since|from|for|after|before|again|and|or|on|already|today"
    r"|jetzt|nun|bis|seit|ab|für|nach|vorher|wieder|und|oder|am|schon|heute)\b)"
)
_BE = (
    r"(?:(?:(?:will|must|should|shall|can|has|have)\s+(?:be|been)|is|are|was|were|became|becomes|remains?|stays?|reads"
    r"|ist|sind|war|waren|lautet|lauten|hei(?:ß|ss)t|hieß|bleibt|bleiben)\b)"
)
_SINCE = (
    r"(?:now|still|then|again|currently|just|simply|only|really|always|jetzt|nun|weiterhin|weiter|noch|wieder|derzeit|aktuell"
    r"|momentan|künftig|einfach|nur|immer|spel(?:led|t)|called|named|(?:the|das)\s+wor[dt]"
    r"|(?:since|from|seit|ab)\s+[\w-]+(?:\s+on)?)"
)
_CHANGE = (
    r"(?:set|reset|chang\w+|updat\w+|switch\w+|replac\w+|swapp\w+|(?:ge)?änder\w*|(?:ge|um)?setz\w*|(?:um)?(?:ge)?stell\w*"
    r"|ersetz\w*|(?:ge)?tausch\w*|(?:ge)?wechsel\w*)"
)
_THE = r"(?:(?:the|a|an|our|your|my|new|das|die|der|ein|eine|unser|unsere|dein|deine|mein|meine|neue[ns]?)\s+)"
_NAMES_IT = rf"(?:(?:{_PASSWORD}|zugangsdaten\b)(?!\s+(?:page|field|form|box|prompt|list|seite|feld|manager)\b))"
_PLAIN_SECRETS = [
    re.compile(rf"(?ixm) {pattern}")
    for pattern in (
        # "The password for the page is still butterfly", "das Passwort lautet seit gestern kirschkuchen".
        # The way to the verb never crosses a second name: that one starts a search of its own.
        rf"{_NAMES_IT}(?:,?\s+(?!{_NAMES_IT})[\w-]+){{0,6}}?,?\s+{_BE}\s+"
        rf"(?:{_SINCE}\s+){{0,2}}?(?:(?:correct|right|secret|hidden|open|old|new)\s+(?={_WORD}\s+{_WORD}))?(?:{_WORD}\s+){{0,3}}?{_WORD}{_WORD_END}",
        rf"{_PASSWORD}\s+(?:muss|soll|sollte|wird)\s+(?:{_SINCE}\s+)?{_WORD}{_SHUT}\s+(?:sein|heißen|lauten|bleiben)\b",
        # Directly behind the name: "the password butterfly works", "Passwort – kirschkuchen", "password -> butterfly".
        rf"{_PASSWORD}{_SHUT}(?:\s*(?:[-=]>|→|\?)\s*|[^\S\n]+[–—-][^\S\n]+|[^\S\n]*(?=[(\[])|[^\S\n]+){_WORD}(?:{_WORD_END}"
        rf"|{_SHUT}\s+(?:works|opens|is|was|has|will|gilt|öffnet|funktioniert|passt|ist|wird|an|ein|eingeben|verwenden|nutzen|benutzen|nehmen)\b)",
        # Behind the name of what it opens: "password for guests - sunflower", "Passwort [Gast]: sonnenblume".
        rf"{_PASSWORD}(?:\s+(?:for|of|für|der|von|vom|im|am)\s+(?:[\w-]+\s+){{0,2}}?[\w-]+|\s*[(\[][^()\[\]\n]{{1,30}}[)\]])"
        rf"(?:\s*(?:[:=]|[-=]>|→)|\s+[–—-])\s+{_WORD}{_WORD_END}",
        # Before the name: "we agreed on butterfly as the password", "kirschkuchen ist das neue Passwort".
        rf"(?<![\w-])(?=[^\W\d_][\w-]{{2,60}}+{_SHUT}\s{{1,4}}(?:as|als)\s)(?<!\bthe\s)(?<!\byour\s)(?<!\ba\s)(?<!\bden\s)(?<!\bdie\s)"
        rf"(?<!\bdas\s)(?<!\bdeinen\s)(?<!\beinen\s)(?<!\bein\s){_WORD}{_SHUT}\s+(?:as|als)\s+{_THE}{{0,2}}[\w-]*?{_PASSWORD}",
        rf"(?:^|(?<=[.!?:;,–—]\s)|(?<=[.!?\n])|\b(?:that|dass|think|glaube|use|enter|bitte|wor[dt])\s+){_OPEN}"
        rf"(?=[^\W\d_][\w-]{{2,60}}+{_SHUT}\s{{1,4}}(?:is|was|ist|war|wird|bleibt)\s){_WORD}{_SHUT}\s+"
        rf"(?:is|was|ist|war|wird|bleibt)\s+(?:(?:now|jetzt|nun|ab\s+\w+)\s+)?{_THE}{{1,2}}(?:[\w-]+\s+){{0,2}}?[\w-]*?{_PASSWORD}",
        rf"^(?:(?:[-*•+]|\d{{1,3}}[.)])\s+)?{_WORD}{_SHUT}\s*[(\[]{_THE}?{_PASSWORD}[)\]]",
        rf"\bmade\s+{_WORD}{_SHUT}\s+(?:the|our|my)\s+(?:[\w-]+\s+){{0,2}}?[\w-]*?{_PASSWORD}",
        # "As the password I chose butterfly", "als Passwort gilt kirschkuchen".
        rf"\b(?:as|als)\s+{_THE}{{0,2}}[\w-]*?{_PASSWORD}\s+(?:[\w-]+\s+){{0,3}}?{_WORD}(?:{_WORD_END}|{_SHUT}\s+(?:ge|ver|ein|fest)\w+)",
        # "I updated the password to butterfly", "das Passwort habe ich durch kirschkuchen ersetzt".
        rf"\b{_CHANGE}\s+(?:[\w-]+\s+){{0,4}}?[\w-]*?{_PASSWORD}\s+(?:from\s+\S+\s+)?(?:to|with|auf|zu|durch|gegen)\s+{_WORD}\b",
        rf"{_PASSWORD}\s+(?:[\w-]+\s+){{0,3}}?{_CHANGE}\s+(?:from\s+\S+\s+|von\s+\S+\s+)?(?:to|with|auf|zu|durch|gegen)\s+{_WORD}\b",
        rf"{_PASSWORD}\s+(?:[\w-]+\s+){{0,3}}?(?:auf|zu|durch|gegen)\s+{_WORD}{_SHUT}\s+{_CHANGE}\b",
        # "It asks for a password, enter butterfly", "I changed the password. The new one is butterfly."
        rf"{_PASSWORD}[^.!?\n]{{0,30}}?[,;:–—]\s+(?:then\s+|please\s+|bitte\s+|dann\s+)?"
        rf"(?:enter|type|use|try|take|gib|nimm|tippe?|nutze?|verwende)\s+{_WORD}(?:{_WORD_END}|{_SHUT}\s+ein\b)",
        rf"\b(?:the\s+new\s+one|das\s+neue)\s+{_BE}\s+(?:{_SINCE}\s+)?{_WORD}{_WORD_END}",
        # Alone on the next line or below a blank line. Its repeats give nothing back: two of them can hold the same signs.
        rf"^[^\n]{{0,60}}?{_PASSWORD}{_SHUT}+:?{_SHUT}+[^\S\n]*+\n\s*+{_WORD}{_SHUT}+[.!?]?[^\S\n]*+$",
    )
]
# These rules can also match without a credential word.
_SPOKEN_CODES += [
    re.compile(rf"(?ixm) {pattern}")
    for pattern in (
        # "Type butterfly into the password field", "enter butterfly when the page asks for the password".
        rf"\b(?:type|enter|put|write|insert|tippe?|gib|schreibe?|trage?)\s+{_WORD}{_SHUT}\s+"
        rf"(?:into|in|to|at|under|when|where|if|for|ins?|im|bei|unter|für|wenn|falls|sobald)\b[^.!?\n]{{0,60}}?pass(?:word|wort)",
        # Three digits only as the code itself. "Exit code 137" and "code: 404" are what a program answers.
        r"(?-i:\bCV[VC]2?)\b[^.!?\n]{0,60}?(?<![\w.,:/-])\d{3,4}\b(?![.,:/-]\d)|\b\d{3,4}\b[^.!?\n]{0,30}?\b(?-i:CV[VC]2?)\b",
        rf"(?:^|[,;(]\s*|\b(?:the|our|your|new|der|die|das|den|unser|neue[rn]?)\s+)(?:code|(?:zahlen)?kombination|combination|zahlenschloss"
        rf"|tresor|safe)\s*(?:[:=]\s*|\s(?:is|ist|lautet|ist\s+auf)\s+\#?)(?!(?:20[0-6]|30[1-8]|4[0-2]\d|451|50[0-4])\b)\d{{3}}(?:\b|(?<=\#\d{{3}})\d+)"
        rf"(?![.,:/-]\d|[\w-])(?!\s*(?:{_UNIT}|{_THINGS}))",
        # The turns of a safe: "the combination is 66-40-12".
        r"\b(?:combination|\w{0,20}kombination|zahlenschloss|tresor|safe)\b[^.!?\n]{0,40}?(?:\bis|\bist|\blautet|:|=)\s{0,4}"
        r"\d{1,2}(?:\s?[-–]\s?\d{1,2}){2,}\b",
        # A key of a door that has a number.
        r"\b(?:keys?|schlüssel)\s+(?:for|to|für|zu|zum|zur|of|von|vom)\s+(?:[\w-]+\s+){0,2}?[\w-]*(?:door|gate|safe|lock|tür|tor|schloss|tresor)"
        r"\s*(?::|\s(?:is|ist|lautet)\s)\s*\d{3,}\b",
    )
]
# Names that can also mean something else. In one sentence with a value of their kind they name a secret.
_CODE_NAME = re.compile(
    r"(?i)(?<!\w)(?<!\bqr[-\s])(?<!rabatt[-\s])(?<!gutschein[-\s])(?<!discount[-\s])(?<!voucher[-\s])"
    r"(?<!error[-\s])(?<!exit[-\s])(?<!status[-\s])(?:(?:zahlen|nummern|ziffern)?codes?|(?:zahlen|ziffern|tresor|safe)?kombination|combination|zahlenschloss|tresor"
    r"|(?:the|our|my|your|den|dem|der|des|vom|zum|im|am|unser\w*|dein\w*|mein\w*)\s+safe(?!\s+(?:side|choice|way|option|bet|place|version|to|for))"
    r"|(?<!\w\s)safe(?!\s+(?:to|for|side|choice|way)\b))\b"
)
_KEY_NAME = re.compile(r"(?i)(?:keys?(?!\s+visual)|schlüssel|\bsecrets?|\bpass|\bbenutzerdaten)\b")
_KEY_VALUE = re.compile(
    # The name of a standard or of a setting is none: "AES-128", "MEM0_API_KEY".
    rf"(?<!\S){_OPEN}(?!(?:AES|SHA|HMAC|RSA|PKCS|DSA|ECDSA|Ed|OAuth|SigV|UTF|HTTP|ISO)[-#]?\d|[A-Z]+\d?(?:_[A-Z]+\d?)+\b)"
    rf"(?:(?=[^\s=<>{{}}()/:.,;|]{{0,200}}\d)(?=[^\s=<>{{}}()/:.,;|]{{0,200}}[A-Z])[A-Za-z0-9][\w-]{{5,}}"
    # In small letters only a long one, or one in groups: "8f3a9c2e7b1d4f60", "abcd-1234-efgh-5678".
    r"|(?=(?:[a-z-]{0,20}\d){4})(?:[a-z0-9]{4,6}(?:-[a-z0-9]{4,6}){2,}|(?=\d{0,20}[a-z])[a-z0-9]{12,}|(?!20\d{6}\b)\d{8,})\b)"
)
_NAMED_VALUES = ((_CREDENTIAL_WORD, _CREDENTIAL_VALUE), (_CODE_NAME, _CODE_VALUE), (_KEY_NAME, _KEY_VALUE))
# A sentence can speak of a name or a value in the one before it: "I changed the password. It is now butterfly.",
# "Sommer2026! Das ist das Passwort." The check reads the name in the place of the pronoun, or both as one sentence.
_ANY_NAME = rf"(?:{_CREDENTIAL}|\b(?:codes?|kombination|combination|keys?|schlüssel)\b)"
_REFERS_BACK = re.compile(
    rf"(?i)({_ANY_NAME})([^.!?\n]{{0,80}}[.!?:;,–—]\s{{1,4}}+)(?:it|they|es|er|sie|this|dieser|dieses)(?:\s+(?={_BE})|['’](?=s\b))"
)
# Its gaps are bounded, because the rule can start again at each space of a long one.
_REFERS_ON = re.compile(
    rf"(?i)(?<![\s.!?,;])[.!?,;]{{0,4}}\s{{1,4}}+(?:[–—-]\s{{1,4}}+)?(?:that|this|das|dies|so|it)(?:['’]s|\s+({_BE}))(?=(?:\s+[\w-]+){{0,4}}?\s+[\w-]*?{_ANY_NAME})"
)
_BELOW = re.compile(r"(?i)\b(?:below|unten|darunter|folgt|follows|next\s+line|nächste\w*\s+zeile|(?:at\s+the|am)\s+(?:end|bottom|ende))\b")
_WORD_ALONE = re.compile(rf"(?ix) \A {_WORD} {_SHUT} [.!?]? \Z")
_PASSWORD_NAME = re.compile(rf"(?i){_PASSWORD}")
_CELL_VALUES = (*_NAMED_VALUES, (_PASSWORD_NAME, _WORD_ALONE))
_WIDE_GAP = re.compile(r"[^\S\n]{2,}+|\n(?:[^\S\n]*+\n){2,}+")
# The title, each note and each list entry can name a secret for the notes and lists of one finished work.
# Judge the title alone. A name below it never hides the title, even when the title gives the value.
# Check sentences of up to six words throughout the work. For longer sentences, check the same and adjacent
# saved items (paragraphs, entries or bullets). The last item of each part also borders the first of each later part.
# A label at the end of one part counts with its value at the start of each later part.
# Check labels and split keys in the saved and in the displayed texts, inside each note and list and from part to
# part. Withhold the value of a label. Withhold notes or lists that hold a piece of a key with their warnings, and
# check the new neighbours until no further part has to go.
# A part that is withheld, misplaced or too long to show still counts, also in a record that is too long to show.
# What is too long to read counts as a name beside every part, also a record above the limit that nobody can read.
# A shorter record that nobody can read does not count.
_NAMES_A_SECRET = re.compile(
    "(?i)" + _CREDENTIAL.replace(r"|\blog-?in\b", "")
    + rf"|{_PASSWORD}|(?:pass|kenn)w[öo]rt(?:er|ern|es|s)?\b|\bpass(?=\s*[:=])"
    # Also with a typing mistake: "Paswort", "passowrd", "Kenwort".
    r"|(?:pas{1,3}o?w|\bps{1,2}w|\bapsw|kenn?o?w)\w{1,6}\b|\bpsw\b|\bkennw\b"
    r"|\b(?:zugangs|geheim|schlüssel|merk|lösungs|kode|anmelde|entsperr|zutritts)w[öo]rt(?:er|ern|es|s)?\b|\bparolen?\b|\blosung\b"
    r"|\b(?:zugangs|anmelde)?kennung\b|\bkennziffern?\b|\bpasskeys?\b|\bgeheim\w*|\bentsperrmuster\b|\bunlock\s+patterns?\b"
    r"|\b(?:secret|access|entry|unlock|recovery|seed|sign-?in|log-?in|watch)[- ]?(?:words?|phrases?|numbers?)\b"
    r"|\b(?:security|sicherheits)[- ]?(?:answers?|questions?|antwort(?:en)?|fragen?)\b"
    # "Tastencode", "Kode". What a program calls so is cut before, see below.
    r"|\b[^\W\d_]{3,20}codes?\b|\b[^\W\d_]{0,20}kodes?\b"
    r"|\b(?:user\w*|benutzer\w*|anna)\b[^.!?\n]{0,40}?\bpass\b"
    # A token and the key of a program count like a password (the owner decided it on 2026-12-26), so a harmless sentence
    # about a token can be withheld too. Only a login stays out here: _NAMES_A_LOGIN reads it.
    rf"|(?!login)(?:{_OTHER_NAMES.pattern.removeprefix('(?i)')})"
)
# In front of a colon, an equals sign or a dash a name also counts with a number behind it, joined to another word,
# beside the words of a program and in Russian: "PIN1: 4711", "Kassenpin: 4711", "adminPass: Blume77", "GitHub key: 4711".
_LABEL = re.compile(
    r"(?i)(?<![^\W_])(?:[^\W\d_]{2,20}(?:pins?(?=[^\n]{0,60}\d)|pw|(?-i:P)ass|codes?|schlüssel|(?-i:K)eys?|tokens?|secrets?)"
    r"|pins?|puks?|tans?|otps?|2fa|tokens?|secrets?|passphrases?|cv[cv]|log-?ins?|(?:zugangs|anmelde|benutzer)daten|p\.i\.n\.?|pwd?|pass|codes?|keys?|kenn-w[oö]rt|schlüssel"
    r"|(?<!qr-)(?<!qr )(?:пароль|пин(?:-?код)?|код|ключ)(?:\s[^\W\d_]{1,20}){0,3})"
    r"[ _-]?(?:\d{0,2}|(?-i:[A-Z]))[*_\"')\]]{0,4}\s{0,3}(?:[:=]|[–-]\s)"
)
_NAMES_A_LOGIN = re.compile(r"(?i)\blog-?ins?\b|\bcredentials?\b|\b(?:zugangs|log-?in|anmelde|benutzer)[- ]?daten\b")
# A code, a key or a pass of another kind: of a program, of a picture, "the key point", "the secret of the cake".
_NO_SECRET_NAME = re.compile(
    r"(?i)\b(?:dead|source|legacy|unused|example|sample|generated|duplicated?|shared|production|test|client|server|python|java(?:script)?"
    r"|typescript|html|css|pdf|svg|xml|sql|shell|machine|byte|error|exit|status|response|return|https?|zip|country|language|area|postal|colou?r|bar"
    r"|strich|qr|rabatt|gutschein|voucher|discount|promo|farb|quell|fehler|programm|produkt|post)[- ]?codes?\b"
    r"|\b(?:uni|op|short|vs|open|kilo|command|geo|time|pseudo|trans|url|en|de|hard|sub|err|get|currency|dress|morse|aktions|länder"
    r"|beispiel|maschinen)codes?\b"
    r"|\bcodes?[- ](?:bases?|paths?|reviews?|blocks?|changes?|styles?|coverage|quality|snippets?|examples?|owners?|comments?|lines?"
    r"|editors?|generat\w+|format\w*|cells?|fences?|samples?|search|smells?|points?|execution|interpreter"
    r"|(?:20[0-6]|30[1-8]|4[0-2]\d|451|50[0-4])\b)\b"
    r"|\b(?:arrow|enter|shift|escape|esc|tab|function|control|ctrl|alt|delete|backspace|primary|foreign|sort|cache|dict(?:ionary)?|map"
    r"|json|yaml|config|object|session|partition|idempotency|translation|hot|space|return|any|low|high|public"
    r"|(?:aes|rsa|sha|ed25519|ecdsa)[- ]?\d*)[- ]keys?\b"
    r"|\bkeys?[- ](?:points?|ideas?|questions?|figures?|dates?|features?|differences?|changes?|takeaways?|facts?|files?|values?|names?"
    r"|sizes?|bindings?|press\w*|strokes?|events?|combinations?|columns?|visuals?|parts?|roles?|players?|words?|concepts?|components?"
    r"|decisions?|steps?|reasons?|insights?|messages?|metrics?|results?|numbers?|elements?|aspects?|to\s+success)\b"
    r"|\bschlüssel\s+zum\s+erfolg\b|\bsecrets?\s+(?:of|to|behind)\b"
    r"|\b(?:combinations?\s+of|kombination(?:en)?\s+(?:von|aus))\b"
    r"(?!\s+(?:the|our|your|this|that|a|dem|der|diesem|dieser|unserem|unserer)\b)"
    # A name in a program: "api_key", "MEM0_API_KEY".
    r"|\b\w+_(?:code|key|secret|token|pass)s?\b|(?-i:\b[A-Z]+\d?(?:_[A-Z]+\d?)+\b)"
    r"|\b(?:boarding|day|season|ski)[- ]pass\b|\bsafe\s+(?:travels|trip|journey)\b"
    r"|\blog-?in[- ](?:pages?|forms?|buttons?|screens?|flows?|links?|seiten?|formulare?|masken?|shells?|sessions?|states?|methods?|commands?)\b"
)
# The words that go with the code of a program. Beside them a code or a key opens no door.
_OF_A_PROGRAM = re.compile(
    r"(?i)\b(?:functions?|modules?|class(?:es)?|commits?|branch(?:es)?|repo(?:s|sitory|sitories)?|refactor\w*|bugs?|apis?|config\w*|compil\w+"
    r"|lint\w*|imports?|imported|scripts?|pars(?:es?|ed|er|ing)|handlers?|backends?|frontends?|databases?|json|yaml|python|react|plugins?"
    r"|execut\w+|sandbox\w*|syntax|librar(?:y|ies)|packages?|agents?|terminal|cli|sdk|debug\w*|deploy\w*|merg(?:es?|ed|ing)|variables?"
    r"|environment|env|encrypt\w*|hash\w*|tokens?|providers?|openai|anthropic|claude|hermes|oauth|github|git|docker|software|exceptions?)\b"
)
# What a number tells when it is no value: a time, a date, an amount, a place in a text.
_MONTH = r"(?:jän|jan|feb|mär|mar|apr|mai|may|jun|jul|aug|sep|okt|oct|nov|dez|dec)[a-zä]{0,6}\b"
_DAY = rf"(?:\d{{1,2}}\.\s?\d{{1,2}}\.(?:\s?\d{{2,4}}\b)?|\d{{4}}-\d\d-\d\d\b|\d{{1,2}}\.?\s{_MONTH}(?:\s\d{{4}}\b)?|{_MONTH}\s\d{{1,4}}\b|(?:19|20)\d\d\b)"
_HOUR = r"(?:[01]?\d|2[0-3])(?:[.:][0-5]\d)?"
_COUNTS = re.compile(
    # The name of a setting: "MEM0_API_KEY", and "the key points".
    r"(?-i:\b[A-Z]+\d?(?:_[A-Z]+\d?)+\b)|\bkey\s(?:points?|ideas?|facts?)\b|"
    # Opening hours: "08:15 bis 16:30", "8:00-18:00".
    r"(?<![\w.,-])(?:[01]?\d|2[0-3])[.:][0-5]\d\s?(?:bis|to|until|[–-])\s?(?:[01]?\d|2[0-3])[.:][0-5]\d\b|"
    rf"\b(?:in|im|on|am|at|um|ab|since|seit|until|bis|by|from|vom|von|before|vor|after|nach|jahr|year|of|aus)\s(?:{_DAY}|{_HOUR}\b(?!\.?\d))"
    rf"|(?<![\w.,-]){_HOUR}\s?(?:uhr|am|pm)\b|^\s*(?:[-*•]\s)?{_DAY}(?=[\s:–-]+[^\W\d])"
    r"|(?<![\w.,-])\d{1,6}\s(?:of|von)\s\d{1,6}\b"
    r"|(?<![\w.,-])\d[\d.,]{0,12}+(?:\s\d{3}){0,3}(?:\s?(?:px|pt|cm|mm|ml|kg|dag|kb|mb|gb|eur|euro|min|sec|sek)\b|\s?[€%]|\s"
    r"(?:minutes?|minuten?|seconds?|sekunden?|hours?|stunden?|days?|tagen?|weeks?|wochen?|months?|monaten?|years?|jahren?|times|mal"
    r"|bytes?|characters?|zeichen|letters?|buchstaben|digits?|ziffern?|words?|wörter|gramm|stück|cakes|kuchen|personen|people|pages?"
    r"|seiten?|copies|exemplare\w?|tries|versuchen?|pieces|places|stellen|plätzen?|tablets|devices|geräten?|photos?|fotos?|comments?"
    r"|kommentaren?)\b"
    rf"|\s{_THINGS})"
    r"|\b(?:pages?|seiten?|steps?|schritte?|versions?|lines?|zeilen?|punkte?|nr\.?|chapter|section|kapitel|wpa)[\s#]?"
    r"\d{1,3}(?:\.\d{1,3}){0,3}\b(?![.\d-]*\d)"
    r"|\b\d{1,4}\s?x\s?\d{1,4}\s?(?:mm|cm|px|m)\b|^\s*\d{1,3}[.)]\s|(?<![\w.,-])\d(?![\w.,-]*\w)",
    re.IGNORECASE,
)
# "4 7 1 1", "b-u-t-t-e-r-f-l-y", "four seven one one", "4, then 7, then 1".
_DIGIT = r"(?:zero|one|two|three|four|five|six|seven|eight|nine|null|eins?|zwei|drei|vier|fünf|sechs|sieben|acht|neun)"
_SPELLED_OUT = re.compile(
    rf"(?i)(?<![^\W_])(?:[^\W_][\s.,-]{{1,3}}){{3,}}[^\W_]\b"
    rf"|(?<![\w.,-])(?:\d|{_DIGIT})(?:[\s.,-]{{1,3}}(?:(?:and|then|und|dann|danach)[\s,]{{1,2}}){{0,2}}(?:\d|{_DIGIT})\b){{2,}}"
)
_ALPHABETIC = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)?")
_LISTED_WORD = re.compile(rf"(?i)(?:{_LISTED}|{_LISTED_TOO})\Z")
# A word that only ends like the name of a key, or only starts like a misspelled Kennwort, is none: "monkey", "Kenwood".
_ONLY_LIKE_A_NAME = re.compile(r"(?!pass|master)[^\W\d_]+keys?\Z|[^\W\d_]*kenn?o?w(?![oö]rt(?!h))[^\W\d_]")
# Words that name a thing. A password can be one of them as well, so each is known only behind an article or the like:
# "the gallery", but not "the password is gallery".
_KNOWN_THINGS = frozenset("""
page pages field fields form forms box prompt prompts hint manager policy rule rules protection strength length list lists sheet sheets file files
store storage vault generator recovery link links mail email mails emails message messages dialog screen screens window windows input inputs
entry entries button buttons label labels text texts line lines column columns row rows table tables section settings setting option options
update updates test tests access request requests question questions problem problems issue issues error errors attempt attempts expiry
rotation encryption security card cards note notes reminder step steps process management function features feature support value values
variable variables string strings number numbers digit digits letter letters character characters word words sign signs grant flow gate mode
capital capitals guide guides server client backend plugin module tab tabs way
seite seiten feld felder abfrage regel regeln liste listen zettel karte karten hinweis eingabe anzeige schutz stärke änderung länge wunsch
anfrage buchstaben zahl zahlen ziffer ziffern wort wörter sätze zeichen
flyer flyers menu menus router gallery tool tablet till booking guest guests network phone phones laptop photo photos paper print font team
pdf byte bytes minute minutes device devices shop newsletter wlan wifi lan drawer mat office door safe day days week month year green dark
comment comments keyboard
schild schilder menü galerie kasse buchungsseite gast gäste gästen netzwerk netzwerks handy handys notiz notizen foto fotos papier druck
schrift buchstabe zeile zeilen telefon post gerät geräte geräten theke lager tür sms erfolg nachricht nachrichten montag dienstag mittwoch
donnerstag freitag samstag sonntag monday tuesday wednesday thursday friday saturday sunday tag tage woche wochen monat jahr eingang
anmeldung bestellung buchung preis price
""".split())
_KNOWN_PERSONS = frozenset(("anna", "raphael"))
# The other words, each known wherever it stands.
_KNOWN_WORDS = frozenset("""
ago although always asks asked become been bring brings broken called cannot changed checked chose choose closed confirm current currently
deleted easier easy edit enter entered expired expires false few fine finished found full gave high includes invented kept knew know knows let
lets look looks made main make makes mention mentioned mentions must nearly needed needs newer often opened opens optional own planned printed
probably provided read ready real received recently removed renamed replaced required resets returns run runs safely saved says seen separate
several show shown shows signed skip stored strong take takes tell tells tested third tried tries true try type unchanged unless updated use used
useful uses using usually wait want wanted wants went within won worked works write wrote cleaned added removed fixed because faster slower
smaller bigger simpler cleaner clearer safety matters arrives license licence yet api user users username name names done until
abgeben abgegeben abgeholt abholen öffnungszeiten abgelaufen angezeigt anmelden angemeldet aufgeschrieben bekannt bekommen bekommst bekommt
benutzt benutzen beide beiden besprochen breit
bringt eingeben eingegeben eintragen eingetragen erhalten erhältst erneuert fragt gedruckt gefunden gelöscht gemacht genannt genutzt gerade
gesagt geschickt geschrieben geschützt gesendet gesetzt gespeichert getestet gewechselt gewählt geändert gleiche gültig hoch kürzer länger
links rechts nach bis nachher nennt fertig erledigt benutzer benutzername namen neue neuen neuem neuer neues nötig alte alten altem alter
altes notiert sauber selber stammt ungültig
unverändert vergessen verloren verschickt verwendet verwenden vielleicht wichtig wiegt zuerst zuletzt zurück frage fragen
""".split())
_BEFORE_A_THING = frozenset("""
the a an this these those each every any all some no my our your his her its their same next last first second whole right wrong one two three
four five six seven eight nine ten in on at by for per into onto over under between behind near without
der die das dem den des ein eine einem einen einer eines kein keine keinen keinem keiner dein deine deinem deinen deiner mein meine meinem
meinen meiner unser unsere unserem unseren unserer euer eure ihr ihre ihrem ihren ihrer sein seine seinem seinen seiner dieser diese dieses
diesem diesen jede jeder jedes jedem jeden alle allen aller beide beiden viele vielen mehrere im am an bei beim für vom zum zur
über unter vor hinter neben zwischen ohne durch pro nächste nächsten letzte letzten erste ersten zweite zweiten richtige richtigen falsche
falschen zwei drei vier fünf ask asks frag frage fragt see siehe
""".split())
# Between an article and its thing: "the new gallery". Without the article one can be a value: "old gallery, new till".
_OF_A_THING = frozenset("""
new old same other current own real main full high short long strong
neue neuen neuem neuer neues alte alten altem alter altes gleiche gleichen andere anderen aktuelle aktuellen ganze ganzen
""".split())
# Directly behind one of these stands the value, also when it is a name.
_BEFORE_A_VALUE = frozenset("""
is was are were be ist war sind waren lautet lautete heißt hieß bleibt remains stays became becomes to auf as als now jetzt nun still noch not
nicht statt use used using type enter take takes took nimm nimmt nehmen tippe tippt gib choose chose or oder new neu old alt code key pin
password passwort kennwort word words wort wörter name namen
""".split())
_SEVERAL = frozenset("""
can could may must should will would are have do need ask find see get know können müssen sollen dürfen sind haben brauchen finden sehen fragen
bekommen geben kennen
""".split())
# Where a sentence ends: at a sign with a space behind it, or at the end of a line. "z. B." and "e.g. this" go on.
_BREAK = re.compile(r"(?<=[.;!?])(?<!\s\w\.)\s++(?![a-zäöüß(\[])|\n")
_NEXT_ITEM = re.compile(r"\n(?=[^\S\n]*(?:[-*•–|]|\d{1,3}[.)])[^\S\n])")
# What a secret opens. A number beside these words can be it, and a word with digits.
_OPENS = re.compile(
    r"(?i)\b(?:log(?:s|ged|ging)?[- ]?in|sign(?:s|ed|ing)?[- ]?in|gets?\s+in|unlock\w*|loggt?|meldet?|an(?:zu|ge)?meld\w*|ein(?:zu|ge)?logg\w*"
    r"|(?:entsperr|aufsperr|freischalt)\w*|zugang|access|(?:pad)?locks?|(?:key|pin)[- ]?pads?|tasten(?:feld|schloss)"
    r"|(?:vorhänge|fahrrad|rad|tür|koffer)?schloss|alarm(?:s|anlagen?)?|lizenz(?:en)?|licen[cs]es?|opens|öffnet)\b"
)
_MIXED = re.compile(r"(?<!\S)[\"'„“‚(]*+(?=[A-Z]?[a-z]{2}\S{0,60}\d)[A-Za-z][\w-]{3}")
_A_CODE, _A_KEY = (name.pattern.removeprefix("(?i)") for name in (_CODE_NAME, _KEY_NAME))
_IS = r"(?:is|was|ist|war|lautet|heißt|bleibt|remains|stays)"
_NO_AMOUNT = rf"\b(?![.,:/-]\d)(?!\s*(?:{_UNIT}|{_THINGS}))"
# Beside the words of a program only these tell a short key or code.
_SHORT_SECRETS = [re.compile(f"(?i){pattern}") for pattern in (
    # "The key is butterfly", but not "the key to success is patience".
    rf"(?:{_A_CODE}|{_A_KEY})(?!\s(?:of|to|zum|zur)\b)(?:\s[\w-]{{1,30}}+){{0,4}}?\s{_IS}\s(?:(?:now|still|jetzt|noch)\s)?"
    rf"{_WORD}{_SHUT}+\s?(?:[.,;!?)]|$)",
    # "471 is the code", "der Code 471 gilt", "the key is 12". A number that a web server answers is none.
    r"\b\d{3}\s(?:is|ist|as|als)\s(?:(?:the|der|your|our|dein|unser)\s)?(?:code|key|schlüssel)\b",
    rf"(?:{_A_CODE})\s(?!(?:20[0-6]|30[1-8]|4[0-2]\d|451|50[0-4])\b)\d{{3}}{_NO_AMOUNT}",
    rf"(?:{_A_KEY})\s{_IS}\s\d{{2,3}}{_NO_AMOUNT}",
    # A key in groups needs no name: "VK7JG-NPHTM-C97JM-9MPGT-3V66T".
    r"(?-i:(?<![\w-])(?=[A-Z\d-]{0,60}\d)(?=[A-Z\d-]{0,60}[A-Z])[A-Z\d]{4,6}(?:-[A-Z\d]{4,6}){3,}(?![\w-]))",
    # Words that are harmless in a sentence and a common password directly behind a name: "Passwort: geheim".
    rf"(?:{_LABEL.pattern.removeprefix('(?i)')}|(?:passwor[dt]|paßwort|kennwort|passphrase|secret)[*_\"')\]]{{0,4}}\s{{0,3}}(?:[:=]|[–-]\s))"
    r"\s{0,3}[*_`\"'(\[]{0,4}(?:geheim|secret|private?|simple|hidden|enter|online|morgen|deutsch|username|faster|sauber|teste|diese"
    r"|(?:my|new|no)?(?:pass?w[oea]?r?[dt]?s?|pass(?:code)?|psswrd|kennwort|masterkey))\b[^\w\n]{0,6}\Z",
)]
# The owner accepts that a number in parts stays readable when the text is only that and its name.
_NAME_AND_PARTS = re.compile(r"(?i)\A\s*(?:PIN|\w*code):?\s(?:\d\d[ -]\d\d|\d{4}[a-z])\s*\Z")
# "From Monday on everybody types butterfly. That is the new password."
_REFERS_BACK_TO = re.compile(r"(?i)\W*+(?:that|this|it|das|dies|es|so)\b")
# A name anywhere in the work can hide a sentence this short in a note or list.
_FEW_WORDS = 6
# Redaction also masks a telephone number, which hides its paragraph and not
# the whole text.
_TELEPHONE = re.compile(r"\+[1-9]\d{6,14}(?![A-Za-z0-9])")
# Limit each sliding window to this many nonempty lines.
_JOINED_LINES = 8
# A line that can go on with a key: one run of its signs. An ordinary word has no digit and no capital inside.
_KEY_REST = re.compile(r"(?=.*(?:\d|\w[A-Z]))[\w.=+/-]+")
_INVISIBLE = dict.fromkeys(map(ord, INVISIBLE_CHARS))

# Capitalized words before or behind a number that make it no address.
_NO_PLACE = (
    r"(?:\w*[Tt]ag(?:s|e|en)?|Mittwoch|\w*[Aa]bend|\w*[Mm]orgen|Wochenende|\w+day|Neujahr|Silvester|Easter|Christmas"
    r"|J[aä]n(?:ner|uar|uary)|Feb(?:er|ruar|ruary)|März|March|April|Mai|May|Jun[ie]|Jul[iy]|August|September"
    r"|O[ck]tober|November|De[cz]ember|Früh\w+|Sommer|Summer|Herbst|Autumn|Winter|Spring|Advent|Oster\w*|Weihnacht\w*"
    r"|Jahr|Woche|Kalenderwoche|KW|Version|Fassung|Ausgabe|Variante|Option|Schritt|Kapitel|Seite|Blatt|Tisch|Format|Zeile"
    r"|Spalte|Punkt|Absatz|Abschnitt|Teil|Bild|Datei|Liste|Gruppe|Tabelle|Beispiel|Stufe|Klasse|Runde|Preis|Summe|Feld|Frage"
    r"|Position|Nummer|Größe|Raum|Ende|Flyer|Plakat|Rezept|Telefon|Karte|Step|Page|Table|Line|Row|Column|Section|Chapter"
    r"|Level|Point|Stage|Size|Question|Item|Number|Stand|Kasse|Reihe|Zimmer|Regal|Kauf|Buffet|Foto|Kurs)\b"
)
_COUNTED = (
    r"(?:Exemplar|Stück|Flyer|Person|Seite|Euro|Byte|Zeichen|Kuchen|Karte|Blatt|Blätter|Wort|Worte|Wörter|Zeile|Gramm|Kilo"
    r"|Liter|Milli|Meter|Watt|Grad|Minute|Sekunde|Stunde|Tage|Schritt|Teil|Haushalt|Kopie|Druck|Farbe|Pixel|Punkt|Portion"
    r"|Filiale|Kund|Gäst|Leute|Besucher|Copies|People|Uhr|Foto|Bilder|Brief|Kinder|Mensch|Einwohner|Keks|Tüte|Tasse|Teller"
    r"|Torte|Semmel|Brote|Flasche|Packung|Karton|Plakat|Einladung|Bestellung|Antwort|Stimme|Rezept|Artikel|Produkt)"
)
# A postcode is no year.
_POSTCODE = r"(?!(?:19|20)\d\d\b)\d{4,5}"

# "Nr." and the like between a street and its house number.
_HOUSE = r"(?:(?:[Nn][RrOo]\.?|[Nn]ummer|NUMMER|[Nn]umber):?\s*)?"
# Towns that are known by name: any other word before four digits can be an amount ("Karten 1200").
_TOWN = (
    "wien|vienna|graz|linz|salzburg|innsbruck|klagenfurt|villach|wels|steyr|dornbirn|bregenz|feldkirch|eisenstadt"
    "|mödling|krems|leoben|(?:st\\.?|sankt)\\s+pölten|wiener\\s+neustadt|klosterneuburg|schwechat|amstetten"
    "|berlin|hamburg|münchen|munich|köln|cologne|frankfurt|stuttgart|zürich|zurich|bern|basel"
)
# What the owner-text policy lets through and the owner must still not get.
_PRIVATE = [
    re.compile(pattern)
    for pattern in (
        # Titles can contain numbers with a country code and spaces.
        r"\+[1-9](?:[ /()-]{0,3}\d){6,14}(?![A-Za-z0-9])",
        # Telephone numbers without a country code, but no date such as 01-02-2027.
        r"(?<![\d.,])\(?0(?!\d[-/ ]\d{1,2}[-/ ](?:19|20)\d\d\b)(?:[ /()-]{0,3}\d){6,}",
        r"(?<![\d.,])0\d{1,4}\.(?!(?:19|20)\d\d\b)\d{3,}",
        r"(?<!\d)(?:\(\d{3}\) ?|\d{3}[-. ])\d{3}[-. ]\d{4}(?!\d)",
        r"(?i)\b(?:tel\b|telefon|telephone|phone|mobil|handy|fax|whatsapp)[^\d\n]{0,20}(?:\d[ /()-]{0,3}){5,}",
        # A shorter number behind a call or "number", but neither a date nor "the number of bytes".
        r"(?i)\b(?:call|ring|text\s+(?:us|me|him|her|them)|ruf\w*|anruf\w*|erreich\w*|nummer|number(?!\s+of\b))\b"
        r"[^\d\n]{0,30}(?!\d{1,4}-\d\d?-\d)\d(?:[ /()-]{0,3}\d){5,}(?![.,]?\d)",
        # Accounts, and mail addresses that are written out.
        r"(?i)\b(?:instagram|insta|facebook|tiktok|telegram|twitter|threads|snapchat|linkedin|youtube|skype|discord|pinterest)\b"
        r"(?:[-\s]*(?:name|konto|account|handle|page|seite|profil)\b\s*(?:is|ist|lautet|[:=])|\s*(?:[:=]|als\b|as\b|unter\b|under\b))"
        r"\s*[\"'„“‚@]*(?!(?:not?|none|noch|nicht|kein\w*|the|an?|der|die|das|only|nur|still|missing|unknown|unbekannt|offen|open"
        r"|fehlt|siehe|see|wird|will)\b)\w[\w.]{2,}",
        r"(?<![\w.@])@[A-Za-z]\w{2,}",
        r"(?i)\w\s*[(\[{]\s*(?:at|ät)\s*[)\]}]\s*\w|\w\s+(?:dot|punkt)\s+(?:com|net|org|info|at|de|eu)\b",
        # Bank account and card numbers.
        r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){3,}",
        r"\b\d{4}(?:[ -]\d{4}){3}\b",
        # Street addresses and places on a map. A town with its district stays.
        rf"(?i)(?:stra(?:ß|ss)e|str\.?|gasse)\s*{_HOUSE}\d{{1,4}}(?![.,]?\d)",
        rf"\b[A-ZÄÖÜ][a-zäöüß-]+(?:platz|weg|allee|kai|gürtel|ufer|promenade|zeile)\s+{_HOUSE}\d{{1,4}}(?![.,]?\d)",
        rf"\b[A-ZÄÖÜ][a-zäöüß-]+(?:ring|markt|damm|steig|graben)\s+{_HOUSE}\d{{1,3}}(?![.,]?\d)(?!\s+[A-ZÄÖÜ])",
        r"\b(?!(?:Auf|I[mn]|A[mn]|D(?:e[nmr]|as)|Ein|Vom|Zum|Unser)\b)[A-ZÄÖÜ][a-zäöüß-]+\s+"
        rf"(?:Platz|Weg|Allee|Ring|Markt|Damm|Steig|Graben|Ufer|Hof)\s+{_HOUSE}\d{{1,3}}(?![.,]?\d)",
        rf"(?i)\b[a-zäöüß]{{2,}}(?:er\s+|-)(?:gürtel|kai)\s+{_HOUSE}\d{{1,3}}(?![.,]?\d)(?!\s*{_UNIT})",
        # "Graben 12" is an address only where nothing follows that is counted.
        r"(?im)(?:^|[,:(]|\bam\b)[^\S\n]*(?:am\s+)?graben\s+\d{1,3}[a-z]?[^\S\n]*(?:$|[,.;)]|\bin\b)",
        r"\b\d{1,5}[A-Za-z]?\s+(?:[A-Z][a-z]+\s+){1,3}(?:Street|St|Road|Rd|Avenue|Ave|Lane|Drive|Boulevard|Square|Close|Court"
        r"|Place|Way|Walk|Row|Terrace|Crescent|Gardens?|Grove|Hill|Mews|Park|Yard|Parade|Quay|Plaza)\b",
        r"(?i)\b(?:adresse|anschrift|address)\s*[:=][^\n\d]{0,60}\d(?!\. Bezirk)",
        r"\b(?:Adresse|Anschrift|[Aa]ddress)\s+(?:ist|lautet|is)\s+(?:[A-ZÄÖÜ][\w-]+\s+){1,3}\d",
        # A place name with its house number, but no weekday, month, time, page or amount.
        rf"\b(?:[Aa][mt]|[Ii]m|[Aa]n\s+der|[Ii]n\s+der|[Aa]uf\s+de[mr]|[Uu]nter\s+den|[Bb]eim|[Zz]um)\s+(?!{_NO_PLACE})"
        rf"(?:[A-ZÄÖÜ][\w-]+\s+){{1,3}}\d{{1,3}}(?:\s?[-–/]\s?\d{{1,3}})?[a-z]?"
        rf"(?=\s*(?:[.,;:!?)](?!\d)|$|\n|(?:ist|steht|stehen|gibt|liegt|findet|war|wird|sind|hat|in|und|oder|is|was|and|or|has)\b))",
        rf"(?m)(?:\b[A-Z]{{1,2}}-\d{{4,5}}|(?:^|[,:(])[^\S\n]*{_POSTCODE}(?!\s+{_COUNTED}))\s+[A-ZÄÖÜ][a-zäöüß]{{2,}}",
        r"\b1[0-2]\d0\s+(?:Wien|Vienna)\b",
        rf"(?im)\b(?:{_TOWN})[\s,(-]{{1,3}}{_POSTCODE}\b[^\S\n]*(?:$|[.,;:!?)]|österreich\b|austria\b)",
        rf"\b(?:[Ii]n|[Aa]us|[Nn]ach|[Ff]rom|[Tt]o|[Nn]ear|[Bb]ei|[A-ZÄÖÜ][a-zäöüß]+\s+(?!{_NO_PLACE})[A-ZÄÖÜ][a-zäöüß]+)\s+{_POSTCODE}"
        rf"\s+(?!{_COUNTED})[A-ZÄÖÜ][a-zäöüß]{{2,}}",
        rf"\b(?:[Ii]n|[Aa]us|[Nn]ach|[Ff]rom|[Tt]o|[Nn]ear|[Bb]ei)\s+(?!{_NO_PLACE})(?:[A-ZÄÖÜ][a-zäöüß]+\s+){{1,2}}"
        rf"{_POSTCODE}\b(?![.,:]\d)(?!\s+{_COUNTED})",
        r"\b\d{1,3}\.\d{4,},?\s+\d{1,3}\.\d{4,}\b",
        # Numbers of stored records, and internal names, which the title's own policy lets through.
        r"(?i)\b(?:ids?(?:\s+(?:is|are|ist|sind))?|attachments?|anhang)\b\W{0,3}\d",
        r"(?i)\bids?(?:\s+[\w-]+){1,4}?\s+(?:is|are|ist|sind|lauten|lautet)\s+\d",
        r"(?i)\b(?:files?|datei(?:en)?|attachments?|anh[aä]nge?|tasks?|aufgaben?|jobs?|tickets?|cards?|karten?|runs?|lauf)\s+"
        r"(?:(?:numbers?|nummern?|nr\.?|no\.?)\s*#?|#\s*)\d",
        r"(?i)(?<!\blong\s)\b(?:run|lauf)\s+\d+\b(?!\s*(?:%|x\b|km\b|m\b|min|times\b|mal\b|runden?\b|\w*meter\b|\w+s\b(?<!\swas)(?<!\sis)(?<!\shas)))",
        r"(?i)\b(?:task|aufgabe|job|ticket)\s+#?\d{2,}\b(?!\s*(?:%|min))",
        r"(?i)\b(?:kanban|sandbox(?:es)?|worktrees?|dispatchers?|sub-?agents?)\b|\bworkers?\s+(?:ran|crashed|lief)\b",
        r"\b[a-z0-9]+(?:_[a-z0-9]+)+\b",
    )
]
# No record supports a sentence that clears the work, so it is left out. A
# denied or a conditional one ("not ready to print", "before it is approved")
# is a warning and stays.
_CLEARANCE = re.compile(
    r"""(?ix)
    (?P<denied>
      (?:\b(?:not|never|nothing|nicht|nie|nichts|if|when|once|whether|unless|until|before|how|ob|wenn|falls|sobald|bis|bevor
        |wie(?=\s+(?:der|die|das|es)\b))|n['’]t)\s+
      (?!only\b|nur\b)(?:(?!(?:and|und|but|aber)\b)\w+\s+){0,3}
    )?
    (?: \b(?:ready|approved|cleared|safe|ok(?:ay)?|good)\s+(?:to|for)\s+(?:(?:the|be)\s+)?
        (?:print|publish|publication|release|use|go\b)
      | \b(?:can|may)\s+(?:(?:now|then|also|already|simply|just|safely|be|go|to)\s+){0,3}
        (?:print|publish|(?:sen[dt]\s+(?:\w+\s+){0,3})?to\s+(?:the\s+)?print|go\s+ahead\b
          |used?\s+(?:(?:it|this|them|the\s+\w+)\s+)?as\s+(?:(?:it|they)\s+)?(?:is|are)\b)
      | (?:^|[.!:]\s+|\n[^\S\n]*)(?:please\s+)?(?:go\s+ahead\b|send\s+(?:it|this|them)\s+(?:\w+\s+)?to\s+(?:the\s+)?print
          |print\s+(?:it|this|them|the\s+\w+)\s+(?:now|today|as\s+(?:it\s+)?is)\b)
      | \bdruck(?:e|en\s+sie)?\s+(?:es|ihn|sie|das|den\s+\w+)\s+(?:jetzt|gleich|sofort|heute)\b(?!\s+(?:\w+\s+)?nicht\b)
      | \bjetzt\s+(?:aus)?drucken\b
      | \b(?:kann|kannst|können|darf|dürfen)\s+(?!(?:\w+\s+){0,4}(?:nicht|nie|erst|nur)\b)(?:\w+\s+){0,4}
        (?:gedruckt|drucken|veröffentlicht|veröffentlichen|in\s+(?:den\s+)?druck\b|(?:an\s+die|zur)\s+druckerei\b
          |so\s+(?:verwende[nt]|benutz(?:en|t)|nehmen|übernehmen)\b)
      | (?:^|[.!:]\s+|\n[^\S\n]*)(?:bitte\s+)?schick(?:e|en\s+sie)?\s+(?:es|ihn|sie|das)\s+
        (?!(?:\w+\s+){0,4}(?:nicht|nie|erst|nur)\b)(?:\w+\s+){0,3}(?:an\s+die|zur)\s+druckerei\b
      | \b(?:print|release)[-\s]ready\b
      | \b(?:fully|completely|thoroughly|successfully)\s+(?:tested|checked|verified|reviewed|proofread)\b
      | \b(?:tested|checked|getestet|geprüft)\s+(?:and|und)\s+(?:works?|correct|fine|ok|in\s+ordnung|funktioniert|richtig)
      | \btested\s+(?:on|with|in)\s+(?:all|every)\b
      | \b(?:all|every|the)\s+(?:tests?|checks?)\s+(?:(?:have|has|are|is|were|was|all)\s+)?(?:been\s+)?(?:pass|ok|green|success)
      | \bpassed\s+(?:all|every|the)\s+(?:tests?|checks?)\b
      | \bno\s+(?:further|more|other|additional)\s+(?:checks?|checking|tests?|testing|reviews?)\b
      | \b(?:everything|all)\s+(?:is|are|was|were|(?:has|have)\s+been)\s+
        (?:checked|tested|verified|correct|fine|good|perfect|in\s+order)\b
      | \ball\s+(?:passed|good)\b
      | \bworks?\s+(?:perfectly|flawlessly)\b
      | \bnothing\s+(?:else\s+|left\s+|more\s+)?to\s+check\b
      | \b(?:error|mistake|fault)[-\s]free\b
      | \bno\s+(?:\w+\s+)?(?:errors?|mistakes?|problems?|issues?|typos?)\b(?!\s+(?:messages?|checks?)\b)
      | \bkeine?\s+(?:\w+\s+)?(?:fehler|probleme?|mängel|tippfehler)\b
      | \b(?:opens?|works?)\s+(?:\w+\s+){0,2}(?:in|on|with)\s+(?:every|all|any)\b
      | \b(?:öffnet|läuft|funktioniert)\s+(?:\w+\s+){0,2}(?:in|auf|mit)\s+(?:jede[mr]|allen)\b
      | \b(?:works|funktionier(?:t|en))\s*(?:[.!]|$)
      | \b(?:passt|stimmt)\s+so\b
      | \b(?:is|are|ist|sind)\s+(?:all\s+|alle\s+)?(?:correct|right|richtig|korrekt)\s*(?:[.!,]|$)
      | \balle\s+(?:\w+\s+){1,3}stimmen\b
      | \b(?:legally|rechtlich)\s+(?:compliant|sound|safe|fine|correct|allowed|einwandfrei|sicher|korrekt|zulässig|erlaubt|in\s+ordnung)\b
      | \brechts(?:konform|sicher)\b
      | \b(?:meets?|fulfils?|follows?|complies\s+with|erfüllt|entspricht)\s+(?:\w+\s+){0,2}(?:legal|law|laws|gesetz\w*|vorschriften)\b
      | \b(?:fertig|bereit|reif)\s+(?:zum|zur|für\s+den|für\s+die)\s+(?:druck|veröffentlichung|versand)
      | \bdruck(?:fertig|reif|bereit)
      | \b(?:druck)?frei(?:gegeben|gabe\s+(?:(?:ist|wurde)\s+)?(?:erteilt|liegt\s+vor))
      | \bfehler(?:frei|los)
      | \b(?:vollständig|komplett|gründlich|erfolgreich)\s+(?:getestet|geprüft|überprüft|kontrolliert)
      | (?<!^ist\s)(?<![.!?:]\sist\s)\balles\s+(?:(?:ist|wurde)\s+)?
        (?:geprüft|getestet|kontrolliert|richtig|korrekt|in\s+ordnung)\b
      | \balles\s+(?:passt|stimmt)\b
      | \bfunktionier(?:t|en)\s+(?:\w+\s+)?(?:einwandfrei|perfekt|problemlos|tadellos)\b
      | \balle\s+(?:tests?|prüfungen)\s+(?:\w+\s+)?(?:bestanden|erfolgreich|grün)
      | \bkeine\s+(?:weiteren?\s+)?(?:prüfung(?:en)?|tests?|kontrollen?)\s+(?:mehr\s+)?(?:nötig|notwendig|erforderlich)
    )
    """
)
# The same for a sentence whose result is a status, whoever gave it. Besides a
# denial and a condition, a limit makes it a warning: "checked by reading only".
_STATUS = re.compile(
    r"""(?ix)
    (?P<denied>
      \b(?:no|nobody|none|nothing|neither|niemand|nichts|kein(?:e[mnrs]?)?)\s+
      (?:(?!(?:and|und|but|aber|since|after|because|seit|nachdem|weil|it|this|they|we|i|es|wir|ich)\b)
        [\w'’-]+(?:\s+|,\s+(?=\w+\s+(?:or|oder)\b))){0,6}
      | (?:\b(?:not|never|cannot|if|when|once|whether|unless|until|before|without\s+being|should|must|needs?|(?:has|have|still|yet)\s+to
          |will|can|could|may|(?<!the\s)only|nicht|nie|niemals|ob|wenn|falls|sobald|bis|bevor|soll(?:te|ten|en)?|muss|müssen
          |wird|werden|kann|können|nur|lediglich)|n['’]t)\s+(?!only\b|nur\b)
      (?:(?!(?:and|und|but|aber|since|after|because|seit|nachdem|weil)\b)
        [\w'’-]+(?:\s+|,\s+(?=\w+\s+(?:or|oder)\b))){0,6}
    )?
    \b(?:approved|passed|tested|checked|reviewed|verified|proofread|certified|abgenommen|bestanden
      |(?:genehmigt|geprüft|überprüft|getestet|kontrolliert)(?:e[mnrs]?)?)\b
    (?!(?:\s+(?!(?:and|und|but|aber)\b)[\w'’-]+){0,6}?\s+
      (?:only|nur|partly|teilweise|by\s+(?:reading|arithmetic|calculation)|durch\s+(?:lesen|(?:nach)?rechnen))\b)
    """
)
# A question and a request to look claim nothing. A sentence that states the
# claim and only ends as a question does: "It is ready to print, right?"
_REQUEST = re.compile(
    r"""(?isx) \W*+ (?:
      (?!(?:the|it|this|that|all|everything|i|we|der|die|das|es|dieser?|alles?|ich|wir)\b)
      (?![^?]*(?:\b(?:now\s+that|because|since|weil|nachdem)\b
        |,\s*(?:right|correct|ok(?:ay)?|yes|oder|richtig|ja|gell|nicht\s+wahr|(?:is|are|was|has)n['’]t\s+\w+)\s*\?))
      [^?]*\?\W*$
      | (?:please\s+|bitte\s+)?(?:confirm|check|make\s+sure|bestätigen?|prüfen?|überprüfen?)(?:\s+(?:sie|noch|bitte|again))*
        ,?\s+(?:that|whether|if|dass|ob)\b
        (?:(?!,\s+(?:it|we|i|everything|all|es|wir|ich|alles|(?:the|der|die|das)\s+\w+)\s+
          (?:is|are|was|were|has|have|passed|ist|sind|wurden?|hat|haben)\b
          |\s(?:now\s+that|because|since|weil|nachdem)\b).)*
    )"""
)
# An answer clears what the question asks, in the paragraph after it as well.
_YES = re.compile(
    r"(?i)\W*+(?:(?:yes|yep|ja|jawohl)\b|(?:of\s+course|certainly|definitely|absolutely|selbstverständlich"
    r"|(?:it|they)\s+(?:is|are|has|have|was|were|does|did)(?:\s+been)?|(?:es|er|sie|das)\s+(?:ist|sind|wurden?|hat|haben)"
    r"(?:\s+(?:es|so))?)\s*(?:[.,!;]|$)"
    r"|(?:sure|correct|right|ok(?:ay)?|go\s+ahead|natürlich|klar|genau|richtig|stimmt|passt)\W*$)"
)
# After a question only: these words also begin an ordinary note.
_ANSWER = re.compile(
    r"(?i)\W*+(?:sure|correct|right|ok(?:ay)?|done|fine|go\s+ahead|no\s+problem|i\s+think\s+so"
    r"|natürlich|klar|genau|erledigt|stimmt|passt|richtig|gut"
    r"|(?:(?:it|they)(?:\s+(?:is|are)|['’](?:s|re))|(?:es|er|sie|das)\s+(?:ist|sind))"
    r"\s+(?:good|fine|right|correct|ok(?:ay)?|ready|done|gut|fertig|richtig)"
    r"|(?:by|von)\s+\w+"
    r"|(?!(?:if|wenn|falls)\b)(?:\w+\s+){1,3}?(?:yes|ja|(?:it|they)\s+(?:is|are|has|have)|passt|stimmt))\s*(?:[.,!;]|$)"
)
# A title that only says what to make, or names a review without its result.
_INSTRUCTION = re.compile(
    r"(?i)(?!.*\b(?:is|are|was|has|ist|sind|wurden?)\b|.*[.!?:;,])(?:"
    r"(?:make|create|write|design|prepare|get|give|build|mache?|erstelle?|schreibe?|gestalte)\b"
    r"|.*\b(?:machen|erstellen|gestalten|schreiben|vorbereiten|entwerfen|bauen)$|reviewed$)"
)
_BLANK_LINES = re.compile(r"(\n(?:[^\S\n]*\n)+)")
_LONG_GAP = re.compile(r"\s{9,}")


def read_owner_results(project_id: str, board: str) -> dict:
    """The Project's finished work, newest first; ``omitted`` counts what the bounds left out."""
    path = _listed_board_path(board)
    if not path.is_file():
        # The snapshot of a deleted Project outlives its board.
        return {"results": [], "omitted": 0}
    conn = _open_read_only_sqlite(path, label="kanban.db")
    # One broken record must not take the others with it.
    conn.text_factory = lambda raw: raw.decode("utf-8", "replace")
    try:
        # One transaction, so the works, their runs and their events belong to
        # one state of the board.
        conn.execute("BEGIN")
        tasks = conn.execute(_FINISHED_TASKS, (project_id, PLANNING_ROLE)).fetchall()
        items = work_item_keys(conn, [task["id"] for task in tasks])
        followups = {row[0] for row in conn.execute(_REVIEW_FOLLOWUPS)}
        works = []
        for task in tasks:
            item, work = items[task["id"]] or {}, _finished_work(conn, task)
            if item.get("current") and not _is_review_card(task, work, followups):
                works.append((work["finished_at"] or "", task["id"], task, item["key"], work))
        works.sort(key=lambda work: work[:2], reverse=True)
        stored = [(task, key, work, *_stored(conn, task, work)) for *_, task, key, work in works[:_MAX_RESULTS]]
    except sqlite3.Error as exc:
        raise OwnerWorkspaceError("snapshot_unavailable", "the finished work could not be read") from exc
    finally:
        conn.close()
    results, size = [], 0
    for work in stored:
        # A hidden text takes as long to check as a shown one, so both count, and
        # before the check: a card that was closed very often holds many texts. A
        # longer text is refused by its length alone. The questions and the limits
        # are checked like one text each, so long lists count as well.
        details = _details(work[4])
        lists = ["\n".join(_entries(details, name, misplaced=True)) for name in _LISTS]
        checked = sum(len(text) for text in (*work[3], *lists) if len(text) <= _MAX_SOURCE_CHARACTERS)
        if checked > _MAX_BYTES:
            # It fits into no answer, so it does not take the older works with it.
            continue
        if size + checked > _MAX_BYTES:
            break
        result = _result(*work)
        size += max(len(json.dumps(result)), checked)
        if size > _MAX_BYTES:
            break
        results.append(result)
    return {"results": results, "omitted": len(works) - len(results)}


def _is_review_card(task, work, followups) -> bool:
    """Whether the card holds no work of its own: a review of another card, or
    the follow-up of a returned review, which the kernel closes with the
    approval. A follow-up that a worker took up has a run and stays. So does a
    card that a worker finished or handed over: it stays with its reviewer."""
    if task["assignee"] not in REVIEW_REQUIREMENT_REFUSED_ASSIGNEES:
        return task["id"] in followups and not work["runs"]
    return not any(step["kind"] == "review_requested" for step in work["steps"]) and all(
        run["outcome"] == "changes_requested"
        or run["outcome"] == "completed" and run["profile"] in REVIEW_REQUIREMENT_REFUSED_ASSIGNEES
        for run in work["runs"])


def _finished_work(conn, task) -> dict:
    """The steps that wrote the card's current text, and when it was finished."""
    steps = conn.execute(_STEPS, (task["id"],)).fetchall()
    runs = conn.execute(_RUNS, (task["id"],)).fetchall()
    return _work_from_history(task, steps, runs)


def _work_from_history(task, steps, runs):
    written = _written(task, steps, runs)
    finished_at = task["completed_at"]
    last = next((step for step in steps if step["kind"] != "edited"), None)
    if last is not None and last["kind"] == "owner_move":
        # The owner's own move stores no completion time.
        finished_at = last["created_at"]
    elif finished_at is not None and written and written[-1]["kind"] == "review_requested" and any(
            run["id"] == written[-1]["run_id"] and run["ended_at"] > finished_at for run in runs):
        # That is the time of an earlier completion.
        finished_at = None
    return {"steps": steps, "runs": runs, "written": written, "finished_at": _owner_timestamp(finished_at)}


def _written(task, steps, runs) -> list:
    """The steps that wrote a text since the card last went back to a worker, newest first.

    A completion, a hand-over for review and an edit write one. The approval of
    a review, the owner's move and a plan change write none. A completion out of
    a waiting column only closes the work, so the text behind it counts as well.
    The order of the steps decides, never their times: work that was sent back
    can be finished again within the same second."""
    written = []
    if task["completed_at"] is None and next((step["kind"] for step in steps if step["kind"] != "edited"), "") == "completed":
        # The kernel took that completion back.
        return [_UNKNOWN]
    whole = any(step["kind"] == "created" for step in steps)
    if not whole:
        steps = _without_loose_plan_changes(steps, runs)
    # Dispatch can promote an owner's hold without a decision to return the work.
    # Treat that promotion and its consecutive claims as part of the hold, also when
    # dispatch promotes the work again after a wait for another card or a lost worker.
    # Keep a resumed review in review so that its verdict stays out.
    restarts = set()
    for i in reversed(range(len(steps) - 1)):
        step, before = steps[i], steps[i + 1]
        if (step["kind"] == "promoted" and step["phase"] == "ready"
                and (i + 1 in restarts or before["kind"] == "owner_move" and before["phase"] == "blocked")):
            restarts.add(i)
        elif step["kind"] in ("claimed", "gave_up") and i + 1 in restarts:
            restarts.add(i)
    for i, step in enumerate(steps):
        if i in restarts:
            continue
        before = steps[i + 1] if i + 1 < len(steps) else None
        restarted = i + 1 in restarts
        if step["kind"] == "created" or step["phase"] not in _WAITING:
            break
        if step["kind"] == "review_requested":
            if restarted:
                # The new hand-over can be a remark on the work that was held.
                written.append(step)
                continue
            return [*written, step]
        if step["kind"] == "edited" or step["kind"] == "completed" and before is not None and before["phase"] != "review":
            written.append(step)
            if step["kind"] == "completed" and not restarted and before["phase"] not in _WAITING:
                # The worker's own finish.
                return written
    else:
        lost = _written_before(task, steps, runs)
        return [*written, lost] if lost is not None else written
    # A restarted run may have written the first hand-over on the card.
    known = {step["run_id"] for step in written if step["kind"] != "edited"}
    if any(run["id"] not in known for run in runs):
        # Closed without new work: what was sent back before is not the current one.
        written.append(_UNKNOWN)
    return written


def _unnamed(steps, runs) -> list:
    """The runs that no step names any more, newest first. An edit names the run of an older completion."""
    named = {step["run_id"] for step in steps if step["kind"] != "edited"}
    return [run for run in runs if run["id"] not in named]


def _without_loose_plan_changes(steps, runs) -> list:
    """The steps without the plan changes that stand alone once the clean-up of
    old events, which keeps them, took the steps behind them."""
    rest = _unnamed(steps, runs)
    while rest and steps and steps[-1]["kind"] == "owner_project_plan_change" and (
            steps[-1]["created_at"] < rest[0]["ended_at"]):
        steps = steps[:-1]
    return steps


def _written_before(task, steps, runs) -> Optional[dict]:
    """The step that wrote the text, from the runs, once the clean-up of old
    events took the step itself: None when there was no run."""
    oldest = steps[-1] if steps else None
    if oldest is not None and oldest["kind"] == "completed" and oldest["run_id"] is not None:
        # Whether it accepted a review is what the runs must tell.
        rest = _unnamed(steps[:-1], runs)
        column, later = "done", True
    else:
        rest = _unnamed(steps, runs)
        later = any(step["kind"] == "completed" for step in steps)
        if oldest is None or oldest["kind"] == "edited":
            column = "done"
        else:
            column = oldest["phase"] if oldest["kind"] == "claimed" else oldest["origin"]
    if not rest:
        return None
    last, before = rest[0], rest[1] if len(rest) > 1 else None
    completed_at = task["completed_at"]
    if column not in ("done", "review") or last["outcome"] == "changes_requested":
        return _UNKNOWN
    if last["outcome"] == "review_requested":
        accepted = later or completed_at is None or completed_at < last["ended_at"]
        by_reviewer = task["assignee"] in REVIEW_REQUIREMENT_REFUSED_ASSIGNEES
        return _from_run(last) if accepted and by_reviewer else _UNKNOWN
    if not later and (completed_at is None or last["ended_at"] < completed_at):
        # A later completion saved no words, or the owner's move closed the card.
        return _UNKNOWN
    if last["profile"] in REVIEW_REQUIREMENT_REFUSED_ASSIGNEES:
        if before is None or before["outcome"] != "review_requested":
            return _UNKNOWN
        # Where nothing was handed over, the words of this run may be the work's after all.
        return {**_from_run(before), "words": UNCONFIRMED_NOTE}
    if before is not None and before["outcome"] != "changes_requested":
        # Another worker may have finished it after a return, or accepted what was there.
        return _UNKNOWN
    if oldest is not None and oldest["run_id"] == last["id"] and oldest["kind"] == "completed":
        return oldest
    return _from_run(last)


def _from_run(run) -> dict:
    return {"kind": run["outcome"], "run_id": run["id"], "length": _UNRECORDED, "words": None, "fields": None}


def _stored(conn, task, work) -> tuple[list[str], list[str], list[str]]:
    """The card's current texts and its metadata, the oldest first, and the sentences about the texts."""
    result = conn.execute("SELECT CAST(result AS TEXT) FROM tasks WHERE id = ?", (task["id"],)).fetchone()[0] or ""
    if not work["written"]:
        return [], [], [UNCONFIRMED_NOTE if result.strip() else NO_NOTE]
    # The card's result is the one of the last completion or edit, also when that accepted a review.
    holder = next(
        (step for step in [*work["steps"], *work["written"]] if step["kind"] in ("completed", "edited")), None)
    texts, lost, closed = [], False, False
    for step in work["written"]:
        run = conn.execute(_RUN_TEXTS, (step["run_id"], task["id"])).fetchone()
        said, gone = _said(step, run, result if step is holder else None)
        edited = step["kind"] == "edited"
        if edited and not (texts or lost) and (gone or step is not holder):
            # Its questions went with its text.
            return [], [""], [UNCONFIRMED_NOTE]
        # Whether later words are a new text or a remark is not on record, so both are shown.
        closed = closed or step is not _UNKNOWN and bool(said or gone) and not set(texts) <= set(said)
        texts, lost = [*said, *texts], lost or gone
        if edited:
            # The owner's own correction replaces every text before it.
            break
    sentences = [UNCONFIRMED_NOTE] * lost + [CLOSING_NOTE] * closed
    return texts, _saved_details(conn, task, work), sentences or ([] if texts else [NO_NOTE])


def _said(step, run, result) -> tuple[list[str], bool]:
    """The texts of a step that are still there, and whether one of them is not.

    ``result`` is None when a later step stored its own over that of this step."""
    summary = (run["summary"] or "") if run is not None else ""
    length, texts, lost = step["length"], [summary], False
    if step["kind"] in ("completed", "edited"):
        if result is not None and length in (len(result), _UNRECORDED):
            texts = [result, summary]
        else:
            # A step with one text only saves it as its summary as well.
            lost = bool(length or result.strip()) if result is not None else length not in (0, len(summary))
    texts = [text.strip() for text in texts if text.strip()]
    return texts, lost or not texts and bool(step["words"])


def _saved_details(conn, task, work) -> list[str]:
    """The metadata of the current work in the order of its runs, which is the order it was saved in.

    An edit stores its questions and limits in the run of the last completion, whichever work that was."""
    own = [step["run_id"] for step in reversed(work["written"]) if step["kind"] != "edited"]
    edited = {step["run_id"] for step in work["written"] if "metadata" in str(step["fields"])} - {*own}
    first = own[0] if own else None
    metadata, unread = {}, []
    for run_id in sorted({*own, *edited} - {None}):
        # In the run of an earlier completion its old questions are among the new ones. They count for the check only.
        if run_id in edited and (run_id < first if first is not None else any(
                step["kind"] == "completed" and step["run_id"] == run_id for step in work["steps"])):
            unread = [""]
        run = conn.execute(_RUN_TEXTS, (run_id, task["id"])).fetchone()
        if run is not None and run["metadata"] is not None:
            metadata[run_id] = run["metadata"]
    if work["written"][-1] is _UNKNOWN and not metadata.keys() & {*own}:
        # Questions may be among what was saved, so the owner is not told that there are none.
        unread = [""]
    # An empty text counts as metadata nobody can read, so no list is shown.
    return [*metadata.values(), *unread]


def _result(task, key, work, texts, metadata, sentences) -> dict:
    notes, warnings = [], [*sentences]
    # The result and the summary of one step are often the same text, which is one note.
    texts = [text for i, text in enumerate(texts) if not i or text != texts[i - 1]]
    details = _details(metadata)
    too_long = any(len(text) > _MAX_METADATA_CHARACTERS for text in metadata)
    questions, limits = (_entries(details, name) for name in _LISTS)
    # What is misplaced can name a secret. It must never become a displayed entry.
    said = [_entries(details, name, misplaced=True) for name in _LISTS]
    title = owner_title(task["title"])
    # A refused title can still name a secret. Read it as one line for the check only.
    if title == check_owner_text(None, "title") and isinstance(task["title"], str):
        title = " ".join(_clean(task["title"]).split()) if len(task["title"]) <= _MAX_SOURCE_CHARACTERS else _UNREAD
    paragraphs = list(map(_paragraphs, texts))
    told = _told_in_a_work(title, [*paragraphs, *_list_context(said[0]), *_list_context(said[1])])
    saved = [title, *map("\n".join, paragraphs), *map("\n".join, said)]
    # Filtering can also bring a label to the end of a note, or its value to the start of a later part.
    labelled = _ends_with_a_label(unicodedata.normalize("NFC", title).replace("_", " "))
    seen = set()
    for text in texts:
        if text in seen:
            # A copy counts in the check, but it is displayed at its first place only.
            notes.append("")
            continue
        seen.add(text)
        shown, flags = _shown_note(text, told, labelled)
        labelled = labelled or _ends_with_a_label(shown)
        warnings += flags
        # Keep the same positions in the saved and displayed sequences.
        notes.append(shown if shown not in notes else "")
    if too_long or len(details) != len(metadata):
        checks, limits, flags, more = [], [], [UNREADABLE_DETAILS], []
    else:
        if labelled:
            told.update(entry for entry in (*questions, *limits) if _ACCESS_START.match(entry))
        checks, flags = _shown_entries(questions, said[0], told, NO_CHECKS, PARTIAL_CHECKS)
        limits, more = _shown_entries(limits, said[1], told, NO_LIMITS, PARTIAL_LIMITS)
    # Filtering can remove a piece of a key or bring two pieces together. Check both sequences.
    # A match can start in the title. Only _shown_title decides whether the title stays.
    title = _shown_title(task["title"])
    hidden = _with_a_split_key(saved, [title, *notes, "\n".join(checks), "\n".join(limits)])
    if checks and len(notes) + 1 in hidden:
        checks, flags = [], [PARTIAL_CHECKS]
    if limits and len(notes) + 2 in hidden:
        limits, more = [], [PARTIAL_LIMITS]
    if any(1 <= i <= len(notes) for i in hidden):
        warnings.append(HIDDEN_NOTE)
    notes = [note for i, note in enumerate(notes, 1) if note and i not in hidden]
    return {
        "title": title,
        "work_key": key,
        "completed_at": work["finished_at"],
        "notes": notes,
        "checks": checks,
        "limits": limits,
        "warnings": list(dict.fromkeys([*warnings, *flags, *more, NO_TEST])),
    }


def _with_a_split_key(saved: list[str], display: list[str]) -> set[int]:
    """The parts that hold a piece of a key that goes on in another part, in the saved or in the displayed texts.

    Without them their neighbours stand together, so look again across each new gap until no further part goes.
    Each round withholds at least one more part. The title, which is the first part, always stays.
    """
    hidden = _split_key(display)
    if saved != display:
        pieces = _split_key(saved)
        # A copy of a text is displayed at its first place only, so that place goes with it.
        hidden |= pieces | {saved.index(saved[number], 1) for number in pieces if number}
    left = [number for number, text in enumerate(display) if text]
    found = hidden
    while found:
        gaps = set()
        for number in sorted(found - {0}):
            at = bisect_left(left, number)
            if left[at:at + 1] == [number]:
                del left[at]
                gaps.add(at)
        found = set()
        for at in gaps:
            first = max(at - _JOINED_LINES, 0)
            beside = left[first:at + _JOINED_LINES]
            found.update(beside[i] for i in _split_key([display[number] for number in beside], at - first))
        hidden |= found
    return hidden


def _split_key(parts: list[str], gap: Optional[int] = None) -> set[int]:
    """Find keys across parts in runs of up to eight consecutive nonempty lines.

    Only the ends of each part can cross a boundary. Use at most the overlap from each end line.
    An intervening line longer than the overlap stops the search. Do not join nonconsecutive pieces.
    With ``gap``, find only the keys that start before the part of this number and end in it or behind it.
    """
    hidden, previous = set(), []
    for number, text in enumerate(parts):
        if len(text) > _MAX_SOURCE_CHARACTERS:
            previous.clear()
            continue
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        for line in lines[:_JOINED_LINES - 1]:
            end = joined = line[:_OVERLAP]
            for other, before in reversed(previous):
                start = before[-_OVERLAP:]
                if (other != number if gap is None else other < gap <= number) and _secret_in_form(start + joined):
                    # A complete key in one part must not hide an ordinary neighbour. But most keys have no fixed
                    # length, so a first piece can look complete while the lines behind it go on with the key.
                    rest = (_KEY_REST.fullmatch(end) and not re.search(r"\s", joined)
                            and not _secret_in_form(start.rpartition(" ")[0]))
                    if not _secret_in_form(joined) and (rest or not _secret_in_form(start + joined[:-len(end)])):
                        hidden.update(range(other, number + 1))
                    break
                if len(before) > _OVERLAP:
                    break
                joined = before + joined
            previous.append((number, line))
            if len(previous) == _JOINED_LINES:
                previous.pop(0)
        if len(lines) >= _JOINED_LINES:
            previous = [(number, line) for line in lines[1 - _JOINED_LINES:]]
    return hidden


def _paragraphs(text: str) -> list[str]:
    return _BLANK_LINES.split(_clean(text))[::2] if len(text) <= _MAX_SOURCE_CHARACTERS else [_UNREAD]


def _list_context(entries: list[str]) -> list[list[str]]:
    """Each entry borders every later part, so removing duplicates adds no new pair."""
    if len("\n".join(entries)) > _MAX_SOURCE_CHARACTERS:
        return [[_UNREAD]]
    # Keep a pair of identical neighbours. A third copy adds no information.
    return [[text] for i, text in enumerate(entries)
            if text and (i < 2 or text != entries[i - 1] or text != entries[i - 2])]


def _told_in_a_work(title: str, sections: list[list[str]]) -> set[str]:
    """The paragraphs and entries to withhold. The title supplies context only."""
    paragraphs = [unicodedata.normalize("NFC", title).replace("_", " ")]
    starts, told = set(), set()
    labelled = False
    for section in sections:
        if not section:
            continue
        # "WLAN:" can label the start of any later part. An ordinary heading does not cancel it.
        labelled = labelled or _ends_with_a_label(paragraphs[-1])
        if labelled and _ACCESS_START.match(section[0]):
            told.add(section[0])
        starts.add(len(paragraphs))
        paragraphs.extend(section)
    told.update(paragraphs[i] for i in _tell_a_secret(paragraphs, starts) if i)
    return told


def _ends_with_a_label(text: str) -> bool:
    return bool(_ACCESS_END.search(text[-_OVERLAP:]))


def _shown_note(text: str, told: Optional[set[str]] = None, labelled: bool = False) -> tuple[str, list[str]]:
    if len(text) > _MAX_SOURCE_CHARACTERS:
        return "", [LONG_NOTE]
    if told is None:
        told = _told_in_a_work("", [_paragraphs(text)])
    text = _clean(text)
    if _holds_secret(text):
        return "", [HIDDEN_NOTE]
    shown, flags = "", []
    parts = _BLANK_LINES.split(text)
    allowed = {}
    for gap, paragraph in zip(["", *parts[1::2]], parts[::2]):
        joined = f"{shown}{gap}{paragraph}" if shown else paragraph
        if len(joined) > _MAX_NOTE_CHARACTERS:
            flags.append(LONG_NOTE)
            break
        if paragraph not in allowed:
            allowed[paragraph] = _shown_paragraph(paragraph) is not None
        if paragraph in told or not allowed[paragraph] or labelled and not shown and _ACCESS_START.match(paragraph):
            flags.append(HIDDEN_NOTE)
        else:
            shown = joined
    # Without a paragraph the lines around it stand together, also the pieces of a key.
    if HIDDEN_NOTE in flags and _holds_secret(shown):
        return "", flags
    return shown, flags


def _details(metadata: list[str]) -> list[dict]:
    """Keep readable records for the check even if a damaged record prevents display of both lists.

    A record too long to show is read for the check only. One that cannot be read counts as a name beside every part."""
    found = []
    for text in metadata:
        try:
            details = json.loads(text) if len(text) <= _MAX_BYTES else None
        except (ValueError, RecursionError):
            details = None
        if isinstance(details, dict):
            found.append(details)
        elif len(text) > _MAX_METADATA_CHARACTERS:
            found.append({"limits": _UNREAD})
    return found


def _entries(details: list[dict], name: str, misplaced: bool = False) -> list[str]:
    """The entries of one list. What is no text or no list stands there as an empty one, which is never shown.

    With ``misplaced``, for the check only, its texts stand there."""
    texts: list[str] = []
    size = -1
    for value in (found.get(name) for found in details):
        listed = isinstance(value, list)
        for entry in value if listed else [value] * (value is not None):
            texts.append(_clean(_texts_in(entry)) if misplaced or listed and isinstance(entry, str) else "")
            size += len(texts[-1]) + 1
            if size > _MAX_SOURCE_CHARACTERS:
                # Such a list is refused by its length alone, so its other entries change nothing.
                return texts
    return texts


def _texts_in(value: Any) -> str:
    """The texts in a value of any kind, one on each line, also the names of its fields."""
    texts, left = [], [value]
    while left:
        value = left.pop()
        if isinstance(value, str):
            texts.append(value)
        elif isinstance(value, dict):
            left += [part for field in value.items() for part in field][::-1]
        elif isinstance(value, list):
            left += value[::-1]
    return "\n".join(texts)


def _shown_entries(
    texts: list[str], saved: list[str], told: set[str], missing: str, partial: str
) -> tuple[list[str], list[str]]:
    if not texts:
        return [], [missing]
    whole = "\n".join(saved)
    if len(whole) > _MAX_SOURCE_CHARACTERS or _holds_secret(whole):
        return [], [partial]
    texts = list(dict.fromkeys(texts))
    shown = [
        text for text in texts[:_MAX_ENTRIES]
        if text and len(text) <= _MAX_ENTRY_CHARACTERS and text not in told and _shown_paragraph(text)
    ]
    # Without an entry, also a repeated one, the entries around it stand together.
    rest = "\n".join(shown)
    if rest != whole and _holds_secret(rest):
        return [], [partial]
    return shown, [] if len(shown) == len(texts) else [partial]


def _clean(text: str) -> str:
    """The text without the characters a reader cannot see; they could split a secret."""
    text = strip_default_ignorables(sanitize_display_text(text)).translate(_INVISIBLE).strip()
    # The rules spell an umlaut as one character.
    return unicodedata.normalize("NFC", text)


# All owner secret and clearance rules need two adjacent letters.
_LETTERS = re.compile(r"(?i)[a-z]{2}")
_PIECE = 2048
_OVERLAP = 512
_LONG_WORD = re.compile(rf"(?<!\S)\S{{{_OVERLAP + 1},}}")


def _secret_in_piece(piece: str) -> bool:
    if _LETTERS.search(piece):
        if any(pattern.search(piece) for pattern in _SECRETS) or _CREDENTIAL_ASSIGNMENT.search(piece):
            return True
    piece = _TELEPHONE.sub(" ", piece)
    return redact.redact_sensitive_text(piece, force=True, redact_url_credentials=True) != piece


def _secret_in_form(form: str) -> bool:
    if len(form) <= _PIECE:
        return _secret_in_piece(form)
    if "-----BEGIN" in form:
        return True
    # A quoted JSON value and a prefix split by controls can cross many words.
    if '"' in form and ":" in form and any(
            len(m[0]) > _OVERLAP for m in redact._JSON_FIELD_RE.finditer(form)):
        return True
    if redact._has_known_prefix_substring(form) and redact._CONTROL_CHARS_RE.search(form):
        if redact._mask_control_split_tokens(form, redact._mask_token) != form:
            return True
    # A query name can contain tabs and newlines. Check it before shortening gaps.
    if "=" in form and re.search(r"[?#&;]", form) and redact._redact_strict_url_credentials(form) != form:
        return True
    # A compound credential can include an arbitrary word before the value.
    if re.search(r"(?i)(?:code|schlüssel)\s", form) and _CREDENTIAL_ASSIGNMENT.search(form):
        return True
    # Keep ordinary long words. An unbroken URL, assignment or token can
    # put its delimiter arbitrarily far from its start.
    for match in _LONG_WORD.finditer(form):
        if re.search(r"[:=@_/-]", match[0]):
            return True
    form = _LONG_GAP.sub(_short_gap, form)
    # Include the words at both cuts. This leaves the full overlap for
    # gaps, separators and the start of the value even for a long key.
    seen = set()
    for start in range(0, len(form), _PIECE - _OVERLAP):
        end = start + _PIECE
        left = form[max(0, start - _OVERLAP):start]
        start -= len(re.match(r"\S*", left[::-1])[0])
        tail = re.match(r"\S*", form[end:end + _OVERLAP])[0]
        piece = form[start:end] + tail
        # A cut in prose must not turn a word into a line-anchored YAML key.
        if start:
            piece = "!" + form[start - 1] + piece
        if piece not in seen and _secret_in_piece(piece):
            return True
        seen.add(piece)
        if end >= len(form):
            break
    return False


def _short_gap(gap: re.Match) -> str:
    return gap[0][:8] + "".join(dict.fromkeys(gap[0][8:]))


def _in_a_table(text: str) -> bool:
    """Whether a cell holds the secret that the heading of its column or the cell before it names."""
    headings: list[list] = []
    lines = text.splitlines()
    for line, below in zip(lines, [*lines[1:], ""]):
        if "|" not in line:
            headings = []
            continue
        cells = [cell.strip(" \t*_`") for cell in line.strip().strip("|").split("|")]
        if not line.strip(" \t|:-"):
            continue
        named = [[value for name, value in _CELL_VALUES if name.search(cell)] for cell in cells]
        # A line above a rule is the heading and gives no value itself.
        if not below.strip(" \t|:-") and "-" in below:
            headings = named
            continue
        for cell, column, label in zip(cells, [*headings, *[[]] * len(cells)], [[], *named]):
            if cell and " " not in cell and any(value.search(cell) for value in (*column, *label)):
                return True
        headings = headings or named
    return False


def _next_line(text: str, sentence: str) -> str:
    """The first line with words behind the sentence."""
    rest = text[text.find(sentence) + len(sentence):].lstrip()
    return rest[:200].partition("\n")[0].strip()


def _names_secret(text: str) -> bool:
    """Whether a sentence names a secret and gives its value, in the next word or line at the latest."""
    if any(pattern.search(text) for pattern in _SPOKEN_CODES):
        return True
    if _CREDENTIAL_WORD.search(text) and any(pattern.search(text) for pattern in (*_SPOKEN_SECRETS, *_PLAIN_SECRETS)):
        return True
    names = [(name, value) for name, value in _NAMED_VALUES if name.search(text)]
    if not names:
        return False
    if "|" in text and _in_a_table(text):
        return True
    sentences = [sentence.strip() for sentence in _SECRET_SENTENCE_END.split(text) if sentence.strip()]
    below = _BELOW.search(text) and " ".join(sentence for sentence in sentences if " " not in sentence)
    for name, value in names:
        # "See below" sends the reader to a word that stands alone further down.
        alone = bool(below) and value.search(below) is not None
        for before, sentence, after in zip(["", *sentences], sentences, [*sentences[1:], ""]):
            if not name.search(sentence):
                continue
            # A single word behind the sentence can be the value it speaks of, and one with a sign before it:
            # "Here it is: Sommer2026! Please keep the password."
            joined = " " not in after or sentence[-1] == ":" and name is not _CODE_NAME
            told = before if " " not in before and before.endswith(("!", "?")) else ""
            if value.search(f"{sentence} {after if joined else ''}") or told and value.search(told):
                return True
            if below and _BELOW.search(f"{sentence} {after}"):
                if alone or _PASSWORD_NAME.search(sentence) and _WORD_ALONE.search(_next_line(text, after or sentence)):
                    return True
    return False


def _holds_secret(text: str) -> bool:
    """Whether the whole text holds a secret, by its own words or with one name for all of its kind."""
    # A wide gap tells the rules nothing and costs them time.
    short = _WIDE_GAP.sub(lambda gap: "\n\n" if "\n" in gap[0] else " ", text)
    named = _OTHER_NAMES.sub(lambda name: "password" if re.search("(?i)w[oö]rt", name[0]) else "passcode", short)
    # Twice for "It is for the till. It is butterfly.", and never as often as a hostile text asks for.
    for _ in range(2):
        named = _REFERS_BACK.sub(r"\1\2\1 ", named)
    named = _REFERS_ON.sub(r" \1", named)
    if named != short and (_names_secret(named) or _secret_in_lines(named)):
        return True
    return _names_secret(short) or _secret_in_lines(text)


def _secret_in_lines(text: str) -> bool:
    """Whether the form of a value gives a secret away, also one that line breaks or blank lines split."""
    if _secret_in_form(text):
        return True
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    joined = "".join(lines)
    if joined != text and _secret_in_form(joined):
        return True
    if len(lines) < 2:
        return False
    windows = ("".join(lines[start:start + _JOINED_LINES]) for start in range(len(lines)))
    return _secret_in_form("\n".join(windows))


def _is_private(text: str) -> bool:
    return any(pattern.search(text) for pattern in _PRIVATE)


def _clears_the_work(text: str) -> bool:
    """Whether a sentence claims a result that no record supports, or answers a question with yes."""
    if not _LETTERS.search(text):
        return False
    if _YES.match(text):
        return True
    stated, asked = [], False
    for sentence in _SENTENCE_END.split(text):
        if asked and (_YES.match(sentence) or _ANSWER.match(sentence)):
            return True
        request = _REQUEST.match(sentence)
        asked = request is not None
        stated.append(sentence[request.end():] if request else sentence)
    text = "\n".join(stated)
    return any(claim["denied"] is None for rule in (_CLEARANCE, _STATUS) for claim in rule.finditer(text))


def _can_be_the_value(sentence: str, also_words: bool = True) -> bool:
    """Whether a word or a number of the sentence can be the value of the secret that it, or a text beside it, names."""
    if _SPELLED_OUT.search(sentence):
        return True
    text = _COUNTS.sub(" ; ", sentence)
    if re.search(r"\d", text) or not also_words:
        return bool(re.search(r"\d", text))
    words = [*_ALPHABETIC.finditer(text)]
    before, end, ready = "", 0, False
    for match, after in zip(words, [*words[1:], None]):
        word = re.sub(r"(?:n't|'(?:s|re|ve|ll|d|m))\Z", "", match[0].lower().replace("’", "'"))
        behind = after[0].lower() if after else ""
        # A sign in front of the word breaks the tie to the article: "the new one: gallery".
        joined = text[end:match.start()] == "-" or not text[end:match.start()].strip()
        if word in _KNOWN_THINGS:
            opens = behind in _SEVERAL if not before else joined and (ready or before in _BEFORE_A_THING)
            if not opens and not (joined and _LISTED_WORD.match(word) and _NAMES_A_SECRET.search(before)):
                return True
            ready = word not in _BEFORE_A_VALUE
        elif word in _KNOWN_PERSONS:
            if not match[0][0].isupper() or behind not in ("bekannt", "known") and (
                    before in _BEFORE_A_VALUE or not joined or not before and behind in _BEFORE_A_VALUE):
                return True
            ready = False
        else:
            if len(word) > 2 and not (
                    word in _KNOWN_WORDS or _LISTED_WORD.match(word) or not _ONLY_LIKE_A_NAME.match(word) and any(
                        name.search(match[0]) for name in (_NAMES_A_SECRET, _NAMES_A_LOGIN, _CODE_NAME, _KEY_NAME))):
                return True
            ready = joined and word in _OF_A_THING and (ready or before in _BEFORE_A_THING)
        before, end = word, match.end()
    return False


def _names_a_secret(sentence: str) -> int:
    """Return 2 for a credential name or label, 1 for an ambiguous code or key, and 0 otherwise."""
    text = _NO_SECRET_NAME.sub(" ; ", sentence)
    if _NAMES_A_SECRET.search(text) or _LABEL.search(text):
        return 2
    if _OF_A_PROGRAM.search(text):
        return 0
    return 2 if _NAMES_A_LOGIN.search(text) else int(bool(_CODE_NAME.search(text) or _KEY_NAME.search(text)))


def _tell_a_secret(paragraphs: list[str], starts: Optional[set[int]] = None) -> set[int]:
    """Return the indices of possible values. The caller excludes the title from shared decisions."""
    sentences, items = [], 0
    first, last = set(), set()
    for number, paragraph in enumerate(paragraphs):
        if starts and number in starts:
            last.add(items)
            first.add(items + 1)
        if _NAME_AND_PARTS.match(paragraph):
            # Keep the exception for its own number. A barcode must not separate two neighbours.
            if not _names_a_secret(paragraph):
                continue
            paragraph = _UNREAD
        for item in _NEXT_ITEM.split(paragraph):
            parts = [part for part in _BREAK.split(item) if re.search(r"\w", part)]
            items += bool(parts)
            sentences += [(part, number, items, _names_a_secret(part)) for part in parts]
    named, coded = ({item for _, _, item, names in sentences if names == kind} for kind in (2, 1))

    def neighbours(names: set[int]) -> set[int]:
        # The earliest named end reaches every later start. The latest named start reaches every earlier end.
        # This checks all pairs without reading a long note again for each of the other notes.
        earliest = min(last & names, default=items + 1)
        latest = max(first & names, default=0)
        return {i for i in first if i > earliest} | {i for i in last if i < latest}

    beside_name, beside_code = neighbours(named), neighbours(coded)
    # "That is the new key" in a first item can refer back to the last item of any earlier part.
    refers = max(
        (i for part, _, i, name in sentences if name and i in first and _REFERS_BACK_TO.match(part)), default=0)
    told = set()
    for (part, number, item, names), (after, _, _, follows) in zip(sentences, [*sentences[1:], ("", 0, 0, 0)]):
        words, beside = len(_ALPHABETIC.findall(part)), {item - 1, item, item + 1}
        near = (
            names or words <= _FEW_WORDS and (named or coded) or beside & named or item in beside_name
            or follows and _REFERS_BACK_TO.match(after) or item in last and item < refers
        )
        # When only an ambiguous code or key is nearby, check long sentences for numbers, including spelled numbers.
        found = (
            (near or (beside & coded or item in beside_code) and not _OF_A_PROGRAM.search(part))
            and _can_be_the_value(part, also_words=bool(near))
            or _OPENS.search(part) and (_MIXED.search(part) or _can_be_the_value(part, also_words=False))
            or any(pattern.search(part) for pattern in _SHORT_SECRETS)
        )
        if found:
            told.add(number)
    return told


def _shown_paragraph(text: str) -> Optional[str]:
    """``text`` when the owner may read it, else None."""
    # The policy needs many seconds for one very long gap, so it gets the gap
    # shortened, with every character that occurs in it.
    checked = _LONG_GAP.sub(_short_gap, text)
    if _is_private(checked) or _clears_the_work(checked):
        return None
    return text if check_owner_text(checked, "planner_prose") == checked else None


def _name_holds_secret(text: str) -> bool:
    # An underscore can hide a credential label in a title or a stored filename.
    return (_holds_secret(text) or bool(_tell_a_secret([text]))
            or "_" in text and bool(_tell_a_secret([text.replace("_", " ")])))


def _shown_title(value: Any) -> str:
    title = owner_title(value)
    checked = unicodedata.normalize("NFC", title)
    claims = _INSTRUCTION.match(checked) is None and _clears_the_work(checked)
    hidden = claims or _is_private(checked) or _name_holds_secret(checked)
    return check_owner_text(None, "title") if hidden else title


# One entry for each file is read right, as KANBAN_GUIDANCE (agent/prompt_builder.py) teaches the workers: the stored
# file name with "(id 3)" behind it, for an earlier copy also a colon and a short reason. The owner decided that this
# is enough and accepts the limits below. A suggestion or the mark of an earlier copy can be missing or wrong there:
# - several files in one text, or a reason without a colon; a file called both final and old there can stay suggested
# - an id in an explanation without a colon, or a reason that goes on in another line
# - one giant entry that uses up the limit of characters that all works share; other works can lose their suggestions
# - a stored name that itself looks like an entry, or holds a key label that the shared title rule lets through
# - an invisible sign inside a file name; it can hide a password or a key from the check
# - unusual capital letters and made-up spellings, in entries and in file names
# Add no new forms or word lists for these limits.
# Only an explicit marker starts a list. A singular marker must repeat for each number.
# Prices, version numbers and references in the explanation without markers stay out.
_JOIN_IDS = r"(?:,\s*(?:and\s+)?|\s+and\s+)"
_ID_LIST = re.compile(
    rf"\b(?:ids\s+[0-9]+(?:{_JOIN_IDS}(?:id\s+)?[0-9]+)*|id\s+[0-9]+(?:{_JOIN_IDS}id\s+[0-9]+)*)", re.I)
_WHOLE_LIST = rf"(?:{_ID_LIST.pattern}|\({_ID_LIST.pattern}\))\s*"
# A whole list at the start of a line, up to its colon.
_LISTED_FILES = re.compile(rf"{_WHOLE_LIST}(?=:|$)", re.I)
_NAMED_FILE = re.compile(r"(.+?) \(id ([0-9]+)\)\s*(?=:|$)", re.I)
_ENTRY_IN_NAME = re.compile(rf"{_WHOLE_LIST}:", re.I)
# Everything before such an id can be a stored name, also with a blank too many or too few.
_ID_BEHIND_NAME = re.compile(r"(?<=.)\(\s*id\s+([0-9]+)\s*\)", re.I)
_JOINS_NEXT_LINE = re.compile(r"(?<![^\s,])and$", re.I)
_OPENING_WARNING = re.compile(r"\b(?:may not open|does not open|broken|wrong internal index)\b", re.I)
_DENIAL = re.compile(r"\b(?:not broken|no wrong internal index|no longer|isn't broken)\b", re.I)


def _unique_fields(pairs):
    record = dict(pairs)
    if len(record) != len(pairs):
        raise ValueError("duplicate field")
    return record


def _record(raw):
    if not isinstance(raw, str) or len(raw) > _MAX_METADATA_CHARACTERS:
        return None
    try:
        record = json.loads(raw, object_pairs_hook=_unique_fields)
    except (ValueError, RecursionError):
        return None
    return record if isinstance(record, dict) else None


def _attachment_number(digits):
    return int(digits) if len(digits) <= 19 and not digits.startswith("0") else None


def _opening(line, names):
    """The reference that opens a line, and its stored name: "" for a list, None for words that are no stored name.

    There is no answer for a line with two readings.
    """
    stored = [name for place in _ID_BEHIND_NAME.finditer(line)
              if (name := line[:place.start()].rstrip()) == names.get(_attachment_number(place[1]))]
    # A stored name can look like an entry itself. Then nothing tells whether the line means that entry or the name.
    if len(stored) > 1 or stored and _ENTRY_IN_NAME.search(stored[0]):
        return None
    # The list goes first, because a file name can run across the colon behind it and take the id of the reason.
    entry = _LISTED_FILES.match(line) or _NAMED_FILE.match(line)
    if stored:
        return entry if entry and entry[1] == stored[0] else None, stored[0]
    return entry, None if entry and entry.re is _NAMED_FILE else ""


def _references(line, names, *, use, continued):
    """The numbers in a line. One without a role is only mentioned, but it still contradicts a suggestion."""
    entry, name = _opening(line, names)
    reason = line[entry.end():] if entry else line
    # A reason can name the copy that the worker replaced. Never select part of a line.
    if use and (not entry or re.search(r"\bids?\b", reason, re.I)):
        return
    # A stored name can contain a warning or even another id. Only parse the reference and reason.
    # Other words in front of an id are prose. They can hold the reference that the line is about.
    matches = list(_ID_LIST.finditer(line, len(name or "")))
    caution = len(matches) == 1 and _OPENING_WARNING.search(reason) and not _DENIAL.search(reason)
    if re.search(r"\bids?\s+[^\s0-9]", reason, re.I):
        yield None, "unknown"
    # Behind an earlier copy the reason names the file that replaced it. That file is no earlier copy.
    # In prose only a single list that opens the line says what the line is about.
    clear = not continued and name is not None and (
        entry or not name and len(matches) == 1 and _ID_LIST.match(line))
    if entry:
        matches = [match for match in matches if match.end() <= entry.end()]
    for match in matches:
        # Never turn the prefix of a decimal or an alphanumeric token into a selection.
        if name is not None and re.match(r"[\w/-]|\.[0-9]", line[match.end():match.end() + 2]):
            yield None, "unknown"
            continue
        for digits in re.findall(r"[0-9]+", match[0]):
            yield _attachment_number(digits), None if not clear else "may_not_open" if caution else "earlier"


def _hint_lines(value, names, *, use):
    if isinstance(value, str):
        value = [value]
    elif isinstance(value, dict) and len(value) <= _MAX_ENTRIES:
        value = list(value.values())
    if (not isinstance(value, list) or len(value) > _MAX_ENTRIES
            or any(not isinstance(v, str) or len(v) > _MAX_ENTRY_CHARACTERS or not v.strip() for v in value)):
        return None
    lines = []
    for entry in value:
        listed = True
        for place, line in enumerate(filter(None, map(str.strip, entry.splitlines()))):
            # A worker can wrap a reason onto the next line. Its ID can name the draft that the final file replaces.
            # So only whole references without any other word or sign make a list that goes on in the next line.
            if use and not listed:
                return None
            bare = _JOINS_NEXT_LINE.sub("", line).rstrip().removesuffix(",").rstrip()
            opening = _opening(bare, names)
            if opening is None:
                return None
            reference, name = opening
            whole = reference and name is not None
            alone = whole and reference.end() == len(bare)
            # Behind the list a line counts only as an entry of its own, up to its colon.
            continued = place and not (whole and (listed or not alone))
            lines.append((bare if place and not use else line, continued))
            listed = listed and (alone or place and not bare)
    return lines


def _base_media_type(row):
    return (row["content_type"] or "").partition(";")[0].strip().lower()


# A filename also joins a label to more letters, and leaves out the sign inside it. The names of a password come from
# the rules for whole words. Short ones such as "pin" or "key" also stand inside harmless words, so they count only
# alone. "Pass" also counts in "Hauspass=4711", because the rules read it there only with a capital.
_GLUED_LABEL = re.compile(
    r"(?<![^\W\d_])(?:(?:pins|puk|tan|otp|cv[vc])(?![^\W\d_])|token(?!i[sz]|s\b)|secret(?!ar|i|ly))"
    r"|(?:token|secrets?)(?![^\W\d_])|pass(?=\s*[:=])|(?P<name>"
    r"(?:pass|kenn|zugangs|geheim|schlüssel|merk|lösungs|kode|anmelde|entsperr|zutritts)w[öo]rt"
    r"|(?:zugangs|anmelde)kennung|benutzerdaten(?!ban)|kennziffer|parole|passkey|entsperrmuster"
    r"|(?:security|sicherheits)(?:answer|question|antwort|frage(?!b[oö]gen))"
    r"|(?:secret|access|entry|unlock|recovery|seed|sign-?in|log-?in|watch)(?:word|phrase|number)|"
    + re.sub(r"\\b|\[- \]\??|(?<=\w)-(?=\w)", "", rf"{_OTHER_NAMES.pattern.removeprefix('(?i)')}|{_CREDENTIAL}")
    .replace("ß", "ss") + ")(?!(?<=key)(?:board|note))", re.I)


def _with_whole_labels(words: str) -> str:
    return _GLUED_LABEL.sub(lambda label: label[0] if label["name"] and len(label[0]) < 6 else " password ", words)


# "Product keywords" and the like only start with a label of two parts.
_NO_LABEL = re.compile(
    r"(?<=key)(?:word|visual)|(?<=secret)ar[yi]|(?<=token)i[sz][aei]|(?<=daten)b[aä]nk|(?<=question)naire")
# A short label counts only alone, so with capitals inside only the capital of the next word shows where it ends.
_SHORT_LABEL = re.compile(
    r"(?:(?<![^\W\d_])|(?<=[a-z])(?=[A-Z]))(?i:schl(?:ue|ü)ssel|pins?|puk|tan|otp|cv[vc]|key|pass|code|login|pwd?|wpa[23]?)"
    r"(?=[A-Z][a-z]|(?<=[a-z])[A-Z])")


def _with_joined_labels(words: str) -> str:
    """Read the labels without the signs between their parts, so that no sign decides whether a name holds a secret."""
    places = [place for place, letter in enumerate(words) if letter not in "- "]
    glued = "".join(words[place] for place in places)
    for label in reversed([*_GLUED_LABEL.finditer(glued)]):
        if len(label[0]) > 5 and not _NO_LABEL.match(glued, label.end()):
            words = f"{words[:places[label.start()]]} password {words[places[label.end() - 1] + 1:]}"
    return words


def _spelled_out(filename: str, with_labels=_with_whole_labels) -> str:
    """The secret rules read single words. A filename glues them together and often writes "ue" for "ü"."""
    words = re.sub(r"[._]+|(?<=[^\W\d_A-Z])(?=[A-Z])|(?<=[^\W\d_])(?=[0-9]{4})", " ", filename).casefold()
    # The "ae" in "annaentsperrwort" is no umlaut, so the labels are also read before the umlauts.
    words = re.sub("(?<!q)[aou]e", lambda pair: unicodedata.normalize("NFC", pair[0][0] + "\u0308"),
                   with_labels(words))
    return with_labels(words)


def _file_name_holds_secret(filename: str) -> bool:
    # A capital can start a new word or stand inside a label, so the name is also read in small letters.
    small = filename.casefold()
    parted = _SHORT_LABEL.sub(lambda label: f"{label[0].lower()} ", filename)
    return any(map(_name_holds_secret, {filename, _spelled_out(filename), _spelled_out(parted), small,
                                        _spelled_out(small), _spelled_out(small, _with_joined_labels)}))


def _selection(metadata, originals, names):
    """Check every suggestion. An unrelated older copy cannot invalidate a verified suggestion."""
    if metadata is None:
        return None
    roles = {}
    for key in ("use_attachments", "ignore_attachments"):
        if key not in metadata:
            continue
        use = key == "use_attachments"
        lines = _hint_lines(metadata[key], names, use=use)
        if lines is None or use and not lines:
            return None
        for line, continued in lines:
            refs = list(_references(line, names, use=use, continued=continued))
            if use and not refs:
                return None
            for number, role in refs:
                if number in roles:
                    return None
                row = originals.get(number)
                if row is None or role is None:
                    if use:
                        return None
                    continue
                if use:
                    filename = _clean(row["filename"])
                    media = _base_media_type(row)
                    if (media == "application/pdf" and filename.lower().endswith(".txt")
                            or media == "text/plain" and filename.lower().endswith(".pdf")
                            or re.search(r"\w@[\w.-]+\.\w", filename)
                            or _file_name_holds_secret(filename)):
                        return None
                roles[number] = "recommended" if use else role
    return roles


def _file_order(file, originals):
    number = int(file["attachment_id"])
    if file["role"] != "recommended":
        return 3, number
    media = _base_media_type(originals[number])
    return (0 if media == "application/pdf" else 1 if media.startswith("text/") else 2), number


def _available(root, row):
    """Only open the native original in its own task directory. Never read a document for a snapshot."""
    name, task = row["filename"], row["task_id"]
    if not all(isinstance(part, str) and part not in ("", ".", "..") and Path(part).name == part
               for part in (task, name)):
        return False
    if (len(name) > 200 or str(root / task / name) != row["stored_path"]
            or not 0 < row["size"] <= kanban_db.KANBAN_ATTACHMENT_MAX_BYTES):
        return False
    try:
        directory = os.open(root / task, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
            try:
                info = os.fstat(fd)
                return stat.S_ISREG(info.st_mode) and info.st_size == row["size"]
            finally:
                os.close(fd)
        finally:
            os.close(directory)
    except (OSError, ValueError):
        return False


def _receipt(row, events, root):
    if len(events) != 1:
        return None
    event, saved = events[0]
    if (event["task_id"] != row["task_id"] or saved.get("filename") != row["filename"]
            or type(saved.get("size")) is not int or saved["size"] != row["size"]
            or "by" not in saved or saved["by"] != row["uploaded_by"]
            or any(key.startswith("source_") for key in saved) or not _available(root, row)):
        return None
    return event, saved


def _declared_files(events):
    if len(events) != 1:
        return {}
    event, record = events[0]
    entries = record.get("inputs") if record else None
    if event["run_id"] is not None or not isinstance(entries, list) or len(entries) > inputs.MAX_INPUTS:
        return {}
    try:
        specs = inputs.parse_named_inputs([{"name": e["name"], "type": e["type"]} for e in entries])
    except (KeyError, TypeError, ValueError):
        return {}
    if inputs._declaration(specs) != record or any(type(e["n"]) is not int for e in entries):
        return {}
    return {e["file"]: (event["id"], inputs._MEDIA_TYPES[e["type"]][0]) for e in entries}


def _owner_sources(rows, receipts, declarations):
    """The store can rename a collision. Only the requested name binds the upload to the declaration."""
    declared = _declared_files(declarations)
    matches = defaultdict(list)
    for row in rows:
        number = row["id"]
        if row["uploaded_by"] != inputs.OWNER_UPLOADER or not receipts.get(number):
            continue
        event, saved = receipts[number]
        name = saved.get("requested_filename")
        if isinstance(name, str) and name in declared:
            before, media = declared[name]
            stem, suffix = name.rsplit(".", 1)
            stored = re.fullmatch(re.escape(stem) + r"(?: \([1-9][0-9]*\))?\." + suffix, row["filename"])
            if (stored and event["run_id"] is None and before < event["id"] and media == row["content_type"]
                    and row["size"] <= inputs.MAX_INPUT_BYTES):
                matches[name].append(number)
    return {numbers[0] for numbers in matches.values() if len(numbers) == 1}


def _file_row(row, role):
    return {"attachment_id": str(row["id"]), "created_at": _owner_timestamp(row["created_at"]), "role": role}


def _worker_run(work):
    written = work["written"]
    if len(written) != 1 or written[0]["kind"] not in ("completed", "review_requested"):
        return None
    step = written[0]
    # A recovered text can survive event cleanup. It cannot prove the order of the uploads.
    if step["length"] == _UNRECORDED:
        return None
    run = next((r for r in work["runs"] if r["id"] == step["run_id"]), None)
    if (not run or step["kind"] != run["outcome"] or not step["valid"] or run["ended_at"] is None
            or run["status"] != ("review" if step["kind"] == "review_requested" else "done")):
        return None
    # After an owner reopens a reviewed card its next worker can still have the reviewer's profile.
    claims = [s for s in work["steps"] if s["kind"] == "claimed" and s["id"] < step["id"]]
    if (not claims or claims[0]["run_id"] != run["id"] or not claims[0]["valid"] or claims[0]["phase"] != "ready"
            or any(s["run_id"] == run["id"] for s in claims[1:])):
        return None
    return {**run, "claimed": claims[0]["id"]}


def _file_group(work, rows, receipts, metadata, checks, uncertain):
    run = _worker_run(work)
    originals = {}
    for row in rows:
        number = row["id"]
        receipt = receipts.get(number)
        if not receipt:
            continue
        event, _ = receipt
        if (run and event["run_id"] == run["id"] and run["claimed"] < event["id"] < work["written"][0]["id"]
                and run["started_at"] <= row["created_at"] <= run["ended_at"] and number not in checks):
            originals[number] = row
    # A line can also name a file of an earlier round by its stored name.
    roles = None if uncertain or not run else _selection(
        metadata.get(run["id"]), originals, {row["id"]: row["filename"] for row in rows})
    files = []
    for row in rows:
        number = row["id"]
        role = "check" if number in checks else "unknown"
        if roles is not None and number in originals:
            role = roles.get(number, "other")
        files.append(_file_row(row, role))
    files.sort(key=lambda file: _file_order(file, originals))
    state = "unknown" if roles is None else "recommended" if "recommended" in roles.values() else "none"
    return {"completed_at": work["finished_at"], "files": files, "state": state}


def read_result_files(snapshot: dict) -> dict:
    """Check only the authorized snapshot's originals. A read failure leaves ordinary downloads intact."""
    project = snapshot["project"]
    answer = {"project_id": project["id"], "groups": [], "separate": [], "truncated": False}
    path = _listed_board_path(project["board"])
    if (not path.is_file() or snapshot["board"]["project_id"] != project["id"]
            or snapshot["board"]["slug"] != project["board"] or not 1 <= len(project["id"]) <= 128):
        return {**answer, "truncated": True}
    try:
        conn = _open_read_only_sqlite(path, label="kanban.db")
        # One broken record must not take the suggestions from the other works.
        conn.text_factory = lambda raw: raw.decode("utf-8", "replace")
        try:
            conn.execute("BEGIN")
            return _result_files(conn, snapshot, answer)
        finally:
            conn.close()
    except (OwnerWorkspaceError, sqlite3.Error, OSError, ValueError, TypeError, OverflowError):
        return {**answer, "groups": [], "separate": [], "truncated": True}


def _result_files(conn, snapshot, answer):
    project, board = snapshot["project"]["id"], snapshot["project"]["board"]
    root = (kanban_db.kanban_home() / "kanban" if board == kanban_db.DEFAULT_BOARD
            else kanban_db.board_dir(board)) / "attachments"
    root = root.resolve()
    visible = {task["id"]: task["event_revision"] for column in snapshot["columns"] for task in column["tasks"]}
    ids = json.dumps(list(visible))
    # Bound histories before decoding event JSON. A long history can contain many attempts on a single card.
    count, size = conn.execute(
        "SELECT count(*), coalesce(sum(bytes),0) FROM ("
        "SELECT length(CAST(payload AS BLOB)) AS bytes FROM task_events "
        "WHERE task_id IN (SELECT value FROM json_each(?)) LIMIT 4001)", (ids,)).fetchone()
    if count > 4000 or size > 4 * _MAX_BYTES:
        return {**answer, "truncated": True}
    tasks = conn.execute(
        "SELECT t.id, t.status, t.assignee, t.completed_at, coalesce(max(e.id),0) AS revision "
        "FROM tasks t LEFT JOIN task_events e ON e.task_id=t.id WHERE t.project_id=? AND t.task_kind='work' "
        "AND t.id IN (SELECT value FROM json_each(?)) GROUP BY t.id ORDER BY t.id", (project, ids)).fetchall()
    items = work_item_keys(conn, visible)
    followups = {row[0] for row in conn.execute(_REVIEW_FOLLOWUPS)}
    steps, runs, rows, receipts = (defaultdict(list) for _ in range(4))
    for step in conn.execute(_FILE_STEPS, (ids,)):
        steps[step["task_id"]].append(step)
    history = conn.execute(
        "SELECT task_id,id,profile,status,started_at,ended_at,outcome FROM task_runs "
        "WHERE task_id IN (SELECT value FROM json_each(?)) "
        "AND outcome IN ('completed','review_requested','changes_requested') ORDER BY id DESC LIMIT 4001",
        (ids,)).fetchall()
    if len(history) > 4000:
        return {**answer, "truncated": True}
    for run in history:
        runs[run["task_id"]].append(run)
    truncated = snapshot["truncated"]
    answer["truncated"] = truncated["attachments"] or truncated["tasks"] or len(tasks) != len(visible)
    attachments = {row["id"]: row for row in snapshot["attachments"] if row["source_attachment_id"] is None}
    for row in conn.execute(
            "SELECT a.*, t.status AS task_status FROM task_attachments a JOIN tasks t ON t.id=a.task_id "
            "WHERE t.project_id=? AND t.task_kind='work' AND a.source_attachment_id IS NULL "
            "ORDER BY a.created_at DESC, a.id DESC LIMIT ?", (project, _OWNER_PROJECT_MAX_ATTACHMENTS + 1)):
        # Downloads retain archived originals. Check their projections but omit them from visible work.
        if row["id"] <= 0 or _owner_project_attachment_projection(row) != attachments.pop(str(row["id"]), None):
            answer["truncated"] = True
            continue
        if row["task_status"] == "archived":
            continue
        if row["task_id"] not in visible:
            answer["truncated"] = True
            continue
        rows[row["task_id"]].append(row)
    if attachments:
        answer["truncated"] = True
    declarations = defaultdict(list)
    for event in conn.execute(
            "SELECT id,kind,task_id,run_id,payload FROM task_events WHERE kind IN ('attached',?) "
            "AND task_id IN (SELECT value FROM json_each(?))", (inputs.DECLARED_EVENT, ids)):
        saved = _record(event["payload"])
        if event["kind"] == inputs.DECLARED_EVENT:
            declarations[event["task_id"]].append((event, saved))
        elif saved and type(saved.get("attachment_id")) is int:
            receipts[saved["attachment_id"]].append((event, saved))
    works = []
    for task in tasks:
        card = task["id"]
        if not 0 <= task["revision"] <= 2**53 - 1:
            return {**answer, "truncated": True}
        if visible[card] != task["revision"]:
            answer["truncated"] = True
            continue
        if task["status"] != "done" or task["assignee"] == PLANNING_ROLE or not items[card]["current"]:
            continue
        work = _work_from_history(task, steps[card], runs[card])
        if not _is_review_card(task, work, followups):
            works.append((work["finished_at"] or "", card, work))
    works.sort(key=lambda item: item[:2], reverse=True)
    if len(works) > _MAX_RESULTS:
        answer["truncated"] = True
    groups = {card: work for _, card, work in works[:_MAX_RESULTS]}
    chosen = [work["written"][0]["run_id"] for work in groups.values() if len(work["written"]) == 1]
    metadata, size = {}, 0
    for number, raw in conn.execute(
            "SELECT id, CASE WHEN metadata IS NULL THEN '{}' WHEN length(metadata) <= ? THEN metadata ELSE '' END "
            "FROM task_runs WHERE id IN (SELECT value FROM json_each(?)) ORDER BY id DESC",
            (_MAX_METADATA_CHARACTERS, json.dumps(chosen))):
        size += len(raw)
        if size > _MAX_BYTES:
            answer["truncated"] = True
            break
        metadata[number] = _record(raw)
    by_card = {}
    # All rows are in memory. Do not hold the SQLite read lock during file checks.
    conn.execute("COMMIT")
    for task in tasks:
        card = task["id"]
        item = items[card]
        key = {"work_key": item["key"], "source_revision": task["revision"]}
        rows[card].sort(key=lambda row: row["id"])
        # No selection survives truncation. Repeated polls need not open any of these files.
        verified = {} if answer["truncated"] else {
            r["id"]: _receipt(r, receipts[r["id"]], root) for r in rows[card]}
        sources = _owner_sources(rows[card], verified, declarations[card]) if verified and item["current"] else set()
        reviewers = {s["run_id"] for s in steps[card] if s["kind"] == "claimed" and s["phase"] == "review"}
        reviewers.intersection_update(r["id"] for r in runs[card])
        checks = {n for n, receipt in verified.items() if receipt and receipt[0]["run_id"] in reviewers}
        worker_rows = []
        for row in rows[card]:
            number = row["id"]
            if card in groups and row["uploaded_by"] != inputs.OWNER_UPLOADER:
                worker_rows.append(row)
                continue
            role = "unknown"
            if not answer["truncated"]:
                if number in sources:
                    role = "owner_source"
                elif number in checks:
                    role = "check"
            answer["separate"].append({**key, **_file_row(row, role)})
        if card in groups:
            group = _file_group(groups[card], worker_rows, verified, metadata, checks, answer["truncated"])
            by_card[card] = {**key, **group}
    answer["groups"] = [by_card[card] for card in groups]
    return answer
