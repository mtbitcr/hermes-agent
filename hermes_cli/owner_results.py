"""The owner's current finished work, for the authorized Project snapshot.

A client that names ``owner_results_v1`` gets each finished task's own words,
its open printing questions and its limits. The words come from a worker, so
nothing in them is trusted: what the owner must not see is left out, and a
fixed sentence says so. No sentence here says that a work is safe to use.
"""

from __future__ import annotations

import json
import re
import sqlite3
import unicodedata
from typing import Any, Optional

from agent import redact
from hermes_cli.kanban_work_items import work_item_keys
from hermes_cli.owner_project_summary import PLANNING_ROLE
from hermes_cli.owner_text import OWNER_TEXT_POLICY, check_owner_text
from hermes_cli.owner_workspace import (
    REVIEW_REQUIREMENT_REFUSED_ASSIGNEES,
    OwnerWorkspaceError,
    _listed_board_path,
    _open_read_only_sqlite,
    _owner_timestamp,
    owner_title,
)
from tools.ansi_strip import sanitize_display_text, strip_default_ignorables
from tools.threat_patterns import INVISIBLE_CHARS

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
_STEPS = (
    "SELECT kind, run_id, created_at, json_extract(data, '$.result_len') AS length, "
    "json_extract(data, '$.summary') AS words, json_extract(data, '$.fields') AS fields, "
    "json_extract(data, '$.expected_status') AS origin, "
    "CASE WHEN kind IN ('completed', 'edited') THEN 'done' WHEN kind = 'review_requested' THEN 'review' "
    "WHEN kind IN ('blocked', 'gave_up') THEN 'blocked' WHEN kind IN ('changes_requested', 'review_reopened', "
    "'promoted_manual', 'specified', 'decomposed') THEN 'ready' "
    "WHEN json_extract(data, '$.action') = 'postpone' THEN 'scheduled' "
    "ELSE coalesce(json_extract(data, '$.to_status'), json_extract(data, '$.resume_status'), "
    "json_extract(data, '$.source_status'), json_extract(data, '$.status'), 'ready') END AS phase "
    "FROM (SELECT *, CASE WHEN json_valid(payload) THEN payload END AS data FROM task_events WHERE task_id = ?) "
    "WHERE json_extract(data, '$.reapproval_required') IS NULL AND (kind IN ('created', 'claimed', 'review_requested', 'changes_requested', 'review_reopened', 'promoted', "
    "'promoted_manual', 'blocked', 'gave_up', 'unblocked', 'specified', 'decomposed', 'status', "
    "'descendant_invalidated', 'owner_move', 'owner_project_plan_change', 'completed') "
    "OR kind = 'edited' AND json_extract(data, '$.result_len') IS NOT NULL) ORDER BY id DESC"
)
# Columns in which finished work can wait. In every other one a worker has the card.
_WAITING = ("done", "review", "blocked", "scheduled", "triage")
# A text is on record, but nothing tells whether it is the current one.
_UNKNOWN = {"kind": "unknown", "run_id": None, "length": None, "words": UNCONFIRMED_NOTE, "fields": None}
# The length of a result whose own step the clean-up of old events took.
_UNRECORDED = -1

# The end of a sentence. A line that goes on in the next one is none.
_SENTENCE_END = re.compile(r"(?<=[.!?:;])(?<!\s\w\.)\s+|(?<!\s)\s+[–—]\s+|\n(?![a-zäöüß])")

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
# "password", so that its rules stay as fast as they are. Only its capitals tell a TAN from the colour "tan".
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
_NO_VALUE = (
    r"(?:not?|none|never|now|still|already|only|the|an?|your|our|my|in|on|at|for|from|to|of|by|and|or|if|that|which|when"
    r"|is|are|was|has|you|we|it|here|there|below|above|once|twice|again|first|page|field|form|box|prompt|hint|please|see|ask"
    r"|missing|unknown|known|secret|correct|wrong|right|empty|hidden|safe|private|optional|new|old|gone|lost|valid|invalid"
    r"|strong|weak|easy|simple|long|short|open|set|different"
    r"|nicht|nie|noch|nur|schon|jetzt|bitte|siehe|frag|der|die|das|dem|den|ein|eine|kein|keine|dein|deine|mir|dir|ihr|uns|euch"
    r"|im|am|an|auf|aus|bei|für|von|vom|zum|zur|und|oder|wenn|wie|hier|dort|weg|seite|feld|abfrage|pflicht"
    r"|falsch|richtig|korrekt|neu|alt|geheim|sicher|leer|offen|lang|kurz|einfach|stark|schwach|gleich|unbekannt|bekannt"
    r"|fehlt|steht|liegt|gilt|geht|kommt|kommst|öffnet|wird|will"
    r"|(?-i:[a-zäöüß]+(?:ed|ing|iert|bar|lich|ig)|(?:un)?(?:ge|ver|be|ent|er|hinter|an|auf|ein|aus|ab|vor|zu)[a-zäöüß]+(?:t|en)"
    r"|öffnen|starten|schützen|sichern|ändern))(?![\w-])"
)
_UNIT = (
    r"(?:uhr|h|am|pm|min\w*|sek\w*|sec\w*|cm|mm|m|ml|l|g|gramm|dag|kg|kb|mb|gb|px|pt|bytes?|zeichen|characters?|eur|euro|€|%"
    r"|x|mal|times|stück|kuchen|cakes|personen|people|pages|seiten|words|wörter|exemplare\w*|copies)\b"
)
_CREDENTIAL_WORD = re.compile(rf"(?i){_CREDENTIAL}")
# The value of a credential in the same sentence: letters and digits in one
# word, or a number that is no date, price, year or amount. The quotes before it
# are never given back: each one that is would search the rest of the word again.
_CREDENTIAL_VALUE = re.compile(
    rf"(?ix) (?<!\S)[\"'„“‚(]*+(?: (?!\d[\d.,:/×x-]*{_UNIT}) (?!wpa\d\b) (?=\S*\d)(?=\S*[^\W\d_])\S{{4,}}"
    rf" | (?<!\bin\s)(?<!\bim\s)(?<!\bseit\s)(?<!\bsince\s)(?<!\bab\s)(?<!\bvon\s)(?<!\bfrom\s)(?<!\bbis\s)"
    rf"   (?<!\buntil\s)(?<!\bby\s)(?<!\bof\s)(?<!\bjahr\s)(?<!\byear\s)(?<!\bwurde\s)"
    rf"   \d{{4,}}\b(?![.,:/-]\d)(?!\s*{_UNIT}) )"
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
_SPOKEN_CODES = [
    re.compile(rf"(?ix) {pattern}")
    for pattern in (
        # A code of digits that is no picture and no voucher.
        rf"(?<!\w)(?<!\bqr[-\s])(?<!rabatt[-\s])(?<!gutschein[-\s])(?<!discount[-\s])(?<!voucher[-\s])"
        # Up to five words can say where it belongs: "the code at the back door is".
        rf"(?:(?:zahlen)?codes?|alarmanlage)\b"
        rf"(?:(?:[^\S\n]{{1,8}}+[\w-]{{1,30}}+){{1,5}}?(?=[^\S\n]{{0,8}}+[:=]|[^\S\n]{{1,8}}+{_GIVES}))?"
        rf"[\s-]*(?:{_GIVES}\s*)?(?:[:=]\s*)?[\"'„“‚]*+\d(?:[^\S\n]?\d){{3,}}\b(?!\s*{_UNIT})",
        # The code before its name.
        r"\b\d{4,}+[\"'“”’]*+[^\S\n]{1,8}+(?:(?:is|ist)\s(?:der|the|your|our|dein|unser)|als|as(?:\sthe)?)\scode\b",
        # A key or an access that is given like a password, or as the digits of a Wi-Fi password. This rule
        # can start again and again inside one long word, so it looks ahead over a bounded length only, and
        # its gaps give nothing back: two of them can hold the same spaces.
        r"\b(?:(?:keys?|pass|(?:schlüssel|w-?lan|wi-?fi|zugang)\b(?:[^\S\n]*+[\w-]{1,30})?)\s*+[:=]\s*+"
        r"|(?:keys?|schlüssel)[^\S\n]{1,8}+(?:is|ist|lautet|are|sind|lauten)[^\S\n]{1,8}+)[\"'„“‚]*+"
        r"(?:\d{8,}|(?=\S{0,200}\d)(?=\S{0,200}[^\W\d_])\S{4,})",
    )
]
# Redaction also masks a telephone number, which hides its paragraph and not
# the whole text.
_TELEPHONE = re.compile(r"\+[1-9]\d{6,14}(?![A-Za-z0-9])")
# A secret that begins a line and goes on over this many lines is still found.
_JOINED_LINES = 8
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
        # longer text is refused by its length alone.
        checked = sum(len(text) for text in work[3] if len(text) <= _MAX_SOURCE_CHARACTERS)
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
    metadata = {}
    for run_id in sorted({*own, *edited} - {None}):
        # In the run of an earlier completion its old questions are among the new ones.
        earlier = run_id in edited and (run_id < first if first is not None else any(
            step["kind"] == "completed" and step["run_id"] == run_id for step in work["steps"]))
        run = conn.execute(_RUN_TEXTS, (run_id, task["id"])).fetchone()
        saved = "" if earlier else run["metadata"] if run is not None else None
        if saved is not None:
            metadata[run_id] = saved
    if work["written"][-1] is _UNKNOWN and not metadata.keys() & {*own}:
        # Questions may be among what was saved, so the owner is not told that
        # there are none: an empty text counts as metadata nobody can read.
        return [""]
    return [*metadata.values()]


def _result(task, key, work, texts, metadata, sentences) -> dict:
    notes, warnings = [], [*sentences]
    for text in dict.fromkeys(texts):
        shown, flags = _shown_note(text)
        warnings += flags
        if shown and shown not in notes:
            notes.append(shown)
    checks, limits, flags = _details(metadata)
    return {
        "title": _shown_title(task["title"]),
        "work_key": key,
        "completed_at": work["finished_at"],
        "notes": notes,
        "checks": checks,
        "limits": limits,
        "warnings": list(dict.fromkeys([*warnings, *flags, NO_TEST])),
    }


def _shown_note(text: str) -> tuple[str, list[str]]:
    if len(text) > _MAX_SOURCE_CHARACTERS:
        return "", [LONG_NOTE]
    text = _clean(text)
    if _holds_secret(text):
        return "", [HIDDEN_NOTE]
    shown, flags = "", []
    parts = _BLANK_LINES.split(text)
    allowed = {}
    for gap, paragraph in zip(["", *parts[1::2]], parts[::2]):
        joined = f"{shown}{gap}{paragraph}" if shown else paragraph
        if len(joined) > _MAX_NOTE_CHARACTERS:
            return shown, [*flags, LONG_NOTE]
        if paragraph not in allowed:
            allowed[paragraph] = _shown_paragraph(paragraph) is not None
        if not allowed[paragraph]:
            flags.append(HIDDEN_NOTE)
        else:
            shown = joined
    return shown, flags


def _details(metadata: list[str]) -> tuple[list[str], list[str], list[str]]:
    found = []
    for text in metadata:
        try:
            details = json.loads(text) if len(text) <= _MAX_METADATA_CHARACTERS else None
        except (ValueError, RecursionError):
            details = None
        if not isinstance(details, dict):
            return [], [], [UNREADABLE_DETAILS]
        found.append(details)
    checks, checks_flag = _entries(
        [details.get("owner_to_check_before_printing") for details in found], NO_CHECKS, PARTIAL_CHECKS)
    limits, limits_flag = _entries([details.get("limits") for details in found], NO_LIMITS, PARTIAL_LIMITS)
    return checks, limits, [*checks_flag, *limits_flag]


def _entries(lists: list, missing: str, partial: str) -> tuple[list[str], list[str]]:
    texts: list[str] = []
    for value in lists:
        if value is not None:
            entries = value if isinstance(value, list) else [None]
            texts += [_clean(entry) if isinstance(entry, str) else "" for entry in entries]
    if not texts:
        return [], [missing]
    whole = "\n".join(texts)
    if len(whole) > _MAX_SOURCE_CHARACTERS or _holds_secret(whole):
        return [], [partial]
    texts = list(dict.fromkeys(texts))
    shown = [
        text for text in texts[:_MAX_ENTRIES]
        if text and len(text) <= _MAX_ENTRY_CHARACTERS and _shown_paragraph(text)
    ]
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


def _holds_secret(text: str) -> bool:
    """Whether the whole text holds a secret, also one that line breaks or blank lines split."""
    named = _OTHER_NAMES.sub("password", text)
    if named != text and _holds_secret(named):
        return True
    if any(pattern.search(text) for pattern in _SPOKEN_CODES):
        return True
    if _CREDENTIAL_WORD.search(text):
        sentences = _SENTENCE_END.split(text)
        if any(pattern.search(text) for pattern in _SPOKEN_SECRETS) or any(
            # A single word behind the sentence can be the value it speaks of.
            _CREDENTIAL_WORD.search(sentence) and _CREDENTIAL_VALUE.search(f"{sentence} {'' if ' ' in after else after}")
            for sentence, after in zip(sentences, [*sentences[1:], ""])
        ):
            return True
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


def _shown_paragraph(text: str) -> Optional[str]:
    """``text`` when the owner may read it, else None."""
    # The policy needs many seconds for one very long gap, so it gets the gap
    # shortened, with every character that occurs in it.
    checked = _LONG_GAP.sub(_short_gap, text)
    if _is_private(checked) or _clears_the_work(checked):
        return None
    return text if check_owner_text(checked, "planner_prose") == checked else None


def _shown_title(value: Any) -> str:
    title = owner_title(value)
    checked = unicodedata.normalize("NFC", title)
    claims = _INSTRUCTION.match(checked) is None and _clears_the_work(checked)
    return check_owner_text(None, "title") if claims or _is_private(checked) or _holds_secret(checked) else title
