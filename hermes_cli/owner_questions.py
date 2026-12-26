"""The owner question rules: one copy, used by a worker that asks the owner.

A worker whose card cannot go on without the owner records one question on
its own card (owner answer plan, decisions S1 to S3 and card P1): the
question in plain words, 0 to 4 choices of one line each, and whether the
owner's own words are optional or required in the answer. A reviewer at its
review limit records its summary of its corrections as the question instead,
and the platform fixes that stop's two choices. A builder whose work needs one
more test file records its plain question and the path of that file (card
F2): the platform checks the path with card F1, fixes the one choice, and
records the path, the blob and the base as data, never as text. A card that a
delivery sent back and that needs one or two files outside its owned paths
asks for them the same way, with the stop ``files``: the platform checks the
paths with ``kanban_added_files``, fixes the two choices, and records the paths,
the blobs and the base as data, never as text.

:func:`declare_owner_question` records the question once, as the task event
``owner_question_declared`` (no schema migration), in the same write
transaction that holds the card ``needs_input`` with the question as its
reason. :func:`current_questions` reads back the question each card waits on
now, and :func:`decision_questions` serves it on the Decisions list (card P2).
:func:`accept_answer` records the owner's answer to it once, as the task event
``owner_answer_recorded``, comments it on the card and resumes the card, in
one write transaction (card P3).

A card the kernel blocked with the block kind ``transient`` stopped for a
short-lived reason, and nothing resumes it by itself. :func:`brief_stops`
finds each such card that still waits, and :func:`decision_questions` serves
it as the one question whether Raphael should continue it, with a fixed text
and one fixed choice (card P5). A worker cannot declare that stop: it is not
one of :data:`STOPS`.

Nor is the stop of a review finding, which :func:`declare_review_finding`
alone records (card 3a): the question is one finding, and the platform makes
its two to four choices from it. The answer also stores an owner rule (card 3b).
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import time
import unicodedata
from types import SimpleNamespace
from typing import Any

from hermes_cli.owner_text import check_owner_text

# The object tag and version of the declaration payload (S1).
OBJECT = "hermes.owner_workspace.owner_question"
SCHEMA_VERSION = 1
# The task event that records a card's question (S1).
DECLARED_EVENT = "owner_question_declared"
# The stops a worker declares: its own question, a reviewer at its review
# limit (S3), a builder that asks for one test file (card F2), or a card a
# delivery sent back that asks for one or two files. A stop without a
# declaration is the reader's to serve (S4, S5).
STOPS = ("question", "review_limit", "test_file", "files")
# Whether the owner's answer may or must hold the owner's own words (S1).
WORDS = ("optional", "required")
# The longest question and the longest choice, in code points (S2).
MAX_QUESTION_LENGTH = 500
MAX_CHOICE_LENGTH = 160
MAX_CHOICES = 4
# The most code points of the owner's own words in an answer (S7), served as ``words_limit``.
WORDS_LIMIT = 1000
# The choices of a review limit stop, in order; the worker cannot change them (S3).
REVIEW_LIMIT_CHOICES = (
    "Repair it once more with the reviewer's corrections.",
    "Stop this work and release nothing.",
)
# The one choice of a test file stop, fixed by the platform too (card F2).
TEST_FILE_CHOICES = ("Add this one check to this work.",)
# The two choices of a files stop, in order, fixed by the platform too; and the last line of a comment that answers No.
FILES_CHOICES = (
    "Allow the files this fix needs for this work.",
    "Do not allow them; the work stays inside its own files.",
)
FILES_NOT_ALLOWED_LINE = "The owner did not allow more files."
FILES_PATHS_REFUSAL = "the stop files needs the paths of one or two different files"
FILES_QUESTION_REFUSAL = "the question of the stop files must not name a requested path, a file name or the repository"
FILES_REPOSITORY_REFUSAL = (
    "the repository of the card could not be verified, so the question of the stop files cannot be checked; "
    "you may declare it again"
)
# The sentence of the refusal ``review_run``, the one code of card F2 that card F1 does not give.
REVIEW_RUN_SENTENCE = (
    "This work is in a review, so no check can be added to it and the work needs a replacement as before."
)
# The task event that records the owner's answer to one stop, and the author of
# the comment that gives the answer to the worker (card P3).
ANSWERED_EVENT = "owner_answer_recorded"
ANSWER_AUTHOR = "owner"
# The stop of a card the kernel blocked as ``transient``, served as one fixed question with one fixed choice (card P5).
BRIEF_STOP = "stopped_briefly"
BRIEF_TEXT = "This work stopped for a short-lived reason. Should Raphael continue it?"
BRIEF_CHOICES = ({"n": 1, "sentence": "Continue the work."},)
# The stop of work that the breaker gave up on: one choice, and words are optional.
GAVE_UP_STOP = "gave_up"
GAVE_UP_CHOICES = ({"n": 1, "sentence": "Try the work again."},)
# The stop of one review finding (card 3a). It stays out of STOPS: a worker's tool hands any other stop name to
# ``declare_owner_question``, which must refuse this one.
FINDING_STOP = "review_finding"
# The choices about a finding by kind, in the order the owner reads them: each opening takes the part of its kind, and
# the stop takes none. The kinds are those of ``owner_rules``, by which card 3b stores the answer.
FINDING_CHOICES = {
    "limit": "Accept it as a limit: ",
    "repair": "Repair it once more: ",
    "stop": "Stop this work and release nothing.",
    "scope": "Change what this work covers: ",
}
# The stop of a change whose turn in the merge queue ran out of time again. Only the queue records it
# (:func:`hold_for_deadline`), with fixed words; its card is no work, so its answer closes the card.
DEADLINE_STOP = "delivery_deadline"
DEADLINE_TEXT = (
    "This approved change did not reach the main version in time. A turn in the queue lasts at most three hours, "
    "and its turn ran out more than once. The approval and the files are still valid. What should happen now?"
)
DEADLINE_CHOICES = (
    "Put it at the end of the queue for one more turn. All checks and reviews still apply.",
    "Leave it out of the queue. It does not reach the main version until a new version is approved.",
)
_KEPT_KINDS = ("stop", "scope")  # an answer of these kinds keeps the card blocked (card 3b)
# The most cards one query reads, as the kernel's ``task_owner_waits`` batches its own reads.
_BATCH = 500


def _plain_text(value: Any, what: str, *, limit: int, sentence: bool) -> str:
    """*value* when it is 1 to *limit* code points of plain owner text.

    Without *sentence*, as for the question, it must hold a letter: marks,
    digits or spaces alone are not plain words. With *sentence*, as for a
    choice (S2), it must be one line that holds a letter or a digit: marks or
    spaces alone are refused. The sentences of a choice are not counted; the
    owner accepted that a choice can hold two sentences on one line.
    """
    if (
        not isinstance(value, str)
        or len(value) > limit
        or not any(char.isalpha() or (sentence and char.isdigit()) for char in value)
        or (sentence and value.splitlines() != [value])
        or check_owner_text(value, "planner_prose") != value
    ):
        shape = "one line of " if sentence else ""
        raise ValueError(
            f"{what} must be {shape}1 to {limit} characters in plain words, "
            "with no path, web address, id, secret or model name"
        )
    return value


NEXT_STEP = "Raphael cannot go on with this work in the way it was planned. What should it do?"
NEXT_CHOICES = (
    {"n": 1, "sentence": "Find another way that needs nothing more from me."},
    {"n": 2, "sentence": "Leave out the part that does not work, and finish the rest."},
)


def plain_question(kind: str, reason: Any) -> tuple[str, tuple, str]:
    """Keep an entire owner question or offer a choice the owner can make."""
    if kind == "needs_input":
        try:
            text = _plain_text(reason, "the question", limit=MAX_QUESTION_LENGTH, sentence=False)
        except ValueError:
            pass
        else:
            from agent.redact import redact_sensitive_text

            # The released app counts UTF-16 units in the reason and code points in the question.
            if (len(text.encode("utf-16-le")) <= 2 * MAX_QUESTION_LENGTH
                    and redact_sensitive_text(text, force=True, redact_url_credentials=True) == text):
                return text, (), "required"
    return NEXT_STEP, NEXT_CHOICES, "optional"


def plain_wait_text(kind: str, reason: Any) -> str:
    """A place that shows only a text has no other way to offer the choices."""
    text, choices, _words = plain_question(kind, reason)
    return "\n".join([text, *(f"{choice['n']}. {choice['sentence']}" for choice in choices)])


def plain_stop_refusal(task_id: str, kind: Any) -> str | None:
    """The tool error for a worker that stops its own card for the owner's input without a question, else ``None``."""
    if kind != "needs_input" or task_id != os.environ.get("HERMES_KANBAN_TASK"):
        return None
    from tools.kanban_ask_owner import _check_ask_owner_mode
    from tools.kanban_tools import _worker_run_id
    from tools.registry import tool_error

    # A declaration requires a dispatcher run. Keep the old path if the caller cannot make one.
    if not _check_ask_owner_mode() or (_worker_run_id(task_id) or 0) <= 0:
        return None
    # The goal-mode gate of kanban_block refuses capability, so name the way that this gate leaves open.
    technical = (
        "call kanban_complete and say what is missing; the completion judge decides."
        if os.environ.get("HERMES_KANBAN_GOAL_MODE") == "1"
        else "use the kind capability; the owner is then asked how to go on."
    )
    return tool_error(
        "The owner reads this and is not a programmer. Ask one question with kanban_ask_owner: "
        "plain words, and two to four choices when you can. If you lack a tool, a folder, an "
        f"account or a machine, {technical}"
    )


def _object_id(value: Any) -> bool:
    """Whether *value* is a git object name of 40 lower-case hexadecimal characters (SHA-1)."""
    return (
        isinstance(value, str) and len(value) == 40
        and all(char in "0123456789abcdef" for char in value)
    )


def _file_keys(path: Any, blob: Any, base: Any) -> dict:
    """The three keys a test file stop adds to the payload, or ``ValueError`` (card F2).

    The path must come back from ``normalize_owned_paths`` as it is. The blob
    and the base are 40 lower-case hexadecimal characters each: a SHA-256
    repository is not supported, and its stop is refused.
    """
    from hermes_cli import kanban_db

    try:
        canonical = kanban_db.normalize_owned_paths([path]) == [path]
    except ValueError:
        canonical = False
    if not canonical:
        raise ValueError("the path must be one canonical path relative to the root of the project")
    if not (_object_id(blob) and _object_id(base)):
        raise ValueError("the blob and the base must each be 40 lower-case hexadecimal characters")
    return {"path": path, "blob": blob, "base": base}


def _files_keys(paths: Any, blobs: Any, base: Any) -> dict:
    """The three keys a files stop adds to the payload, or ``ValueError``.

    The paths are one or two different strings that come back from
    ``normalize_owned_paths`` as they are; there is one blob for each path. The
    blobs and the base are 40 lower-case hexadecimal characters each.
    """
    from hermes_cli import kanban_added_files, kanban_db

    if not kanban_added_files.is_one_or_two_files(paths):
        raise ValueError(FILES_PATHS_REFUSAL)
    try:
        canonical = kanban_db.normalize_owned_paths(paths) == list(paths)
    except ValueError:
        canonical = False
    if not canonical:
        raise ValueError("each path must be one canonical path relative to the root of the project")
    if not (
        isinstance(blobs, (list, tuple)) and len(blobs) == len(paths)
        and all(_object_id(blob) for blob in blobs) and _object_id(base)
    ):
        raise ValueError("the base and the blob of each path must be 40 lower-case hexadecimal characters")
    return {"paths": list(paths), "blobs": list(blobs), "base": base}


def _declaration(
    stop: Any, question: Any, choices: Any, words: Any,
    path: Any = None, blob: Any = None, base: Any = None, paths: Any = None, blobs: Any = None,
) -> dict:
    """The S1 payload of a worker's question, or ``ValueError`` (S2, S3).

    A review limit stop ignores the worker's *choices* and *words*: it offers
    exactly :data:`REVIEW_LIMIT_CHOICES`, and the owner's words are optional.
    A test file stop does the same with :data:`TEST_FILE_CHOICES` (card F2),
    and it alone holds *path*, *blob* and *base*, as three more keys after the
    six. A files stop does the same with :data:`FILES_CHOICES`, and it alone
    holds *paths*, *blobs* and *base*, as three more keys after the six; the
    other stops leave them out.
    """
    if stop not in STOPS:
        raise ValueError('stop must be "question", "review_limit", "test_file" or "files"')
    question = _plain_text(question, "the question", limit=MAX_QUESTION_LENGTH, sentence=False)
    if stop != "question":
        fixed = {"review_limit": REVIEW_LIMIT_CHOICES, "test_file": TEST_FILE_CHOICES, "files": FILES_CHOICES}[stop]
        choices = [{"n": n, "sentence": sentence} for n, sentence in enumerate(fixed, start=1)]
        words = "optional"
    else:
        if not isinstance(choices, list) or len(choices) > MAX_CHOICES:
            raise ValueError(f"choices must be a list of 0 to {MAX_CHOICES} entries")
        for n, choice in enumerate(choices, start=1):
            if not isinstance(choice, dict) or set(choice) != {"n", "sentence"}:
                raise ValueError("each choice must be exactly an n and a sentence")
            if type(choice["n"]) is not int or choice["n"] != n:
                raise ValueError("choices must be numbered from 1 in order, with no gaps")
            _plain_text(
                choice["sentence"], f"the sentence of choice {n}",
                limit=MAX_CHOICE_LENGTH, sentence=True,
            )
        if words not in WORDS:
            raise ValueError('words must be "optional" or "required"')
        if not choices and words != "required":
            raise ValueError('a question with no choices must have words "required"')
        choices = [{"n": choice["n"], "sentence": choice["sentence"]} for choice in choices]
    declared = {
        "object": OBJECT,
        "schema_version": SCHEMA_VERSION,
        "stop": stop,
        "question": question,
        "choices": choices,
        "words": words,
    }
    if stop == "test_file":
        declared.update(_file_keys(path, blob, base))
    elif stop == "files":
        declared.update(_files_keys(paths, blobs, base))
    return declared


def _fold(text: str) -> str:
    return unicodedata.normalize("NFKC", unicodedata.normalize("NFKC", text).casefold())


# The scripts written with no spaces between words, or that glue a particle to the word before it.
_UNSPACED = ("CJK", "HIRAGANA", "KATAKANA", "HANGUL", "THAI", "LAO", "KHMER", "MYANMAR")


def _unspaced(char: str) -> bool:
    return unicodedata.name(char, "").startswith(_UNSPACED)


def _joins(edge: str, near: str) -> bool:
    """Whether *near*, the character beside a name whose edge character is *edge*, makes it part of a longer word."""
    return (near.isalnum() or near == "_") and not (_unspaced(edge) or _unspaced(near))


def _is_named(text: str, name: str) -> bool:
    """Whether one occurrence of *name* in *text* (both folded), overlapping ones too, stands as a whole word.

    A side is a boundary when no character, a character that is no letter, digit or underscore, or a letter of an
    unspaced script is beside it; a name whose own edge letter is of such a script needs none on that side, as it
    cannot be told from a longer word. A name that folds to nothing is skipped.
    """
    start = text.find(name) if name else -1
    while start != -1:
        end = start + len(name)
        if not (_joins(name[0], text[max(start - 1, 0):start]) or _joins(name[-1], text[end:end + 1])):
            return True
        start = text.find(name, start + 1)
    return False


def _refuse_names(conn: sqlite3.Connection, task_id: str, question: Any, paths: list[str]) -> None:
    """Refuse a question of the stop files that names a requested path, a file name or the card's repository.

    A name counts when it stands as a whole word of the question after NFKC and case folding (:func:`_is_named`).
    The paths and file names are compared first, with no git. Then the repository is read once, the way the delivery
    reads it, from the card's own workspace: a read that raises ends the declaration, and a read that gives no name
    refuses it, as the question cannot be checked. A question that is no text is left to ``_plain_text``.
    """
    if not isinstance(question, str):
        return
    from hermes_cli import kanban_delivery

    text = _fold(question)
    if any(_is_named(text, _fold(name)) for name in (*paths, *(path.rsplit("/", 1)[-1] for path in paths))):
        raise ValueError(FILES_QUESTION_REFUSAL)
    row = conn.execute("SELECT workspace_path FROM tasks WHERE id = ?", (task_id,)).fetchone()
    repository = kanban_delivery._origin_repository(kanban_delivery._repository(row[0] if row else None))
    if not repository:
        raise ValueError(FILES_REPOSITORY_REFUSAL)
    if _is_named(text, _fold(repository.rsplit("/", 1)[-1])):
        raise ValueError(FILES_QUESTION_REFUSAL)


def declare_owner_question(
    conn: sqlite3.Connection,
    task_id: str,
    stop: Any,
    question: Any,
    choices: Any,
    words: Any,
    *,
    board: str,
    expected_run_id: int,
    path: Any = None,
    paths: Any = None,
) -> None:
    """Record the worker's question on *task_id* and hold the card for the owner.

    For a worker's tool, on the worker's own current card of *board*. In one
    write transaction on *conn*: *question*, *choices* and *words* are checked
    by S2 and S3; one ``owner_question_declared`` event is written; and the
    card is held ``needs_input`` with the question as its reason through
    ``_block_task_within_txn``, only while *expected_run_id* is still the
    card's current run. ``kanban_task_blocked`` fires once the transaction
    committed, as ``block_task`` fires it.

    *expected_run_id* is required: the worker's run id from its dispatcher, a
    whole number of at least 1. Anything else, None or a bool included, is
    refused before the transaction opens, so a card that no worker claimed, or
    that a newer run claimed, is never held. *stop* is "question",
    "review_limit", "test_file" or "files"; *choices* is a list of 0 to 4 ``{"n",
    "sentence"}`` numbered from 1 in order; *words* is "optional" or
    "required". A card held now cannot declare; once it was resumed it may
    declare again. A refused run id, text or shape, or a card that cannot be
    held, raises ``ValueError`` with a plain message, and then nothing was
    written.

    The stop "test_file" (card F2) asks the owner to add one test file to the
    card: *path* is that file, and the question says in plain words which
    check it is. It ignores *choices* and *words*, and the first step that
    fails ends the call, before anything is written: the run id as above;
    *path* must be a string and text that can be written as UTF-8 (else
    ``not_canonical``); the run must not have been claimed from the review
    lane (``review_run``); and card F1 must accept the path, which reads
    git, so before the write transaction (the refusal reads
    ``<code>: <sentence>``). The transaction then reads the card's
    ``base_commit`` and records it with the path and the file's blob as
    ``path``, ``blob`` and ``base``, as data; the question is the card's
    reason and holds no path. A *path* with any other stop is refused.

    The stop "files" asks the owner to add one or two files to a card that a
    delivery sent back: *paths* is a list of one or two different
    strings, the exact files, and the question says in plain words what the
    fix needs. It ignores *choices* and *words* and goes through the same steps
    as "test_file" with ``kanban_added_files`` as the check, which reads git
    for every path before the write transaction. The question must not name a
    requested path, the name of a requested file or the card's repository
    (:func:`_refuse_names`, before anything is written); a card whose
    repository name cannot be verified is refused with
    :data:`FILES_REPOSITORY_REFUSAL`, as its question cannot be checked, and
    may declare again. The transaction checks
    once more that no other open card of the project owns one of the paths
    (``held_by_open_card``, the refusal of the early check), then records the
    card's ``base_commit`` with the paths and their blobs as ``paths``,
    ``blobs`` and ``base``, as data; the question holds no path. *paths* with
    any other stop is refused, and so is *path* with this one.
    """
    from hermes_cli import kanban_added_files, kanban_added_test_file, kanban_db

    if type(expected_run_id) is not int or expected_run_id < 1:
        raise ValueError(
            "the worker's run id is required: the whole number of at least 1 "
            "its dispatcher gave it"
        )
    if paths is not None and stop in STOPS and stop != "files":
        raise ValueError("the paths are only for the stop files")
    blob = blobs = None
    if stop == "test_file":
        if not isinstance(path, str):
            raise ValueError("the stop test_file needs the path of one test file")
        # No event may hold a name that is not UTF-8 text: a reader of the card would fail on it.
        try:
            path.encode("utf-8")
        except UnicodeEncodeError:
            raise ValueError(f"not_canonical: {kanban_added_test_file.SENTENCES['not_canonical']}") from None
        if kanban_db.run_claimed_from_review(conn, task_id, expected_run_id):
            raise ValueError(f"review_run: {REVIEW_RUN_SENTENCE}")
        checked = kanban_added_test_file.check_added_test_file(conn, task_id, path)
        if not checked.ok:
            raise ValueError(f"{checked.code}: {kanban_added_test_file.SENTENCES[checked.code]}")
        blob = checked.blob
    elif path is not None and stop in STOPS:
        raise ValueError("the path is only for the stop test_file")
    elif stop == "files":
        if not kanban_added_files.is_one_or_two_files(paths):
            raise ValueError(FILES_PATHS_REFUSAL)
        # No event may hold a name that is not UTF-8 text: a reader of the card would fail on it.
        try:
            for each in paths:
                each.encode("utf-8")
        except UnicodeEncodeError:
            raise ValueError(f"not_canonical: {kanban_added_files.SENTENCES['not_canonical']}") from None
        if kanban_db.run_claimed_from_review(conn, task_id, expected_run_id):
            raise ValueError(f"review_run: {kanban_added_files.SENTENCES['review_run']}")
        checked_files = kanban_added_files.check_added_files(conn, task_id, paths)
        if not checked_files.ok:
            raise ValueError(f"{checked_files.code}: {kanban_added_files.SENTENCES[checked_files.code]}")
        blobs = list(checked_files.blobs)
        _refuse_names(conn, task_id, question, paths)
    with kanban_db.write_txn(conn):
        base = None
        if stop in ("test_file", "files"):
            row = conn.execute("SELECT base_commit, project_id FROM tasks WHERE id = ?", (task_id,)).fetchone()
            base = row[0] if row is not None else None
            if stop == "files" and kanban_added_files.held_by_open_card(conn, task_id, row[1] if row else None, paths):
                raise ValueError(f"held_by_open_card: {kanban_added_files.SENTENCES['held_by_open_card']}")
        payload = _declaration(stop, question, choices, words, path, blob, base, paths, blobs)
        kanban_db._append_event(conn, task_id, DECLARED_EVENT, payload)
        blocked = kanban_db._block_task_within_txn(
            conn, task_id, reason=payload["question"], kind="needs_input",
            expected_run_id=expected_run_id,
        )
        if blocked is None:
            raise ValueError(
                f"task {task_id!r} cannot wait for the owner's answer: it is not "
                "running, or this run is not its current run"
            )
    kanban_db._fire_kanban_lifecycle_hook(
        "kanban_task_blocked",
        task_id,
        board=board,
        assignee=blocked["assignee"],
        run_id=blocked["run_id"],
        reason=payload["question"],
    )


def _finding_declaration(finding: Any, parts: Any) -> dict:
    """The declaration payload of one review finding, with its choices made from *parts*.

    A declaration is written and checked again by this one rule, so a
    recorded choice that the finding's own parts do not make is never served.
    ``parts`` and ``kinds`` stay private to the platform: the first lets a
    reader make the choices again, and by the second card 3b knows the kind
    of choice *n*, ``kinds[n - 1]``, although an absent part moves the numbers.
    """
    finding = _plain_text(finding, "the finding", limit=MAX_QUESTION_LENGTH, sentence=False)
    # An owner rule holds the finding on one line (``owner_rules.compose_owner_rule``), so card 3b could not store more.
    if finding.splitlines() != [finding]:
        raise ValueError("the finding must be one line")
    if not isinstance(parts, dict) or "repair" not in parts or not set(parts) <= {"limit", "repair", "scope"}:
        raise ValueError('the parts of a finding are "repair" and, only where they apply, "limit" and "scope"')
    kinds = [kind for kind in FINDING_CHOICES if kind == "stop" or kind in parts]
    choices = []
    for n, kind in enumerate(kinds, start=1):
        sentence = FINDING_CHOICES[kind]
        if kind in parts:
            sentence += _plain_text(parts[kind], f"the {kind} part", limit=MAX_CHOICE_LENGTH, sentence=True)
        choices.append({
            "n": n,
            "sentence": _plain_text(sentence, f"the sentence of choice {n}", limit=MAX_CHOICE_LENGTH, sentence=True),
        })
    return {
        "object": OBJECT,
        "schema_version": SCHEMA_VERSION,
        "stop": FINDING_STOP,
        "question": finding,
        "choices": choices,
        "words": "optional",
        "parts": {kind: parts[kind] for kind in kinds if kind in parts},
        "kinds": kinds,
    }


def _findings_handed_back(conn: sqlite3.Connection, task_id: str) -> bool:
    """Whether a reviewer delivered findings back on *task_id* at least once.

    The kernel's history keeps a delivery whatever its fields hold, and it
    raises on a record it cannot read as one. Neither shows that findings
    were delivered, so a delivery counts only with fields its writer could
    have written. A store that cannot be read raises.
    """
    from hermes_cli import kanban_db

    def is_text(value: Any) -> bool:
        return isinstance(value, str) and bool(value.strip())

    try:
        history = kanban_db._review_findings_history(conn, task_id)
    except (TypeError, ValueError, RecursionError):
        return False
    return any(
        delivery["fingerprints"] and all(is_text(each) for each in delivery["fingerprints"])
        and is_text(delivery["candidate_digest"])
        and type(delivery["attachment_id"]) is int and 1 <= delivery["attachment_id"] <= 2**63 - 1
        for delivery in history
    )


def declare_review_finding(
    conn: sqlite3.Connection,
    task_id: str,
    finding: Any,
    parts: Any,
    *,
    board: str,
    expected_run_id: int,
) -> None:
    """Record one review finding as the question on *task_id* and hold the card for the owner (card 3a).

    For the run that holds the card now, when it was claimed from review, or
    when a reviewer delivered findings back on this card before it. Internal:
    only ``kanban_ask_owner`` reaches it. One question is one finding, so that the
    owner's answer is about that finding alone; a second finding is asked
    after the first is answered.

    *parts* holds the words the choices are made from. ``repair`` is required.
    The run gives ``limit`` only when the finding can be accepted, and
    ``scope`` only when the repair needs another owned path, permission or
    cost. It decides both from the finding: the platform checks the text of a
    part and does not interpret what it means.

    The claim, the handback and the run are checked inside the write that
    records the finding, so no takeover can come between a check and the
    hold. A refusal raises ``ValueError``, and a read or a write that fails
    raises its own error; both leave nothing written and nothing fired.
    ``kanban_task_blocked`` fires once the transaction committed, as for
    :func:`declare_owner_question`.
    """
    from hermes_cli import kanban_db

    if type(expected_run_id) is not int or expected_run_id < 1:
        raise ValueError(
            "the worker's run id is required: the whole number of at least 1 "
            "its dispatcher gave it"
        )
    payload = _finding_declaration(finding, parts)
    with kanban_db.write_txn(conn):
        if not (
            kanban_db.run_claimed_from_review(conn, task_id, expected_run_id)
            or _findings_handed_back(conn, task_id)
        ):
            raise ValueError(
                f"task {task_id!r} cannot ask about a review finding: this run is not a "
                "review, and no review delivered findings back on the card"
            )
        kanban_db._append_event(conn, task_id, DECLARED_EVENT, payload)
        blocked = kanban_db._block_task_within_txn(
            conn, task_id, reason=payload["question"], kind="needs_input",
            expected_run_id=expected_run_id,
        )
        if blocked is None:
            raise ValueError(
                f"task {task_id!r} cannot wait for the owner's answer: it is not "
                "running, or this run is not its current run"
            )
    kanban_db._fire_kanban_lifecycle_hook(
        "kanban_task_blocked",
        task_id,
        board=board,
        assignee=blocked["assignee"],
        run_id=blocked["run_id"],
        reason=payload["question"],
    )


def _deadline_declaration() -> dict:
    return {
        "object": OBJECT, "schema_version": SCHEMA_VERSION, "stop": DEADLINE_STOP, "question": DEADLINE_TEXT,
        "choices": [{"n": n, "sentence": sentence} for n, sentence in enumerate(DEADLINE_CHOICES, start=1)],
        "words": "optional",
    }


def hold_for_deadline(conn: sqlite3.Connection, task_id: str) -> None:
    """Hold the queue's own new card *task_id* for the owner with the one question, in the caller's transaction."""
    from hermes_cli import kanban_db

    kanban_db._append_event(conn, task_id, DECLARED_EVENT, _deadline_declaration())
    if kanban_db._block_task_within_txn(
        conn, task_id, reason=DEADLINE_TEXT, kind="needs_input", expected_run_id=None, synthesize_run=False,
    ) is None:
        raise ValueError(f"task {task_id!r} cannot wait for the owner's answer")


def stop_at_review_limit(conn: sqlite3.Connection, task_id: str, reason: Any) -> None:
    """Hold *task_id* for the owner at its third review return since the owner's last answer.

    For ``kanban_db._request_changes_within_txn``, inside the write transaction
    that records the return (owner decision of 2026-12-16). The returns are the
    card's ``changes_requested`` events after its newest :data:`ANSWERED_EVENT`,
    or since it was created. From the third on, the card the return gave back
    to its builder, ``ready`` or ``todo`` while its parents are not done, is
    held as a reviewer at its review limit holds it: one :data:`DECLARED_EVENT`
    of the stop ``review_limit`` with :data:`REVIEW_LIMIT_CHOICES`, then the
    block ``needs_input`` with its question as the reason, and no run is made.
    The question is *reason* when S2 takes it, else the fixed stop sentence of
    the owner text policy. A card in any other state, as one that waits on its
    question already, is left as it is. Nothing fires after the commit; a read
    or a write that fails raises, and the caller's transaction rolls back with
    the return.
    """
    from hermes_cli import kanban_db

    row = conn.execute(
        "SELECT status, (SELECT COUNT(*) FROM task_events WHERE task_id = tasks.id AND kind = 'changes_requested' "
        "AND id > COALESCE((SELECT MAX(id) FROM task_events WHERE task_id = tasks.id AND kind = ?), 0)) "
        "FROM tasks WHERE id = ? AND task_kind = 'work'",
        (ANSWERED_EVENT, task_id),
    ).fetchone()
    if row is None or row[0] not in ("ready", "todo") or row[1] < 3:
        return
    try:
        payload = _declaration("review_limit", reason, None, None)
    except ValueError:
        payload = _declaration("review_limit", check_owner_text(None, "stop_reason_decision"), None, None)
    # The block holds only a ready or running card. The card passes through
    # ready inside this same transaction, so no other connection sees it there.
    conn.execute("UPDATE tasks SET status = 'ready' WHERE id = ?", (task_id,))
    kanban_db._append_event(conn, task_id, DECLARED_EVENT, payload)
    kanban_db._block_task_within_txn(
        conn, task_id, reason=payload["question"], kind="needs_input",
        expected_run_id=None, synthesize_run=False,
    )


def current_questions(
    conn: sqlite3.Connection, task_ids: list[str],
) -> dict[str, tuple[int, dict]]:
    """The question each of *task_ids* waits on now, with its stop's event id.

    The rule of ``owner_design_choices._waiting_declarations``. A declaration
    counts exactly while both are true: the card is blocked now with block
    kind ``needs_input``, by the kernel's own reading of the status changes it
    records (``task_owner_waits``); and the card's newest ``blocked`` event is
    the one the declaration wrote in its own transaction, its first after the
    declaration. So a resume ends a question for good, and a card blocked
    again has no current question until it declares again. Every event that
    leaves the card's status as it is leaves the question as it is too.

    Each entry is ``(id of that blocked event, payload as declared)``: the
    stop reference is computed from that id (S6), and the reader checks the
    payload again before it shows it (S2). Batched: a few queries for all of
    *task_ids* together, never one per card. They all read one snapshot, so
    a resume, claim or declaration that commits meanwhile never mixes two
    states: inside a transaction the caller holds already, which stays open;
    otherwise inside a read transaction opened and ended here, so a read-only
    connection serves too.
    """
    from hermes_cli import kanban_db

    own_transaction = not conn.in_transaction
    if own_transaction:
        conn.execute("BEGIN")
    try:
        held = [
            task_id for task_id, wait in kanban_db.task_owner_waits(conn, task_ids).items()
            if wait["kind"] == "needs_input"
        ]
        if not held:
            return {}
        declared: dict[str, dict] = {}
        hold: dict[str, tuple[int, dict]] = {}
        newest: dict[str, int] = {}
        for task_id, event_id, kind, payload in conn.execute(
            "SELECT task_id, id, kind, payload FROM task_events WHERE kind IN (?, 'blocked') "
            "AND task_id IN (" + ", ".join("?" for _ in held) + ") ORDER BY id",
            (DECLARED_EVENT, *held),
        ).fetchall():
            task_id = str(task_id)
            if kind == DECLARED_EVENT:
                declared[task_id] = json.loads(payload)
                continue
            newest[task_id] = int(event_id)
            if task_id in declared:
                hold[task_id] = (int(event_id), declared.pop(task_id))
    finally:
        if own_transaction and conn.in_transaction:
            conn.execute("ROLLBACK")  # a read keeps nothing
    return {
        task_id: current for task_id, current in hold.items() if current[0] == newest[task_id]
    }


def _stop_ref(profile: str, task_id: str, blocked_event_id: int) -> str:
    """The reference of one stop (S6): computed, never stored."""
    canonical = "\x00".join((profile, task_id, str(blocked_event_id)))
    return "stop_" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:32]


def _served_declaration(payload: Any) -> dict | None:
    """*payload* when the S2 and S3 checks still pass on it as declared, else None.

    A test file stop (card F2) passes again only with its path, blob and base
    as :func:`_file_keys` takes them, and a files stop only with its paths,
    blobs and base as :func:`_files_keys` takes them, after the six keys and in
    the order it was declared in, and with its schema version and its choice
    numbers as whole numbers: ``true`` and ``1.0`` are equal to 1 but are not
    1. Git is not asked: the check was made once, when it was declared. A
    review finding (card 3a) passes as strictly, and only when its choices and
    their kinds are those :func:`_finding_declaration` makes from its parts.
    """
    if not isinstance(payload, dict) or payload.get("object") != OBJECT:
        return None
    try:
        if payload.get("stop") == FINDING_STOP:
            checked = _finding_declaration(payload.get("question"), payload.get("parts"))
        elif payload.get("stop") == DEADLINE_STOP:
            checked = _deadline_declaration()
        else:
            checked = _declaration(
                payload.get("stop"), payload.get("question"), payload.get("choices"),
                payload.get("words"), payload.get("path"), payload.get("blob"), payload.get("base"),
                payload.get("paths"), payload.get("blobs"),
            )
    except ValueError:
        return None
    if checked != payload:
        return None
    if checked["stop"] in ("test_file", "files", FINDING_STOP, DEADLINE_STOP) and (
        list(checked) != list(payload)
        or type(payload["schema_version"]) is not int
        or any(type(choice["n"]) is not int for choice in payload["choices"])
    ):
        return None
    return payload


def _answered(conn: sqlite3.Connection, task_ids: list[str], profile: str) -> dict[str, set[str]]:
    """The ``stop_ref`` of each stop of *task_ids* that the owner has answered (card P3).

    A stop is answered when the card holds an ``owner_answer_recorded`` event
    with its ``stop_ref``. The answer covers one more ``blocked`` event: the
    park that :func:`accept_answer`'s own resume writes, instead of an
    ``unblocked`` event, when the card's route must be approved again
    (``kanban_db._pause_unpinnable_task``, ``reapproval_required`` in its
    payload). That park is the card's first ``blocked`` event after the
    answer to the stop before it, and while it stays the card's newest
    ``blocked`` event the stop is still the one the owner answered. Every
    other ``blocked`` event is a new stop: the next one after any release of
    the card, and each later block of the parked card. Read in the caller's
    snapshot.
    """
    blocked: dict[str, int] = {}  # each card's newest blocked event so far
    after_answer: set[str] = set()  # the cards whose newest event so far answers the stop of that blocked event
    answered: dict[str, set[str]] = {}
    for task_id, event_id, kind, payload in conn.execute(
        "SELECT task_id, id, kind, payload FROM task_events WHERE kind IN (?, 'blocked', 'unblocked', 'gave_up') "
        "AND task_id IN (" + ", ".join("?" for _ in task_ids) + ") ORDER BY id",
        (ANSWERED_EVENT, *task_ids),
    ).fetchall():
        task_id = str(task_id)
        if kind == ANSWERED_EVENT:
            stop_ref = json.loads(payload)["stop_ref"]
            answered.setdefault(task_id, set()).add(stop_ref)
            if task_id in blocked and stop_ref == _stop_ref(profile, task_id, blocked[task_id]):
                after_answer.add(task_id)
            continue
        if kind in ("blocked", "gave_up"):
            if task_id in after_answer:
                try:
                    park = json.loads(payload) if payload else {}
                except (TypeError, ValueError):
                    park = {}
                if isinstance(park, dict) and park.get("reapproval_required") is True:
                    answered[task_id].add(_stop_ref(profile, task_id, int(event_id)))
            blocked[task_id] = int(event_id)
        after_answer.discard(task_id)
    return answered


def brief_stops(
    conn: sqlite3.Connection, task_ids: list[str], profile: str,
) -> dict[str, dict[str, int]]:
    """The cards of *task_ids* that stopped briefly and wait on the owner now, each with its stop (card P5).

    A work card with the status ``blocked`` and the block kind ``transient``
    is a brief stop by the rule ``task_owner_waits`` applies to its own two
    kinds, with the kernel's two event lists read at each call: the card's
    newest event of ``_STOP_TRANSITION_EVENT_KINDS`` is a ``blocked`` event,
    and no event of ``_STOP_SUPERSEDING_EVENT_KINDS`` has a higher id. A
    ``gave_up`` stop never counts. A stop whose ``stop_ref`` the owner has
    answered (:func:`_answered`) is left out. Each entry is ``{"event_id",
    "since"}``: the id of that ``blocked`` event, which the ``stop_ref`` is
    made from for *profile*, and its ``created_at``, the time of the stop.

    Batched, and read inside the transaction the caller holds, so the reads of
    one call see one snapshot. A read that fails raises ``sqlite3.Error`` and
    serves no brief stop, where ``task_owner_waits`` would return nothing: an
    owner question must never drop out of the list unseen.
    """
    from hermes_cli import kanban_db
    from hermes_cli.kanban_delivery_deadline import held_for_time

    transitions = kanban_db._STOP_TRANSITION_EVENT_KINDS
    superseding = kanban_db._STOP_SUPERSEDING_EVENT_KINDS
    kinds = (*transitions, *superseding)
    stops: dict[str, dict[str, int]] = {}
    for start in range(0, len(task_ids), _BATCH):
        batch = task_ids[start:start + _BATCH]
        blocked = {
            str(row[0]): row[1] for row in conn.execute(
                "SELECT id, created_by FROM tasks WHERE task_kind = 'work' AND status = 'blocked' "
                "AND block_kind = 'transient' AND id IN (" + ", ".join("?" for _ in batch) + ")",
                batch,
            ).fetchall()
        }
        if not blocked:
            continue
        latest_stop: dict[str, tuple[int, str, int]] = {}  # each card's newest stop transition
        latest_superseding: dict[str, int] = {}
        for task_id, event_id, kind, created_at, payload in conn.execute(
            "SELECT task_id, id, kind, created_at, payload FROM task_events WHERE kind IN ("
            + ", ".join("?" for _ in kinds) + ") AND task_id IN ("
            + ", ".join("?" for _ in blocked) + ") ORDER BY id",
            (*kinds, *blocked),
        ).fetchall():
            task_id = str(task_id)
            if kind in transitions:
                latest_stop[task_id] = (int(event_id), kind, int(created_at))
                # The merge queue holds and releases this review itself: nothing here waits on the owner.
                if kind == "blocked" and held_for_time(blocked[task_id], payload):
                    del latest_stop[task_id]
            if kind in superseding:
                latest_superseding[task_id] = int(event_id)
        current = {
            task_id: (event_id, created_at)
            for task_id, (event_id, kind, created_at) in latest_stop.items()
            if kind == "blocked" and latest_superseding.get(task_id, 0) <= event_id
        }
        answered = _answered(conn, list(current), profile) if current else {}
        for task_id, (event_id, created_at) in current.items():
            if _stop_ref(profile, task_id, event_id) not in answered.get(task_id, ()):
                stops[task_id] = {"event_id": event_id, "since": created_at}
    return stops


def decision_questions(
    conn: sqlite3.Connection, task_ids: list[str], ctx: Any,
) -> dict[str, dict]:
    """The ``question`` object (plan 5.1) of each of *task_ids* that waits on the owner now.

    For the Decisions list read with ``owner_answer_v1`` (card P2), on a
    read-only connection to the cards' own store. *task_ids* are work cards
    the caller already found to hold no missing named input and no design
    options. A card that waits on the owner now (``task_owner_waits``) and
    whose current declaration passes S2 and S3 again is served as that
    declaration; a test file stop (card F2), a files stop and a review finding
    (card 3a) are served as an ordinary question: the stop ``question``, its
    question, its choices, optional words, and nothing of its paths, blobs,
    base, parts or kinds. A card whose current declaration fails them is left
    out, and its item stays today's.
    A plain stop takes its text and answer form from :func:`plain_question`.
    A card that stopped
    briefly (:func:`brief_stops`, card P5) is served as the stop
    :data:`BRIEF_STOP`: the fixed :data:`BRIEF_TEXT`, the one choice
    :data:`BRIEF_CHOICES` and optional words, whatever the card declared
    before. Each carries its ``stop_ref`` (S6), made from ``ctx.profile`` and
    the id of the card's newest ``blocked`` event. A card whose ``stop_ref``
    names a stop the owner has answered (:func:`accept_answer`, card P3;
    :func:`_answered`) is left out too, and its item, if it keeps one, stays today's. Batched,
    and read from one snapshot, as :func:`current_questions` is.
    """
    from hermes_cli import kanban_db
    from hermes_cli.owner_workspace import owner_stop_reason

    if not task_ids:
        return {}
    own_transaction = not conn.in_transaction
    if own_transaction:
        conn.execute("BEGIN")
    try:
        waits = kanban_db.task_owner_waits(conn, task_ids)
        brief = brief_stops(conn, task_ids, str(ctx.profile))
        declared: dict[str, tuple[int, dict]] = {}
        newest: dict[str, int] = {}
        answered: dict[str, set[str]] = {}
        if waits:
            declared = current_questions(conn, list(waits))
            newest = {
                str(task_id): int(event_id)
                for task_id, event_id in conn.execute(
                    # The newest of the two is the stop: an older one never ends a wait of the other kind.
                    "SELECT task_id, MAX(id) FROM task_events WHERE kind IN ('blocked', 'gave_up') AND task_id IN ("
                    + ", ".join("?" for _ in waits) + ") GROUP BY task_id",
                    list(waits),
                ).fetchall()
            }
            answered = _answered(conn, list(waits), str(ctx.profile))
    finally:
        if own_transaction and conn.in_transaction:
            conn.execute("ROLLBACK")  # a read keeps nothing
    served: dict[str, dict] = {}
    for task_id, wait in waits.items():
        if task_id not in newest:
            continue
        stop_ref = _stop_ref(str(ctx.profile), task_id, newest[task_id])
        if stop_ref in answered.get(task_id, ()):
            continue
        if wait["kind"] == GAVE_UP_STOP:
            stop, text = GAVE_UP_STOP, owner_stop_reason(wait["reason"])
            choices, words = GAVE_UP_CHOICES, "optional"
        elif task_id in declared:
            payload = _served_declaration(declared[task_id][1])
            if payload is None:
                continue
            stop, text = payload["stop"], payload["question"]
            if stop in ("test_file", "files", FINDING_STOP, DEADLINE_STOP):
                # The owner sees an ordinary question; the paths, blobs and base (card F2) and the parts and kinds
                # of a finding (card 3a) stay unserved.
                stop = "question"
            choices, words = payload["choices"], payload["words"]
        else:
            stop = "plain"
            text, choices, words = plain_question(wait["kind"], wait["reason"])
        served[task_id] = {
            "object": OBJECT,
            "stop": stop,
            "stop_ref": stop_ref,
            "text": text,
            "choices": [dict(choice) for choice in choices],
            "words": words,
            "words_limit": WORDS_LIMIT,
        }
    for task_id, stop in brief.items():
        served[task_id] = {
            "object": OBJECT,
            "stop": BRIEF_STOP,
            "stop_ref": _stop_ref(str(ctx.profile), task_id, stop["event_id"]),
            "text": BRIEF_TEXT,
            "choices": [dict(choice) for choice in BRIEF_CHOICES],
            "words": "optional",
            "words_limit": WORDS_LIMIT,
        }
    return served


class _NothingAdded(Exception):
    """Nothing was added: the transaction of the answer rolls back. Its argument is the result, else "not_waiting"."""


def _recorded_scope(conn: sqlite3.Connection, task_id: str, stop_event_id: int) -> list[str] | None:
    """The owned paths the kernel recorded for the card before the stop *stop_event_id*, or None when it recorded none.

    The newest ``created`` or ``review_requested`` event older than the stop that names the scope decides. A
    record that cannot be read as a list of paths raises ``_NothingAdded``, and None (no record, or a newest record
    that says "no scope") ends in the same way: the answer is "not_waiting".
    """
    from hermes_cli import kanban_db

    rows = conn.execute(
        "SELECT kind, CAST(payload AS BLOB) FROM task_events"
        " WHERE task_id = ? AND kind IN ('created', 'review_requested') AND id < ? ORDER BY id DESC",
        (task_id, stop_event_id),
    ).fetchall()
    for kind, raw in rows:
        if raw is None:
            continue
        try:
            payload = json.loads(str(raw, "utf-8"))
        except (ValueError, RecursionError):
            raise _NothingAdded from None
        if not isinstance(payload, dict):
            raise _NothingAdded
        key = "owned_paths" if kind == "created" else kanban_db._REVIEW_SCOPE_PATHS_KEY
        if key not in payload:
            continue
        paths = payload[key]
        if paths is None:
            return None
        if not isinstance(paths, list):
            raise _NothingAdded
        try:
            return kanban_db.normalize_owned_paths(paths)
        except ValueError:
            raise _NothingAdded from None
    return None


def kept_finding_filter() -> str:
    """SQL for a query of ``tasks``: omit each card that a stop or a scope answer to a finding keeps blocked (card 3b).

    The answer's rule is the record. A later stop, resume or move shows the item again, as does an unreadable record.
    """
    from hermes_cli import kanban_db

    moves = (*kanban_db._STOP_TRANSITION_EVENT_KINDS, *kanban_db._STOP_SUPERSEDING_EVENT_KINDS)
    return (
        " AND NOT EXISTS (SELECT 1 FROM task_events AS rule WHERE rule.task_id = tasks.id "
        "AND rule.kind = 'owner_rule_added' AND CASE WHEN json_valid(rule.payload) "
        f"THEN json_extract(rule.payload, '$.kind') IN {_KEPT_KINDS} END "
        "AND NOT EXISTS (SELECT 1 FROM task_events AS later WHERE later.task_id = rule.task_id "
        f"AND later.id > rule.id AND later.kind IN {moves}))"
    )


def _add_finding_rule(
    conn: sqlite3.Connection, task_id: str, question: dict, choice: int, kinds: list[str], words: str | None, now: int,
) -> tuple[str, bool]:
    """Store the rule of the answer to a finding; give the comment's last line, and if the card stays blocked (card 3b).

    Words that no rule can hold are "not_allowed" before any write; whatever else fails raises, so nothing is saved.
    """
    from hermes_cli.owner_rules import compose_owner_rule, record_owner_rule  # it imports this module's text checks

    kind, text, chosen = kinds[choice - 1], question["text"], question["choices"][choice - 1]["sentence"]
    try:
        compose_owner_rule(1, kind, text, chosen, words, added_at=now)
    except ValueError:
        raise _NothingAdded("not_allowed") from None
    stop = question["stop_ref"]
    rule = record_owner_rule(conn, task_id, stop_ref=stop, kind=kind, finding=text, choice=chosen, words=words, now=now)
    return f"Raphael added owner rule {rule['number']} to this work.", kind in _KEPT_KINDS


def _checked_lookups(conn: sqlite3.Connection, task_id: str) -> tuple[Any, tuple[int, dict] | None]:
    """What the lookups of an answer read through, and the current declaration, itself a checked read (card 3b).

    The kernel takes a failed read for a card that waits on nothing, so a checked read raises what it does not catch.
    """
    def execute(*statement):
        try:
            rows = conn.execute(*statement).fetchall()
        except sqlite3.Error as failed:
            raise RuntimeError("a lookup of the owner's answer failed") from failed
        return SimpleNamespace(fetchall=lambda: rows)

    checked = SimpleNamespace(execute=execute, in_transaction=conn.in_transaction)
    declared = current_questions(checked, [task_id]).get(task_id)
    finding = declared is not None and isinstance(declared[1], dict) and declared[1].get("stop") == FINDING_STOP
    return checked if finding else conn, declared  # the other stops keep their results


def accept_answer(
    conn: sqlite3.Connection, task_id: str, stop_ref: str, choice: int | None, words: str | None,
    *, owner: Any,
) -> str:
    """Record the owner's answer to the stop *stop_ref* of a stopped card.

    For the owner answer route (card P3), which resolved *task_id* through the
    owner's own Decisions list. In one write transaction on *conn*, and the
    first check that fails ends the call: the stop must still take an answer,
    with no missing named input, no design options waiting and a question
    :func:`decision_questions` serves, by the one rule it serves by; that
    question must be served for *stop_ref*; a *choice* that is given must be
    one it offers; and the answer must have the form it asks for, the
    owner's words when they are required and else a choice. The stop of a
    card that stopped briefly (:func:`brief_stops`, card P5) asks for its one
    choice and takes the owner's words as an option, so its answer is that
    choice, with or without words, and words with no choice are not allowed.
    One ``owner_answer_recorded`` event ``{stop_ref, choice, words_length,
    actor, answered_at}`` is written; ``owner`` comments on the card with the
    question, the choice and the words; and the card is resumed as
    ``unblock_task`` resumes it, to ``review`` when the stop came in a review.

    Returns "resumed", or "recorded" when the card is parked for re-approval
    instead; or "not_waiting" or "not_allowed", and then nothing was
    written. A stop takes one answer only. The answer to a card whose current
    declaration is the stop ``test_file`` (card F2) first needs the card's owned
    paths to be the scope the kernel recorded before the stop (see
    :func:`_recorded_scope`), else the call returns "not_waiting" and nothing
    was written; so it does for a card the kernel recorded no scope for (its
    history may be pruned), since nothing then shows that the list is still
    the one the stop was declared for. It then goes through the same checks,
    and card F3 checks the file again in this transaction, with
    the blob and the base the declaration named (git does not run here). When
    the check passes, ``add_owned_path`` adds the one path to the card's owned
    paths and records one ``owned_path_added`` event, the comment gets the last
    line "Owner added one owned path: ..." and the card is resumed; when no
    path can be added the call returns "not_waiting" and nothing was written.
    When the check refuses, the answer is recorded and the comment ends with
    the sentence of the refusal: no path is added, the card is not resumed, the
    call returns "recorded", the stop counts as answered and the card waits on
    its ordinary item again.

    The stop ``files`` is answered the same way, with the same scope check for
    both of its choices: choice 1 checks the files again with the blobs and the
    base the declaration named (:func:`kanban_added_files.check_added_files`),
    ``add_owned_path`` adds one file (the card may hold 63 paths before it) and
    ``add_owned_paths`` adds two (62 before them), and the comment ends with
    "Owner added these owned paths: ..."; when the writer adds nothing the call
    returns "not_waiting" and nothing was written. Choice 2 adds nothing, the
    comment ends with :data:`FILES_NOT_ALLOWED_LINE` and the card is resumed.
    An answer with no choice, or with words alone, matches neither: it returns
    "not_waiting".

    The answer to a review finding is its choice, with or without one line of words (card 3b). It also stores one owner
    rule, whose number ends the comment. A limit or a repair resumes the card. A stop or a scope keeps it blocked, off
    the Decisions list, and returns "recorded". A failed lookup for it, or of any declaration, raises: nothing is saved.

    Either answer to the merge queue's own question (:data:`DEADLINE_STOP`) archives its card, which holds no work, and
    returns "recorded": the queue reads the choice on its next pass.
    """
    from hermes_cli import kanban_added_files, kanban_added_test_file, kanban_db, kanban_owned_path_addition
    from hermes_cli.owner_design_choices import decision_design_options
    from hermes_cli.owner_named_inputs import decision_missing_inputs
    from hermes_cli.owner_workspace import _owner_timestamp

    now = int(time.time())
    try:
        with kanban_db.write_txn(conn):
            reads, declared = _checked_lookups(conn, task_id)
            if decision_missing_inputs(reads, [task_id]).get(task_id) or decision_design_options(reads, [task_id]):
                return "not_waiting"
            question = decision_questions(reads, [task_id], owner).get(task_id)
            if question is None or question["stop_ref"] != stop_ref:
                return "not_waiting"
            stop_name = declared[1].get("stop") if declared is not None else None
            if stop_name in ("test_file", "files"):
                recorded = _recorded_scope(conn, task_id, declared[0])
                # With no record of the scope, nothing shows that the list is still the one the stop was declared for.
                if recorded is None:
                    return "not_waiting"
                stored, storage = conn.execute(
                    "SELECT CAST(owned_paths AS BLOB), typeof(owned_paths) FROM tasks WHERE id = ?", (task_id,),
                ).fetchone()
                # The bytes of a BLOB are no list to the kernel, whatever they hold.
                try:
                    live = None if storage == "blob" else kanban_db._decode_owned_paths(
                        None if stored is None else str(stored, "utf-8"),
                    )
                except (ValueError, RecursionError):
                    live = None
                if live != recorded:
                    return "not_waiting"
            chosen = next((served for served in question["choices"] if served["n"] == choice), None)
            # A files stop is answered by one of its two choices: the owner's words alone match none of them.
            if (choice is not None or stop_name == "files") and chosen is None:
                return "not_waiting"
            # The form of the answer: the owner's words when the question requires them, else a choice.
            if (words if question["words"] == "required" else choice) is None:
                return "not_allowed"
            last, refused = None, False
            if stop_name == FINDING_STOP:
                last, refused = _add_finding_rule(conn, task_id, question, choice, declared[1]["kinds"], words, now)
            elif stop_name == "files" and choice == 2:
                last = FILES_NOT_ALLOWED_LINE
            elif stop_name == "files":
                paths, blobs, base = declared[1]["paths"], declared[1]["blobs"], declared[1]["base"]
                declared_blobs = dict(zip(paths, blobs))
                # Git does not run inside this transaction: the declaration is the one reader of the base.
                checked_files = kanban_added_files.check_added_files(
                    conn, task_id, paths,
                    read_base_entry=lambda _worktree, base_commit, candidate: (
                        ("100644", declared_blobs[candidate])
                        if base_commit == base and candidate in declared_blobs else None
                    ),
                )
                if not checked_files.ok:
                    last, refused = kanban_added_files.SENTENCES[checked_files.code], True
                elif (
                    # The check lets a card end at 64 paths: only the writer of one file takes a card that holds 63.
                    kanban_owned_path_addition.add_owned_path(
                        conn, task_id, paths[0], blob=checked_files.blobs[0], stop_ref=stop_ref,
                        actor=owner.actor, added_at=_owner_timestamp(now),
                    )
                    if len(paths) == 1
                    else kanban_owned_path_addition.add_owned_paths(
                        conn, task_id, paths, blobs=list(checked_files.blobs), stop_ref=stop_ref,
                        actor=owner.actor, added_at=_owner_timestamp(now),
                    )
                ):
                    last = kanban_added_files.added_line(paths, checked_files.blobs)
                else:
                    raise _NothingAdded
            elif stop_name == "test_file":
                path, blob, base = declared[1]["path"], declared[1]["blob"], declared[1]["base"]
                # Git does not run inside this transaction: the declaration is the one reader of the base.
                checked = kanban_added_test_file.check_added_test_file(
                    conn, task_id, path,
                    read_base_entry=lambda _worktree, base_commit, candidate: (
                        ("100644", blob) if base_commit == base and candidate == path else None
                    ),
                )
                if not checked.ok:
                    last, refused = kanban_added_test_file.SENTENCES[checked.code], True
                elif kanban_owned_path_addition.add_owned_path(
                    conn, task_id, path, blob=checked.blob, stop_ref=stop_ref,
                    actor=owner.actor, added_at=_owner_timestamp(now),
                ):
                    last = kanban_owned_path_addition.added_line(path, checked.blob)
                else:
                    raise _NothingAdded
            kanban_db._append_event(conn, task_id, ANSWERED_EVENT, {
                "stop_ref": stop_ref, "choice": choice,
                "words_length": len(words) if words is not None else 0,
                "actor": owner.actor, "answered_at": _owner_timestamp(now),
            })
            lines = [f"The owner answered: {question['text']}"]
            if chosen is not None:
                lines.append(f"Choice {choice}: {chosen['sentence']}")
            if words is not None:
                lines.append(words)
            if last is not None:
                lines.append(last)
            kanban_db.add_comment(
                conn, task_id, ANSWER_AUTHOR, "\n".join(lines), operation_key=f"owner_answer:{stop_ref}",
            )
            if stop_name == DEADLINE_STOP:  # the queue reads the answer; no worker ever runs this card
                conn.execute("UPDATE tasks SET status = 'archived' WHERE id = ?", (task_id,))
                kanban_db._append_event(conn, task_id, "archived", None)
                return "recorded"
            if refused:
                return "recorded"
            resumed = kanban_db._unblock_task_within_txn(conn, task_id, now)
    except _NothingAdded as nothing:
        return next(iter(nothing.args), "not_waiting")
    return "resumed" if resumed else "recorded"
