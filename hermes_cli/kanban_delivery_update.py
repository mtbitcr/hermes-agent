"""Card 3 (kanban.delivery.exact_base): a delivery row the arm left base_moved, brought up to date on main.

Main moved past an approved head H, so card 2's arm sent nothing and recorded base_moved. That approval covers H
on its reviewed base only; it never merges anything else. Here main is read as GitHub holds it now and its objects
fetched with the fenced fetch worktree_start uses, into refs/remotes/origin/main of the source card's project folder
only, so no checkout moves; a failed fetch leaves the row base_moved, and the next pass reads main again. The
update is then computed without touching any checkout: ``git merge-tree --write-tree`` of that main and H, and
``git commit-tree`` of that tree with H and main as its two parents. Before anything is created, the update must
change the same set of paths relative to main as H did relative to its reviewed base, and nothing outside the source
card's owned paths. When H continues an earlier delivery, its reviewed base the head of a delivery of a task_links
parent of its card or of a card its card replaced, the change is measured from where the chain started, which main
and H must both hold. Card B: an update git merged with no conflict, while main changed none of the source card's
owned paths since that start, test files included, is clean and makes no card. The write transaction that checks
those paths records it in the source card's ``delivery_updated`` event, ``clean`` true, naming H, main and the
updated head, beside a delivery row of the source card at the updated head. Only through that record does the publish
fence move H's pull request to the updated head by a fast-forward, H being its first parent; CI, the tier's review
cards, the arm and the merge then each run at exactly that head, which is never reported as reviewed. When main
moves again, the row at that head is updated the same way, main's change still measured from H's approved start; its
record names H as head and the head before as ``previous_update_head``, the first parent the fence requires. Such a
later update is clean only while H itself passes the approval proof the publish fence applies to it, so once the
kernel's event retention removed H's review, every later update makes the update card, whatever the chain shows.
Otherwise one update card is made per source card, H and main, through the card creation of
:func:`hermes_cli.kanban_delivery._continuation`: a task_links child of the source card for its builder, with the
source's tier, route, effort, policy lock, owner receipt binding, risk tier and review requirement, on a branch at
the updated head. Its builder hands that head over unchanged through the normal completion, so the kernel's own
reviewer nomination and route pins apply, and only its own approval merges it. As that completion hands over only
committed changes since the card's recorded base, the base _continuation records, the updated head, is then moved
to main in the same transaction: the handover is exactly the approved paths on main. The kernel's
``delivery_updated`` event of the source card, written in the transaction that creates the card, is the one record
of it: an existing update card is accepted only through that event, never through a task's caller-chosen fields.
The row is then final, ``updated``, and :func:`hermes_cli.kanban_delivery._replaced` closes its pull request once
the update is published. Another set of paths goes back to the builder through H's continuation card instead. So
does a conflict, unless git's merged tree passes the same checks and git's own messages, never the merged files, name
only content conflicts, each in a file inside the approved and owned paths: then the update card is made the same way
on that tree, which holds those files as git marked them, its body names them for its builder to resolve and nothing
else, and its delivery_updated event names them as ``conflicts``. Every text written here, each card body, return
reason and commit message, names H and its reviewed base only as the kernel's approval record of the source card names
them, never as the chain of clean records or the row's head would: past H, the row's head is named only as the
delivered head, on the main it was built on, each commit message naming H as the approved head and the base of its
original review, and when that record names no H, the text says that the approval could not be confirmed and names no
head as approved. The chain, with H's approval proof, decides only whether a later update may be clean.
:func:`hermes_cli.kanban_delivery.publish_step` calls :func:`update_step` once per pass, with the setting on only.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import time
from pathlib import Path
from typing import Optional

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_delivery as kd
from hermes_cli.kanban_delivery_fences import _clean_chain
from hermes_cli.kanban_replaced_cards import replaced_task_ids

logger = logging.getLogger(__name__)

_BRANCH = "delivery-update/{source}-{head}-{main}"
_AUTHOR = ("-c", f"user.name={kd._REVIEW_CREATOR}", "-c", "user.email=kanban-delivery@localhost")
_MESSAGE = ("{head} of {source} brought up to date on main {main}\n\nThe change approved at {approved}, reviewed on "
            "{reviewed}, merged with main at {main}: git merge-tree --write-tree of main and the approved head.\n")
_LATER = ("{approved} of {source} brought up to date on main {main}\n\nThe change approved at {approved}, at the "
          "delivered head {head} on the main it was built on, {base}, merged with main at {main}: git merge-tree "
          "--write-tree of main and the delivered head. The kernel's approval record of {source} names the approved "
          "head {approved} and the base of its original review, {reviewed}.\n")
_UNCONFIRMED = ("{head} of {source} brought up to date on main {main}\n\nThe approval could not be confirmed, so no "
                "head is named as approved. The delivered head {head}, on the main it was built on, {base}, merged with "
                "main at {main}: git merge-tree --write-tree of main and the delivered head.\n")
_MOVED = ("Main moved past the approved head {approved} of {source} (pull request #{number} of {repository}), "
          "reviewed on {reviewed}: main is at {main}.")
_UPDATE_BODY = _MOVED + (
    " This card carries that change brought up to date on main as {update}, on branch {branch}: git merge-tree "
    "--write-tree of main and the approved head, committed with the approved head and main as its two parents. Its "
    "recorded base is main, so it changes the same paths relative to main as the approved change did relative to its "
    "base, all within the source card's owned paths. Hand {update} over unchanged for review: the approval of "
    "{approved} does not cover it, and only this card's own review delivers it.")
_CONFLICT = (
    " Merging it with the approved change conflicts in these files: {conflicts}. This card's branch {branch} at "
    "{update} is on current main with the conflict marked. Resolve the marked conflicts in those files only, change "
    "nothing else, and hand over for review. If your resolution leaves no change against main, the approved change "
    "is no longer needed. Do not hand over. Block this card with the reason: The approved change is no longer needed "
    "after a change on main.")
_CONFLICT_BODY = _MOVED + _CONFLICT
_RETURN = " {why} Bring the change up to date on main and hand it over for review again."
_RETURN_BODY = _MOVED + _RETURN
_WHY = {
    "conflict": "Merging main and the approved head conflicts, so no update was made.",
    "paths": ("The update on main would change another set of paths relative to main than the approved change "
              "did relative to its base, or paths outside the source card's owned paths, so no update was made."),
}
# The same texts past H, whether or not the chain of clean records holds: the row's head, an update head of H that no
# review saw, is named only as the delivered head, on the main it was built on, and H and its reviewed base only as
# the kernel's approval record of the source card names them.
_LATER_MOVED = ("The change of {source} was approved at {approved}, reviewed on {reviewed}. Main moved past the "
                "delivered head of {source} (pull request #{number} of {repository}), update head {head} on the main "
                "it was built on, {base}: main is at {main}.")
_CARRIED = (
    " This card carries that change brought up to date on main as {update}, on branch {branch}: git merge-tree "
    "--write-tree of main and the delivered head, committed with the delivered head and main as its two parents. Its "
    "recorded base is main, so it changes the same paths relative to main as the approved change did relative to its "
    "base, all within the source card's owned paths. Hand {update} over unchanged for review: ")
_LATER_BODIES = {
    _UPDATE_BODY: _LATER_MOVED + _CARRIED + (
        "the approval of {approved} does not cover it, and only this card's own review delivers it."),
    _CONFLICT_BODY: _LATER_MOVED + _CONFLICT,
    _RETURN_BODY: _LATER_MOVED + _RETURN,
}
_LATER_WHY = {**_WHY, "conflict": "Merging main and the delivered head conflicts, so no update was made."}
# And when that record names no H or no reviewed base of it: no head is named as approved, nor any base as reviewed.
_UNCONFIRMED_MOVED = ("The approval could not be confirmed, so no head is named as approved. Main moved past the "
                      "delivered head {head} of {source} (pull request #{number} of {repository}), on the main it was "
                      "built on, {base}: main is at {main}.")
_UNCONFIRMED_BODIES = {
    _UPDATE_BODY: _UNCONFIRMED_MOVED + _CARRIED + "no approval covers it, and only this card's own review delivers it.",
    _CONFLICT_BODY: _UNCONFIRMED_MOVED + _CONFLICT,
    _RETURN_BODY: _UNCONFIRMED_MOVED + _RETURN,
}
# Card 4471: each text of a delivery prepared before its first publication (:func:`prepare`) names no pull request.
_UNPUBLISHED = ("(pull request #{number} of {repository})", "(not yet published to {repository})")


def update_step(db_path: Path) -> None:
    """Card 3 on the board whose file is ``db_path``: each row the arm left base_moved gets its one update card
    on main as GitHub holds it now, or goes back to its builder. Only with ``kanban.delivery.exact_base`` exactly
    true; otherwise a base_moved row stays where it is. Raises no error, so the tick goes on."""
    if not kd.delivery_settings() or not kd.exact_base_settings():
        return
    try:
        with kb.connect_closing(db_path=db_path) as conn:
            rows = [dict(row) for row in conn.execute(
                f"SELECT d.*, {kd._RECEIPT.format('d')} AS repository FROM kanban_deliveries AS d "
                "WHERE d.pull_request_number IS NOT NULL AND d.pull_request_state = ? ORDER BY d.id",
                (kd._BASE_MOVED,))]
    except Exception:
        logger.exception("kanban delivery: the update step failed")
        return
    for row in rows:
        try:
            _update(db_path, row)
        except kd.PublishRefused as refusal:
            logger.warning("kanban delivery: delivery %s not updated: %s (%s)", row["id"], refusal.code,
                           refusal.detail)
        except Exception:
            logger.exception("kanban delivery: delivery %s not updated", row["id"])


def _update(db_path: Path, row: dict) -> Optional[str]:
    """One base_moved row: main read and fetched now, the update of H on it checked before anything is created,
    then the update card, or H back to its builder. Card B: a row at a clean update of H (:func:`_clean_start`) is
    updated the same way from that head. Its texts name H and its reviewed base as the kernel's approval record of the
    source card names them (:func:`_form`). Returns what was done, if anything."""
    source, head = row["source_task_id"], row["pull_request_head"]
    with kb.connect_closing(db_path=db_path) as conn:
        moved = _moved(conn, row)
        task = kb.get_task(conn, source)
        chain = _clean_start(conn, row)
        approval = kd.approval_facts(conn, source, head)
    base = kd._sha(moved.get("reviewed_base"))
    if kd._sha(head) != head or base is None or moved.get("repository") != row["repository"]:
        raise kd.PublishRefused("no_main", f"delivery {row['id']} records no reviewed base of its repository")
    root = _folder(task.project_id, row["repository"])
    if root is None:
        raise kd.PublishRefused("no_repository", f"the project folder of {source} is no checkout of "
                                f"{row['repository']}")
    main = _main(root, row["repository"])
    facts, made = _proof(db_path, row, root, task, chain, approval, base, main)
    if isinstance(made, str):
        return _returned(db_path, row, facts, made)
    return _updated(db_path, row, facts, made)


def _proof(db_path: Path, row: dict, root: Path, task, chain: Optional[list], approval: dict, base: str,
           main: str) -> tuple:
    """The update of the row's head on ``main``, checked before anything is created: the facts its texts name, with
    None when the kernel's record of the update card exists already, the reason when the work goes back to its
    builder, or else the folder, branch and commit of the update. Card 4471 (:func:`prepare`) proves an admitted
    delivery's candidate on the main read after its grant with this same proof."""
    source, head = row["source_task_id"], row["pull_request_head"]
    if not all(kd._git_proof(root, commit, None)[0] for commit in (head, base, main)):
        raise kd.PublishRefused("no_repository", f"the project folder of {source} does not hold {head}, {base} "
                                f"and {main} of {row['repository']}")
    # H and its reviewed base, as the kernel's approval record of the source card names them, for the texts only
    facts = {"head": head, "base": base, "main": main, "source": source, "approved": approval["head_commit"],
             "reviewed": approval["base"]}
    with kb.connect_closing(db_path=db_path) as conn:
        made = _made(conn, row, main)
    if made is not None:  # the kernel's record of the update card: nothing is computed or made again
        return facts, None
    merged = kd._run_git(root, "merge-tree", "--write-tree", "-z", "--name-only", "--messages", main, head)
    if merged is None or merged.returncode not in (0, 1):
        raise kd.PublishRefused("no_update", f"git merge-tree of {main} and {head} did not run")
    # Exit 1 is a conflict, read from git's own messages as _conflicts reads them, never from the merged files, its
    # names raw as _paths reads its names. Its update is made only as a clean one is, with git naming content conflicts
    # only, each in a file inside the approved and owned paths; anything else sends it back as a conflict.
    fields = merged.stdout.decode("utf-8", "surrogateescape").split("\0")
    reason = "conflict" if merged.returncode == 1 else "paths"
    with kb.connect_closing(db_path=db_path) as conn:
        start = _approved_base(conn, source, base)
    if start != base:  # H continues an earlier delivery of the same work: approved from where the chain started
        if start is None or not (kd._git_proof(root, start, None)[0] and kd._git_proof(root, main, start)[1]
                                 and kd._git_proof(root, head, start)[1]):
            return facts, reason
        facts["approved_base"] = start
    tree = kd._sha(fields[0])
    approved, update = _paths(root, start, head), _paths(root, main, tree)
    if tree is None or approved is None or update is None:
        raise kd.PublishRefused("no_update", f"the paths of {head} on {main} cannot be read")
    if update != approved or not all(_owned(path, task.owned_paths) for path in update):
        return facts, reason
    if merged.returncode == 1:
        conflicts, paths = _conflicts(fields) or ([], [])
        # A name that is no UTF-8 holds a lone surrogate here, which neither the event nor the body can store as text.
        if not conflicts or not all(path in approved and _owned(path, task.owned_paths)
                                    and path == path.encode("utf-8", "replace").decode("utf-8")
                                    for path in conflicts + paths):
            return facts, "conflict"
        facts["conflicts"] = conflicts
    else:  # card B: what main changed since the approved start, which _updated checks against the owned paths;
        # after a clean update, the start H's own update had, as the kernel's record of it names it
        since = kd._sha(chain[-1].get("approved_base") or chain[-1].get("reviewed_base")) if chain else start
        changed = _paths(root, since, main) if since else None
        if changed is not None:
            facts["main_changed"] = changed
    branch = _BRANCH.format(source=source, head=head[:12], main=main[:12])
    message = {"approved": _MESSAGE, "later": _LATER, "unconfirmed": _UNCONFIRMED}[_form(facts)].format(**facts)
    commit = _branch(root, branch, tree, head, main, message)
    return facts, (root, branch, commit)


def _moved(conn, row: dict) -> dict:
    """The row's latest delivery_base_moved event at its head: the reviewed base and the main the arm read."""
    for (payload,) in conn.execute("SELECT payload FROM task_events WHERE task_id = ? "
                                   "AND kind = 'delivery_base_moved' ORDER BY id DESC", (row["source_task_id"],)):
        moved = json.loads(payload)
        if moved.get("delivery_id") == row["id"] and moved.get("head") == row["pull_request_head"]:
            return moved
    return {}


def _approved_base(conn, source: str, base: str) -> Optional[str]:
    """Where the change reviewed on ``base`` for ``source`` starts: while ``base`` is the head of a delivery of a
    task_links parent of the card or of a card it replaced, an earlier delivery the card continues, that delivery's
    reviewed base, then on from that card, at most 8 links back. ``base`` itself when no such delivery is at it;
    None when a link records no reviewed base or the chain goes on past 8 links."""
    for link in range(9):
        cards = [parent for (parent,) in conn.execute("SELECT parent_id FROM task_links WHERE child_id = ?",
                                                      (source,))] + replaced_task_ids(conn, source)
        earlier = conn.execute(
            "SELECT source_task_id FROM kanban_deliveries WHERE pull_request_head = ? AND source_task_id IN "
            f"({', '.join('?' * len(cards))}) ORDER BY id DESC LIMIT 1", (base, *cards)).fetchone() if cards else None
        if earlier is None:
            return base
        if link == 8:
            break
        source, base = earlier[0], kd._reviewed(conn, earlier[0], base)[0]
        if base is None:
            return None
    return None  # a ninth link: where the chain starts is not read, so the work goes back


def _folder(project: Optional[str], repository: Optional[str]) -> Optional[Path]:
    """The primary folder the project registry records for the source card's project, as the continuation's,
    when its origin names the repository the delivery recorded."""
    from hermes_cli import projects_db

    folder = None
    if project:
        with contextlib.suppress(Exception), projects_db.connect_closing() as registry:  # kb.create_task's registry
            found = projects_db.get_project(registry, project)
            folder = found.primary_path if found is not None else None
    root = Path(folder) if folder and os.path.isabs(folder) else None
    if root is None or not repository or kd._origin_repository(root) != repository:
        return None
    return root


def _main(root: Path, repository: str) -> str:
    """Main as GitHub holds it now, its objects fetched into ``root`` with the fenced fetch worktree_start uses:
    into refs/remotes/origin/main only, so HEAD, branches, index and worktree never move. A failed fetch refuses
    the pass, so the row stays base_moved and the next pass reads main again."""
    from hermes_cli.kanban_delivery_github import GitHubTransport, GitHubTransportError

    try:
        main = kd._sha(GitHubTransport("publish", repository).fetch_main(root))
    except GitHubTransportError:
        main = None
    if main is None:
        raise kd.PublishRefused("no_main", f"main of {repository} was not fetched")
    return main


def _made(conn, row: dict, main: str) -> Optional[dict]:
    """The kernel's own record of the row's update card on ``main``: the source card's delivery_updated event of
    this delivery, H and main, written in the transaction that created the card. None while there is none; no
    field a caller can choose on a task, as its idempotency key, ever stands for it."""
    for (payload,) in conn.execute("SELECT payload FROM task_events WHERE task_id = ? AND kind = 'delivery_updated' "
                                   "ORDER BY id", (row["source_task_id"],)):
        made = json.loads(payload)
        if (made.get("delivery_id"), made.get("head"), made.get("observed_main")) == (
                row["id"], row["pull_request_head"], main) and made.get("update_task_id"):
            return made
    return None


def _paths(root: Path, old: str, new: str) -> Optional[frozenset]:
    """The paths git changes from ``old`` to ``new``, each tree-ish, renames as two paths."""
    changed = kd._run_git(root, "diff-tree", "-r", "--name-only", "--no-renames", "-z", old, new)
    if changed is None or changed.returncode != 0:
        return None
    return frozenset(path for path in changed.stdout.decode("utf-8", "surrogateescape").split("\0") if path)


def _conflicts(fields: list) -> Optional[tuple]:
    """Git's own account of a conflicted ``git merge-tree --write-tree -z --name-only --messages``, its output split at
    each NUL, never the merged files: the tree, each conflicted name, an empty field, then each of git's messages as
    its number of paths, those paths, its stable type and its text ended by a newline, and the empty field after the
    last NUL, names and paths raw. The conflicted names and the paths of the "CONFLICT (contents)" messages when the
    output parses exactly so, every message is "Auto-merging" or "CONFLICT (contents)" and at least one is
    "CONFLICT (contents)"; None for anything else, so any other type of conflict, an unknown one included."""
    end = fields.index("", 1) if "" in fields[1:] else len(fields)
    names, rest, paths = fields[1:end], fields[end + 1:], []
    while len(rest) > 1:
        count = int(rest[0]) if rest[0].isascii() and rest[0].isdigit() else 0
        if not 0 < count < len(rest) - 3:
            return None
        message, kind, text, rest = rest[1:count + 1], rest[count + 1], rest[count + 2], rest[count + 3:]
        if "" in message or not text.endswith("\n") or kind not in ("Auto-merging", "CONFLICT (contents)"):
            return None
        if kind == "CONFLICT (contents)":
            paths += message
    if rest != [""] or not paths:
        return None
    return names, paths


def _owned(path: str, owned: Optional[list]) -> bool:
    """The kernel's owned path rule: "." owns the repository, every other entry one exact file or subtree.
    An unscoped card (None) or a read-only one owns nothing that can be shown."""
    return bool(owned) and ("." in owned or any(path == owner or path.startswith(f"{owner}/") for owner in owned))


def _branch(root: Path, name: str, tree: str, head: str, main: str, message: str) -> str:
    """The updated head on ``name``: the commit of ``tree`` with H and main as its parents, made before the write
    transaction, or the one a pass stopped before its commit left on the name. No checkout is touched."""
    found = kd._run_git(root, "rev-parse", "--verify", "--quiet", f"refs/heads/{name}")
    if found is None or found.returncode != 0:
        made = kd._run_git(root, *_AUTHOR, "commit-tree", tree, "-p", head, "-p", main, "-m", message)
        commit = kd._sha(made.stdout.decode()) if made is not None and made.returncode == 0 else None
        if commit is None:
            raise kd.PublishRefused("no_update", f"git commit-tree of {tree} did not run")
        kd._run_git(root, "branch", name, commit)  # git refuses a name that exists; the read below decides
        found = kd._run_git(root, "rev-parse", "--verify", "--quiet", f"refs/heads/{name}")
    commit = kd._sha(found.stdout.decode()) if found is not None and found.returncode == 0 else None
    if commit is None or _commit(root, commit) != (tree, [head, main]):
        raise kd.PublishRefused("branch_not_at_update", f"{name} is not the update of {head} on {main}")
    return commit


def _commit(root: Path, commit: str) -> tuple:
    """A commit's tree and parents."""
    tree = kd._run_git(root, "rev-parse", "--verify", "--quiet", f"{commit}^{{tree}}")
    parents = kd._run_git(root, "rev-list", "--parents", "-n", "1", commit)
    if tree is None or parents is None or tree.returncode != 0 or parents.returncode != 0:
        return None, None
    return kd._sha(tree.stdout.decode()), parents.stdout.decode().split()[1:]


def _still_moved(conn, row: dict) -> bool:
    """The row is still base_moved at its head and pull request, with the setting still on."""
    return kd.delivery_settings() and kd.exact_base_settings() and conn.execute(
        "SELECT 1 FROM kanban_deliveries WHERE id = ? AND pull_request_state = ? AND pull_request_head = ? "
        "AND pull_request_number = ?", (row["id"], kd._BASE_MOVED, row["pull_request_head"],
                                        row["pull_request_number"])).fetchone() is not None


def _clean_start(conn, row: dict) -> Optional[list]:
    """Card B: when the row's head is the update head of the kernel's own clean delivery_updated record of the
    source card's approved head H, that record and the records of the update heads before it back to H's own update
    (:func:`hermes_cli.kanban_delivery._update_chain`), newest first, each a clean update of H by a delivery row of
    the source card carrying the row's approval. None otherwise, H's own row included."""
    source, head = row["source_task_id"], row["pull_request_head"]
    task = kb.get_task(conn, source)
    approved = kd._sha(task.head_commit) if task is not None else None
    record = kd._clean_record(conn, source, head) if approved not in (None, head) else None
    chain = [record, *kd._update_chain(conn, source, record)] if record is not None else []
    if not chain or not _clean_chain(approved, head, chain):
        return None
    if not all(conn.execute("SELECT 1 FROM kanban_deliveries WHERE id = ? AND source_task_id = ? AND approval_run_id "
                            "IS ?", (link.get("delivery_id"), source, row["approval_run_id"])).fetchone()
               for link in chain):
        return None
    return chain


def _clean(conn, row: dict, facts: dict) -> Optional[str]:
    """Card B, inside _updated's write transaction: the source card's approved head H when the update is clean, so
    when git merged it with no conflict, H is the first parent of the updated head or the row a clean start
    (:func:`_clean_start`) while H itself passes the approval proof the publish fence applies to it
    (:func:`hermes_cli.kanban_delivery.prove_approval`), and main changed none of the card's owned paths since the
    approved start, test files included. None otherwise."""
    task = kb.get_task(conn, row["source_task_id"])
    approved = kd._sha(task.head_commit) if task is not None else None
    if "main_changed" not in facts or approved is None or not task.owned_paths or any(
            _owned(path, task.owned_paths) for path in facts["main_changed"]):
        return None
    if approved == facts["head"]:
        return approved
    # Past H the publish fence admits the update on H's own approval only: once H no longer passes that proof, as
    # after the kernel's event retention removed its review, the update card is made instead, whatever the chain shows.
    return approved if _clean_start(conn, row) is not None and kd.prove_approval(
        conn, row["source_task_id"], approved).allowed else None


def _updated(db_path: Path, row: dict, facts: dict, update: Optional[tuple]) -> Optional[str]:
    """One write transaction, while the row is still base_moved. A clean update (:func:`_clean`, checked here) makes
    no card: the source card gets a delivery row at the updated head carrying the approval of H, and the kernel's
    delivery_updated event marks it clean, naming H, main and the updated head, the one record through which the
    publish fence admits that head to H's pull request by a fast-forward. The update of a row at an earlier clean
    update head also names that head, its first parent, as previous_update_head, H staying its head. Otherwise,
    unless that event of this delivery, H and main records the update card already, the card is made through
    _continuation's card creation at the updated head, so for the source's builder with the source's governance, its
    recorded base then main, and that event names it. Then the row is final, updated."""
    with kb.connect_closing(db_path=db_path) as conn, kb.write_txn(conn):
        if not _still_moved(conn, row):
            return None
        return _record(conn, db_path, row, facts, update)


def _record(conn, db_path: Path, row: dict, facts: dict, update: Optional[tuple], **bound) -> Optional[str]:
    """_updated's writes, inside its write transaction (and card 4471's, :func:`prepare`), ``bound`` added to the
    record of a clean update."""
    approved = _clean(conn, row, facts) if update is not None else None
    if approved is not None:
        branch, commit = update[1:]
        conn.execute("INSERT OR IGNORE INTO kanban_deliveries (source_task_id, source_head, approval_run_id, "
                     "created_at) SELECT source_task_id, ?, approval_run_id, ? FROM kanban_deliveries WHERE id = ?",
                     (commit, int(time.time()), row["id"]))
        kb._append_event(conn, row["source_task_id"], "delivery_updated", kd._outcome(
            row, head=approved, repository=row["repository"], reviewed_base=facts["base"],
            observed_main=facts["main"], update_head=commit, update_branch=branch, clean=True,
            **({"previous_update_head": facts["head"]} if facts["head"] != approved else {}),
            **({"approved_base": facts["approved_base"]} if "approved_base" in facts else {}), **bound))
    elif _made(conn, row, facts["main"]) is None:
        if update is None:
            return None
        root, branch, commit = update
        body = _body(_CONFLICT_BODY if "conflicts" in facts else _UPDATE_BODY, row, facts, update=commit,
                     branch=branch, conflicts=", ".join(facts.get("conflicts", ())))
        made = kd._continuation(conn, db_path, {**row, "pull_request_head": commit}, body, (root, branch))
        # The kernel's scoped completion hands over only committed changes since the recorded base, so the
        # unchanged updated head is handed over against main, which it holds: exactly the approved paths.
        conn.execute("UPDATE tasks SET base_commit = ? WHERE id = ? AND base_commit = ?",
                     (facts["main"], made["rework"], commit))
        kb._append_event(conn, row["source_task_id"], "delivery_updated", kd._outcome(
            row, repository=row["repository"], reviewed_base=facts["base"], observed_main=facts["main"],
            update_task_id=made["rework"], update_head=commit, update_branch=branch,
            **({"approved_base": facts["approved_base"]} if "approved_base" in facts else {}),
            **({"conflicts": facts["conflicts"]} if "conflicts" in facts else {}),
            **({"parked": made["parked"]} if made.get("parked") else {})))
    conn.execute("UPDATE kanban_deliveries SET pull_request_state = ? WHERE id = ?", (kd._UPDATED, row["id"]))
    return kd._UPDATED


def _returned(db_path: Path, row: dict, facts: dict, reason: str) -> Optional[str]:
    """H back to its builder through its continuation card, on the continuation branch made at H first as card
    2's return does; the row is returned for changes. The card's body says why, past H naming the row's head only as
    the delivered head (:func:`_form`), and _continuation's own review_followup_recorded event names the card, so no
    other event is written. No card goes to review."""
    branch = kd._return_branch(db_path, row)
    with kb.connect_closing(db_path=db_path) as conn, kb.write_txn(conn):
        if not _still_moved(conn, row):
            return None
        body = _body(_RETURN_BODY, row, facts, why=(_WHY if _form(facts) == "approved" else _LATER_WHY)[reason])
        kd._continuation(conn, db_path, row, body, branch)
        conn.execute("UPDATE kanban_deliveries SET pull_request_state = 'returned_for_changes' WHERE id = ?",
                     (row["id"],))
    return "returned_for_changes"


def _form(facts: dict) -> str:
    """Which wording every text of the row takes, read from the kernel's approval record of the source card alone,
    never from the chain of clean records: "approved" while the row's head is the approved head H that record names,
    "later" past H, naming H and its reviewed base as that record names them and the row's head only as the delivered
    head, on the main it was built on, and "unconfirmed" when that record names no H or no reviewed base of it, so
    that no head is named as approved."""
    if facts["approved"] is None or facts["reviewed"] is None:
        return "unconfirmed"
    return "approved" if facts["approved"] == facts["head"] else "later"


def _body(template: str, row: dict, facts: dict, **text) -> str:
    """The body of a card made past the row's head: ``template``, naming that head as the approved head while it is
    H, or else in its later or unconfirmed form (:func:`_form`), naming that head only as the delivered head, on the
    main it was built on, and H and its reviewed base only as the kernel's approval record names them, if it does."""
    form = _form(facts)
    if form != "approved":
        template = (_LATER_BODIES if form == "later" else _UNCONFIRMED_BODIES)[template]
    if row["pull_request_number"] is None:
        template = template.replace(*_UNPUBLISHED)
    return template.format(
        head=facts["head"], source=facts["source"], number=row["pull_request_number"], repository=row["repository"],
        base=facts["base"], main=facts["main"], approved=facts["approved"], reviewed=facts["reviewed"], **text)


# --- card 4471: an admitted delivery prepared on current main ---------------------------------------------------------

def prepare(db_path: Path, record, holder: str, repository: str, slot: dict, head: str, base: Optional[str],
            ledger: dict, workdir: Optional[Path]) -> dict:
    """Card 4471 (dbec6712, facts 11 and 14): the candidate ``head`` of an admitted delivery, on the main read after its
    grant or a restart, before its first publication or the fast-forward of its pull request. Main is read and fetched
    now (:func:`_main`), into the project folder or else the card's own checkout. While the existing exact-base
    predicate accepts ``head`` on it from ``base``, the base its publication binds
    (:func:`hermes_cli.kanban_delivery.base_allows_merge`), the head is kept, and the checkout, base and main are
    returned for the reads of main right before each change on GitHub. Otherwise the delivery is prepared on that main
    by this module's own proof (:func:`_proof`), from the head its pull request is recorded at while the ledger leaves
    it updated, else from ``head``: a clean update becomes the delivery's next row, its kernel record naming the slot
    entry and the generation it is published under, which the first-publication fence requires; any other update
    makes the update card, and anything else goes back to the builder, by the update step's own rules and texts. The
    pass then ends (admission_wait): the slot is kept, and the next pass reads main again."""
    source = record["source_task_id"]
    if kd._sha(head) != head or kd._sha(base) != base:
        raise kd.PublishRefused("no_main", f"delivery {record['id']} records no base of {head}")
    with kb.connect_closing(db_path=db_path) as conn:
        task = kb.get_task(conn, source)
    root = _folder(task.project_id if task is not None else None, repository)
    checkout = root or workdir
    try:  # a fetch that failed leaves the row as it is: the next pass reads main again
        main = _main(checkout, repository)
    except kd.PublishRefused as refusal:
        raise kd.PublishRefused("transport_failed", refusal.detail) from None
    # 94862fd3 (facts 14): a creation or fast-forward of this generation that no receipt accounts for is read back and
    # adopted by the publish first, and never replaced here
    issued = (slot.get("operation") or "").startswith(("pull_request:", "fast_forward:"))
    if issued and kd.admission.unsettled(slot, dict(record)):
        return {"checkout": checkout, "base": base, "main": main}
    if kd.base_allows_merge(checkout, base, main, head):
        _rebind(db_path, record, holder, slot, head)
        return {"checkout": checkout, "base": base, "main": main}
    if root is None:
        raise kd.PublishRefused("no_repository", f"the project folder of {source} is no checkout of {repository}")
    # A pull request left updated moves on only by a fast-forward of the head it is recorded at, so that is the start.
    number = ledger["pull_request"] if ledger["state"] == kd._UPDATED else None
    start = ledger["head"] if number is not None else head
    with kb.connect_closing(db_path=db_path) as conn:
        start_base = kd._reviewed(conn, source, start)[0] if number is not None else base
        row = dict(record, pull_request_head=start, pull_request_number=number, repository=repository)
        chain = _clean_start(conn, row)
        approval = kd.approval_facts(conn, source, start)
    if start_base is None:
        raise kd.PublishRefused("no_main", f"delivery {record['id']} records no reviewed base of {start}")
    facts, made = _proof(db_path, row, root, task, chain, approval, start_base, main)
    branch = _return_branch(db_path, row, root) if isinstance(made, str) else None
    with kb.connect_closing(db_path=db_path) as conn, kb.write_txn(conn):
        recorded = conn.execute("SELECT pull_request_number, pull_request_head, pull_request_state FROM "
                                "kanban_deliveries WHERE source_task_id = ? AND pull_request_number IS NOT NULL "
                                "ORDER BY id DESC LIMIT 1", (source,)).fetchone()
        if kd._held(conn, record["id"], holder)["pull_request_state"] is not None or number is not None and (
                tuple(recorded) if recorded else None) != (number, start, kd._UPDATED):
            raise kd.PublishRefused("lease_lost", f"the records of delivery {record['id']} changed; nothing was stored")
        if isinstance(made, str):
            body = _body(_RETURN_BODY, row, facts, why=(_WHY if _form(facts) == "approved" else _LATER_WHY)[made])
            kd._continuation(conn, db_path, row, body, branch)
            # With the pull request's own row, so that a later approval moves it on as after any return for changes
            conn.execute("UPDATE kanban_deliveries SET pull_request_state = 'returned_for_changes' WHERE id = ? OR "
                         "(source_task_id = ? AND pull_request_number = ? AND pull_request_head = ? AND "
                         "pull_request_state = ?)", (record["id"], source, number, start, kd._UPDATED))
            done = "returned_for_changes"
        else:
            done = _record(conn, db_path, row, facts, made,
                           admission={"entry": slot["id"], "generation": slot["generation"] + 1})
    raise kd.PublishRefused("admission_wait", f"{head} is not on main {main} of {repository}: delivery "
                            f"{record['id']} is {done or 'unchanged'}; main is read again on the next pass")


def _rebind(db_path: Path, record, holder: str, slot: dict, head: str) -> None:
    """c9680ee3 (facts 11, 13 and 14): a clean update prepared under an earlier generation of the slot (parked by a
    pause before its publication, then granted again at the tail), which the exact-base predicate still accepts on the
    main read now, is recorded again under the generation it is published under, once the kernel proves it again in
    the write transaction: the lease, the clean record of ``head`` naming the approved head H, its chain back to H by
    rows carrying the row's approval (:func:`_clean_start`) and H's approval (the publish fence's own proof). The old
    binding is never reused. The pass then ends (admission_wait), so the next pass reads main and the records again.
    Nothing is recorded when the record names no admission (an update outside the slot, or one recorded by an earlier
    version), already this one, or the proof fails (the fence then refuses the old binding)."""
    source, current = record["source_task_id"], {"entry": slot["id"], "generation": slot["generation"]}
    with kb.connect_closing(db_path=db_path) as conn:
        found = kd._clean_record(conn, source, head)
    if found is None or found.get("admission") in (None, current):
        return
    with kb.connect_closing(db_path=db_path) as conn, kb.write_txn(conn):
        found = kd._clean_record(conn, source, head)  # read again in the write transaction
        if found is None or found.get("admission") in (None, current):
            return
        if kd._held(conn, record["id"], holder)["pull_request_state"] is not None:
            raise kd.PublishRefused("lease_lost", f"the records of delivery {record['id']} changed; nothing was stored")
        task = kb.get_task(conn, source)
        approved = kd._sha(task.head_commit) if task is not None else None
        if (found.get("clean") is not True or approved is None or found.get("head") != approved
                or _clean_start(conn, dict(record, pull_request_head=head)) is None
                or not kd.prove_approval(conn, source, approved).allowed):
            return
        kb._append_event(conn, source, "delivery_updated", dict(found, admission=current))
    raise kd.PublishRefused("admission_wait", f"the clean update {head} of delivery {record['id']} is recorded again "
                            f"under generation {slot['generation']} of its admission; it is published on the next pass")


def _return_branch(db_path: Path, row: dict, root: Path) -> Optional[tuple]:
    """Card 4471: :func:`hermes_cli.kanban_delivery._return_branch` for a delivery prepared before its first
    publication, which no receipt names a repository for: the continuation branch made at the row's head in ``root``,
    the project folder :func:`_folder` found for the repository the publish read. None when the continuation is
    recorded already, as that card has its branch."""
    from hermes_cli import kanban_delivery_return_release as release

    source, head = row["source_task_id"], row["pull_request_head"]
    with kb.connect_closing(db_path=db_path) as conn:
        if kd._continued(conn, source, head)[1] is not None:
            return None
        branch = release.continuation_branch(conn, source, head)
    kd._run_git(root, "branch", branch, head)  # git refuses a name that exists; the read below decides
    found = kd._run_git(root, "rev-parse", "--verify", "--quiet", f"refs/heads/{branch}")
    if found is None or found.returncode != 0 or kd._sha(found.stdout.decode()) != head:
        raise kd.PublishRefused("branch_not_at_head", f"{branch} is not at {head}")
    return root, branch
