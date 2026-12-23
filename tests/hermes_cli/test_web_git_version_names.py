"""A version name from a dashboard request that starts with ``-`` is refused with a 400 before git runs.

Git would read such a name as an option: ``--output=<file>`` makes ``git diff`` overwrite that file, and
``--upload-pack=<command>`` makes ``git fetch`` run a command. Real git and the real routes; no network."""

from __future__ import annotations

import subprocess

import pytest

from hermes_cli import web_git
from tests.hermes_cli.test_web_server_git import client, repo, repo_with_remote  # noqa: F401  (fixtures)

LIST, DIFF, PARSE = "/api/git/review/list", "/api/git/review/diff", "/api/git/review/rev-parse"
ADD, SWITCH = "/api/git/worktree/add", "/api/git/branch/switch"


@pytest.fixture
def git_calls(monkeypatch):
    """Every git command the routes start, in order; each one still runs."""
    calls, real = [], web_git._run
    monkeypatch.setattr(web_git, "_run", lambda argv, *rest: calls.append(argv) or real(argv, *rest))
    return calls


def _out(cwd, *args):
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def _refused(response):
    assert response.status_code == 400, response.text
    assert "Invalid revision" in response.json()["detail"]


# --- refused names ---


@pytest.mark.parametrize("route, field, extra", [
    (LIST, "base", {"scope": "lastTurn"}),
    (LIST, "base", {}),
    (LIST, "base", {"scope": "branch"}),
    (DIFF, "base", {"file": "a.txt", "scope": "lastTurn"}),
    (DIFF, "base", {"file": "a.txt"}),
    (DIFF, "base", {"file": "a.txt", "scope": "branch"}),
    (PARSE, "ref", {}),
], ids=["list-last-turn", "list-default-scope", "list-branch-scope",
        "diff-last-turn", "diff-default-scope", "diff-branch-scope", "rev-parse"])
def test_a_review_route_refuses_an_option_and_git_does_not_run(client, repo, tmp_path, git_calls, route, field, extra):  # noqa: F811
    kept = tmp_path / "kept.txt"
    kept.write_text("keep me\n", encoding="utf-8")
    _refused(client.get(route, params={"path": str(repo), field: f"--output={kept}", **extra}))
    assert git_calls == []
    assert kept.read_text(encoding="utf-8") == "keep me\n"


@pytest.mark.parametrize("route", [LIST, DIFF], ids=["list", "diff"])
def test_list_and_diff_check_the_name_before_the_folder(client, tmp_path, git_calls, route):  # noqa: F811
    _refused(client.get(route, params={"path": str(tmp_path / "gone"), "file": "a.txt", "base": "-x"}))
    assert git_calls == []


@pytest.mark.parametrize("name", ["-1", "-版本", "-\0"], ids=["negative", "multibyte", "nul"])
def test_the_refusal_repeats_the_name_and_tells_why(client, repo, git_calls, name):  # noqa: F811
    response = client.get(PARSE, params={"path": str(repo), "ref": name})
    _refused(response)
    assert response.json()["detail"] == f"Invalid revision: {name} (a version name must not start with '-')"
    assert git_calls == []


@pytest.mark.parametrize("names", [
    {"base": "--lock"},
    {"base": "origin/--upload-pack=false"},
    {"branch": "-x"},
    {"branch": "-x", "base": "-y"},
    {"branch": "fresh", "base": "-y"},
    {"existingBranch": "-x"},
], ids=["base", "base-after-origin", "branch", "branch-and-base", "base-with-a-normal-branch", "existing"])
def test_worktree_add_refuses_an_option_and_leaves_a_plain_folder_alone(client, tmp_path, git_calls, names):  # noqa: F811
    folder = tmp_path / "plain"
    folder.mkdir()
    _refused(client.post(ADD, json={"path": str(folder), "name": "x", **names}))
    assert git_calls == []
    assert list(folder.iterdir()) == []


def test_a_remote_branch_named_like_an_option_never_reaches_fetch(client, repo_with_remote, git_calls):  # noqa: F811
    _out(repo_with_remote, "update-ref", "refs/remotes/origin/-p", "HEAD")
    _refused(client.post(ADD, json={"path": str(repo_with_remote), "existingBranch": "origin/-p"}))
    assert git_calls  # only git can tell that this is a remote branch
    assert not [argv for argv in git_calls if "fetch" in argv or "-p" in argv]


def test_branch_switch_refuses_an_option_and_git_does_not_run(client, repo, git_calls):  # noqa: F811
    _out(repo, "branch", "other")  # a cleaned name would switch to it without a word
    _refused(client.post(SWITCH, json={"path": str(repo), "branch": "-other"}))
    assert git_calls == []


# --- names that work as before ---


@pytest.mark.parametrize("kind", ["branch", "remote-branch", "tag", "commit", "short-commit", "zero", "multibyte"])
def test_normal_names_still_work_on_every_route(client, repo_with_remote, kind):  # noqa: F811
    root = repo_with_remote
    first = _out(root, "rev-parse", "HEAD")
    ref = {"branch": "topic/a-b", "remote-branch": "origin/main", "tag": "v1.0-rc1", "commit": first,
           "short-commit": first[:8], "zero": "0", "multibyte": "版本-1"}[kind]
    for branch in ("topic/a-b", "0", "版本-1"):
        _out(root, "branch", branch)
    _out(root, "tag", "v1.0-rc1")
    # HEAD moves one commit past every name, so a name that is ignored gives another answer.
    (root / "a.txt").write_text("one\ntwo\n", encoding="utf-8")
    _out(root, "commit", "-qam", "second")
    query = {"path": str(root), "scope": "lastTurn", "base": ref}

    listed = client.get(LIST, params=query).json()
    assert ([row["path"] for row in listed["files"]], listed["base"]) == (["a.txt"], ref)
    assert "+two" in client.get(DIFF, params={**query, "file": "a.txt"}).json()["diff"]
    assert client.get(PARSE, params={"path": str(root), "ref": ref}).json() == {"sha": first}
    added = client.post(ADD, json={"path": str(root), "branch": "fresh-1", "base": ref}).json()
    assert (added["branch"], _out(added["path"], "rev-parse", "HEAD")) == ("fresh-1", first)


def test_normal_branch_names_still_switch_and_open(client, repo_with_remote):  # noqa: F811
    root = repo_with_remote
    _out(root, "branch", "topic/a-b")
    _out(root, "branch", "other-1")
    _out(root, "push", "-q", "origin", "main:fix-1")
    assert client.post(SWITCH, json={"path": str(root), "branch": "topic/a-b"}).json() == {"branch": "topic/a-b"}
    assert _out(root, "branch", "--show-current") == "topic/a-b"
    for name, local in (("other-1", "other-1"), ("origin/fix-1", "fix-1")):
        added = client.post(ADD, json={"path": str(root), "existingBranch": name}).json()
        assert (added["branch"], _out(added["path"], "branch", "--show-current")) == (local, local)


@pytest.mark.parametrize("blank, switch_status", [
    ({}, 422),
    (dict.fromkeys(("base", "ref", "branch", "existingBranch"), ""), 400),
], ids=["missing", "empty"])
def test_a_request_without_a_name_works_as_before(client, repo, blank, switch_status):  # noqa: F811
    query = {"path": str(repo), "file": "a.txt", **blank}
    last_turn = {**query, "scope": "lastTurn"}
    assert [row["path"] for row in client.get(LIST, params=query).json()["files"]] == ["a.txt", "new.py"]
    assert client.get(LIST, params=last_turn).json() == {"files": [], "base": None}
    assert "+three" in client.get(DIFF, params=query).json()["diff"]
    assert client.get(DIFF, params=last_turn).json() == {"diff": ""}
    assert client.get(PARSE, params=query).json() == {"sha": _out(repo, "rev-parse", "HEAD")}
    assert client.post(ADD, json={**query, "name": "x"}).json()["branch"] == "hermes/x"
    switched = client.post(SWITCH, json=query)  # the one route that always needed a name
    assert switched.status_code == switch_status and "Invalid revision" not in switched.text
