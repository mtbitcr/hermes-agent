"""A refused release names the kind and the place of a settings file problem, never a name from the file."""

from __future__ import annotations

import errno
import json
import logging
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

import utils
from hermes_cli import (
    config, config_backups, managed_scope, owner_write_watch, release_cmd, release_routes, release_runner,
)
from hermes_cli.release_routes import RouteChange, RoutePlanError, apply_routes
from tests.hermes_cli import test_release_recover as recovering
from tests.hermes_cli.test_release_run import (
    ADD_JOBS, RoutedHost, _accepted, _run,
    delivered,  # noqa: F401  (autouse: the skill delivery is replaced by a record)
    root,  # noqa: F401  (the root Hermes home with the release settings)
    sent,  # noqa: F401  (autouse: the owner's send is replaced by a record of its lines)
)

REPO = Path(__file__).resolve().parents[2]
NAME = "zz-invented-label"
NO_CONSTRUCTOR = "ConstructorError: could not determine a constructor for the tag"
# Broken text, then the kind and the place its message must keep. A word marked as a number, as
# yes/no or as a date has no place: the reader gives none.
BROKEN = {
    "alias": (f"release:\n  a: *{NAME}\n", "ComposerError: found undefined alias", "line 2, column 6"),
    "anchor": (
        f"a: &{NAME} 1\nb: &{NAME} 2\n", "ComposerError: found duplicate anchor",
        "line 1, column 4, second occurrence, line 2, column 4",
    ),
    "tag": (f"release:\n  a: !{NAME} 1\n", NO_CONSTRUCTOR, "line 2, column 6"),
    "tag-with-a-quote": (f"a: !{NAME}'s 1\n", NO_CONSTRUCTOR, "line 1, column 4"),
    "tag-handle": (
        f"release:\n  a: !{NAME}!x 1\n", "ParserError: while parsing a node",
        "line 2, column 6, found undefined tag handle, line 2, column 6",
    ),
    "key": (
        f"release:\n  a: 1\n  {NAME}\n  b: 2\n", "ScannerError: while scanning a simple key",
        "line 3, column 3, could not find expected, line 4, column 3",
    ),
    "int": (f"a: !!int {NAME}\n", "ValueError", ""),
    "bool": (f"a: !!bool {NAME}\n", "KeyError", ""),
    "date": (f"a: !!timestamp {NAME}\n", "AttributeError", ""),
    # The first character of the file, multibyte text and NUL text.
    "first-character": (f"*{NAME}\n", "ComposerError: found undefined alias", "line 1, column 1"),
    "multibyte": (f"é: !{NAME}-%C3%A9 1\n", NO_CONSTRUCTOR, "line 1, column 4"),
    "nul": (f"a: {NAME}\x00\n", "unacceptable character #x0000", "position 20"),
}
broken = pytest.mark.parametrize(("text", "kind", "place"), BROKEN.values(), ids=BROKEN)


@pytest.fixture
def home(tmp_path, monkeypatch):
    """A Hermes home without files, and an environment that says nothing about the listener."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    for name in ("API_SERVER_HOST", "API_SERVER_PORT"):
        monkeypatch.delenv(name, raising=False)
    return tmp_path


def _says(shown, kind, place=""):
    assert NAME not in shown
    assert kind in shown and place in shown


# The text itself.


@broken
@pytest.mark.parametrize("loader", [utils._fast_yaml_loader, yaml.SafeLoader], ids=["fast", "plain"])
def test_the_fault_keeps_the_kind_and_the_place_of_each_reader(loader, text, kind, place):
    with pytest.raises(Exception) as raised:
        yaml.load(text, Loader=loader)

    fault = utils.yaml_fault(raised.value)

    _says(fault, kind, place)
    assert place or fault == kind  # without a place, the type alone


@pytest.mark.parametrize(
    "error",
    [RuntimeError(NAME), LookupError(NAME), yaml.YAMLError(NAME), yaml.MarkedYAMLError(NAME, problem=NAME)],
    ids=lambda error: type(error).__name__,
)
def test_an_unknown_error_or_one_without_a_place_shows_only_its_type(error):
    assert utils.yaml_fault(error) == type(error).__name__


def test_a_text_with_nothing_before_its_quotation_mark_leaves_only_its_place():
    """The plain reader's text for a tag with a bad escape starts with the quoted codec."""
    with pytest.raises(yaml.YAMLError) as raised:
        yaml.load(f"a: !{NAME}%FF 1\n", Loader=yaml.SafeLoader)

    fault = utils.yaml_fault(raised.value)

    assert fault == "ScannerError: while scanning a tag, line 1, column 4, line 1, column 22"


# The settings warning.


@broken
def test_the_real_command_still_refuses_and_shows_no_name(tmp_path, text, kind, place):
    (tmp_path / "config.yaml").write_text(text, encoding="utf-8")
    env = {key: value for key, value in os.environ.items() if not key.startswith("HERMES")}
    env.update(HERMES_HOME=str(tmp_path), HOME=str(tmp_path), PYTHONPATH=str(REPO))

    done = subprocess.run(
        [sys.executable, "-m", "hermes_cli.main", "release", "prepare"],
        env=env, cwd=REPO, capture_output=True, encoding="utf-8", timeout=120,
    )

    assert done.returncode == 1
    assert "Refused: " in done.stdout and "Nothing in the release state was written." in done.stdout
    _says(done.stdout + done.stderr, kind, place)
    logs = list((tmp_path / "logs").rglob("*.log"))
    assert logs and not any(NAME in log.read_text(encoding="utf-8") for log in logs)


@broken
def test_the_log_and_the_kept_reason_show_no_name(home, caplog, text, kind, place):
    (home / "config.yaml").write_text(text, encoding="utf-8")

    with caplog.at_level(logging.WARNING):
        assert config.read_raw_config() == {}

    _says(caplog.text, kind, place)
    _says(config.get_active_config_parse_failure(), kind, place)


def test_the_warning_still_names_the_file_and_the_saved_copy_once_for_each_version(home, caplog):
    path = home / "config.yaml"
    path.write_text(BROKEN["tag"][0], encoding="utf-8")
    with caplog.at_level(logging.WARNING):
        config.read_raw_config()
        config.read_raw_config()
        (copy,) = (home / "backups" / "config").iterdir()
        assert copy.read_text(encoding="utf-8") == BROKEN["tag"][0]
        assert caplog.text.count(f"Failed to parse {path}: ") == 1
        assert caplog.text.count(f"A copy of the corrupted file was saved to {copy}.") == 1

        path.write_text(BROKEN["int"][0], encoding="utf-8")
        config.read_raw_config()

    assert caplog.text.count(f"Failed to parse {path}: ") == 2


def test_a_saved_copy_that_fails_after_its_open_leaves_the_warning_without_a_name(home, monkeypatch, caplog):
    def full(_source, target):
        with open(target, "wb"):
            raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC), str(target))

    monkeypatch.setattr(config_backups.shutil, "copy2", full)
    text, kind, place = BROKEN["tag"]
    (home / "config.yaml").write_text(text, encoding="utf-8")

    with caplog.at_level(logging.WARNING):
        assert config.read_raw_config() == {}

    _says(caplog.text, f"Failed to parse {home / 'config.yaml'}: {kind}", place)
    assert "was saved to" not in caplog.text


def test_a_settings_file_that_is_a_list_keeps_the_text_of_its_type_error(home, caplog):
    (home / "config.yaml").write_text(f"- {NAME}\n", encoding="utf-8")

    with caplog.at_level(logging.WARNING), pytest.raises(RuntimeError):
        config.require_readable_config_before_write()

    _says(caplog.text, "top-level YAML must be a mapping, got list")


@broken
def test_a_broken_managed_file_is_logged_without_a_name(tmp_path, monkeypatch, caplog, text, kind, place):
    (tmp_path / "config.yaml").write_text(text, encoding="utf-8")
    monkeypatch.setattr(managed_scope, "get_managed_dir", lambda: tmp_path)

    with caplog.at_level(logging.WARNING):
        assert managed_scope.load_managed_config() == {}

    _says(caplog.text, kind, place)


# The local listener's address.


@broken
def test_the_listener_address_of_a_broken_file_is_refused_without_a_name(home, text, kind, place):
    (home / "config.yaml").write_text(text, encoding="utf-8")

    with pytest.raises(owner_write_watch.ListenerUnknown) as raised:
        release_cmd._listener_base()

    _says(str(raised.value), kind, place)
    assert raised.value.__cause__ is None and raised.value.__context__ is None  # the reader's error


@pytest.mark.parametrize("port", [-1, 0], ids=["negative", "zero"])
def test_an_unknown_listener_passes_through_unchanged(home, port):
    settings = {"gateway": {"api_server": {"port": port}}}
    (home / "config.yaml").write_text(yaml.safe_dump(settings), encoding="utf-8")

    with pytest.raises(owner_write_watch.ListenerUnknown) as raised:
        release_cmd._listener_base()

    assert str(raised.value) == f"the port {port}, not an integer from 1 to 65535"


@pytest.mark.parametrize(
    ("files", "port"),
    [
        ({}, owner_write_watch.DEFAULT_PORT),
        ({"config.yaml": ""}, owner_write_watch.DEFAULT_PORT),
        ({"gateway.json": json.dumps({"platforms": {"api_server": {"extra": {"port": 9001}}}})}, 9001),
    ],
    ids=["missing", "empty", "record-of-the-previous-version"],
)
def test_a_home_without_a_fault_still_gives_the_address(home, files, port):
    for name, text in files.items():
        (home / name).write_text(text, encoding="utf-8")

    assert release_cmd._listener_base() == f"http://{owner_write_watch.DEFAULT_HOST}:{port}"


def test_a_settings_file_that_cannot_be_opened_keeps_its_own_error(home):
    """A folder in its place: a file error's text holds no name from the file, so nothing changes it."""
    (home / "config.yaml").mkdir()

    with pytest.raises(OSError) as raised:
        release_cmd._listener_base()

    assert utils.yaml_fault(raised.value) == str(raised.value)


def test_a_settings_file_in_another_encoding_keeps_the_text_of_its_error(home, caplog):
    (home / "config.yaml").write_bytes(f"a: {NAME}ÿ\n".encode("latin-1"))

    with caplog.at_level(logging.WARNING):
        assert config.read_raw_config() == {}
    with pytest.raises(owner_write_watch.ListenerUnknown) as raised:
        release_cmd._listener_base()

    for shown in (caplog.text, config.get_active_config_parse_failure(), str(raised.value)):
        _says(shown, "'utf-8' codec can't decode byte 0xff in position 20")


def _breaks():
    """The settings file broke since the release read it: the reader's own error at the listener's read."""
    yaml.safe_load(BROKEN["tag"][0])


def test_a_release_whose_file_breaks_before_the_cutover_refuses_without_a_name(
    root, monkeypatch, capsys  # noqa: F811
):
    monkeypatch.setattr(owner_write_watch, "_listener_base", _breaks)
    _accepted(1)
    host = RoutedHost(plan=ADD_JOBS)

    assert _run(monkeypatch, host) == 1

    out = capsys.readouterr().out
    assert NAME not in out
    assert (
        "Refused: a step before the cutover failed"
        f" (ListenerUnknown: the settings file: {NO_CONSTRUCTOR}, line 2, column 6)."
    ) in out.splitlines()
    assert (host.stops, host.results, host.written) == (0, [], [])


@pytest.mark.linux_only
def test_a_recovery_whose_file_is_broken_tells_the_unknown_address_without_a_name(
    root, monkeypatch, capsys  # noqa: F811
):
    monkeypatch.setattr(release_runner, "_wait", lambda seconds: None)
    monkeypatch.setattr(owner_write_watch, "_listener_base", _breaks)
    batch_id = recovering._stopped_midway()
    reader, actions = recovering._route_files(root, monkeypatch, "all")
    host = recovering.PlanRouteHost(reader, actions, snapshot=recovering.BOTH, live=recovering.HALF)

    assert recovering._command(monkeypatch, host, "recover", str(batch_id)) == 0

    out = capsys.readouterr().out
    assert NAME not in out
    assert (
        "The local listener's address is unknown"
        f" (ListenerUnknown: the settings file: {NO_CONSTRUCTOR}, line 2, column 6)."
    ) in out.splitlines()


# The route list.

LIST = "    allowed_routes:\n      - GET /v1/models\n"


def _refusal(text):
    with pytest.raises(RoutePlanError) as raised:
        apply_routes(text.encode(), RouteChange("default", ("POST /v1/runs",), ()))
    assert NAME not in raised.value.reason
    return raised.value.reason


@pytest.mark.parametrize(("mark", "kind"), [("&", "an anchor"), ("!", "a tag")], ids=["anchor", "tag"])
@pytest.mark.parametrize(
    ("head", "where", "place"),
    [
        ("{}\ngateway:\n  api_server:\n", "the root", "line 1, column 1"),
        ("gateway:\n  {}\n  api_server:\n", "the value of 'gateway'", "line 2, column 3"),
        ("gateway:\n  api_server:\n    {}\n", "the value of 'api_server'", "line 3, column 5"),
    ],
    ids=["root", "gateway", "api_server"],
)
def test_a_route_list_refusal_gives_the_place_and_not_the_name(monkeypatch, mark, kind, head, where, place):
    if mark == "!":  # the gateway cannot build an unknown tag, so its reading is stood in for
        monkeypatch.setattr(release_routes, "_route_list", lambda _text: ("allowlist", ["GET /v1/models"]))

    reason = _refusal(head.format(mark + NAME) + LIST)

    assert reason.endswith(f"condition i does not hold: the parser shows {kind} on {where} ({place})")


def test_the_place_counts_the_lines_of_the_plain_form_and_not_those_of_the_parser():
    """The parser also ends a line at a next-line and at a line separator; the plain form does not.
    So the parser reads an anchor in what the plain form takes for a comment."""
    reason = _refusal(f"# é\u0085\u2028\ngateway:\n# é\u0085  &{NAME}\n  api_server:\n{LIST}")

    assert reason.endswith("the parser shows an anchor on the value of 'gateway' (line 3, column 7)")


@pytest.mark.parametrize(
    ("text", "where", "place"),
    [
        (f"gateway:\n  &{NAME} api_server:\n{LIST}", "the key 'api_server'", "line 2, column 3"),
        (
            f"gateway:\n  api_server:\n    allowed_routes: &{NAME}\n      - GET /v1/models\n",
            "the value of 'allowed_routes'", "line 3, column 21",
        ),
        (
            f"gateway:\n  api_server:\n    allowed_routes:\n      - &{NAME} GET /v1/models\n",
            "the item on line 4", "line 4, column 9",
        ),
    ],
    ids=["key", "list", "item"],
)
def test_the_parser_check_gives_the_place_on_a_key_the_list_and_an_item(text, where, place):
    """An earlier condition refuses each of these files, so the parser check is asked by itself."""
    fault = release_routes._parser_fault(text, [0, 1, 2], range(3, 4))

    assert fault == f"the parser shows an anchor on {where} ({place})"
