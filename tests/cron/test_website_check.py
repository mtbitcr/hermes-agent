"""The website check: one report for each new version, silence for a version that was checked."""

import io
import json
import re
import subprocess

import pytest

from cron.scripts import website_check

REAL_READ = website_check._read
OLD, NEW = "a" * 40, "b" * 40
GOOD = {"performance": 60, "accessibility": 100, "best-practices": 100, "seo": 100, "kb": 80}


@pytest.fixture
def site(tmp_path, monkeypatch):
    """A website of two pages at version NEW; ``answers`` holds the scores that each run gives, page by page."""

    class Site:
        version, runs, answers, record = NEW, [], {}, tmp_path / "cron" / "website_check.json"

        def read(self, path, whole=False):
            if self.version is None:
                raise OSError("the site does not answer")
            return {"/version.json": json.dumps({"commit": self.version}),
                    "/": '<a href="/contact/"><a href="/"><a href="/x.svg"><a href="//evil.example/"><a href="/$(id)/">'
                    }[path]

        def ssh(self, command, *, input, **_):
            pages = command[2].split(" -s -- ")[1].split()
            self.runs.append(pages)
            rows = [[page, form, self.answers.get((len(self.runs), page, form), GOOD)]
                    for page in pages for form in ("desktop", "mobile")]
            return subprocess.CompletedProcess(command, 0, "\n".join(map(json.dumps, rows)), "")

    found = Site()
    monkeypatch.setattr(website_check, "get_hermes_home", lambda: tmp_path)
    monkeypatch.setattr(website_check, "_runner_route", lambda home: ("runner", "/scripts"))
    monkeypatch.setattr(website_check, "_read", found.read)
    monkeypatch.setattr(website_check.subprocess, "run", found.ssh)
    return found


def test_a_new_version_is_checked_and_reported_once(site, capsys):
    assert website_check.main() == 0
    assert capsys.readouterr().out == (
        "The website version bbbbbbbb is live. All 2 pages passed the check at both sizes.\n")
    assert website_check.main() == 0
    assert capsys.readouterr().out == "" and site.runs == [["/", "/contact/"]]


GONE = {"performance": 0, "accessibility": 0, "best-practices": 0, "seo": 0, "kb": None}


def test_only_a_second_low_result_counts(site, capsys):
    heavy = {**GOOD, "seo": 92, "kb": 151}
    site.answers = {(1, "/", "mobile"): {**GOOD, "seo": 91}, (1, "/contact/", "desktop"): heavy,
                    (2, "/contact/", "desktop"): heavy, (2, "/contact/", "mobile"): GONE}
    website_check.main()
    assert site.runs == [["/", "/contact/"], ["/", "/contact/"]]
    assert capsys.readouterr().out.splitlines()[1:] == [
        "- /contact/ on a computer: search 92, 151 KB", "- /contact/ on a phone: no result"]
    assert json.loads(site.record.read_text()) == {"checked": NEW}



def test_a_page_that_lighthouse_cannot_load_is_reported_as_no_result(site, capsys):
    site.answers = {(run, "/contact/", form): GONE for run in (1, 2) for form in ("desktop", "mobile")}
    assert website_check.main() == 0
    assert site.runs == [["/", "/contact/"], ["/contact/"]]
    assert capsys.readouterr().out.splitlines()[1:] == [
        "- /contact/ on a computer: no result", "- /contact/ on a phone: no result"]
    assert json.loads(site.record.read_text()) == {"checked": NEW}


def test_a_page_without_a_weight_in_the_first_run_passes_when_the_second_run_is_good(site, capsys):
    site.answers = {(1, "/contact/", "desktop"): GONE}
    assert website_check.main() == 0
    assert site.runs == [["/", "/contact/"], ["/contact/"]]
    assert capsys.readouterr().out == "The website version bbbbbbbb is live. All 2 pages passed the check at both sizes.\n"
    assert json.loads(site.record.read_text()) == {"checked": NEW}


def test_a_failed_run_is_told_once_and_tried_again(site, capsys, monkeypatch):
    def broken(command, **_):
        raise subprocess.CalledProcessError(255, command)

    monkeypatch.setattr(website_check.subprocess, "run", broken)
    website_check.main()
    website_check.main()
    assert capsys.readouterr().out == "The check of the live website could not run. It tries again each hour.\n"
    monkeypatch.setattr(website_check.subprocess, "run", site.ssh)
    website_check.main()
    assert "All 2 pages passed" in capsys.readouterr().out and json.loads(site.record.read_text()) == {"checked": NEW}


def test_a_site_that_is_down_is_told_once_for_each_failure(site, capsys):
    site.record.parent.mkdir()
    site.record.write_text(json.dumps({"checked": NEW}))
    for version, told in ((None, True), (None, False), (NEW, False), (None, True)):
        site.version = version
        website_check.main()
        assert bool(capsys.readouterr().out) is told
    assert site.runs == []


def _home(monkeypatch, site, html):
    original = site.read
    monkeypatch.setattr(website_check, "_read", lambda path, whole=False: html if path == "/" else original(path))


def test_only_plain_page_addresses_reach_the_remote_command(site, monkeypatch):
    hostile = ["/Contact/", "/café/", "/a\x00b/", "/a b/", "/a;id/", "/a`id`/", "/a$(id)/", "/a'b/", "/a\nb/",
               "/a/../", "/a//b/", "//evil/", "/a?x=1/", "/٣/", "/a_b/", "/a.b/", "/x.svg", "contact/", "/nodash"]
    _home(monkeypatch, site, "".join(f'<a href="{page}">' for page in ["/a-b/c1/", *hostile, "/z/"]))
    seen = []
    monkeypatch.setattr(website_check.subprocess, "run", lambda command, **kw: seen.append(command) or site.ssh(command, **kw))
    website_check.main()
    assert site.runs == [["/", "/a-b/c1/", "/z/"]]
    assert re.fullmatch(r"[^\n]* -s -- [a-z0-9/ -]+", seen[0][2])


def test_the_remote_run_is_decoded_as_utf8_with_replacement(site, monkeypatch):
    seen = []
    monkeypatch.setattr(website_check.subprocess, "run", lambda command, **kw: seen.append(kw) or site.ssh(command, **kw))
    website_check.main()
    assert seen and all(kw["encoding"] == "utf-8" and kw["errors"] == "replace" for kw in seen)


@pytest.mark.parametrize("html", ["", "no links", '<a href="/">', "é\x00٣"])
def test_a_home_page_without_links_is_checked_alone(site, capsys, monkeypatch, html):
    _home(monkeypatch, site, html)
    website_check.main()
    assert site.runs == [["/"]]
    assert capsys.readouterr().out == "The website version bbbbbbbb is live. All 1 pages passed the check at both sizes.\n"


@pytest.mark.parametrize("answer", [
    "", "not json", "[]", "null", "5", '{}', '{"commit": null}', '{"commit": 5}', '{"commit": ""}',
    '{"commit": "' + "b" * 39 + '"}', '{"commit": "' + "b" * 41 + '"}', '{"commit": "' + "B" * 40 + '"}',
    '{"commit": "' + "b" * 40 + '\\n"}', '{"commit": "' + "b" * 39 + '\\u0000"}', '{"commit": "' + "b" * 39 + '\\u00e9"}',
    '{"commit": "' + "\\u0663" * 40 + '"}'])
def test_a_version_file_that_is_not_a_version_counts_as_a_failure(site, capsys, monkeypatch, answer):
    original = site.read
    monkeypatch.setattr(website_check, "_read", lambda path, whole=False: answer if path == "/version.json" else original(path))
    website_check.main()
    website_check.main()
    assert capsys.readouterr().out == "The check of the live website could not run. It tries again each hour.\n"
    assert "checked" not in json.loads(site.record.read_text()) and site.runs == []


def test_a_home_page_that_cannot_be_read_counts_as_a_failure(site, capsys, monkeypatch):
    original = site.read

    def read(path, whole=False):
        if path == "/":
            raise OSError("reset")
        return original(path)

    monkeypatch.setattr(website_check, "_read", read)
    website_check.main()
    assert capsys.readouterr().out.startswith("The check of the live website could not run")
    assert site.runs == [] and "checked" not in json.loads(site.record.read_text())


class _Answer(io.BytesIO):
    def __init__(self, data, status=200):
        super().__init__(data)
        self.status = status

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False


def test_read_asks_with_its_own_name_and_decodes_multibyte_text(monkeypatch):
    asked = []
    monkeypatch.setattr(website_check.urllib.request, "urlopen",
                        lambda request, timeout: asked.append((request, timeout)) or _Answer("café \U0001f600".encode()))
    assert website_check._read("/x") == "café \U0001f600"
    request, timeout = asked[0]
    assert request.full_url == website_check.SITE + "/x" and request.get_header("User-agent") == "website-check" and timeout
    for bad in (b"\xff\xfe", b"\xc3"):
        monkeypatch.setattr(website_check.urllib.request, "urlopen", lambda request, timeout, bad=bad: _Answer(bad))
        with pytest.raises(UnicodeDecodeError):
            website_check._read("/")
    monkeypatch.setattr(website_check.urllib.request, "urlopen", lambda request, timeout: _Answer(b""))
    assert website_check._read("/") == ""


@pytest.mark.parametrize("stdout", [
    "", "\n", "garbage", '["/", "desktop", {}]', '["/", "desktop"]', '[1]', "null", '["/x/", "desktop", {}]',
    '["/\\u0000", "desktop", {}]', '["/café", "mobile", {}]', '["/", "desktop", null]', '["/", "desktop", 5]'])
def test_an_answer_that_is_cut_off_or_odd_counts_as_a_failure(site, capsys, monkeypatch, stdout):
    monkeypatch.setattr(website_check.subprocess, "run",
                        lambda command, **kw: subprocess.CompletedProcess(command, 0, stdout, ""))
    website_check.main()
    website_check.main()
    assert capsys.readouterr().out == "The check of the live website could not run. It tries again each hour.\n"
    assert "checked" not in json.loads(site.record.read_text())


def test_scores_of_zero_are_low_and_missing_scores_are_named(site, capsys):
    site.answers = {(1, "/", "desktop"): {"accessibility": 0, "best-practices": 100, "seo": 0, "kb": 0},
                    (2, "/", "desktop"): {"accessibility": 0, "best-practices": 100, "seo": 0, "kb": 0},
                    (1, "/contact/", "mobile"): {"kb": 150}, (2, "/contact/", "mobile"): {"kb": 150}}
    website_check.main()
    assert capsys.readouterr().out.splitlines() == [
        "The website version bbbbbbbb is live, and 2 of 4 checks failed. Each score must be 100 and each page at most"
        " 150 KB.",
        "- / on a computer: accessibility 0, search 0",
        "- /contact/ on a phone: accessibility None, best practices None, search None"]


def test_a_script_without_a_runner_route_is_told_once(site, capsys, monkeypatch):
    monkeypatch.setattr(website_check, "_runner_route", lambda home: None)
    website_check.main()
    website_check.main()
    assert capsys.readouterr().out == "The check of the live website could not run. It tries again each hour.\n"
    assert site.runs == []


def test_a_failure_after_a_good_run_is_told_again(site, capsys, monkeypatch):
    def broken(command, **_):
        raise subprocess.TimeoutExpired(command, 1500)

    website_check.main()
    assert "All 2 pages passed" in capsys.readouterr().out
    site.version = "c" * 40
    monkeypatch.setattr(website_check.subprocess, "run", broken)
    website_check.main()
    website_check.main()
    assert capsys.readouterr().out == "The check of the live website could not run. It tries again each hour.\n"
    assert json.loads(site.record.read_text()) == {"checked": NEW, "failed": "TimeoutExpired"}
    monkeypatch.setattr(website_check.subprocess, "run", site.ssh)
    website_check.main()
    assert "version cccccccc is live" in capsys.readouterr().out
    monkeypatch.setattr(website_check.subprocess, "run", broken)
    site.version = "d" * 40
    website_check.main()
    assert capsys.readouterr().out.startswith("The check of the live website could not run")


@pytest.mark.parametrize("stored", [
    b"", b"\x00", b"\xff\xfe\x00", "café".encode(), b"{", b'{"checked": "' + NEW.encode() + b'"',
    b"[]", b"null", b'"failed"', b"5", b"true", b'{"checked": 5}', b'{"checked": null}', b'{"checked": ["x"]}',
    b'{"version": "' + NEW.encode() + b'"}', b'{"checked": "' + OLD.encode() + b'", "failed": null}'])
def test_a_record_that_this_script_does_not_know_is_replaced_after_one_report(site, capsys, stored):
    site.record.parent.mkdir()
    site.record.write_bytes(stored)
    website_check.main()
    assert "All 2 pages passed" in capsys.readouterr().out
    assert json.loads(site.record.read_text()) == {"checked": NEW}
    website_check.main()
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("stored", [b"[]", b"null", b'"x"', b"5"])
def test_a_record_that_is_not_an_object_does_not_hide_a_failure(site, capsys, monkeypatch, stored):
    site.record.parent.mkdir()
    site.record.write_bytes(stored)
    monkeypatch.setattr(website_check.subprocess, "run", lambda command, **_: (_ for _ in ()).throw(OSError("no ssh")))
    assert website_check.main() == 0
    assert capsys.readouterr().out == "The check of the live website could not run. It tries again each hour.\n"
    assert json.loads(site.record.read_text()) == {"failed": "OSError"}


def test_a_record_that_cannot_be_read_counts_as_not_checked(site, capsys, monkeypatch):
    site.record.parent.mkdir()
    site.record.write_text(json.dumps({"checked": NEW}))
    monkeypatch.setattr(type(site.record), "read_text", lambda self, **_: (_ for _ in ()).throw(PermissionError("no")))
    website_check.main()
    assert "All 2 pages passed" in capsys.readouterr().out


def test_a_record_that_cannot_be_written_stops_loudly_and_is_tried_again(site, capsys, monkeypatch):
    real = type(site.record).write_text

    def half(self, text, **kw):
        real(self, text[:3], **kw)
        raise OSError("disk full")

    monkeypatch.setattr(type(site.record), "write_text", half)
    with pytest.raises(OSError):
        website_check.main()
    assert "All 2 pages passed" in capsys.readouterr().out
    monkeypatch.setattr(type(site.record), "write_text", real)
    website_check.main()
    assert "All 2 pages passed" in capsys.readouterr().out
    assert json.loads(site.record.read_text()) == {"checked": NEW}
    website_check.main()
    assert capsys.readouterr().out == "" and len(site.runs) == 2


def _web(monkeypatch, home, status=200):
    def urlopen(request, timeout):
        if request.full_url.endswith("/version.json"):
            return _Answer(json.dumps({"commit": NEW}).encode())
        if isinstance(home, Exception):
            raise home
        return _Answer(home, status)

    monkeypatch.setattr(website_check.urllib.request, "urlopen", urlopen)


def _failed_then_recovered(site, capsys, monkeypatch, home, status=200, error="ValueError"):
    site.record.parent.mkdir()
    site.record.write_text(json.dumps({"checked": OLD}))
    monkeypatch.setattr(website_check, "_read", REAL_READ)
    _web(monkeypatch, home, status)
    website_check.main()
    assert capsys.readouterr().out == "The check of the live website could not run. It tries again each hour.\n"
    assert site.runs == [] and json.loads(site.record.read_text()) == {"checked": OLD, "failed": error}
    _web(monkeypatch, b'<a href="/contact/"></html>')
    website_check.main()
    assert "All 2 pages passed" in capsys.readouterr().out and site.runs == [["/", "/contact/"]]
    assert json.loads(site.record.read_text()) == {"checked": NEW}


@pytest.mark.parametrize("home", [
    b'<a href="/contact/"></html>', b'<a href="/contact/"></html>\n', b'<a href="/contact/"></html> \t\r\n\n ',
    '<a href="/contact/">é\x00٣</html>\u3000'.encode()])
def test_a_whole_home_page_is_accepted_and_its_links_are_checked(site, capsys, monkeypatch, home):
    monkeypatch.setattr(website_check, "_read", REAL_READ)
    _web(monkeypatch, home)
    website_check.main()
    assert "All 2 pages passed" in capsys.readouterr().out and site.runs == [["/", "/contact/"]]
    assert json.loads(site.record.read_text()) == {"checked": NEW}


@pytest.mark.parametrize("home", [
    b'<a href="/contact/"', b'<a href="/contact/">', b'<a href="/contact/"></htm', b"", b"   \n", b"</html>x",
    b"</html>\x00", b"</html></html", b"<a href=\"/contact/\"></html></a>"])
def test_a_home_page_that_does_not_end_with_html_leaves_the_version_unchecked_and_is_tried_again(
        site, capsys, monkeypatch, home):
    _failed_then_recovered(site, capsys, monkeypatch, home)


@pytest.mark.parametrize("status", [204, 206, 203, 0, -1])
def test_a_home_page_with_a_status_other_than_200_leaves_the_version_unchecked_and_is_tried_again(
        site, capsys, monkeypatch, status):
    _failed_then_recovered(site, capsys, monkeypatch, b'<a href="/contact/"></html>', status)


def test_a_home_page_that_the_hosting_refuses_leaves_the_version_unchecked_and_is_tried_again(
        site, capsys, monkeypatch):
    refused = website_check.urllib.error.HTTPError(website_check.SITE + "/", 503, "down", {}, None)
    _failed_then_recovered(site, capsys, monkeypatch, refused, error="HTTPError")


@pytest.mark.parametrize("home", [
    b"x" * 2_000_001, b"x" * 2_000_000 + b"</html>", b"<html>" + b"x" * 2_000_001 + b"</html>"],
    ids=["no-end", "end-past-the-limit", "whole-but-big"])
def test_a_home_page_over_the_limit_leaves_the_version_unchecked_and_is_tried_again(site, capsys, monkeypatch, home):
    _failed_then_recovered(site, capsys, monkeypatch, home)


def test_read_takes_a_whole_page_up_to_the_limit_and_the_version_file_needs_no_html_end(monkeypatch):
    page = b"x" * (2_000_000 - 7) + b"</html>"
    for body, whole in ((page, True), ("é\x00٣</html>\n".encode(), True), (b"abc", False), (b"", False),
                        (b"x" * 2_000_000, False)):
        monkeypatch.setattr(website_check.urllib.request, "urlopen", lambda request, timeout, b=body: _Answer(b))
        assert website_check._read("/", whole=whole) == body.decode()


@pytest.mark.parametrize("body, status", [(b"", 200), (b"abc", 200), (b"x" * 2_000_001, 200), (b"</html>", 206),
                                          (b"</html>", 204), (b"</html>\x00", 200)],
                         ids=["empty", "short", "big", "206", "204", "nul"])
def test_read_of_a_page_that_is_not_whole_raises(monkeypatch, body, status):
    monkeypatch.setattr(website_check.urllib.request, "urlopen", lambda request, timeout: _Answer(body, status))
    with pytest.raises(ValueError):
        website_check._read("/", whole=True)


def test_a_report_that_is_missing_after_the_immediate_retry_counts_as_a_failure_and_is_tried_again(
        site, capsys):
    site.record.parent.mkdir()
    site.record.write_text(json.dumps({"checked": OLD}))
    site.answers = {(run, "/contact/", "mobile"): None for run in (1, 2, 3, 4)}
    website_check.main()
    website_check.main()
    assert capsys.readouterr().out == "The check of the live website could not run. It tries again each hour.\n"
    assert site.runs == [["/", "/contact/"], ["/contact/"]] * 2
    assert json.loads(site.record.read_text()) == {"checked": OLD, "failed": "RuntimeError"}
    site.answers, site.runs = {}, []
    website_check.main()
    assert "All 2 pages passed" in capsys.readouterr().out and site.runs == [["/", "/contact/"]]
    assert json.loads(site.record.read_text()) == {"checked": NEW}


def test_a_report_that_is_missing_at_first_and_there_on_the_immediate_retry_gives_a_normal_result(site, capsys):
    site.answers = {(1, "/", "desktop"): None, (1, "/contact/", "mobile"): None}
    website_check.main()
    assert site.runs == [["/", "/contact/"], ["/", "/contact/"]]
    assert capsys.readouterr().out == "The website version bbbbbbbb is live. All 2 pages passed the check at both sizes.\n"
    assert json.loads(site.record.read_text()) == {"checked": NEW}


def test_a_valid_report_of_a_failing_page_is_recorded_beside_a_report_that_came_back_on_the_retry(site, capsys):
    low = {**GOOD, "seo": 90}
    site.answers = {(1, "/", "desktop"): None, (1, "/contact/", "mobile"): low, (2, "/contact/", "mobile"): low}
    website_check.main()
    assert capsys.readouterr().out.splitlines()[1:] == ["- /contact/ on a phone: search 90"]
    assert json.loads(site.record.read_text()) == {"checked": NEW}
