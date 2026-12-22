#!/usr/bin/env python3
"""Script-only hourly cron job: check each page of the live website once after a new version is published.

The hosting publishes main of the website by itself, so no other step looks at the live pages. The pages are the home
page and the pages that it links to. Lighthouse runs on Server 2 in one disposable container of the journeys browser
image, with no mount and no credential, because npx downloads and runs packages. Prints nothing for a version that was
checked.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import urllib.request

from cron.scripts.server_cleanup import _runner_route
from hermes_constants import get_hermes_home

SITE = "https://raphael.agentsbridge.net"
GOALS = {"accessibility": "accessibility", "best-practices": "best practices", "seo": "search"}
# The speed score depends on the load of Server 2 (50 to 98 for the same pages on 2026-12-21), so the weight of the page
# stands for it: 74 to 83 KB on that day.
MAX_KB = 150
MAX_BYTES = 2_000_000
FORMS = {"desktop": "a computer", "mobile": "a phone"}
IN_CONTAINER = """
export CHROME_PATH=$(ls -d /ms-playwright/chromium-*/chrome-linux*/chrome | head -1)
for page in "$@"; do for form in desktop mobile; do
  preset=; [ $form = desktop ] && preset=--preset=desktop
  npx -y lighthouse@12.8.2 "%s$page" $preset --output=json --output-path=/tmp/r.json --quiet \\
    --chrome-flags="--headless=new --no-sandbox --disable-dev-shm-usage" >/dev/null 2>&1
  node -e 'let s = null; try { const r = JSON.parse(require("fs").readFileSync("/tmp/r.json")), t = {};
    for (const k in r.categories) t[k] = Math.round((r.categories[k].score || 0) * 100);
    t.kb = Math.round(r.audits["total-byte-weight"].numericValue / 1024); s = t } catch {}
    console.log(JSON.stringify([process.argv[1], process.argv[2], s]))' "$page" $form
  rm -f /tmp/r.json
done; done
""" % SITE


def _read(path: str, whole: bool = False) -> str:
    # The hosting answers 403 to the default name of urllib.
    request = urllib.request.Request(SITE + path, headers={"User-Agent": "website-check"})
    with urllib.request.urlopen(request, timeout=20) as answer:
        body = answer.read(MAX_BYTES + 1)
        if len(body) > MAX_BYTES:
            raise ValueError("the answer is too big")
        text = body.decode("utf-8")
        # Whole: status 200, ends in </html>. Accepted limit: partial ranges, several length fields, early end after it.
        if whole and (answer.status != 200 or not text.rstrip().endswith("</html>")):
            raise ValueError("the home page is not whole")
        return text


def _measure(alias: str, pages: list[str]) -> dict:
    command = ('docker run --rm -i --entrypoint sh "$(docker images -q raphael-journeys-browser | head -1)" -s -- '
               + " ".join(pages))
    done = subprocess.run(["ssh", alias, command], input=IN_CONTAINER, capture_output=True,
                          text=True, encoding="utf-8", errors="replace", timeout=1500, check=True)
    rows = {(page, form): scores for page, form, scores in map(json.loads, done.stdout.splitlines())}
    return {(page, form): rows[page, form] for page in pages for form in FORMS}  # KeyError: the run was cut off


def _low(scores: dict) -> str:
    if scores.get("kb") is None:
        return "no result"
    low = [f"{name} {scores.get(key)}" for key, name in GOALS.items() if scores.get(key) != 100]
    return ", ".join(low + ([f"{scores['kb']} KB"] if scores["kb"] > MAX_KB else []))


def _report(version: str) -> str:
    pages = sorted({"/", *re.findall(r'href="(/(?:[a-z0-9-]+/)+)"', _read("/", whole=True))})
    alias, _ = _runner_route(get_hermes_home())
    rows = _measure(alias, pages)
    again = sorted({page for (page, _), scores in rows.items() if scores is None or _low(scores)})
    if again:  # about one run in 25 cannot read robots.txt, so only a second low result counts
        rows.update(_measure(alias, again))
    if None in rows.values():  # no report, not a failed page: the next run tries again
        raise RuntimeError("Lighthouse gave no report")
    low = [f"- {page} on {FORMS[form]}: {_low(scores)}" for (page, form), scores in rows.items() if _low(scores)]
    if not low:
        return f"The website version {version[:8]} is live. All {len(pages)} pages passed the check at both sizes."
    return "\n".join([f"The website version {version[:8]} is live, and {len(low)} of {len(rows)} checks failed. Each"
                      f" score must be 100 and each page at most {MAX_KB} KB.", *low])


def main() -> int:
    record = get_hermes_home() / "cron" / "website_check.json"
    try:
        seen = json.loads(record.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        seen = {}
    if not isinstance(seen, dict):
        seen = {}
    try:
        version = re.fullmatch("[0-9a-f]{40}", json.loads(_read("/version.json"))["commit"])[0]
        if version != seen.get("checked"):
            print(_report(version))
        now = {"checked": version}
    except Exception as error:
        if "failed" not in seen:
            print("The check of the live website could not run. It tries again each hour.")
        now = {**seen, "failed": type(error).__name__}
    if now != seen:
        record.parent.mkdir(parents=True, exist_ok=True)
        record.write_text(json.dumps(now), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
