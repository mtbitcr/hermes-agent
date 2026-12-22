#!/bin/bash
# Script-only job: opens the Planner's card for a model check. A run opens a new card when none was opened in the same
# clock hour (Vienna time). The date, the hour and the offset from UTC are the idempotency key, so a later run in the
# same hour gets the same card back. The output is one line for the owner when the card is new, and empty otherwise. Any
# failure ends the run with a nonzero exit.
set -euo pipefail
# One clock read per run. The UTC offset tells apart the two passes through the hour that repeats when clocks go back.
NOW=$(TZ=Europe/Vienna date '+%s %Y-%m-%d %H %z')
read -r START DAY HOUR ZONE <<< "$NOW"
M=${DAY%-*}
# HERMES_HOME is the Planner profile's home. The project is registered in the root home, so the card is opened there.
# The platform command is in the account home that holds the root home. HOME can be the profile's own folder, so neither
# path uses it.
ROOT="${HERMES_HOME:?no profile home is known, so no card was opened}"
ROOT="${ROOT%/profiles/*}"
HM="${ROOT%/*}/.local/bin/hermes"
BODY="Monthly model check for ${M}. Step 1. Run hermes model update-check for this card with the board tool for it; the tool takes no arguments. Note its answer. Step 2, only when step 1 filed no suggestion. Read the official model catalogs of the providers the team uses and the run receipts summary of the last 30 days (kanban_receipts_summary). If one change to a role's model or effort is clearly justified by quality, cost or availability, file it as one suggestion with its reason, its expected effect and its rollback (kanban_recommend), giving it a short label in plain words that names the role and the change but no provider or model name, because the owner's Decisions page hides any title that names one (for example: Lower the checking role's effort by one step); otherwise write one short note that nothing should change. Change no setting, start no other work, and ask for no new access. Finish the card with the answer of step 1 and the result of step 2."
# The title names the date on every day except the first of the month.
TITLE="Monthly model check for ${M}"
[[ "$DAY" == *-01 ]] || TITLE="${TITLE} (${DAY})"
# No card listing here: it would also run the board's readiness pass.
OUT=$(HERMES_HOME="$ROOT" "$HM" kanban --board team-operating-system create "$TITLE" --assignee raphael-planner \
  --project team-operating-system --read-only --idempotency-key "model-update-check:${DAY}T${HOUR}${ZONE}" --created-by model-update-check \
  --body "$BODY" --json)
CREATED=$(printf '%s' "$OUT" | python3 -c 'import json,sys; d=json.load(sys.stdin); print(int(d.get("created_at") or 0))')
[[ "$CREATED" -ge $((START - 5)) ]] && echo "Raphael opened a new model check (${DAY}, ${HOUR}:00 to ${HOUR}:59). A second run in the same hour keeps this check, and a run in a later hour opens a new one. Any suggestion it makes will wait for you on the Decisions page."
exit 0
