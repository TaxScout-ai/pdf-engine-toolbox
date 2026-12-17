#!/usr/bin/env bash
# TAX-14396: the one way to put a PDF engine commit on production.
#
#   deploy/prod/deploy.sh <commit> [--drill]
#
# Refuses a commit that is not on main or whose `engine-tests` check did not
# pass. Then, on the prod Coolify host (through ~/ops/prod-ssm.sh): pins the
# smoke-tests the live engine first (a failure there changes nothing), pins the
# engine to the commit, deploys, smoke-tests it from inside the Inngest worker's
# container (deploy/prod/smoke.mjs: /health serves that build, a fictional W-2
# comes back masked), and on any failure pins the previous commit back,
# redeploys it and smoke-tests that. --drill skips the main/CI gate: only to
# prove the rollback with a deliberately broken commit (founder OK 2026-12-17).
#
# Exit: 0 deployed (or already live), 1 rolled back, 2 refused, 3 rollback failed.
set -euo pipefail
REPO=TaxScout-ai/pdf-engine-toolbox
HERE=$(cd "$(dirname "$0")" && pwd)
[ $# -ge 1 ] || { echo "usage: $0 <commit> [--drill]" >&2; exit 2; }
DRILL=0; [ "${2:-}" = --drill ] && DRILL=1
SHA=$(gh api "repos/$REPO/commits/$1" --jq .sha)
if [ "$DRILL" = 0 ]; then
  on_main=$(gh api "repos/$REPO/compare/$SHA...main" --jq .status)
  case "$on_main" in identical|ahead) ;; *) echo "refused: ${SHA:0:7} is not on main ($on_main)" >&2; exit 2 ;; esac
  tests=$(gh api "repos/$REPO/commits/$SHA/check-runs?check_name=engine-tests" --jq '[.check_runs[].conclusion] | if any(. == "success") then "success" else (first // "none") end')
  [ "$tests" = success ] || { echo "refused: engine-tests on ${SHA:0:7} is '$tests', not success" >&2; exit 2; }
else
  echo "DRILL: no main/CI gate for ${SHA:0:7}"
fi
OUT=$(mktemp "${TMPDIR:-/tmp}/pdf-engine-deploy-XXXXXX.sh")
trap 'rm -f "$OUT"' EXIT
python3 - "$HERE" "$SHA" "$OUT" <<'PY'
import pathlib, sys
here, sha, out = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3]
js = (here / "smoke.mjs").read_text().replace("@W2_B64@", (here / "smoke-w2.pdf.b64").read_text().strip())
script = (here / "remote.sh").read_text().replace("@NEW@", sha).replace("@SMOKE_JS@", js.rstrip("\n"))
pathlib.Path(out).write_text(script)
PY
chmod +x "$OUT"
LOG=$(mktemp); trap 'rm -f "$OUT" "$LOG"' EXIT
"${PROD_SSM:-$HOME/ops/prod-ssm.sh}" "$OUT" | tee "$LOG"
case "$(grep -o 'RESULT: [A-Z ]*' "$LOG" | tail -1)" in
  "RESULT: DEPLOYED "*|"RESULT: ALREADY LIVE "*) exit 0 ;;
  "RESULT: ROLLED BACK"*) exit 1 ;;
  "RESULT: REFUSED"*) exit 2 ;;
  *) exit 3 ;;
esac
