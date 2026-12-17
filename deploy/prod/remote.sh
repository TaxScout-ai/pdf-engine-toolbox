#!/bin/bash
# TAX-14396: deploy one engine commit on the prod Coolify host, smoke-test it, and
# put the previous commit back when the deploy or the smoke test fails.
# Rendered by deploy/prod/deploy.sh (commit and smoke test filled in) and run through
# ~/ops/prod-ssm.sh. Not secret: commit SHAs and Coolify app ids only.
set -u
ENGINE=vppribtpugg0vnngp8ooigiw          # Coolify app: pdf-engine-toolbox
SAAS=b0w80880wws4go4gowc4ks0k            # Coolify app: the CPA web app
WORKER=u9dcmckxvq0fb0uifmb1shhr          # Coolify app: the Inngest worker, which masks documents
KEY=PDF_ENGINE_EXPECTED_SOURCE_COMMIT
NEW=@NEW@
TOKEN=$(aws ssm get-parameter --region us-east-1 --name /coolify/admin-token --with-decryption --query Parameter.Value --output text)
API=http://localhost:8000/api/v1
H=(-H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json")

engine_sha() { curl -fsS "${H[@]}" "$API/applications/$ENGINE" | jq -r '.git_commit_sha'; }

pin() {  # the engine app, and the expected engine commit of both CPA apps, to $1
  curl -fsS -o /dev/null -X PATCH "${H[@]}" --data "$(jq -cn --arg s "$1" '{git_commit_sha:$s}')" \
    "$API/applications/$ENGINE" || return 1
  local app body method
  body=$(jq -cn --arg k "$KEY" --arg v "$1" '{key:$k, value:$v, is_preview:false, is_literal:true}')
  for app in "$SAAS" "$WORKER"; do
    method=POST
    curl -fsS "${H[@]}" "$API/applications/$app/envs" | jq -e --arg k "$KEY" \
      'any(.[]; .key==$k and .is_preview==false)' >/dev/null && method=PATCH
    curl -fsS -o /dev/null -X "$method" "${H[@]}" --data "$body" "$API/applications/$app/envs" || return 1
  done
  [ "$(engine_sha)" = "$1" ]
}

deploy() {  # 0 when Coolify finished the deployment; $1=false reuses a built image (a rollback)
  local dep st=""
  dep=$(curl -fsS -X POST "${H[@]}" "$API/deploy?uuid=$ENGINE&force=${1:-true}" | jq -r '.deployments[0].deployment_uuid // empty')
  [ -n "$dep" ] || { echo "deploy: not queued"; return 1; }
  for _ in $(seq 1 90); do
    st=$(curl -fsS "${H[@]}" "$API/deployments/$dep" | jq -r '.status // empty')
    case "$st" in
      finished) echo "deploy $dep: finished"; return 0 ;;
      failed|cancelled*) echo "deploy $dep: $st"; return 1 ;;
    esac
    sleep 10
  done
  echo "deploy $dep: still '$st' after 15 min"; return 1
}

smoke() {  # 0 when the worker's container reaches the engine at $1 and a W-2 comes back masked;
  # $2 = seconds to wait for /health to serve $1 (default 300, 0 = one look)
  local c
  c=$(docker ps --format '{{.Names}}' | grep -m1 "$WORKER") || { echo "SMOKE setup: no worker container"; return 1; }
  docker exec -i -e EXPECT="$1" -e HEALTH_WAIT_S="${2:-300}" "$c" node --input-type=module - <<'JS'
@SMOKE_JS@
JS
}

PREV=$(engine_sha)
echo "engine before: $PREV"
[[ "$PREV" =~ ^[0-9a-f]{40}$ ]] || { echo "RESULT: REFUSED, no current engine commit"; exit 2; }
# The live engine must pass first. Otherwise a failure says nothing about the new
# commit (a broken smoke test, an engine already down), and nothing is changed.
smoke "$PREV" || { echo "RESULT: REFUSED, the live engine ${PREV:0:7} fails the smoke test; nothing changed"; exit 2; }
[ "$PREV" = "$NEW" ] && { echo "RESULT: ALREADY LIVE ${NEW:0:7}"; exit 0; }
if pin "$NEW" && deploy && smoke "$NEW"; then
  echo "RESULT: DEPLOYED ${NEW:0:7} (was ${PREV:0:7})"
  exit 0
fi
echo "rolling back to ${PREV:0:7}"
# A build that failed left the old container serving: one look, and no second
# restart then. (The 2026-12-17 drill waited 5 minutes here with the broken
# engine serving.)
if pin "$PREV" && { smoke "$PREV" 0 || { deploy false && smoke "$PREV"; }; }; then
  echo "RESULT: ROLLED BACK, ${NEW:0:7} failed; ${PREV:0:7} serves again"
  exit 1
fi
echo "RESULT: ROLLBACK FAILED, the engine may be down; engine now $(engine_sha)"
exit 3
