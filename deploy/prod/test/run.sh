#!/usr/bin/env bash
# TAX-14396: deploy/prod/remote.sh against a fake Coolify and a fake engine
# (curl, docker, aws in this folder). Needs bash, jq, python3. Exit 0 = all pass.
set -u
HERE=$(cd "$(dirname "$0")" && pwd); PROD=$(dirname "$HERE")
W=$(mktemp -d); trap 'rm -rf "$W"' EXIT
mkdir "$W/bin"; cp "$HERE/curl" "$HERE/docker" "$HERE/aws" "$W/bin/"; chmod +x "$W/bin/"*
OLD=$(printf 'a%.0s' {1..40}); NEW=$(printf 'b%.0s' {1..40})
python3 - "$PROD" "$NEW" "$W/run.sh" <<'PY'
import pathlib, sys
here, sha, out = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3]
s = (here / "remote.sh").read_text().replace("@NEW@", sha).replace("@SMOKE_JS@", "// js").replace("sleep 10", "sleep 0")
pathlib.Path(out).write_text(s)
PY
fails=0
check() {  # name, expected exit, expected journal, setup...
  local name=$1 want_rc=$2 want_log=$3; shift 3
  export ST="$W/$name"; mkdir -p "$ST"; echo "$OLD" > "$ST/sha"; echo "$OLD" > "$ST/serving"
  for x in "$@"; do eval "$x"; done
  PATH="$W/bin:$PATH" bash "$W/run.sh" > "$ST/out" 2>&1; local rc=$?
  local log; log=$(tr '\n' ';' < "$ST/log")
  if [ "$rc" = "$want_rc" ] && [ "$log" = "$want_log" ]; then echo "ok   $name"
  else echo "FAIL $name: exit $rc (want $want_rc), journal $log (want $want_log)"; fails=$((fails+1)); fi
}
check good 0 "smoke ok aaaaaaa;pin bbbbbbb;env bbbbbbb;env bbbbbbb;deploy bbbbbbb;smoke ok bbbbbbb;"
check broken 1 "smoke ok aaaaaaa;pin bbbbbbb;env bbbbbbb;env bbbbbbb;deploy bbbbbbb;smoke fail bbbbbbb;pin aaaaaaa;env aaaaaaa;env aaaaaaa;look aaaaaaa;smoke fail aaaaaaa;deploy aaaaaaa;smoke ok aaaaaaa;" \
  'echo "$NEW" > "$ST/broken"'
check unbuildable 1 "smoke ok aaaaaaa;pin bbbbbbb;env bbbbbbb;env bbbbbbb;deploy bbbbbbb;pin aaaaaaa;env aaaaaaa;env aaaaaaa;look aaaaaaa;smoke ok aaaaaaa;" \
  'echo "$NEW" > "$ST/unbuildable"'
check live-failing 2 "smoke fail aaaaaaa;" 'echo "$OLD" > "$ST/broken"'
check already-live 0 "smoke ok bbbbbbb;" 'echo "$NEW" > "$ST/sha"; echo "$NEW" > "$ST/serving"'
exit $fails
