#!/bin/bash
# The runs of evidence/30: sensitivity of within-deadline retrieval to sync interval
# parameters (fixed diff-sync periods and reset-on-timeout poll-rule grid), on seeds
# 161 to 180 of the main cell (p 0.2, k 4, wv workload, 8-12 s outage shape), matching
# evidence/29 exactly except for the 26 new arms and 2 bandwidth conditions (no limit,
# 100 kbps).
#
# 26 new arms:
#   - 4 fixed-period diff sync arms: 2.0, 2.7, 5.0, 7.4 s (jitter 0.1)
#       stage arm names: b2p0, b2p7, b5p0, b7p4
#   - 22 poll-rule arms (on_timeout="reset", jitter_frac=0.1):
#       i_min_s in {2.0, 2.7, 3.695} x factor in {1.25, 1.5, 2, 3} x i_max_s in {6.0, 10.043}
#       excluding the 2 points already run in evidence/29:
#         (3.695, 2, 10.043) = T37r (s29t37r_*)
#         (3.695, 1.5, 10.043) = F  (s29f_*)
#       stage arm names: r_<min>_f<fac>_m<max> (dots replaced by p)
#
# 26 arms x 2 bandwidths (nobw, bw0p1) x 20 seeds (161-180) = 1040 runs.
#
# Usage:
#   sudo env W=/home/lab_shared/wt/semindex-ev30 bash main30.sh sweep
#   bash main30.sh --print [SEED]
set -u

W="${W:-/home/lab_shared/wt/semindex-ev30}"
R="${R:-/home/lab_shared/cefore-emu-sslab}"
S="${S:-/home/lab_shared/ev30-runs}"
PY="${PY:-/home/lab_shared/cefore-semindex/.venv/bin/python3}"

SRC_COMMIT_PLACEHOLDER=FILL_IN_THE_REVIEWED_SRC_COMMIT
SRC_COMMIT=5f2f558637f304b5a588de58a2427a18779971ba

SEEDS_ALL="$(seq 161 180)"

BODY_BYTES=512
QUERY_FILTER='{"zone":"zone1"}'
BW_LIST="0.1"

C="--p 0.2 --k 4 --store-synchronous NORMAL --workload wv --disconnect-duration-s 8 12 --body-bytes $BODY_BYTES"

PRINT=0

refuse_if_testbed_running() {
  local pat
  for pat in '[m]ininet:' '[c]efnetd' '[c]smgrd'; do
    if pgrep -f "$pat" >/dev/null 2>&1; then
      echo "REFUSING: a ${pat//[][]/} process is already running. Stop it before this sweep starts." >&2
      exit 1
    fi
  done
}

refuse_if_src_commit_placeholder() {
  if [ "$SRC_COMMIT" = "$SRC_COMMIT_PLACEHOLDER" ]; then
    echo "REFUSING: SRC_COMMIT is still the placeholder. Set it to the reviewed src commit first." >&2
    exit 1
  fi
}

assert_src_commit() {
  local head
  head=$(git -c safe.directory="$W" -C "$W" rev-parse HEAD 2>&1) || {
    echo "REFUSING: cannot read $W's HEAD ($head). Set up the src checkout first." >&2
    exit 1
  }
  if ! git -c safe.directory="$W" -C "$W" merge-base --is-ancestor "$SRC_COMMIT" "$head"; then
    echo "REFUSING: $W at $head does not descend from the src commit $SRC_COMMIT." >&2
    exit 1
  fi
  if ! git -c safe.directory="$W" -C "$W" diff --quiet "$SRC_COMMIT" "$head" -- src; then
    echo "REFUSING: $W's src differs from the src commit $SRC_COMMIT." >&2
    exit 1
  fi
  local status_out
  status_out=$(git -c safe.directory="$W" -C "$W" status --porcelain) || {
    echo "REFUSING: cannot read $W's git status." >&2
    exit 1
  }
  local dirty=0
  [ -n "$status_out" ] && dirty=$(printf '%s\n' "$status_out" | wc -l)
  if [ "$dirty" != 0 ]; then
    echo "REFUSING: $W has $dirty uncommitted change(s); the src checkout must be clean." >&2
    exit 1
  fi
}

run() {
  if [ "$PRINT" = 1 ]; then
    printf 'env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=%s/src %s -m semindex.evalrun --store %s --recefore %s' \
      "$W" "$PY" "$S" "$R"
    local a
    for a in "$@"; do
      case "$a" in
        *[[:space:]\"]*) printf " '%s'" "$a" ;;
        *) printf ' %s' "$a" ;;
      esac
    done
    printf '\n'
    return 0
  fi
  env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$W/src" "$PY" -m semindex.evalrun --store "$S" --recefore "$R" "$@"
  local rc=$?
  echo "== exit $rc : $*"
  if [ "$rc" != 0 ]; then
    echo "REFUSING: semindex.evalrun exited $rc; stopping the sweep." >&2
    exit "$rc"
  fi
}

run_arm() {
  local arm="$1" seed="$2"
  shift 2
  run --stage "s30${arm}_nobw" $C --query-filter "$QUERY_FILTER" --seeds "$seed" "$@"
  local bw
  for bw in $BW_LIST; do
    run --stage "s30${arm}_bw${bw//./p}" $C --query-filter "$QUERY_FILTER" --seeds "$seed" "$@" --bw-mbps "$bw"
  done
}

sweep() {
  local seed imin fac imax arm rule
  for seed in $SEEDS_LIST; do
    # 4 new fixed-period diff-sync arms
    run_arm b2p0 "$seed" --interval-choices 2.0 --choice-jitter 0.1
    run_arm b2p7 "$seed" --interval-choices 2.7 --choice-jitter 0.1
    run_arm b5p0 "$seed" --interval-choices 5.0 --choice-jitter 0.1
    run_arm b7p4 "$seed" --interval-choices 7.4 --choice-jitter 0.1

    # 22 new poll-rule arms (24 grid points minus ev29 T37r and F)
    for imin in 2.0 2.7 3.695; do
      for fac in 1.25 1.5 2 3; do
        for imax in 6.0 10.043; do
          if [ "$imin" = "3.695" ] && [ "$imax" = "10.043" ] && { [ "$fac" = "2" ] || [ "$fac" = "1.5" ]; }; then
            continue
          fi
          arm="r_${imin//./p}_f${fac//./p}_m${imax//./p}"
          rule="{\"i_min_s\": ${imin}, \"factor\": ${fac}, \"i_max_s\": ${imax}, \"jitter_frac\": 0.1, \"on_timeout\": \"reset\"}"
          run_arm "$arm" "$seed" --poll-rule "$rule"
        done
      done
    done
  done
}

case "${1:-}" in
  sweep)
    SEEDS_LIST="$SEEDS_ALL"
    refuse_if_src_commit_placeholder
    refuse_if_testbed_running
    assert_src_commit
    echo "== commit $(git -c safe.directory="$W" -C "$W" rev-parse HEAD) dirty=$(git -c safe.directory="$W" -C "$W" status --porcelain | wc -l)" \
      "src-equal-to $SRC_COMMIT" \
      "recefore $(git -c safe.directory="$R" -C "$R" rev-parse HEAD) dirty=$(git -c safe.directory="$R" -C "$R" status --porcelain | wc -l)" \
      "start $(date -Is)"
    sweep
    ;;
  --print)
    PRINT=1
    if [ "$SRC_COMMIT" = "$SRC_COMMIT_PLACEHOLDER" ]; then
      echo "WARNING: SRC_COMMIT is still the placeholder; \`sweep\` will refuse to run until it is set." >&2
    fi
    if [ -n "${2:-}" ]; then
      SEEDS_LIST="$2"
      echo "== sweep, seed $2 only (52 commands)"
    else
      SEEDS_LIST="$SEEDS_ALL"
      echo "== sweep (1040 commands)"
    fi
    sweep
    ;;
  *)
    echo "usage: sudo bash main30.sh sweep   (or: bash main30.sh --print [SEED])"; exit 2
    ;;
esac
echo "== main30 ${1} finished $(date -Is)"
