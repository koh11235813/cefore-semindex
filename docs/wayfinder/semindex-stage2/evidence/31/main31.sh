#!/bin/bash
# The runs of evidence/31: fixed-period diff sync at sub-2 s periods, judged on within-deadline
# retrieval and on the whole network's wire bytes, on seeds 161 to 180 of the main cell (p 0.2,
# k 4, wv workload, 8-12 s outage shape). Every flag except the period matches main30.sh's
# fixed-diff arms.
#
# 5 fixed-period diff sync arms (jitter 0.1):
#   0.5, 1.0, 1.5 s (new) and the anchors 2.0 s (= ev30 s30b2p0) and 3.695 s (= ev29 s29b3p695),
#   rerun because mininet-debian moved from Cefore 0.12.0 to 0.12.1 on 2026-12-17.
#   stage arm names: b0p5, b1p0, b1p5, b2p0, b3p695
#
# 5 arms x 2 bandwidths (nobw, bw0p1) x 20 seeds (161-180) = 200 runs, serial.
#
# Around every evalrun call, wire_watch.sh (next to this file) samples every switch port's
# counters every 0.5 s into $S/_wire/<stage>_seed<seed>.tsv, outside the evalrun run dir.
#
# Usage:
#   sudo env W=<clean run checkout> bash main31.sh sweep
#   sudo env W=<clean run checkout> bash main31.sh smoke [SEED]   (default seed 71, store /home/lab_shared/ev31-smoke)
#   bash main31.sh --print [SEED]
set -u

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
W="${W:-/home/lab_shared/wt/semindex-ev31}"
R="${R:-/home/lab_shared/cefore-emu-sslab}"
S="${S:-/home/lab_shared/ev31-runs}"
SMOKE_S=/home/lab_shared/ev31-smoke
PY="${PY:-/home/lab_shared/cefore-semindex/.venv/bin/python3}"

SRC_COMMIT=5f2f558637f304b5a588de58a2427a18779971ba

SEEDS_ALL="$(seq 161 180)"
SMOKE_SEED_DEFAULT=71
P=0.2
WIRE_PERIOD_S=0.5

BODY_BYTES=512
QUERY_FILTER='{"zone":"zone1"}'
BW_LIST="0.1"

C="--p $P --k 4 --store-synchronous NORMAL --workload wv --disconnect-duration-s 8 12 --body-bytes $BODY_BYTES"

PRINT=0
WATCH_PID=

refuse_if_testbed_running() {
  local pat
  for pat in '[m]ininet:' '[c]efnetd' '[c]smgrd'; do
    if pgrep -f "$pat" >/dev/null 2>&1; then
      echo "REFUSING: a ${pat//[][]/} process is already running. Stop it before this sweep starts." >&2
      exit 1
    fi
  done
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

# Create a store directory the way evalrun leaves its own: 0755, owned by the sudo invoker, so
# evalrun's store-permission check still passes and the invoker can read and move the files.
make_store_dir() {
  [ -d "$1" ] && return 0
  install -d -m 0755 "$1" || exit 1
  if [ -n "${SUDO_UID:-}" ]; then chown "$SUDO_UID:${SUDO_GID:-$SUDO_UID}" "$1"; fi
}

stop_watch() {
  if [ -n "$WATCH_PID" ]; then
    kill "$WATCH_PID" 2>/dev/null
    wait "$WATCH_PID" 2>/dev/null
    WATCH_PID=
  fi
}

run_one() {
  local stage="$1" seed="$2"
  shift 2
  local tsv="$S/_wire/${stage}_seed${seed}.tsv"
  if [ "$PRINT" = 1 ]; then
    printf '# wire: bash %s/wire_watch.sh %s <main31 pid> %s &\n' "$HERE" "$tsv" "$WIRE_PERIOD_S"
    printf 'env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=%s/src %s -m semindex.evalrun --store %s --recefore %s' \
      "$W" "$PY" "$S" "$R"
    local a
    for a in --stage "$stage" $C --query-filter "$QUERY_FILTER" --seeds "$seed" "$@"; do
      case "$a" in
        *[[:space:]\"]*) printf " '%s'" "$a" ;;
        *) printf ' %s' "$a" ;;
      esac
    done
    printf '\n'
    return 0
  fi
  # evalrun would skip a DONE run anyway; skipping it here keeps its wire file from being truncated.
  if [ -e "$S/$stage/p$P/$seed/DONE" ]; then
    echo "== skip (DONE): $stage seed $seed"
    return 0
  fi
  make_store_dir "$S"
  make_store_dir "$S/_wire"
  bash "$HERE/wire_watch.sh" "$tsv" "$$" "$WIRE_PERIOD_S" &
  WATCH_PID=$!
  env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$W/src" "$PY" -m semindex.evalrun --store "$S" --recefore "$R" \
    --stage "$stage" $C --query-filter "$QUERY_FILTER" --seeds "$seed" "$@"
  local rc=$?
  stop_watch
  if [ -n "${SUDO_UID:-}" ]; then chown "$SUDO_UID:${SUDO_GID:-$SUDO_UID}" "$tsv"; fi
  echo "== exit $rc : --stage $stage --seeds $seed $*"
  if [ "$rc" != 0 ]; then
    echo "REFUSING: semindex.evalrun exited $rc; stopping the sweep." >&2
    exit "$rc"
  fi
}

run_arm() {
  local arm="$1" seed="$2"
  shift 2
  run_one "s31${arm}_nobw" "$seed" "$@"
  local bw
  for bw in $BW_LIST; do
    run_one "s31${arm}_bw${bw//./p}" "$seed" "$@" --bw-mbps "$bw"
  done
}

run_seed() {
  local seed="$1"
  run_arm b0p5 "$seed" --interval-choices 0.5 --choice-jitter 0.1
  run_arm b1p0 "$seed" --interval-choices 1.0 --choice-jitter 0.1
  run_arm b1p5 "$seed" --interval-choices 1.5 --choice-jitter 0.1
  run_arm b2p0 "$seed" --interval-choices 2.0 --choice-jitter 0.1
  run_arm b3p695 "$seed" --interval-choices 3.695 --choice-jitter 0.1
}

sweep() {
  local seed
  for seed in $SEEDS_LIST; do
    run_seed "$seed"
  done
}

preflight() {
  refuse_if_testbed_running
  assert_src_commit
  trap stop_watch EXIT
  trap 'stop_watch; exit 130' INT
  trap 'stop_watch; exit 143' TERM
  echo "== commit $(git -c safe.directory="$W" -C "$W" rev-parse HEAD) dirty=$(git -c safe.directory="$W" -C "$W" status --porcelain | wc -l)" \
    "src-equal-to $SRC_COMMIT" \
    "recefore $(git -c safe.directory="$R" -C "$R" rev-parse HEAD) dirty=$(git -c safe.directory="$R" -C "$R" status --porcelain | wc -l)" \
    "store $S" \
    "start $(date -Is)"
}

case "${1:-}" in
  sweep)
    SEEDS_LIST="$SEEDS_ALL"
    preflight
    sweep
    ;;
  smoke)
    # The smoke never writes to the production store, whatever S says.
    S="$SMOKE_S"
    SEEDS_LIST="${2:-$SMOKE_SEED_DEFAULT}"
    preflight
    run_arm b0p5 "$SEEDS_LIST" --interval-choices 0.5 --choice-jitter 0.1
    ;;
  --print)
    PRINT=1
    if [ -n "${2:-}" ]; then
      SEEDS_LIST="$2"
      echo "== sweep, seed $2 only (10 commands)"
    else
      SEEDS_LIST="$SEEDS_ALL"
      echo "== sweep (200 commands)"
    fi
    sweep
    ;;
  *)
    echo "usage: sudo bash main31.sh sweep | sudo bash main31.sh smoke [SEED]   (or: bash main31.sh --print [SEED])"; exit 2
    ;;
esac
echo "== main31 ${1} finished $(date -Is)"
