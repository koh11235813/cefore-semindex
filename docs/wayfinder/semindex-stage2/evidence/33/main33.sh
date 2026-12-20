#!/bin/bash
# The runs of evidence/33: the shape of ok against the state-poll period between 0.5 and 1.4 s in
# 0.1 s steps, fixed-period diff sync at 100 kbps, under two down-length families of the outage
# shape, on the untouched seeds 201 to 240. Every flag except the period matches main32.sh's
# 100 kbps u10 and e10 cells (p 0.2, k 4, wv workload, store-synchronous NORMAL, body 512 B, query
# filter zone1, jitter 0.1, --bw-mbps 0.1).
#
# Families: u10 uniform 8-12 s (--disconnect-duration-s 8 12), e10 exponential mean 10 s.
# Periods 0.5, 0.6, ..., 1.4 s.
#
# Stage name s33<family>t<period>k100, e.g. s33u10t0p5k100: 14 characters in every cell, as in
# evidence/32, so the group name (<stage>_p020_seed<seed>) has the same length everywhere.
#
# Production, store /home/lab_shared/ev33-runs: seeds 201-240 outer, then family, then period
# ascending: 40 x 2 x 10 = 800 runs.
# Pilot, store /home/lab_shared/ev33-pilot: u10 at 1.0 s, a replicate of that cell under the name
#   s33u10r1p0k100, and 1.1 s, on dev seeds 71-80 = 30 runs. The scenario and jitter streams depend
#   only on the seed, the workload and the node, not on the stage name, so the replicate repeats the
#   1.0 s run exactly but for runtime timing, and measures the run-to-run noise at a zero gap.
# Smoke, store /home/lab_shared/ev33-smoke: u10 and e10 at 0.5 and 1.4 s on dev seed 71 = 4 runs.
#
# Only seeds 71-80 (dev) and 201-240 (evaluation) are allowed; any other seed is refused.
#
# Around every evalrun call, wire_watch.sh (next to this file, copied unchanged from evidence/31)
# samples every switch port's counters every 0.5 s into $S/_wire/<stage>_seed<seed>.tsv.
#
# Usage:
#   sudo env W=<clean run checkout> bash main33.sh sweep | pilot | smoke
#   bash main33.sh --print [SEED|smoke|pilot]
set -u

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
W="${W:-/home/lab_shared/wt/semindex-ev33}"
R="${R:-/home/lab_shared/cefore-emu-sslab}"
S="${S:-/home/lab_shared/ev33-runs}"
PILOT_S=/home/lab_shared/ev33-pilot
SMOKE_S=/home/lab_shared/ev33-smoke
PY="${PY:-/home/lab_shared/cefore-semindex/.venv/bin/python3}"

SRC_COMMIT=0dc60a403404bcce479c88f1091ccb7ad0f33036

SEEDS_ALL="$(seq 201 240)"
PILOT_SEEDS="$(seq 71 80)"
SMOKE_SEEDS="71"
P=0.2
WIRE_PERIOD_S=0.5

BODY_BYTES=512
QUERY_FILTER='{"zone":"zone1"}'
PERIODS="0.5 0.6 0.7 0.8 0.9 1.0 1.1 1.2 1.3 1.4"
FAMILIES="u10 e10"
BW=0.1

C_HEAD="--p $P --k 4 --store-synchronous NORMAL --workload wv"
C_TAIL="--body-bytes $BODY_BYTES"

PRINT=0
WATCH_PID=

# A seed outside the dev range 71-80 and the evaluation range 201-240 would spend a seed set that
# is reserved (81-100, 121-160), of unknown status (101-120) or already used (161-200), so it is
# never run.
seed_allowed() {
  case "$1" in
    7[1-9] | 80 | 20[1-9] | 2[1-3][0-9] | 240) return 0 ;;
    *) return 1 ;;
  esac
}

# The disconnect flags of one family label.
family_flags() {
  case "$1" in
    u10) echo "--disconnect-duration-s 8 12" ;;
    e10) echo "--disconnect-down exponential --disconnect-mean-s 10" ;;
  esac
}

# Stage name of one cell, fixed width: s33 + family (3) + t + period (3) + k100.
stage_name() {
  echo "s33${1}t${2//./p}k100"
}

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
  local stage="$1" seed="$2" fam="$3"
  shift 3
  if ! seed_allowed "$seed"; then
    echo "REFUSING: seed $seed is not in the allowed seeds (71-80, 201-240)." >&2
    exit 2
  fi
  local tsv="$S/_wire/${stage}_seed${seed}.tsv"
  if [ "$PRINT" = 1 ]; then
    printf '# wire: bash %s/wire_watch.sh %s <main33 pid> %s &\n' "$HERE" "$tsv" "$WIRE_PERIOD_S"
    printf 'env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=%s/src %s -m semindex.evalrun --store %s --recefore %s' \
      "$W" "$PY" "$S" "$R"
    local a
    for a in --stage "$stage" $C_HEAD $(family_flags "$fam") $C_TAIL --query-filter "$QUERY_FILTER" --seeds "$seed" "$@"; do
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
    --stage "$stage" $C_HEAD $(family_flags "$fam") $C_TAIL --query-filter "$QUERY_FILTER" --seeds "$seed" "$@"
  local rc=$?
  stop_watch
  if [ -n "${SUDO_UID:-}" ]; then chown "$SUDO_UID:${SUDO_GID:-$SUDO_UID}" "$tsv"; fi
  echo "== exit $rc : --stage $stage --seeds $seed $fam $*"
  if [ "$rc" != 0 ]; then
    echo "REFUSING: semindex.evalrun exited $rc; stopping the sweep." >&2
    exit "$rc"
  fi
}

# One cell: stage name, seed, family, period.
run_cell() {
  run_one "$1" "$2" "$3" --interval-choices "$4" --choice-jitter 0.1 --bw-mbps "$BW"
}

# Seeds outer, so a sweep stopped partway leaves whole seeds that pair across all 20 cells.
sweep() {
  local seed fam period
  for seed in $SEEDS_LIST; do
    for fam in $FAMILIES; do
      for period in $PERIODS; do
        run_cell "$(stage_name "$fam" "$period")" "$seed" "$fam" "$period"
      done
    done
  done
}

pilot() {
  local seed
  for seed in $PILOT_SEEDS; do
    run_cell s33u10t1p0k100 "$seed" u10 1.0
    run_cell s33u10r1p0k100 "$seed" u10 1.0
    run_cell s33u10t1p1k100 "$seed" u10 1.1
  done
}

smoke() {
  local seed fam period
  for seed in $SMOKE_SEEDS; do
    for fam in $FAMILIES; do
      for period in 0.5 1.4; do
        run_cell "$(stage_name "$fam" "$period")" "$seed" "$fam" "$period"
      done
    done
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
  pilot)
    # The pilot and the smoke never write to the production store, whatever S says.
    S="$PILOT_S"
    preflight
    pilot
    ;;
  smoke)
    S="$SMOKE_S"
    preflight
    smoke
    ;;
  --print)
    PRINT=1
    case "${2:-}" in
      smoke)
        S="$SMOKE_S"
        echo "== smoke (4 commands)"
        smoke
        ;;
      pilot)
        S="$PILOT_S"
        echo "== pilot (30 commands)"
        pilot
        ;;
      "")
        SEEDS_LIST="$SEEDS_ALL"
        echo "== sweep (800 commands)"
        sweep
        ;;
      *)
        SEEDS_LIST="$2"
        echo "== sweep, seed $2 only (20 commands)"
        sweep
        ;;
    esac
    ;;
  *)
    echo "usage: sudo bash main33.sh sweep | pilot | smoke   (or: bash main33.sh --print [SEED|smoke|pilot])"; exit 2
    ;;
esac
echo "== main33 ${1} finished $(date -Is)"
