#!/bin/bash
# The runs of evidence/32: fixed-period diff sync under three down-length families of the outage
# shape, at three bandwidths, on the untouched seeds 181 to 200. Every flag except the outage
# family, the period and the bandwidth matches main31.sh's fixed-diff arms (p 0.2, k 4, wv
# workload, store-synchronous NORMAL, body 512 B, query filter zone1, jitter 0.1).
#
# Down-length families (mean L, p 0.2, exponential up periods of mean L(1-p)/p):
#   u10  uniform 8-12 s (--disconnect-duration-s 8 12, the evidence/29-31 path, unchanged)
#   e10  exponential, mean 10 s
#   g10  lognormal sigma 1.5, mean 10 s
#   e20  exponential, mean 20 s (100 kbps only)
# Periods 1.0, 1.5, 2.0, 3.0 s; bandwidths 10, 30, 100 kbps (--bw-mbps 0.01, 0.03, 0.1).
#
# Stage name s32<family><L>t<period>k<kbps>, e.g. s32u10t1p5k100: 14 characters in every cell,
# because the group name (<stage>_p020_seed<seed>) rides on every sync name and its length would
# otherwise differ between cells in the wire bytes.
#
# Production, store /home/lab_shared/ev32-runs, in this order, seeds outer within each stage:
#   stage 1: u10, e10 x 3 bandwidths x 4 periods x seeds 181-200 = 480 runs
#   stage 2: g10      x 3 bandwidths x 4 periods x seeds 181-200 = 240 runs
#   stage 3: e20      x 100 kbps     x 4 periods x seeds 181-200 =  80 runs
# Per seed: 24 + 12 + 4 = 40 commands; 800 in all.
# Preview (store /home/lab_shared/ev32-preview): u10, e10, g10 x 4 periods x 10 kbps x seeds 71-73 = 36.
# Smoke (store /home/lab_shared/ev32-smoke): u10, e10, g10 x 1.5 s x 100 kbps x seeds 71-72 = 6.
#
# Only seeds 71-80 (dev) and 181-200 (evaluation) are allowed; any other seed is refused.
#
# Around every evalrun call, wire_watch.sh (next to this file) samples every switch port's
# counters every 0.5 s into $S/_wire/<stage>_seed<seed>.tsv, outside the evalrun run dir.
#
# Usage:
#   sudo env W=<clean run checkout> bash main32.sh sweep [1|2|3]   (no argument: stages 1, 2, 3)
#   sudo env W=<clean run checkout> bash main32.sh preview
#   sudo env W=<clean run checkout> bash main32.sh smoke
#   bash main32.sh --print [SEED|smoke|preview]
set -u

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
W="${W:-/home/lab_shared/wt/semindex-ev32}"
R="${R:-/home/lab_shared/cefore-emu-sslab}"
S="${S:-/home/lab_shared/ev32-runs}"
PREVIEW_S=/home/lab_shared/ev32-preview
SMOKE_S=/home/lab_shared/ev32-smoke
PY="${PY:-/home/lab_shared/cefore-semindex/.venv/bin/python3}"

SRC_COMMIT=0dc60a403404bcce479c88f1091ccb7ad0f33036

SEEDS_ALL="$(seq 181 200)"
PREVIEW_SEEDS="$(seq 71 73)"
SMOKE_SEEDS="$(seq 71 72)"
P=0.2
WIRE_PERIOD_S=0.5

BODY_BYTES=512
QUERY_FILTER='{"zone":"zone1"}'
PERIODS="1.0 1.5 2.0 3.0"
BWS_ALL="0.01 0.03 0.1"

# The family's disconnect flags go between these two, where main31.sh has --disconnect-duration-s,
# so a u10 command reads exactly as main31.sh's does but for the stage, the store and W.
C_HEAD="--p $P --k 4 --store-synchronous NORMAL --workload wv"
C_TAIL="--body-bytes $BODY_BYTES"

PRINT=0
WATCH_PID=

# A seed outside the dev range 71-80 and the evaluation range 181-200 would spend a seed set that
# is reserved (81-100, 121-160) or already used for selection (161-180), so it is never run.
seed_allowed() {
  case "$1" in
    7[1-9] | 80 | 18[1-9] | 19[0-9] | 200) return 0 ;;
    *) return 1 ;;
  esac
}

# The disconnect flags of one family label.
family_flags() {
  case "$1" in
    u10) echo "--disconnect-duration-s 8 12" ;;
    e10) echo "--disconnect-down exponential --disconnect-mean-s 10" ;;
    g10) echo "--disconnect-down lognormal --disconnect-mean-s 10 --disconnect-lognormal-sigma 1.5" ;;
    e20) echo "--disconnect-down exponential --disconnect-mean-s 20" ;;
  esac
}

# Stage name of one cell, fixed width: s32 + family (3) + t + period (3) + k + kbps (3).
stage_name() {
  local fam="$1" period="$2" bw="$3" kbps
  case "$bw" in
    0.01) kbps=010 ;;
    0.03) kbps=030 ;;
    0.1) kbps=100 ;;
  esac
  echo "s32${fam}t${period//./p}k${kbps}"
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
    echo "REFUSING: seed $seed is not in the allowed seeds (71-80, 181-200)." >&2
    exit 2
  fi
  local tsv="$S/_wire/${stage}_seed${seed}.tsv"
  if [ "$PRINT" = 1 ]; then
    printf '# wire: bash %s/wire_watch.sh %s <main32 pid> %s &\n' "$HERE" "$tsv" "$WIRE_PERIOD_S"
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

# One seed's cells for the given families, bandwidths and periods, in that nesting order.
run_cells() {
  local seed="$1" fams="$2" bws="$3" periods="$4" fam bw period
  for fam in $fams; do
    for bw in $bws; do
      for period in $periods; do
        run_one "$(stage_name "$fam" "$period" "$bw")" "$seed" "$fam" \
          --interval-choices "$period" --choice-jitter 0.1 --bw-mbps "$bw"
      done
    done
  done
}

# One production stage over every seed in SEEDS_LIST, seeds outer, so a stage stopped partway
# leaves whole seeds that pair across all of its cells.
run_stage() {
  local seed
  for seed in $SEEDS_LIST; do
    case "$1" in
      1) run_cells "$seed" "u10 e10" "$BWS_ALL" "$PERIODS" ;;
      2) run_cells "$seed" "g10" "$BWS_ALL" "$PERIODS" ;;
      3) run_cells "$seed" "e20" "0.1" "$PERIODS" ;;
    esac
  done
}

preview() {
  local seed
  for seed in $PREVIEW_SEEDS; do
    run_cells "$seed" "u10 e10 g10" "0.01" "$PERIODS"
  done
}

smoke() {
  local seed
  for seed in $SMOKE_SEEDS; do
    run_cells "$seed" "u10 e10 g10" "0.1" "1.5"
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
    case "${2:-all}" in
      1 | 2 | 3 | all) ;;
      *) echo "usage: sudo bash main32.sh sweep [1|2|3]"; exit 2 ;;
    esac
    SEEDS_LIST="$SEEDS_ALL"
    preflight
    if [ "${2:-all}" = all ]; then
      run_stage 1
      run_stage 2
      run_stage 3
    else
      run_stage "$2"
    fi
    ;;
  preview)
    # The preview and the smoke never write to the production store, whatever S says.
    S="$PREVIEW_S"
    preflight
    preview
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
        echo "== smoke (6 commands)"
        smoke
        ;;
      preview)
        S="$PREVIEW_S"
        echo "== preview (36 commands)"
        preview
        ;;
      "")
        SEEDS_LIST="$SEEDS_ALL"
        echo "== sweep (800 commands: stage 1 480, stage 2 240, stage 3 80)"
        run_stage 1
        run_stage 2
        run_stage 3
        ;;
      *)
        SEEDS_LIST="$2"
        echo "== sweep, seed $2 only (40 commands: stage 1 24, stage 2 12, stage 3 4)"
        run_stage 1
        run_stage 2
        run_stage 3
        ;;
    esac
    ;;
  *)
    echo "usage: sudo bash main32.sh sweep [1|2|3] | preview | smoke   (or: bash main32.sh --print [SEED|smoke|preview])"; exit 2
    ;;
esac
echo "== main32 ${1} finished $(date -Is)"
