#!/bin/bash
# The runs of evidence/35: does a heavier body load slow name discovery, and does the 20 % share
# reserved for the body then cost discovery? See spec.md, written before any evaluation run.
#
# Everything is evidence/34's u10 cell at 100 kbps (period 3.695 s, jitter 0.1, k 4, wv workload,
# outages uniform 8-12 s, p 0.2, query filter zone1), except: the body size, h4 asking for WINDOW
# chunks at a time, and no probes at h2 (each would fetch a whole body on top of h4's).
#
# Arms:  fn full replication; fe full replication with 20 % of every port guaranteed to the body, at
#        the index's own priority; dn diff sync.
# Sizes: 512 B, 4, 16, 64, 80 and 128 KiB. Every body of a run has the same size.
#
# sweep:  3 arms x 6 sizes x 20 seeds (261-280) = 360 runs, store /home/lab_shared/ev35-runs.
# window: fn fe x 16 and 64 KiB x WINDOW 1 4 8 x dev seeds 71 72 = 24 runs, store ev35-window.
#         pick35.py reads it and names the WINDOW the sweep must use.
# smoke:  dev seed 71, WINDOW 8, 128 KiB: dn at 10 Mbps without outages, then fn and fe at 100 kbps
#         = 3 runs, store ev35-smoke. check35.py reads it.
#
# Stage name s35<arm>w<window>b<bytes, 6 digits>, e.g. s35few4b016384: one length in every cell,
# because the name is part of every Interest.
#
# ../34/share_watch.sh builds the arm on each port and samples the counters into
# $S/_share/<stage>_seed<seed>.tsv. A run where it did not build all 16 ports stops the sweep.
#
# Usage:
#   sudo env W=<clean run checkout> bash main35.sh smoke | window
#   sudo env W=<clean run checkout> WINDOW=<1|4|8> [SEEDS="261 262 ..."] bash main35.sh sweep
#   [WINDOW=..] bash main35.sh --print sweep | smoke | window
set -u

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
W="${W:-/home/lab_shared/wt/semindex-ev35run}"
R="${R:-/home/lab_shared/cefore-emu-sslab}"
PY="${PY:-/home/lab_shared/cefore-semindex/.venv/bin/python3}"

SRC_COMMIT=4e8b17c61631a15d8d022fc895f93a2949d8998e

SEEDS_ALL="$(seq 261 280)"
SIZES="512 4096 16384 65536 81920 131072"
PERIOD=3.695
N_PORTS=16
QUERY_FILTER='{"zone":"zone1"}'
OUTAGES="--p 0.2 --disconnect-duration-s 8 12"

PRINT=0
WATCH_PID=

# 71-80 are for development and 261-280 for this evaluation. Every other seed is reserved, of
# unknown status or already used, so it is never run.
seed_allowed() {
  case "$1" in
    7[1-9] | 80 | 26[1-9] | 27[0-9] | 280) return 0 ;;
    *) return 1 ;;
  esac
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

# cefnetd's sockets take these sysctls as they are. Below about 4.6 MB (two full port queues) its
# sendto blocks, and the body waits behind the index before it can reach its reserved share.
refuse_if_small_buffers() {
  local v
  v=$(sysctl -n net.core.wmem_default)
  if [ "$v" -lt 8000000 ]; then
    echo "REFUSING: net.core.wmem_default is $v; cefnetd would block on its send buffer." >&2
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

# One cell: arm, window, body bytes, seed, then optionally the link rate in kbit/s and the outage flags.
run_cell() {
  local arm="$1" window="$2" bytes="$3" seed="$4" kbit="${5:-100}" outages="${6:-$OUTAGES}" stage p mode=none sync=
  stage="s35${arm}w${window}b$(printf %06d "$bytes")"
  p=p0.2; [ "$outages" = "--p 0.0" ] && p=p0
  [ "$arm" = fe ] && mode=equal
  case "$arm" in f?) sync="--sync-mode full" ;; esac
  if ! seed_allowed "$seed"; then
    echo "REFUSING: seed $seed is not in the allowed seeds (71-80, 261-280)." >&2
    exit 2
  fi
  local tsv="$S/_share/${stage}_seed${seed}.tsv"
  local cmd=(env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$W/src" "$PY" -m semindex.evalrun --store "$S"
    --recefore "$R" --stage "$stage" --k 4 --store-synchronous NORMAL --workload wv $outages
    --body-bytes "$bytes" --query-filter "$QUERY_FILTER" --body-chunk-window "$window" --no-probes
    --seeds "$seed" $sync --interval-choices "$PERIOD" --choice-jitter 0.1
    --bw-mbps "$(awk "BEGIN {print $kbit / 1000}")")
  if [ "$PRINT" = 1 ]; then
    echo "# share_watch.sh $tsv <pid> $mode $kbit"
    echo "${cmd[*]@Q}"
    return 0
  fi
  # evalrun would skip a DONE run anyway; skipping it here keeps its counter file from being truncated.
  if [ -e "$S/$stage/$p/$seed/DONE" ]; then
    echo "== skip (DONE): $stage seed $seed"
    return 0
  fi
  make_store_dir "$S"
  make_store_dir "$S/_share"
  bash "$HERE/../34/share_watch.sh" "$tsv" "$$" "$mode" "$kbit" &
  WATCH_PID=$!
  "${cmd[@]}"
  local rc=$?
  stop_watch
  if [ -n "${SUDO_UID:-}" ]; then chown "$SUDO_UID:${SUDO_GID:-$SUDO_UID}" "$tsv"; fi
  local built failed
  built=$(awk -F'\t' '$2 == "applied"' "$tsv" | wc -l)
  failed=$(awk -F'\t' '$2 == "failed"' "$tsv" | wc -l)
  echo "== exit $rc : $stage seed $seed mode $mode ports_built $built failed $failed"
  if [ "$rc" != 0 ]; then
    echo "REFUSING: semindex.evalrun exited $rc; stopping the sweep." >&2
    exit "$rc"
  fi
  if [ "$mode" != none ] && { [ "$built" != "$N_PORTS" ] || [ "$failed" != 0 ]; }; then
    echo "REFUSING: $stage seed $seed ran without its arm on every port; move that run away and redo it." >&2
    exit 1
  fi
}

# Seeds outer, so a sweep stopped partway leaves whole seeds that pair across all 18 cells.
sweep() {
  local seed bytes arm
  for seed in ${SEEDS:-$SEEDS_ALL}; do
    for bytes in $SIZES; do
      for arm in fn fe dn; do run_cell "$arm" "$WINDOW" "$bytes" "$seed"; done
    done
  done
}

window() {
  local seed bytes arm w
  for seed in 71 72; do
    for bytes in 16384 65536; do
      for w in 1 4 8; do
        for arm in fn fe; do run_cell "$arm" "$w" "$bytes" "$seed"; done
      done
    done
  done
}

smoke() {
  run_cell dn 8 131072 71 10000 "--p 0.0"
  run_cell fn 8 131072 71
  run_cell fe 8 131072 71
}

preflight() {
  refuse_if_testbed_running
  refuse_if_small_buffers
  assert_src_commit
  trap stop_watch EXIT
  trap 'stop_watch; exit 130' INT
  trap 'stop_watch; exit 143' TERM
  echo "== commit $(git -c safe.directory="$W" -C "$W" rev-parse HEAD) dirty=$(git -c safe.directory="$W" -C "$W" status --porcelain | wc -l)" \
    "src-equal-to $SRC_COMMIT" \
    "recefore $(git -c safe.directory="$R" -C "$R" rev-parse HEAD) dirty=$(git -c safe.directory="$R" -C "$R" status --porcelain | wc -l)" \
    "store $S wmem_default $(sysctl -n net.core.wmem_default)" \
    "start $(date -Is)"
}

cmd="${1:-}"
if [ "$cmd" = --print ]; then
  PRINT=1
  cmd="${2:-}"
fi
case "$cmd" in
  sweep)
    S="${S:-/home/lab_shared/ev35-runs}"
    # No default: the pilot decides it, and a sweep at an unintended window costs 16 hours.
    case "${WINDOW:-}" in 1 | 4 | 8) ;; *) echo "REFUSING: set WINDOW to the one pick35.py named." >&2; exit 2 ;; esac
    ;;
  window) S="${S:-/home/lab_shared/ev35-window}" ;;
  smoke) S="${S:-/home/lab_shared/ev35-smoke}" ;;
  *) echo "usage: sudo env W=... bash main35.sh sweep | window | smoke   (or: bash main35.sh --print ...)"; exit 2 ;;
esac
[ "$PRINT" = 1 ] || preflight
"$cmd"
echo "== main35 $cmd finished $(date -Is)"
