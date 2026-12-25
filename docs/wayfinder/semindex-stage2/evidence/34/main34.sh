#!/bin/bash
# The runs of evidence/34: does index traffic squeeze the body out, at which link rate, and does a
# share reserved for the body bring it back? See spec.md, written before any evaluation run.
#
# Period 3.695 s, jitter 0.1, k 4, wv workload, store-synchronous NORMAL, body 512 B, query filter
# zone1: evidence/29's cells, on the untouched seeds 241 to 260 and Cefore 0.12.1.
#
# Arms:     fn full replication; fs full replication with 20 % of every port reserved for the body;
#           dn diff sync;
#           fo, do = fn, dn with h4 fetching no body (h0 still puts them).
#           fe fs without its priority: the same 20 %, served in turn with the index. Only in "prio".
# Families: u10 uniform 8-12 s, e10 exponential mean 10 s, g10 lognormal sigma 1.5 mean 10 s (all
#           p 0.2), p00 no outage (p 0).
# Cells per seed, 46 in all:
#   u10 x fn fs dn x 30 50 100 150 200 300 400 500 1000 kbps = 27
#   u10 x fo do    x 50 100 200 300 500 kbps                 = 10
#   e10 g10 p00 x fn fs dn x 100 kbps                        =  9
# 46 x 20 seeds = 920 runs, store /home/lab_shared/ev34-runs. Smoke: dev seed 71, u10 100 kbps x 5
# arms, p00 100 kbps fs and u10 30 kbps fs = 7 runs, store /home/lab_shared/ev34-smoke.
#
# prio: u10 100 kbps x fn fs fe x 20 seeds = 60 runs, store /home/lab_shared/ev34-prio. fn and fs run
# again, because seeds 251-260 of the main sweep ran on another machine. prio-smoke: fe on seed 71.
#
# Stage name s34<family><arm>k<kbps, 4 digits>, e.g. s34u10fsk0100: 13 characters in every cell,
# because the name is part of every Interest.
#
# share_watch.sh (next to this file) builds the arm on each port and samples the counters into
# $S/_share/<stage>_seed<seed>.tsv. A run where it did not build all 16 ports stops the sweep.
#
# Usage:
#   sudo env W=<clean run checkout> [SEEDS="241 242 ..."] bash main34.sh sweep | smoke | prio | prio-smoke
#   bash main34.sh --print [SEED|smoke]
set -u

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
W="${W:-/home/lab_shared/wt/semindex-ev34}"
R="${R:-/home/lab_shared/cefore-emu-sslab}"
S="${S:-/home/lab_shared/ev34-runs}"
SMOKE_S=/home/lab_shared/ev34-smoke
PRIO_S=/home/lab_shared/ev34-prio
PY="${PY:-/home/lab_shared/cefore-semindex/.venv/bin/python3}"

SRC_COMMIT=0dc60a403404bcce479c88f1091ccb7ad0f33036

SEEDS_ALL="$(seq 241 260)"
SMOKE_SEEDS="71"
PERIOD=3.695
N_PORTS=16

BODY_BYTES=512
QUERY_FILTER='{"zone":"zone1"}'

C_HEAD="--k 4 --store-synchronous NORMAL --workload wv"
C_TAIL="--body-bytes $BODY_BYTES"

PRINT=0
WATCH_PID=

# A seed outside the dev range 71-80 and the evaluation range 241-260 would spend a seed set that
# is reserved (81-100, 121-160), of unknown status (101-120) or already used (161-240), so it is
# never run.
seed_allowed() {
  case "$1" in
    7[1-9] | 80 | 24[1-9] | 25[0-9] | 260) return 0 ;;
    *) return 1 ;;
  esac
}

# The disconnect flags of one family label, p included.
family_flags() {
  case "$1" in
    u10) echo "--p 0.2 --disconnect-duration-s 8 12" ;;
    e10) echo "--p 0.2 --disconnect-down exponential --disconnect-mean-s 10" ;;
    g10) echo "--p 0.2 --disconnect-down lognormal --disconnect-mean-s 10 --disconnect-lognormal-sigma 1.5" ;;
    p00) echo "--p 0.0" ;;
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

# One cell: family, arm, link rate in kbit/s, seed.
run_cell() {
  local fam="$1" arm="$2" kbit="$3" seed="$4" stage p mode sync= query=(--query-filter "$QUERY_FILTER")
  stage="s34$fam${arm}k$(printf %04d "$kbit")"
  p=p0.2; [ "$fam" = p00 ] && p=p0
  case "$arm" in fs) mode=share ;; fe) mode=equal ;; *) mode=none ;; esac
  case "$arm" in f?) sync="--sync-mode full" ;; esac
  case "$arm" in ?o) query=() ;; esac
  if ! seed_allowed "$seed"; then
    echo "REFUSING: seed $seed is not in the allowed seeds (71-80, 241-260)." >&2
    exit 2
  fi
  local tsv="$S/_share/${stage}_seed${seed}.tsv"
  local cmd=(env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$W/src" "$PY" -m semindex.evalrun --store "$S"
    --recefore "$R" --stage "$stage" $C_HEAD $(family_flags "$fam") $C_TAIL "${query[@]}"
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
  bash "$HERE/share_watch.sh" "$tsv" "$$" "$mode" "$kbit" &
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

# Seeds outer, so a sweep stopped partway leaves whole seeds that pair across all 46 cells.
sweep() {
  local seed fam arm kbit
  for seed in $SEEDS_LIST; do
    for kbit in 100 200 300 500 50; do
      for arm in fn fs dn fo do; do run_cell u10 "$arm" "$kbit" "$seed"; done
    done
    for kbit in 30 150 400 1000; do
      for arm in fn fs dn; do run_cell u10 "$arm" "$kbit" "$seed"; done
    done
    for fam in p00 e10 g10; do
      for arm in fn fs dn; do run_cell "$fam" "$arm" 100 "$seed"; done
    done
  done
}

smoke() {
  local arm
  for arm in fn fs dn fo do; do run_cell u10 "$arm" 100 "$SMOKE_SEEDS"; done
  run_cell p00 fs 100 "$SMOKE_SEEDS"
  run_cell u10 fs 30 "$SMOKE_SEEDS"
}

prio() {
  local seed arm
  for seed in $SEEDS_LIST; do
    for arm in fn fs fe; do run_cell u10 "$arm" 100 "$seed"; done
  done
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

case "${1:-}" in
  sweep)
    SEEDS_LIST="${SEEDS:-$SEEDS_ALL}"
    preflight
    sweep
    ;;
  smoke)
    S="$SMOKE_S"
    preflight
    smoke
    ;;
  prio)
    S="$PRIO_S"
    SEEDS_LIST="${SEEDS:-$SEEDS_ALL}"
    preflight
    prio
    ;;
  prio-smoke)
    S="$SMOKE_S"
    preflight
    run_cell u10 fe 100 "$SMOKE_SEEDS"
    ;;
  --print)
    PRINT=1
    case "${2:-}" in
      prio)
        S="$PRIO_S"
        SEEDS_LIST="$SEEDS_ALL"
        echo "== prio (60 commands)"
        prio
        ;;
      smoke)
        S="$SMOKE_S"
        echo "== smoke (7 commands)"
        smoke
        ;;
      "")
        SEEDS_LIST="$SEEDS_ALL"
        echo "== sweep (920 commands)"
        sweep
        ;;
      *)
        SEEDS_LIST="$2"
        echo "== sweep, seed $2 only (46 commands)"
        sweep
        ;;
    esac
    ;;
  *)
    echo "usage: sudo bash main34.sh sweep | smoke | prio | prio-smoke   (or: bash main34.sh --print [SEED|smoke|prio])"; exit 2
    ;;
esac
echo "== main34 ${1} finished $(date -Is)"
