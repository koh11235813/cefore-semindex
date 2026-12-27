#!/bin/bash
# The runs of evidence/36: with 16 KiB bodies, does a larger share guaranteed to the body bring the
# body back, and how much discovery does that cost? See spec.md, written before any run.
#
# Everything is evidence/35's fe cell at 16 KiB (100 kbps, outages uniform 8-12 s at p 0.2, period
# 3.695 s, jitter 0.1, k 4, wv workload, query filter zone1, h4 asking for 8 chunks at a time, no
# probes, full replication), except the share: 0 (no classes), 20, 40, 60 or 80 % of every port
# guaranteed to the body, at the index's own priority (share_watch.sh's "equal").
#
# Seeds 261-280 again, on purpose: the schedules then match evidence/35's runs seed by seed, so its
# diff-sync runs pair with these, and the 0 and 20 % cells repeat evidence/35's fn and fe.
#
# sweep: 5 shares x 20 seeds = 100 runs, store /home/lab_shared/ev36-runs.
# smoke: dev seed 71 at 80 % = 1 run, store /home/lab_shared/ev36-smoke.
#
# Stage name s36e<share / 10>w8b016384, e.g. s36e4w8b016384: 14 characters, as evidence/35's, because
# the name is part of every Interest and a longer one would add index traffic.
#
# Usage:
#   sudo env W=<clean run checkout> bash main36.sh smoke | sweep
#   bash main36.sh --print smoke | sweep
set -u

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
W="${W:-/home/lab_shared/wt/semindex-ev36run}"
R="${R:-/home/lab_shared/cefore-emu-sslab}"
PY="${PY:-/home/lab_shared/cefore-semindex/.venv/bin/python3}"

# The src evidence/35 ran, so the 0 and 20 % cells are the same program as its fn and fe.
SRC_COMMIT=4e8b17c61631a15d8d022fc895f93a2949d8998e

SEEDS_ALL="$(seq 261 280)"
SHARES="0 20 40 60 80"
N_PORTS=16

PRINT=0
WATCH_PID=

# 71-80 are for development; 261-280 are evidence/35's, reused on purpose (see above). Every other
# seed is reserved, of unknown status or used elsewhere, so it is never run.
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

# One cell: share in %, seed.
run_cell() {
  local share="$1" seed="$2" stage mode=equal
  stage="s36e$((share / 10))w8b016384"
  [ "$share" = 0 ] && mode=none
  if ! seed_allowed "$seed"; then
    echo "REFUSING: seed $seed is not in the allowed seeds (71-80, 261-280)." >&2
    exit 2
  fi
  local tsv="$S/_share/${stage}_seed${seed}.tsv"
  local cmd=(env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$W/src" "$PY" -m semindex.evalrun --store "$S"
    --recefore "$R" --stage "$stage" --k 4 --store-synchronous NORMAL --workload wv
    --p 0.2 --disconnect-duration-s 8 12
    --body-bytes 16384 --query-filter '{"zone":"zone1"}' --body-chunk-window 8 --no-probes
    --seeds "$seed" --sync-mode full --interval-choices 3.695 --choice-jitter 0.1 --bw-mbps 0.1)
  if [ "$PRINT" = 1 ]; then
    echo "# share_watch.sh $tsv <pid> $mode 100 $share"
    echo "${cmd[*]@Q}"
    return 0
  fi
  # evalrun would skip a DONE run anyway; skipping it here keeps its counter file from being truncated.
  if [ -e "$S/$stage/p0.2/$seed/DONE" ]; then
    echo "== skip (DONE): $stage seed $seed"
    return 0
  fi
  make_store_dir "$S"
  make_store_dir "$S/_share"
  bash "$HERE/../34/share_watch.sh" "$tsv" "$$" "$mode" 100 "$share" &
  WATCH_PID=$!
  "${cmd[@]}"
  local rc=$?
  stop_watch
  if [ -n "${SUDO_UID:-}" ]; then chown "$SUDO_UID:${SUDO_GID:-$SUDO_UID}" "$tsv"; fi
  local built failed
  built=$(awk -F'\t' '$2 == "applied"' "$tsv" | wc -l)
  failed=$(awk -F'\t' '$2 == "failed"' "$tsv" | wc -l)
  echo "== exit $rc : $stage seed $seed share $share ports_built $built failed $failed"
  if [ "$rc" != 0 ]; then
    echo "REFUSING: semindex.evalrun exited $rc; stopping the sweep." >&2
    exit "$rc"
  fi
  if [ "$mode" != none ] && { [ "$built" != "$N_PORTS" ] || [ "$failed" != 0 ]; }; then
    echo "REFUSING: $stage seed $seed ran without its share on every port; move that run away and redo it." >&2
    exit 1
  fi
}

# Seeds outer, so a sweep stopped partway leaves whole seeds that pair across all 5 shares.
sweep() {
  local seed share
  for seed in $SEEDS_ALL; do
    for share in $SHARES; do run_cell "$share" "$seed"; done
  done
}

smoke() {
  run_cell 80 71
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
  sweep) S="${S:-/home/lab_shared/ev36-runs}" ;;
  smoke) S="${S:-/home/lab_shared/ev36-smoke}" ;;
  *) echo "usage: sudo env W=... bash main36.sh sweep | smoke   (or: bash main36.sh --print sweep | smoke)"; exit 2 ;;
esac
[ "$PRINT" = 1 ] || preflight
"$cmd"
echo "== main36 $cmd finished $(date -Is)"
