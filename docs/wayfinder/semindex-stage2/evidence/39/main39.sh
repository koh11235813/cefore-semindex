#!/bin/bash
# The runs of evidence/39: does the squeeze of the body grow with outages on seeds no stage has used,
# and do full replication and the share behave under evidence/32's e20 as under the other shapes?
# See spec.md, written before any evaluation run.
#
# Everything but the seeds, the stage name and the store is evidence/34's 100 kbps cell: period
# 3.695 s, jitter 0.1, k 4, wv workload, store-synchronous NORMAL, body 512 B, query filter zone1,
# src 0dc60a4, ReCefore a54da93, Cefore 0.12.1.
#
# Arms:     fn full replication; fs full replication with 20 % of every port reserved for the body
#           and sent first; dn diff sync.
# Families: p00 no outage (p 0); u10 uniform 8-12 s, e10 exponential mean 10 s, g10 lognormal
#           sigma 1.5 mean 10 s, e20 exponential mean 20 s (all p 0.2).
# Cells per seed:
#   p00 e10 g10 u10 x fn dn  = 8, seeds 281-320
#   e20 x fn fs dn           = 3, seeds 281-300 only
# 40 x 8 + 20 x 3 = 380 runs, store /home/lab_shared/ev39-runs. Smoke: dev seed 71, e20 x fn fs dn
# = 3 runs, store /home/lab_shared/ev39-smoke.
#
# Stage name s39<family><arm>k0100: 13 characters, like evidence/34's, because the name is part of
# every Interest and a longer one would change the packet sizes.
#
# The share is evidence/34's share_watch.sh, unchanged, which also samples the counters into
# $S/_share/<stage>_seed<seed>.tsv for every run. An fs run where it did not build all 16 ports
# stops the sweep.
#
# Usage:
#   sudo env W=<clean run checkout> [SEEDS="281 282 ..."] bash main39.sh sweep | smoke
#   bash main39.sh --print [SEED|smoke]
#   touch <store>/STOP stops a sweep after the run in progress; remove it to run again, and the
#   runs already DONE are skipped.
#   A run main39.sh refuses, or one check39.py rejects, stays DONE: move it aside as RUN.txt says
#   before running again, or the restart skips it.
set -u

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
W="${W:-/home/lab_shared/wt/semindex-ev39run}"
R="${R:-/home/lab_shared/cefore-emu-sslab}"
S="${S:-/home/lab_shared/ev39-runs}"
SMOKE_S=/home/lab_shared/ev39-smoke
PY="${PY:-/home/lab_shared/cefore-semindex/.venv/bin/python3}"
SHARE_WATCH="$HERE/../34/share_watch.sh"

SRC_COMMIT=0dc60a403404bcce479c88f1091ccb7ad0f33036
RECEFORE_COMMIT=a54da93
# The kernel the sweep starts on. 2027-01-01: the apt upgrade that day installed a newer one, which
# waits for a reboot; a reboot partway would split the seeds between two kernels, so main39.sh does
# not start on any other. spec.md says how to go on if the kernel changes anyway.
KERNEL=6.12.111+deb13-amd64

SEEDS_ALL="$(seq 281 320)"
E20_LAST_SEED=300
SMOKE_SEED=71
KBIT=100
PERIOD=3.695
N_PORTS=16

BODY_BYTES=512
QUERY_FILTER='{"zone":"zone1"}'

C_HEAD="--k 4 --store-synchronous NORMAL --workload wv"
C_TAIL="--body-bytes $BODY_BYTES"

PRINT=0
WATCH_PID=

# Seeds 281-320 are the first that no stage of evidence/04-38 has run (161-280 are spent, 121-160
# reserved, 101-120 of unknown status); 71-80 is the dev range. Any other seed is never run.
seed_allowed() {
  case "$1" in
    7[1-9] | 80 | 28[1-9] | 29[0-9] | 30[0-9] | 31[0-9] | 320) return 0 ;;
    *) return 1 ;;
  esac
}

# The disconnect flags of one family label, p included: evidence/34's, and evidence/32's e20.
family_flags() {
  case "$1" in
    u10) echo "--p 0.2 --disconnect-duration-s 8 12" ;;
    e10) echo "--p 0.2 --disconnect-down exponential --disconnect-mean-s 10" ;;
    g10) echo "--p 0.2 --disconnect-down lognormal --disconnect-mean-s 10 --disconnect-lognormal-sigma 1.5" ;;
    e20) echo "--p 0.2 --disconnect-down exponential --disconnect-mean-s 20" ;;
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

refuse_if_other_kernel() {
  local k
  k=$(uname -r)
  if [ "$k" != "$KERNEL" ]; then
    echo "REFUSING: the running kernel is $k, not $KERNEL; see spec.md before going on." >&2
    exit 1
  fi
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
  if [ -n "$(git -c safe.directory="$W" -C "$W" status --porcelain)" ]; then
    echo "REFUSING: $W has uncommitted changes; the src checkout must be clean." >&2
    exit 1
  fi
}

# evidence/34 and 37 ran on ReCefore a54da93; a confirmation on another testbed commit would not be
# the same cell.
assert_recefore_commit() {
  local head
  head=$(git -c safe.directory="$R" -C "$R" rev-parse HEAD 2>&1) || {
    echo "REFUSING: cannot read $R's HEAD ($head)." >&2
    exit 1
  }
  case "$head" in
    "$RECEFORE_COMMIT"*) ;;
    *)
      echo "REFUSING: ReCefore $R is at $head, not $RECEFORE_COMMIT. Point R at a clean checkout of it." >&2
      exit 1
      ;;
  esac
  # 2027-01-01 fix: untracked files were let through, but evalrun records them as recefore_git_dirty
  # and check39.py rejects every such run, so a sweep could run for hours only to be thrown away.
  if [ -n "$(git -c safe.directory="$R" -C "$R" status --porcelain)" ]; then
    echo "REFUSING: ReCefore $R has uncommitted changes or untracked files." >&2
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

# One cell: family, arm, seed.
run_cell() {
  local fam="$1" arm="$2" seed="$3" stage p mode sync=
  stage="s39$fam${arm}k$(printf %04d "$KBIT")"
  p=p0.2; [ "$fam" = p00 ] && p=p0
  mode=none; [ "$arm" = fs ] && mode=share
  case "$arm" in f?) sync="--sync-mode full" ;; esac
  if ! seed_allowed "$seed"; then
    echo "REFUSING: seed $seed is not in the allowed seeds (71-80, 281-320)." >&2
    exit 2
  fi
  local tsv="$S/_share/${stage}_seed${seed}.tsv"
  local cmd=(env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$W/src" "$PY" -m semindex.evalrun --store "$S"
    --recefore "$R" --stage "$stage" $C_HEAD $(family_flags "$fam") $C_TAIL --query-filter "$QUERY_FILTER"
    --seeds "$seed" $sync --interval-choices "$PERIOD" --choice-jitter 0.1
    --bw-mbps "$(awk "BEGIN {print $KBIT / 1000}")")
  if [ "$PRINT" = 1 ]; then
    echo "# share_watch.sh $tsv <pid> $mode $KBIT"
    echo "${cmd[*]@Q}"
    return 0
  fi
  # evalrun would skip a DONE run anyway; skipping it here keeps its counter file from being truncated.
  if [ -e "$S/$stage/$p/$seed/DONE" ]; then
    echo "== skip (DONE): $stage seed $seed"
    return 0
  fi
  # A STOP file in the store ends the sweep between two runs, so no run is cut off midway.
  if [ -e "$S/STOP" ]; then
    echo "== STOP found in $S: stopping before $stage seed $seed"
    exit 0
  fi
  make_store_dir "$S"
  make_store_dir "$S/_share"
  bash "$SHARE_WATCH" "$tsv" "$$" "$mode" "$KBIT" &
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

# Seeds outer, so the seeds finished before a stop are whole, and starting again completes the one it
# cut: one seed's cells then ran on the same machine state, which their pairing relies on.
sweep() {
  local seed fam arm
  for seed in $SEEDS_LIST; do
    for fam in p00 e10 g10 u10; do
      for arm in fn dn; do run_cell "$fam" "$arm" "$seed"; done
    done
    if [ "$seed" -le "$E20_LAST_SEED" ]; then
      for arm in fn fs dn; do run_cell e20 "$arm" "$seed"; done
    fi
  done
}

smoke() {
  local arm
  for arm in fn fs dn; do run_cell e20 "$arm" "$SMOKE_SEED"; done
}

preflight() {
  refuse_if_testbed_running
  refuse_if_other_kernel
  refuse_if_small_buffers
  assert_src_commit
  assert_recefore_commit
  trap stop_watch EXIT
  trap 'stop_watch; exit 130' INT
  trap 'stop_watch; exit 143' TERM
  echo "== commit $(git -c safe.directory="$W" -C "$W" rev-parse HEAD) src-equal-to $SRC_COMMIT" \
    "recefore $(git -c safe.directory="$R" -C "$R" rev-parse HEAD)" \
    "kernel $(uname -r) store $S wmem_default $(sysctl -n net.core.wmem_default)" \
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
  --print)
    PRINT=1
    case "${2:-}" in
      smoke)
        S="$SMOKE_S"
        echo "== smoke (3 commands)"
        smoke
        ;;
      "")
        SEEDS_LIST="$SEEDS_ALL"
        echo "== sweep (380 commands)"
        sweep
        ;;
      *)
        SEEDS_LIST="$2"
        echo "== sweep, seed $2 only"
        sweep
        ;;
    esac
    ;;
  *)
    echo "usage: sudo bash main39.sh sweep | smoke   (or: bash main39.sh --print [SEED|smoke])"; exit 2
    ;;
esac
echo "== main39 ${1} finished $(date -Is)"
