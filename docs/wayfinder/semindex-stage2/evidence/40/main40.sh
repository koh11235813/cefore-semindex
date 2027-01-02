#!/bin/bash
# The runs of evidence/40: at a 30 s deadline, is the squeeze of the body larger with outages than
# without, on seeds no stage has used? See spec.md, written before any evaluation run.
#
# Everything but the seeds, the stage name and the store is evidence/34's 100 kbps cell: period
# 3.695 s, jitter 0.1, k 4, wv workload, store-synchronous NORMAL, body 512 B, query filter zone1,
# src 0dc60a4, ReCefore a54da93, Cefore 0.12.1.
#
# Arms:     fn full replication; dn diff sync. No share: the question is the squeeze, not its cure.
# Families: p00 no outage (p 0); u10 uniform 8-12 s, e10 exponential mean 10 s, g10 lognormal
#           sigma 1.5 mean 10 s (all p 0.2).
# Cells per seed: p00 e10 g10 u10 x fn dn = 8, seeds 321-380.
# 60 x 8 = 480 runs, store /home/lab_shared/ev40-runs. Smoke: dev seed 71, p00 e10 x fn dn = 4 runs,
# store /home/lab_shared/ev40-smoke.
#
# Stage name s40<family><arm>k0100: 13 characters, like evidence/34's, because the name is part of
# every Interest and a longer one would change the packet sizes.
#
# evidence/34's share_watch.sh runs with mode none beside every run: it builds no share and only
# samples the counters into $S/_share/<stage>_seed<seed>.tsv, where check40.py looks for stalls.
#
# Usage:
#   sudo env W=<clean run checkout> [SEEDS="321 322 ..."] bash main40.sh sweep | smoke
#   bash main40.sh --print [SEED|smoke]
#   touch <store>/STOP stops a sweep after the run in progress; once it has ended, remove it to run
#   again, and the runs already DONE are skipped.
#   A run check40.py rejects stays DONE: move it aside as RUN.txt says before running again, or the
#   restart skips it.
set -u

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
W="${W:-/home/lab_shared/wt/semindex-ev40run}"
R="${R:-/home/lab_shared/cefore-emu-sslab}"
S="${S:-/home/lab_shared/ev40-runs}"
SMOKE_S=/home/lab_shared/ev40-smoke
PY="${PY:-/home/lab_shared/cefore-semindex/.venv/bin/python3}"
SHARE_WATCH="$HERE/../34/share_watch.sh"

SRC_COMMIT=0dc60a403404bcce479c88f1091ccb7ad0f33036
RECEFORE_COMMIT=a54da93
# The kernel evidence/39 ran on. A newer one has waited for a reboot since the apt upgrade of
# 2027-01-01; a reboot partway would split the seeds between two kernels, so main40.sh does not start
# on any other. spec.md says how to go on if the kernel changes anyway.
KERNEL=6.12.111+deb13-amd64

SEEDS_ALL="$(seq 321 380)"
SMOKE_SEED=71
KBIT=100
PERIOD=3.695

BODY_BYTES=512
QUERY_FILTER='{"zone":"zone1"}'

C_HEAD="--k 4 --store-synchronous NORMAL --workload wv"
C_TAIL="--body-bytes $BODY_BYTES"

PRINT=0
WATCH_PID=

# Seeds 321-380 are the first that no stage of evidence/04-39 has run (161-320 are spent, 121-160
# reserved, 101-120 of unknown status); 71-80 is the dev range. Any other seed is never run.
seed_allowed() {
  case "$1" in
    7[1-9] | 80 | 32[1-9] | 3[3-7][0-9] | 380) return 0 ;;
    *) return 1 ;;
  esac
}

# The disconnect flags of one family label, p included: evidence/34's.
family_flags() {
  case "$1" in
    u10) echo "--p 0.2 --disconnect-duration-s 8 12" ;;
    e10) echo "--p 0.2 --disconnect-down exponential --disconnect-mean-s 10" ;;
    g10) echo "--p 0.2 --disconnect-down lognormal --disconnect-mean-s 10 --disconnect-lognormal-sigma 1.5" ;;
    p00) echo "--p 0.0" ;;
  esac
}

# 2027-01-02 fix: evalrun also runs while no network is up (generation, mn -c, copying and
# validation), so without it a sweep started in those phases of another would pass and run the same
# cells beside it. It still passes in the moment between two evalruns, while main40.sh moves to the
# next cell (RUN.txt 2). The dot stays escaped so a file path such as semindex/evalrun.py does not
# match.
refuse_if_testbed_running() {
  local pat
  for pat in '[m]ininet:' '[c]efnetd' '[c]smgrd' '[s]emindex\.evalrun'; do
    if pgrep -f "$pat" >/dev/null 2>&1; then
      echo "REFUSING: a ${pat//[][\\]/} process is already running. Stop it before this sweep starts." >&2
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
# sendto blocks, and the body waits behind the index for a reason that is not the link.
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

# evidence/34, 37 and 39 ran on ReCefore a54da93; a confirmation on another testbed commit would not
# be the same cell. evalrun records untracked files as recefore_git_dirty, which check40.py rejects,
# so they are refused here too, before hours of runs are made only to be thrown away.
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
  local fam="$1" arm="$2" seed="$3" stage p sync= mode=none
  stage="s40$fam${arm}k$(printf %04d "$KBIT")"
  p=p0.2; [ "$fam" = p00 ] && p=p0
  [ "$arm" = fn ] && sync="--sync-mode full"
  if ! seed_allowed "$seed"; then
    echo "REFUSING: seed $seed is not in the allowed seeds (71-80, 321-380)." >&2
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
  echo "== exit $rc : $stage seed $seed"
  if [ "$rc" != 0 ]; then
    echo "REFUSING: semindex.evalrun exited $rc; stopping the sweep." >&2
    exit "$rc"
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
  done
}

smoke() {
  local fam arm
  for fam in p00 e10; do
    for arm in fn dn; do run_cell "$fam" "$arm" "$SMOKE_SEED"; done
  done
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
        echo "== smoke (4 commands)"
        smoke
        ;;
      "")
        SEEDS_LIST="$SEEDS_ALL"
        echo "== sweep (480 commands)"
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
    echo "usage: sudo bash main40.sh sweep | smoke   (or: bash main40.sh --print [SEED|smoke])"; exit 2
    ;;
esac
echo "== main40 ${1} finished $(date -Is)"
