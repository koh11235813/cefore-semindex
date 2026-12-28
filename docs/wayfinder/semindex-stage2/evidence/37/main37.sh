#!/usr/bin/env bash
# evidence/37: does diff sync gain from the same reserved share that brought full replication's
# bodies back in evidence/34? See spec.md, written before any run.
#
# Cells: evidence/34's 100 kbps u10 cell (zone1, 512 B bodies, period 3.695 s, Cefore 0.12.1, src
# 0dc60a4), on its seeds 241 to 260 again, so every run pairs by seed with evidence/34's 60 runs of
# fn, fs and fe on this machine.
# Arms:     dn diff sync, untouched: run again because seeds 251-260 of evidence/34's dn ran on
#              another machine;
#           ds diff sync with evidence/34's fs share: 20 % of every port guaranteed, body first;
#           de diff sync with evidence/34's fe share: the same 20 %, served in turn with the index.
# 3 arms x 20 seeds = 60 runs, store /home/lab_shared/ev37-runs. Smoke: dev seed 71, the 3 arms,
# store /home/lab_shared/ev37-smoke.
#
# Stage name s37u10<arm>k0100: 13 characters like evidence/34's, because the stage name travels in
# every Interest and a longer one would add index bytes.
#
# The share itself is evidence/34's share_watch.sh, unchanged, which also samples the counters into
# $S/_share/<stage>_seed<seed>.tsv. A ds or de run where it did not build all 16 ports stops the sweep.
#
# Usage:
#   sudo env W=<clean run checkout> [SEEDS="241 242 ..."] [ARMS="dn ds de"] bash main37.sh sweep | smoke
#   bash main37.sh --print [SEED|smoke]
set -u

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
W="${W:-/home/lab_shared/wt/semindex-ev37run}"
R="${R:-/home/lab_shared/cefore-emu-sslab}"
S="${S:-/home/lab_shared/ev37-runs}"
SMOKE_S=/home/lab_shared/ev37-smoke
PY="${PY:-/home/lab_shared/cefore-semindex/.venv/bin/python3}"
SHARE_WATCH="$HERE/../34/share_watch.sh"

SRC_COMMIT=0dc60a403404bcce479c88f1091ccb7ad0f33036

SEEDS_ALL="$(seq 241 260)"
SMOKE_SEEDS="71"
# ARMS lets a sweep leave out one share kind if the user settles on the other; a run already DONE is
# never run again, so narrowing ARMS partway keeps what has been measured.
ARMS_LIST="${ARMS:-dn ds de}"
PERIOD=3.695
KBIT=100
N_PORTS=16

BODY_BYTES=512
QUERY_FILTER='{"zone":"zone1"}'

C_HEAD="--k 4 --store-synchronous NORMAL --workload wv"
C_TAIL="--body-bytes $BODY_BYTES"
U10="--p 0.2 --disconnect-duration-s 8 12"

PRINT=0
WATCH_PID=

# Only evidence/34's seeds (the pairing is the point) and the dev range 71-80 are ever run.
seed_allowed() {
  case "$1" in
    7[1-9] | 80 | 24[1-9] | 25[0-9] | 260) return 0 ;;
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

# One cell: arm, seed.
run_cell() {
  local arm="$1" seed="$2" stage p=p0.2 mode
  stage="s37u10${arm}k$(printf %04d "$KBIT")"
  case "$arm" in
    dn) mode=none ;;
    ds) mode=share ;;
    de) mode=equal ;;
    *)
      echo "REFUSING: unknown arm $arm (dn, ds, de)." >&2
      exit 2
      ;;
  esac
  if ! seed_allowed "$seed"; then
    echo "REFUSING: seed $seed is not in the allowed seeds (71-80, 241-260)." >&2
    exit 2
  fi
  local tsv="$S/_share/${stage}_seed${seed}.tsv"
  # evidence/34's dn command, with only the stage name and the store changed: diff sync is
  # evalrun's default, so no --sync-mode is passed.
  local cmd=(env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$W/src" "$PY" -m semindex.evalrun --store "$S"
    --recefore "$R" --stage "$stage" $C_HEAD $U10 $C_TAIL --query-filter "$QUERY_FILTER"
    --seeds "$seed" --interval-choices "$PERIOD" --choice-jitter 0.1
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

# Seeds outer, so a sweep stopped partway leaves whole seeds that pair across the arms.
sweep() {
  local seed arm
  for seed in $SEEDS_LIST; do
    for arm in $ARMS_LIST; do run_cell "$arm" "$seed"; done
  done
}

smoke() {
  local arm
  for arm in dn ds de; do run_cell "$arm" "$SMOKE_SEEDS"; done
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
    "store $S arms '$ARMS_LIST' wmem_default $(sysctl -n net.core.wmem_default)" \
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
        echo "== sweep ($(($(wc -w <<<"$SEEDS_LIST") * $(wc -w <<<"$ARMS_LIST"))) commands)"
        sweep
        ;;
      *)
        SEEDS_LIST="$2"
        echo "== sweep, seed $2 only ($(wc -w <<<"$ARMS_LIST") commands)"
        sweep
        ;;
    esac
    ;;
  *)
    echo "usage: sudo bash main37.sh sweep | smoke   (or: bash main37.sh --print [SEED|smoke])"
    exit 2
    ;;
esac
echo "== main37 ${1} finished $(date -Is)"
