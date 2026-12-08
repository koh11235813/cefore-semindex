#!/bin/bash
# The runs of evidence/29: full replication against diff sync, with and without a link rate
# limit, on seeds 161 to 180 of the main cell (p 0.2, k 4, the wv workload, the 8-12 s outage
# shape), every run putting a per-record body on h0 and running the body-fetching query.
# Eight arms, each run four times (no limit, and every link at each rate of BW_LIST from the start):
#   full<i> : --sync-mode full with the fixed interval i (3.695, 6.0, 10.043), jitter 0.1
#   b<i>    : diff sync with the same fixed interval i, jitter 0.1
#   t37r    : diff sync with the rule T37r
#   f       : diff sync with the pinned formula F
# 32 stages, 20 seeds each, 640 runs. Stage names are s29<arm>_<nobw|bw0p01|bw0p1|bw1p0>: evalrun does not
# compare settings across stages, so every distinct setting needs its own stage name, and the
# s29 prefix belongs to this evidence alone.
#   sweep   : the 640 runs, seed outer (for each seed, the 32 stages in the order below).
#             evalrun itself skips a (stage, seed) whose store directory already has DONE and
#             clears a store directory left without it, so a re-run resumes where a stopped
#             one left off.
#   --print : echo every evalrun command line this sweep would run, with no evalrun, sudo,
#             mininet or Cefore daemon touched, for review before `sweep`. An optional seed
#             argument (e.g. `--print 161`) narrows this to one seed's 32 lines.
#
# T37r and F are copied unchanged from evidence/25/main12.sh (which copied them unchanged from
# evidence/20/main10.sh), so s29t37r_* and s29f_* run the same two baselines those sweeps
# measured.
#
# Every stage runs from ONE clean checkout ($W) whose src tree is byte-equal to SRC_COMMIT;
# assert_src_commit refuses anything else before the first run.
#
# PYTHONDONTWRITEBYTECODE: root would otherwise leave __pycache__ in a checkout its own owner
# cannot delete.
# Run as root: sudo bash main29.sh sweep
set -u

# Every path below can be overridden from the environment (W=... bash main29.sh ...), so this
# script can be pointed at a scratch checkout for review without editing the file.
W="${W:-/home/lab_shared/wt/semindex-fullsync}"   # the one run checkout, checked below
R="${R:-/home/lab_shared/cefore-emu-sslab}"
# The production store for this evidence. /home/lab_shared/semindex-eval is not writable for
# this sweep, so its runs live in a store of their own. This script never opens a path under
# it itself: every byte written there goes through semindex.evalrun, named on the command line.
S="${S:-/home/lab_shared/ev29-runs}"
PY="${PY:-/home/lab_shared/cefore-semindex/.venv/bin/python3}"

# The commit whose src tree this sweep measures. Not overridable: this is the value $W is
# checked against, not a setting of this script. `sweep` refuses to start while it still
# holds the placeholder; `--print` only warns.
SRC_COMMIT_PLACEHOLDER=FILL_IN_THE_REVIEWED_SRC_COMMIT
SRC_COMMIT=5f2f558637f304b5a588de58a2427a18779971ba

SEEDS_ALL="$(seq 161 180)"

# BODY_BYTES and QUERY_FILTER as the user confirmed on 2026-12-08.
BODY_BYTES=512
QUERY_FILTER='{"zone":"zone1"}'
# The rate limits (Mbps) of the *_bw stages, 10 kbps, 100 kbps and 1 Mbps as the user chose on
# 2026-12-08. Each stage suffix is derived from its rate (0.1 -> bw0p1), so changing a rate also
# changes the stage names instead of resuming another rate's runs.
BW_LIST="0.01 0.1 1.0"

C="--p 0.2 --k 4 --store-synchronous NORMAL --workload wv --disconnect-duration-s 8 12 --body-bytes $BODY_BYTES"
# T37r, copied unchanged from evidence/25/main12.sh.
T37R='{"i_min_s": 3.695, "factor": 2, "i_max_s": 10.043, "jitter_frac": 0.1, "on_timeout": "reset"}'
# The pinned F, copied unchanged from evidence/25/main12.sh. Not re-derived here: a second
# definition of the same string could drift from the one earlier sweeps measured.
FPIN='{"i_min_s": 3.695, "factor": 1.5, "i_max_s": 10.043, "jitter_frac": 0.1, "on_timeout": "reset"}'

PRINT=0

refuse_if_testbed_running() {
  # A bracket around one letter of the pattern keeps this grep from matching its own argv:
  # pgrep's own command line contains the literal text "[c]efnetd", not the three letters
  # "cef" in a row, so it never matches the pattern it is searching for.
  # Mininet is found by the name it gives each host's shell ("bash ... -is mininet:h0"), colon
  # included: the testbed machine's own host name is mininet-debian, and a bare "mininet" also
  # matched avahi-daemon and any process that carries the host name, so the sweep would refuse
  # on an idle testbed.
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
  # `git status --porcelain | wc -l` would discard git's own exit code, so a git status that
  # failed would read as "0 dirty files"; its exit code is checked before counting.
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

# In --print, an argument holding a space or a double quote is printed inside single quotes
# and every other argument bare, so a reviewer reads one line per run with the JSON intact.
# No argument here holds a single quote, so the printed line can also be pasted into a shell.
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
  # evalrun.run_all already catches every per-run exception inside itself, so a non-zero exit
  # here is sweep-level (a DirtySemindexError, a refused setting, a broken venv, a signal), and
  # carrying on would only repeat it for every remaining call.
  if [ "$rc" != 0 ]; then
    echo "REFUSING: semindex.evalrun exited $rc; stopping the sweep." >&2
    exit "$rc"
  fi
}

# One arm on one seed, first without a rate limit and then at each rate of BW_LIST.
# $1: the arm's name inside the stage name; $2: the seed; the rest: the arm's own evalrun flags.
run_arm() {
  local arm="$1" seed="$2"
  shift 2
  run --stage "s29${arm}_nobw" $C --query-filter "$QUERY_FILTER" --seeds "$seed" "$@"
  local bw
  for bw in $BW_LIST; do
    run --stage "s29${arm}_bw${bw//./p}" $C --query-filter "$QUERY_FILTER" --seeds "$seed" "$@" --bw-mbps "$bw"
  done
}

# Seeds are the OUTER loop, and each evalrun call covers one (stage, seed), not one stage with
# --seeds 161-180: a sweep stopped part way then leaves complete seed groups (every seed has
# either all 32 stages done or is the one seed in progress), so the finished seeds already
# compare all 32 stages on the same disconnect schedules. A stage-outer sweep stopped part way
# would leave the last stages with no seeds at all. Within a seed the order is fixed: the
# full arms, the diff fixed arms, T37r, F; each arm without the limit, then at each rate.
sweep() {
  local seed
  for seed in $SEEDS_LIST; do
    run_arm full3p695 "$seed" --sync-mode full --interval-choices 3.695 --choice-jitter 0.1
    run_arm full6p0 "$seed" --sync-mode full --interval-choices 6.0 --choice-jitter 0.1
    run_arm full10p043 "$seed" --sync-mode full --interval-choices 10.043 --choice-jitter 0.1
    run_arm b3p695 "$seed" --interval-choices 3.695 --choice-jitter 0.1
    run_arm b6p0 "$seed" --interval-choices 6.0 --choice-jitter 0.1
    run_arm b10p043 "$seed" --interval-choices 10.043 --choice-jitter 0.1
    run_arm t37r "$seed" --poll-rule "$T37R"
    run_arm f "$seed" --poll-rule "$FPIN"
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
      echo "== sweep, seed $2 only (32 commands)"
    else
      SEEDS_LIST="$SEEDS_ALL"
      echo "== sweep (640 commands)"
    fi
    sweep
    ;;
  *)
    echo "usage: sudo bash main29.sh sweep   (or: bash main29.sh --print [SEED])"; exit 2
    ;;
esac
echo "== main29 ${1} finished $(date -Is)"
