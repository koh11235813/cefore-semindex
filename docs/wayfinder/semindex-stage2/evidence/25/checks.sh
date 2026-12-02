#!/bin/bash
# Runs arms.py on all 280 s12 runs and parity.py on the 80 decider runs (spec.md pass lines 1 and 2):
# one output file per invocation under OUT/arms and OUT/parity, and each return code and last line in
# OUT/index.tsv, so a FAIL on any single run stays visible after the loop. Reads the store and the
# record directories only. Usage: bash checks.sh OUT
set -u
export PYTHONDONTWRITEBYTECODE=1
HERE=$(cd "$(dirname "$0")" && pwd)
W=$(cd "$HERE/../../../.." && pwd)
PY=/home/lab_shared/cefore-semindex/.venv/bin/python3
S=/home/lab_shared/semindex-eval
R=/home/lab_shared/t25rec-s12
O=$1
cd "$HERE"
mkdir -p $O/arms $O/parity
: > $O/index.tsv
for st in s12b3p695 s12b6p0 s12b10p043 s12t37r s12f s12m s12l; do
  case $st in
    s12b3p695) ch="3.695";; s12b6p0) ch="6.0";; s12b10p043) ch="10.043";;
    s12t37r) ch="3.695 7.39 10.043";;
    s12f) ch="3.695 5.5424999999999995 8.313749999999999 10.043";;
    *) ch="3.695 6.0 10.043";;
  esac
  for seed in $(seq 121 160); do
    run=$S/$st/p0.2/$seed
    if [ "$st" = s12m ] || [ "$st" = s12l ]; then
      PYTHONPATH=$W/src $PY -B arms.py --run $run --choices $ch --jitter 0.1 --record-dir $R/$st/$seed > $O/arms/${st}_$seed.txt 2>&1
      rc=$?; printf 'arms\t%s\t%s\t%s\t%s\n' $st $seed $rc "$(tail -1 $O/arms/${st}_$seed.txt)" >> $O/index.tsv
      PYTHONPATH=$W/src $PY -B parity.py --run $run --record-dir $R/$st/$seed > $O/parity/${st}_$seed.txt 2>&1
      rc=$?; printf 'parity\t%s\t%s\t%s\t%s\n' $st $seed $rc "$(tail -1 $O/parity/${st}_$seed.txt)" >> $O/index.tsv
    else
      PYTHONPATH=$W/src $PY -B arms.py --run $run --choices $ch --jitter 0.1 > $O/arms/${st}_$seed.txt 2>&1
      rc=$?; printf 'arms\t%s\t%s\t%s\t%s\n' $st $seed $rc "$(tail -1 $O/arms/${st}_$seed.txt)" >> $O/index.tsv
    fi
  done
done
