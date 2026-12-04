#!/bin/bash
# Dev-seed (71-80) gain of the references and, optionally, one candidate, in ticket 12's form.
# Usage: bash dev_gain.sh [LABEL=PATH:DECIDER]
# Every keep/revert in evidence/28 reads this output, so both tuners score through the same call.
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
PY=${PY:-/home/lab_shared/cefore-semindex/.venv/bin/python3}
D=$HERE/dev
args=(--seeds 71-80
  --row c3=$D/const3.695.csv:const3.695 --row c6=$D/const6.000.csv:const6.000 --row c10=$D/const10.043.csv:const10.043
  --arms c3,c6,c10
  --row F=$D/F.csv:F --row M_v2_full=$D/M_v2_full.csv:M_v2_full --row L_v2=$D/L_v2.csv:L_v2 --row d1_2B=$D/d1_2B.csv:d1_2B
  --rule F --rule M_v2_full --rule L_v2 --rule d1_2B
  --diff "d1_2B-M_v2_full=d1_2B,M_v2_full" --diff "d1_2B-L_v2=d1_2B,L_v2" --diff "L_v2-M_v2_full=L_v2,M_v2_full")
if [ $# -ge 1 ]; then
  lab=${1%%=*}
  args+=(--row "$1" --rule "$lab" --diff "$lab-M_v2_full=$lab,M_v2_full" --diff "$lab-L_v2=$lab,L_v2")
fi
PYTHONDONTWRITEBYTECODE=1 "$PY" -B "$HERE/gain_dev.py" "${args[@]}"
