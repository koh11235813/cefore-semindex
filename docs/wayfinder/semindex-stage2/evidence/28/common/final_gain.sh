#!/bin/bash
# Seeds 81-100 (final) gain in ticket 12's form for one finalist CSV, with its paired differences against
# M_v2_full and L_v2. Main session only. Usage: bash final_gain.sh LABEL=PATH:DECIDER
# gain_dev.py pointed at the 81-100 reference rows reproduces evidence/27/gain_d1.txt exactly
# (M_v2_full +19.31, L_v2 +19.32, d1_2B -4.21, d1_2B-L_v2 -23.16), checked 2026-12-04.
set -eu
HERE=$(cd "$(dirname "$0")" && pwd); W=$(cd "$HERE/../.." && pwd)
PY=${PY:-/home/lab_shared/cefore-semindex/.venv/bin/python3}
lab=${1%%=*}
PYTHONDONTWRITEBYTECODE=1 "$PY" -B "$HERE/gain_dev.py" --seeds 81-100 \
  --row c3=$W/23/eval.csv:const3.695 --row c6=$W/23/eval.csv:const6.000 --row c10=$W/23/eval.csv:const10.043 --arms c3,c6,c10 \
  --row F=$W/23/eval.csv:F --row M_v2_full=$W/26/eval_m_v2_full.csv:M_v2_full --row L_v2=$W/26/eval_l_v2.csv:L_v2 \
  --row "$1" --rule F --rule M_v2_full --rule L_v2 --rule "$lab" \
  --diff "$lab-M_v2_full=$lab,M_v2_full" --diff "$lab-L_v2=$lab,L_v2"
