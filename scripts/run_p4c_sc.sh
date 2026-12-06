#!/bin/bash
# Phase 4-C: 지어낸 세계 재방문 자기 일관성 (scripts/self_consistency.py). run_p4c_1.sh가 끝난 뒤 실행.
cd "$(dirname "$0")/.."
until grep -q P4C1_DONE outputs/run_p4c_1.log 2>/dev/null; do sleep 60; done
L=outputs/self_consistency.log
for N in lat_n_mem_k4 token_mem_k4 lat_k4 token_k4; do
  python -W ignore scripts/self_consistency.py --model outputs/$N/last.pt --context 1 >> $L 2>&1
done
python -W ignore scripts/self_consistency.py --model outputs/lat_n_mem_k4/last.pt --context 1 --mem_off >> $L 2>&1
for N in lat_n_mem_k4 token_k4; do
  python -W ignore scripts/self_consistency.py --model outputs/$N/last.pt --context 16 >> $L 2>&1
done
echo P4C_SC_DONE >> $L
