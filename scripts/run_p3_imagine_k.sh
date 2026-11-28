#!/bin/bash
# 진단: 관측을 back−k까지 주고 마지막 k스텝만 상상. k가 커질수록 정답 위치에서도 keep이 떨어지면 '상상한 h가 메모리를 덮어씀'.
cd "$(dirname "$0")/.."
M=outputs/rssm_mem_v3/last.pt
R=outputs/results_observe_imagine.csv
for k in 1 2 4 8 16 32 64; do
  for f in "" --oracle_pos --mem_off; do
    python -W ignore src/eval_observe.py --model $M --imagine $k --results $R $f
  done
done
echo ALL_DONE
