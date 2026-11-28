#!/bin/bash
# 진단 2: 상상한 프레임을 메모리에 쓰지 않음 + 정답 위치 → 메모리에는 실제로 본 칸만. 그래도 떨어지면 상태 h가 메모리를 덮어씀.
cd "$(dirname "$0")/.."
M=outputs/rssm_mem_v3/last.pt
R=outputs/results_observe_imagine.csv
for k in 2 4 8 16 32 64; do
  python -W ignore src/eval_observe.py --model $M --imagine $k --results $R --oracle_pos --no_write
done
echo ALL_DONE
