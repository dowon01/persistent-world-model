#!/bin/bash
# Phase 4-B: memory 위치 규칙 walkable (가려던 칸이 걸을 수 있으면 이동). 재학습 없음, token_mem_k4와 같이.
cd "$(dirname "$0")/.."
for N in lat_mem_k4 token_mem_k4; do
  M=outputs/$N/last.pt
  python -W ignore src/eval_revisit.py --model $M --pos_rule walkable > outputs/eval_${N}_walkable.log 2>&1
  python -W ignore src/eval_real_return.py --model $M --pos_rule walkable > outputs/real_return_${N}_walkable.log 2>&1
  python -W ignore scripts/analyze_position.py --model $M --context 4 --pos_rule walkable > outputs/analyze_position_${N}_walkable.log 2>&1
done
echo WALKABLE_DONE
