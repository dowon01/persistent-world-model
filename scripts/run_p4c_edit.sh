#!/bin/bash
# Phase 4-C: 편집 맵에서 이미지 한 장 시작 — 재생 keep (eval_revisit) + 자기 일관성 (self_consistency). 앞 단계가 끝난 뒤 실행.
cd "$(dirname "$0")/.."
until grep -q EDIT_SC_DONE outputs/make_edit_scenarios.log 2>/dev/null && grep -q P4C_SC_DONE outputs/self_consistency.log 2>/dev/null; do sleep 60; done
for e in ring lava rare uniform letter; do
  for N in lat_n_mem_k4 token_mem_k4 token_k4; do
    python -W ignore src/eval_revisit.py --model outputs/$N/last.pt --context 1 --scenarios data/scenarios_edit/$e --results outputs/results_edit.csv > outputs/eval_${N}_ctx1_edit_$e.log 2>&1
    python -W ignore scripts/self_consistency.py --model outputs/$N/last.pt --context 1 --scenarios data/scenarios_edit/$e >> outputs/self_consistency_edit.log 2>&1
  done
  echo "done $e $(date)"
done
echo P4C_EDIT_DONE
