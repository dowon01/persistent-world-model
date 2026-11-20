#!/bin/bash
# Phase 2 마무리 평가 (재학습 없음): 실제 위치 기준 복귀, N=1 개선(tile_all), 다시 바꾸기, 물체 잔상.
# nohup bash scripts/run_p2_final_checks.sh > outputs/run_p2_final_checks.log 2>&1 &
set -e
cd "$(dirname "$0")/.."
source ~/miniconda3/etc/profile.d/conda.sh
conda activate pcwm
D=outputs/memory_aligned_v3/last.pt
M=outputs/diffusion_memory_v3/last.pt
rm -f outputs/results_real_return.csv outputs/results_closed_loop_tile_all.csv
echo "=== real return $(date)"
python -W ignore src/eval_real_return.py --model outputs/baseline_v2/last.pt > outputs/real_return_baseline.log 2>&1
python -W ignore src/eval_real_return.py --model outputs/diffusion_baseline_v2/last.pt > outputs/real_return_diff_baseline.log 2>&1
for rule in recent tile tile_all; do
  python -W ignore src/eval_real_return.py --model $D --retrieval $rule > outputs/real_return_det_$rule.log 2>&1
  python -W ignore src/eval_real_return.py --model $M --retrieval $rule > outputs/real_return_diff_$rule.log 2>&1
done
echo "=== tile_all closed + replay $(date)"
python -W ignore src/eval_closed_loop.py --model $D --retrieval tile_all --results outputs/results_closed_loop_tile_all.csv > outputs/closed_tile_all_det.log 2>&1
python -W ignore src/eval_closed_loop.py --model $M --retrieval tile_all --results outputs/results_closed_loop_tile_all.csv > outputs/closed_tile_all_diff.log 2>&1
python -W ignore src/eval_revisit.py --model $D --retrieval tile_all --batch 100 > outputs/eval_tile_all_det.log 2>&1
python -W ignore src/eval_revisit.py --model $M --retrieval tile_all --batch 100 > outputs/eval_tile_all_diff.log 2>&1
echo "=== side effects $(date)"
: > outputs/memory_side_effects.log
for rule in recent tile tile_all; do
  for model in $D $M; do
    python -W ignore scripts/analyze_memory_side_effects.py --check rechange --model $model --retrieval $rule >> outputs/memory_side_effects.log 2>&1
    python -W ignore scripts/analyze_memory_side_effects.py --check ghost --model $model --retrieval $rule >> outputs/memory_side_effects.log 2>&1
  done
done
python -W ignore scripts/analyze_memory_side_effects.py --check ghost --model outputs/baseline_v2/last.pt >> outputs/memory_side_effects.log 2>&1
echo "=== done $(date)"
