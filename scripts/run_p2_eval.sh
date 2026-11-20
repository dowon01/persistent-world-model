#!/bin/bash
# Phase 2 평가 전용 실험 (재학습 없음): (A) 생성 스텝 3 → 10, (B) 걸을 수 있는지로 위치 추정.
# nohup bash scripts/run_p2_eval.sh > outputs/run_p2_eval.log 2>&1 &
set -e
cd "$(dirname "$0")/.."
source ~/miniconda3/etc/profile.d/conda.sh
conda activate pcwm
ev() { python -W ignore src/eval_revisit.py "$@"; }
M=outputs/diffusion_memory_v3/last.pt
B=outputs/diffusion_baseline_v2/last.pt
D=outputs/memory_aligned_v3/last.pt
echo "=== walkable $(date)"
ev --model $D --pos_rule walkable > outputs/eval_p2_det_walkable.log 2>&1
ev --model $M --pos_rule walkable > outputs/eval_p2_diff_walkable.log 2>&1
echo "=== steps10 $(date)"
ev --model $M --steps 10 > outputs/eval_p2_diff_steps10.log 2>&1
ev --model $B --steps 10 > outputs/eval_p2_base_steps10.log 2>&1
ev --model $M --steps 10 --pos_rule walkable > outputs/eval_p2_diff_steps10_walkable.log 2>&1
echo "=== position analysis $(date)"
python -W ignore scripts/analyze_position.py --model $M --steps 10 > outputs/analyze_position_p2_steps10.log 2>&1
python -W ignore scripts/analyze_position.py --model $M --pos_rule walkable > outputs/analyze_position_p2_walkable.log 2>&1
python -W ignore scripts/analyze_position.py --model $D --pos_rule walkable > outputs/analyze_position_det_walkable.log 2>&1
echo "=== done $(date)"
