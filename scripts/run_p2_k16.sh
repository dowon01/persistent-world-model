#!/bin/bash
# Phase 2 context 비교: 결정론·diffusion baseline K=16 학습 → 재생·폐루프 평가 (v2 설정, context만 변경).
# nohup bash scripts/run_p2_k16.sh > outputs/run_p2_k16.log 2>&1 &
set -e
cd "$(dirname "$0")/.."
source ~/miniconda3/etc/profile.d/conda.sh
conda activate pcwm
for cfg in baseline_v2_k16 diffusion_baseline_v2_k16; do
  echo "=== train $cfg $(date)"
  python src/train.py --config configs/$cfg.yaml > outputs/train_$cfg.log 2>&1
  echo "=== eval $cfg $(date)"
  python -W ignore src/eval_revisit.py --model outputs/$cfg/last.pt > outputs/eval_$cfg.log 2>&1
  python -W ignore src/eval_revisit.py --model outputs/$cfg/last.pt --start before > outputs/eval_${cfg}_before.log 2>&1
  python -W ignore src/eval_closed_loop.py --model outputs/$cfg/last.pt > outputs/closed_$cfg.log 2>&1
done
echo "=== done $(date)"
