#!/bin/bash
# Phase 2: diffusion + memory (핵심) → diffusion baseline (대조군) 학습 → 평가 → 분석 → 그래프.
# nohup bash scripts/run_p2.sh > outputs/run_p2.log 2>&1 &
set -e
cd "$(dirname "$0")/.."
source ~/miniconda3/etc/profile.d/conda.sh
conda activate pcwm
ev() { python -W ignore src/eval_revisit.py "$@"; }
for cfg in diffusion_memory_v3 diffusion_baseline_v2; do
  echo "=== train $cfg $(date)"
  python src/train.py --config configs/$cfg.yaml > outputs/train_$cfg.log 2>&1
  echo "=== eval $cfg $(date)"
  ev --model outputs/$cfg/last.pt --gif_dir outputs/gifs > outputs/eval_$cfg.log 2>&1
  ev --model outputs/$cfg/last.pt --start before --gif_dir outputs/gifs_before > outputs/eval_${cfg}_before.log 2>&1
done
echo "=== analysis $(date)"
ev --model outputs/diffusion_memory_v3/last.pt --oracle_pos > outputs/eval_diffusion_memory_v3_oracle.log 2>&1
python -W ignore src/eval_change.py --models outputs/baseline_v2/last.pt outputs/memory_aligned_v3/last.pt \
  outputs/diffusion_baseline_v2/last.pt outputs/diffusion_memory_v3/last.pt > outputs/eval_change_p2.log 2>&1
python -W ignore scripts/analyze_position.py --model outputs/diffusion_memory_v3/last.pt > outputs/analyze_position_p2.log 2>&1
python -W ignore scripts/analyze_false_change.py outputs/memory_aligned_v3/last.pt outputs/diffusion_memory_v3/last.pt \
  > outputs/analyze_false_change_p2.log 2>&1
python scripts/plot_results.py --point back --exclude 'start_before|oracle|raw|k16|_s1|aligned@|aligned_v2' \
  --tag _p2 --runs outputs/baseline_v2 outputs/memory_aligned_v3 outputs/diffusion_baseline_v2 outputs/diffusion_memory_v3
echo "=== done $(date)"
