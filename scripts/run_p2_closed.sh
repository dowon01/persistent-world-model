#!/bin/bash
# Phase 2 폐루프 재방문 평가 (재학습 없음). 실제 Crafter = 평가 도구의 상한선.
# nohup bash scripts/run_p2_closed.sh > outputs/run_p2_closed.log 2>&1 &
set -e
cd "$(dirname "$0")/.."
source ~/miniconda3/etc/profile.d/conda.sh
conda activate pcwm
cl() { python -W ignore src/eval_closed_loop.py "$@"; }
M=outputs/diffusion_memory_v3/last.pt
B=outputs/diffusion_baseline_v2/last.pt
rm -f outputs/results_closed_loop.csv
echo "=== real $(date)"; cl --model real > outputs/closed_real.log 2>&1
echo "=== deterministic $(date)"
cl --model outputs/baseline_v2/last.pt > outputs/closed_baseline_v2.log 2>&1
cl --model outputs/memory_aligned_v3/last.pt > outputs/closed_memory_v3.log 2>&1
echo "=== diffusion $(date)"
cl --model $B > outputs/closed_diff_baseline.log 2>&1
cl --model $M > outputs/closed_diff_memory.log 2>&1
cl --model $M --steps 1 > outputs/closed_diff_memory_s1.log 2>&1
cl --model $M --steps 10 > outputs/closed_diff_memory_s10.log 2>&1
echo "=== open-loop 1 step $(date)"
python -W ignore src/eval_revisit.py --model $M --steps 1 > outputs/eval_p2_diff_steps1.log 2>&1
python -W ignore scripts/analyze_imagination.py --models $M --kinds control --steps 1 --resample > outputs/analyze_imagination_p2_steps1.log 2>&1
echo "=== done $(date)"
