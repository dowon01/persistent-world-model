#!/bin/bash
# Phase 2 진단 (재학습 없음): memory 입력을 칸별 최신 합성으로 바꾸면 폐루프 망각이 줄어드는가.
# 학습과 GPU를 나눠 쓰므로 배치를 줄인다. 대조용 recent도 같은 배치로 다시 돌린다 (diffusion 샘플링 난수를 맞추기 위해).
# nohup bash scripts/run_p2_tile.sh > outputs/run_p2_tile.log 2>&1 &
set -e
cd "$(dirname "$0")/.."
source ~/miniconda3/etc/profile.d/conda.sh
conda activate pcwm
D=outputs/memory_aligned_v3/last.pt
M=outputs/diffusion_memory_v3/last.pt
R=outputs/results_closed_loop_tile.csv
rm -f $R
cl() { python -W ignore src/eval_closed_loop.py --batch 60 --results $R "$@"; }
echo "=== closed tile $(date)"
cl --model $D --retrieval tile > outputs/closed_tile_det.log 2>&1
cl --model $M --retrieval tile > outputs/closed_tile_diff.log 2>&1
echo "=== closed recent (대조) $(date)"
cl --model $D > outputs/closed_recent_det_b60.log 2>&1
cl --model $M > outputs/closed_recent_diff_b60.log 2>&1
echo "=== replay tile $(date)"
python -W ignore src/eval_revisit.py --model $D --retrieval tile --batch 100 > outputs/eval_tile_det.log 2>&1
python -W ignore src/eval_revisit.py --model $M --retrieval tile --batch 100 > outputs/eval_tile_diff.log 2>&1
echo "=== done $(date)"
