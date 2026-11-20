#!/bin/bash
# 칸별 최신 합성 검증 (재학습 없음): 바뀌지 않은 칸·채집 장면을 폐루프에서 잘못 그리지 않는지, 변화 직전부터도 곡선이 같은지.
# nohup bash scripts/run_p2_tile_check.sh > outputs/run_p2_tile_check.log 2>&1 &
set -e
cd "$(dirname "$0")/.."
source ~/miniconda3/etc/profile.d/conda.sh
conda activate pcwm
D=outputs/memory_aligned_v3/last.pt
M=outputs/diffusion_memory_v3/last.pt
R=outputs/results_closed_loop_check.csv
rm -f $R
cl() { python -W ignore src/eval_closed_loop.py --batch 60 --results $R --kinds control,collect_tree "$@"; }
echo "=== closed control,collect_tree $(date)"
cl --model $D --retrieval tile > outputs/closed_check_tile_det.log 2>&1
cl --model $M --retrieval tile > outputs/closed_check_tile_diff.log 2>&1
cl --model $D > outputs/closed_check_recent_det.log 2>&1
cl --model $M > outputs/closed_check_recent_diff.log 2>&1
echo "=== replay start before $(date)"
python -W ignore src/eval_revisit.py --model $D --retrieval tile --batch 100 --start before > outputs/eval_tile_det_before.log 2>&1
python -W ignore src/eval_revisit.py --model $M --retrieval tile --batch 100 --start before > outputs/eval_tile_diff_before.log 2>&1
echo "=== done $(date)"
