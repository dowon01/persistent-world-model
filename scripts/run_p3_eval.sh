#!/bin/bash
# Phase 3 4단계 평가: RSSM 재생·폐루프·실제 위치 기준 + 전 모델 '관측 받으며 걷기'. Phase 1·2 모델의 앞 세 평가는 기존 결과를 쓴다.
set -e
cd "$(dirname "$0")/.."
for m in rssm_v3 rssm_v2; do
  python -W ignore src/eval_revisit.py --model outputs/$m/last.pt --gif_dir outputs/gifs/$m > outputs/eval_$m.log 2>&1
done
python -W ignore src/eval_closed_loop.py --model outputs/rssm_v3/last.pt > outputs/closed_rssm_v3.log 2>&1
python -W ignore src/eval_real_return.py --model outputs/rssm_v3/last.pt > outputs/real_return_rssm_v3.log 2>&1
for m in b0 outputs/baseline_v2/last.pt outputs/baseline_v2_k16/last.pt outputs/diffusion_baseline_v2/last.pt \
         outputs/memory_aligned_v3/last.pt outputs/diffusion_memory_v3/last.pt outputs/rssm_v2/last.pt outputs/rssm_v3/last.pt; do
  python -W ignore src/eval_observe.py --model $m >> outputs/observe_all.log 2>&1
done
echo ALL_DONE >> outputs/observe_all.log
