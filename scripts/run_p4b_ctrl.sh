#!/bin/bash
# Phase 4-B 대조 실험: lam_16 (정규화 없음) latent로 lat16_mem_k4 학습 → 평가·진단 + 위치 분석 + 추론 latent MSE. 다시 실행하면 이어 간다.
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
N=lat16_mem_k4
if ! grep -q "^eval $(grep '^  steps:' configs/$N.yaml | awk '{print $2}') " outputs/train_$N.log 2>/dev/null; then
  R=""; [ -f outputs/$N/last.pt ] && R="--resume outputs/$N/last.pt"
  python -W ignore src/train_token.py --config configs/$N.yaml $R >> outputs/train_$N.log 2>&1 || { echo "train $N failed $(date)"; exit 1; }
fi
grep -q ALL_DONE outputs/observe_$N.log 2>/dev/null || { rm -f outputs/observe_$N.log outputs/observe_imagine_all_$N.log; scripts/run_p4_eval.sh $N mem; }
[ -f outputs/analyze_position_$N.log ] || python -W ignore scripts/analyze_position.py --model outputs/$N/last.pt --context 4 > outputs/analyze_position_$N.log 2>&1
python -W ignore scripts/rollout_inferred_latent.py --model outputs/$N/last.pt --lam outputs/lam_16/config.yaml >> outputs/rollout_inferred_latent.log 2>&1
echo "done $N $(date)"
echo P4B_CTRL_DONE
