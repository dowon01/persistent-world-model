#!/bin/bash
# Phase 4-A 체인: 학습 → 평가를 모델마다 차례로 (학습과 평가를 겹치지 않는다). 다시 실행하면 끝난 단계는 건너뛰고 체크포인트에서 이어 간다.
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for spec in token_mem_k4:mem token_k4: token_k16:; do
  N=${spec%%:*}; F=${spec#*:}
  if ! grep -q "^eval $(grep '^  steps:' configs/$N.yaml | awk '{print $2}') " outputs/train_$N.log 2>/dev/null; then
    R=""; [ -f outputs/$N/last.pt ] && R="--resume outputs/$N/last.pt"
    python -W ignore src/train_token.py --config configs/$N.yaml $R >> outputs/train_$N.log 2>&1 || { echo "train $N failed $(date)"; exit 1; }
  fi
  grep -q ALL_DONE outputs/observe_$N.log 2>/dev/null || { rm -f outputs/observe_$N.log outputs/observe_imagine_all_$N.log; scripts/run_p4_eval.sh $N $F; }
  echo "done $N $(date)"
done
echo P4A_ALL_DONE
