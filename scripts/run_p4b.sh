#!/bin/bash
# Phase 4-B 체인: LAM 2개 학습·라벨 → 미리 정한 기준으로 선택 → latent dynamics 학습 → 평가 (학습과 평가를 겹치지 않는다).
# 다시 실행하면 끝난 단계는 건너뛰고 체크포인트(1,000스텝마다)에서 이어 간다.
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for L in lam_8 lam_16; do
  S=$(grep '^  steps:' configs/$L.yaml | awk '{print $2}')
  grep -q "^eval $S " outputs/train_$L.log 2>/dev/null || \
    python -W ignore src/train_lam.py train --resume --config configs/$L.yaml >> outputs/train_$L.log 2>&1 || { echo "train $L failed $(date)"; exit 1; }
  [ -f outputs/$L/analysis.json ] || python -W ignore src/train_lam.py label --config configs/$L.yaml > outputs/label_$L.log 2>&1 || { echo "label $L failed"; exit 1; }
  echo "done $L $(date)"
done
python src/train_lam.py choose outputs/lam_8 outputs/lam_16 > outputs/choose_lam.log 2>&1 || { cat outputs/choose_lam.log; echo "P4B_LAM_FAIL $(date)"; exit 1; }
cat outputs/choose_lam.log
for spec in lat_mem_k4:mem lat_k4:; do
  N=${spec%%:*}; F=${spec#*:}
  if ! grep -q "^eval $(grep '^  steps:' configs/$N.yaml | awk '{print $2}') " outputs/train_$N.log 2>/dev/null; then
    R=""; [ -f outputs/$N/last.pt ] && R="--resume outputs/$N/last.pt"
    python -W ignore src/train_token.py --config configs/$N.yaml $R >> outputs/train_$N.log 2>&1 || { echo "train $N failed $(date)"; exit 1; }
  fi
  grep -q ALL_DONE outputs/observe_$N.log 2>/dev/null || { rm -f outputs/observe_$N.log outputs/observe_imagine_all_$N.log; scripts/run_p4_eval.sh $N $F; }
  echo "done $N $(date)"
done
echo P4B_ALL_DONE
