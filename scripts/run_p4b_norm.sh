#!/bin/bash
# Phase 4-B: 바뀐 칸 가중치를 전이별로 정규화한 LAM 2개 → 방향 순도 + 설치 분리 기준으로 선택
# → lat_n_mem_k4 학습 → 평가 (진단 포함) + 위치·설치 환각 분석. 다시 실행하면 끝난 단계는 건너뛰고 체크포인트에서 이어 간다.
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for L in lam_8n lam_16n; do
  S=$(grep '^  steps:' configs/$L.yaml | awk '{print $2}')
  grep -q "^eval $S " outputs/train_$L.log 2>/dev/null || \
    python -W ignore src/train_lam.py train --resume --config configs/$L.yaml >> outputs/train_$L.log 2>&1 || { echo "train $L failed $(date)"; exit 1; }
  [ -f outputs/$L/analysis.json ] || python -W ignore src/train_lam.py label --config configs/$L.yaml > outputs/label_$L.log 2>&1 || { echo "label $L failed"; exit 1; }
  echo "done $L $(date)"
done
python -W ignore src/train_lam.py choose --place --link outputs/lam_chosen_n outputs/lam_8n outputs/lam_16n > outputs/choose_lam_n.log 2>&1 || { cat outputs/choose_lam_n.log; echo "P4BN_LAM_FAIL $(date)"; exit 1; }
cat outputs/choose_lam_n.log
N=lat_n_mem_k4
if ! grep -q "^eval $(grep '^  steps:' configs/$N.yaml | awk '{print $2}') " outputs/train_$N.log 2>/dev/null; then
  R=""; [ -f outputs/$N/last.pt ] && R="--resume outputs/$N/last.pt"
  python -W ignore src/train_token.py --config configs/$N.yaml $R >> outputs/train_$N.log 2>&1 || { echo "train $N failed $(date)"; exit 1; }
fi
grep -q ALL_DONE outputs/observe_$N.log 2>/dev/null || { rm -f outputs/observe_$N.log outputs/observe_imagine_all_$N.log; scripts/run_p4_eval.sh $N mem; }
[ -f outputs/analyze_position_$N.log ] || python -W ignore scripts/analyze_position.py --model outputs/$N/last.pt --context 4 > outputs/analyze_position_$N.log 2>&1
python -W ignore scripts/rollout_inferred_latent.py --model outputs/$N/last.pt --lam outputs/lam_chosen_n/config.yaml >> outputs/rollout_inferred_latent.log 2>&1
echo "done $N $(date)"
echo P4BN_ALL_DONE
