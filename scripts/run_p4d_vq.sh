#!/bin/bash
# 4-D: VQ-VAE 학습 → 전체 에피소드 토큰화. 사용: scripts/run_p4d_vq.sh [config 이름, 기본 vqvae_miner]. 다시 실행하면 체크포인트에서 이어 간다.
cd "$(dirname "$0")/.."
C=${1:-vqvae_miner}
S=$(grep '^  steps:' configs/$C.yaml | awk '{print $2}')
grep -q "^eval $S " outputs/train_$C.log 2>/dev/null || \
  python -W ignore src/train_vqvae.py train --config configs/$C.yaml --resume >> outputs/train_$C.log 2>&1 || { echo "train failed $(date)"; exit 1; }
python -W ignore src/train_vqvae.py encode --config configs/$C.yaml >> outputs/train_$C.log 2>&1 || { echo "encode failed"; exit 1; }
echo "P4D_VQ_DONE $C $(date)"
