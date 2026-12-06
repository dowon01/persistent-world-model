#!/bin/bash
# Phase 4-D 최종: FP32 토큰 (data/procgen_miner_tokens_fp32) 위에서 LAM 8·16 → 선택 → dynamics 4개
# (lat_mem_miner·token_mem_miner = 학습 위치도 픽셀 판정, lat_embmem_miner = 위치 없는 memory, lat_miner) → 평가·진단.
# 토크나이저와 토큰은 scripts/run_p4d_vq.sh vqvae_miner_patch. 다시 실행하면 끝난 단계는 건너뛰고 이어 간다.
source ~/miniconda3/etc/profile.d/conda.sh; conda activate pcwm
cd "$(dirname "$0")/.."
# PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True는 쓰지 않는다: WSL에서 FP32 큰 묶음 인코딩(500장 이상)이 `device not ready`로 실패함
# r LOG cmd...: `CUDA driver error: device not ready`면 60초 뒤 다시 (최대 3번), 출력은 LOG에 덧붙임
r() {
  local L=$1; shift
  for k in 1 2 3; do
    "$@" > outputs/.r_tmp.log 2>&1
    grep -q "device not ready" outputs/.r_tmp.log || break
    echo "retry $k: $* $(date)"; sleep 60
  done
  cat outputs/.r_tmp.log >> $L
}
for L in lam_miner_8 lam_miner_16; do
  grep -q "^eval 45000 " outputs/train_$L.log 2>/dev/null || \
    python -W ignore src/train_lam_procgen.py train --resume --config configs/$L.yaml >> outputs/train_$L.log 2>&1 || { echo "train $L failed $(date)"; exit 1; }
  [ -f outputs/$L/analysis.json ] || python -W ignore src/train_lam_procgen.py label --config configs/$L.yaml > outputs/label_$L.log 2>&1 || { echo "label $L failed"; exit 1; }
  echo "done $L $(date)"
done
[ -e outputs/lam_miner_chosen ] || python -W ignore src/train_lam_procgen.py choose outputs/lam_miner_8 outputs/lam_miner_16 --link outputs/lam_miner_chosen > outputs/choose_lam_miner.log 2>&1
cat outputs/choose_lam_miner.log
[ -e outputs/lam_miner_chosen ] || { echo "choose failed (기준 통과 LAM 없음)"; exit 1; }
: > outputs/check_encode_path_fp32.log; r outputs/check_encode_path_fp32.log python -W ignore scripts/check_encode_path.py; cat outputs/check_encode_path_fp32.log
echo "P4D_LAM_DONE $(date)"
for N in lat_mem_miner lat_embmem_miner token_mem_miner lat_miner; do
  grep -q "^eval 90000 " outputs/train_$N.log 2>/dev/null || \
    python -W ignore src/train_token_miner.py --config configs/$N.yaml --resume >> outputs/train_$N.log 2>&1 || { echo "train $N failed $(date)"; exit 1; }
  echo "done $N $(date)"
done
echo "P4D_DYN_DONE $(date)"
for N in lat_mem_miner lat_embmem_miner token_mem_miner lat_miner; do
  M=outputs/$N/last.pt; L=outputs/eval_miner_$N.log
  [ -f $L ] && grep -q EVAL_DONE $L && continue
  : > $L
  r $L python -W ignore src/eval_miner.py --model $M --self_con
  r $L python -W ignore src/eval_miner.py --model $M --context 1 --self_con
  case $N in
    lat_embmem_miner)
      for f in --mem_off --no_write; do r $L python -W ignore src/eval_miner.py --model $M $f; done
      r outputs/diag_miner_embmem.log python -W ignore scripts/diag_miner_embmem.py --model $M
      r outputs/diag_miner_embmem.log python -W ignore scripts/diag_miner_embmem.py --model $M --context 1;;
    *mem*)
      for f in --mem_off --oracle_pos --no_write "--oracle_pos --no_write" "--pos_rule token"; do r $L python -W ignore src/eval_miner.py --model $M $f; done
      r outputs/diag_miner_pos.log python -W ignore scripts/diag_miner_pos.py --model $M;;
  esac
  echo EVAL_DONE >> $L
  echo "done eval $N $(date)"
done
echo "P4D_FINAL_DONE $(date)"
