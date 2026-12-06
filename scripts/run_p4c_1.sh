#!/bin/bash
# Phase 4-C: 이미지 한 장으로 시작 — context 빈자리는 같은 이미지 반복 (TokenWorldModel._ctx), 추가 학습 없음.
# replay는 시작 프레임 16 (기존) → 4 → 1장, closed·real은 1장. memory 모델은 memory 끔도. 결과 이름에 +ctx{n}.
cd "$(dirname "$0")/.."
for N in lat_n_mem_k4 token_mem_k4 lat_k4 token_k4; do
  M=outputs/$N/last.pt
  for c in 4 1; do python -W ignore src/eval_revisit.py --model $M --context $c > outputs/eval_${N}_ctx$c.log 2>&1; done
  case $N in *mem*) python -W ignore src/eval_revisit.py --model $M --context 1 --mem_off > outputs/eval_${N}_ctx1_memoff.log 2>&1;; esac
  python -W ignore src/eval_closed_loop.py --model $M --context 1 > outputs/closed_${N}_ctx1.log 2>&1
  python -W ignore src/eval_real_return.py --model $M --context 1 > outputs/real_return_${N}_ctx1.log 2>&1
  echo "done $N $(date)"
done
echo P4C1_DONE
