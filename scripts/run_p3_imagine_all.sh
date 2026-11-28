#!/bin/bash
# 진단 3: 변화 프레임 다음부터 전부 상상 (= 재생). 메모리 오염(상상 프레임 쓰기) 유무 비교.
cd "$(dirname "$0")/.."
M=outputs/rssm_mem_v3/last.pt
R=outputs/results_observe_imagine.csv
for f in "" --oracle_pos "--oracle_pos --no_write" --no_write; do
  python -W ignore src/eval_observe.py --model $M --imagine 0 --results $R $f
done
echo ALL_DONE
