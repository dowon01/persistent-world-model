#!/bin/bash
# RSSM+메모리 평가: 4종 + 메모리 끔 + 정답 위치 + 진단 (상상 프레임 쓰기 끔, 시야 안 되돌림). 학습이 끝나면 실행.
# 사용: scripts/run_p3_mem_eval.sh [이름]  (기본 rssm_mem_v3, outputs/<이름>/last.pt). 한 평가가 실패해도 나머지는 돌린다
cd "$(dirname "$0")/.."
N=${1:-rssm_mem_v3}
M=outputs/$N/last.pt
python -W ignore src/eval_revisit.py --model $M --gif_dir outputs/gifs/$N > outputs/eval_$N.log 2>&1
python -W ignore src/eval_revisit.py --model $M --mem_off > outputs/eval_${N}_memoff.log 2>&1
python -W ignore src/eval_revisit.py --model $M --oracle_pos > outputs/eval_${N}_oracle.log 2>&1
python -W ignore src/eval_closed_loop.py --model $M > outputs/closed_$N.log 2>&1
python -W ignore src/eval_real_return.py --model $M > outputs/real_return_$N.log 2>&1
for f in "" --mem_off --oracle_pos; do
  python -W ignore src/eval_observe.py --model $M $f >> outputs/observe_$N.log 2>&1
done
for f in "" --oracle_pos "--oracle_pos --no_write" --no_write; do
  python -W ignore src/eval_observe.py --model $M --imagine 0 --results outputs/results_observe_imagine.csv $f >> outputs/observe_imagine_all_$N.log 2>&1
done
for f in --oracle_pos "--oracle_pos --no_write" ""; do
  python -W ignore scripts/measure_inview.py --model $M $f >> outputs/measure_inview_$N.log 2>&1
done
echo ALL_DONE >> outputs/observe_$N.log
