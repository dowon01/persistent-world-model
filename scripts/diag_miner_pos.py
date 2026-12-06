"""4-D 위치 오류 진단: 추정 위치가 처음 틀어지는 곳 (context 구간 / 상상 구간)과 오판 종류 (놓친 이동 / 없는 이동 / 방향).
상상 구간에서는 모델 프레임이 실제로 행동 방향으로 밀렸는지(모델 세계 기준 정답)를 '모델 프레임 픽셀 8px 판정'으로 따로 본다.
python scripts/diag_miner_pos.py --model outputs/lat_mem_miner/last.pt [--context 16]
"""
import argparse
import collections
import glob
import pathlib
import sys

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src.eval_miner import run_batch  # noqa: E402
from src.scenarios_miner import pixel_move  # noqa: E402
from src.train_token_miner import build, wrap  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument('--model', required=True)
p.add_argument('--context', type=int, default=16)
p.add_argument('--pos_rule', default=None, choices=['token', 'pixel'])  # 기본 = 모델 config
a = p.parse_args()
dev = torch.device('cuda')
ck = torch.load(a.model, map_location=dev, weights_only=False)
net = build(ck['cfg']).to(dev).eval()
net.load_state_dict(ck['net'])
wm = wrap(net, ck['cfg'], dev)
wm.pos_rule = a.pos_rule or wm.pos_rule
scs = [dict(np.load(f)) for f in sorted(glob.glob('data/procgen_miner_scenarios/*.npz'))]
scs.sort(key=lambda s: int(s['final_idx'] - s['change_idx']))
DELTA = {1: (-1, 0), 7: (1, 0), 5: (0, -1), 3: (0, 1), 4: (0, 0)}
where, kinds, model_obey, judge_ok = collections.Counter(), collections.Counter(), [], []
ctx_err = []
for i in range(0, len(scs), 120):
  b = scs[i:i + 120]
  preds, est, true = run_batch(wm, b, a.context, dev, False)        # est[:, t] = pred t 이후 위치, true[:, 0] = 변화 프레임
  # context 끝 위치 (init_context 결과) = true[:, 0]과 비교: est 이전 값이 없으므로 첫 상상 스텝 이전 = est[:,0] - 이동
  for j, s in enumerate(b):
    c0 = int(s['change_idx'])
    T = int(s['final_idx']) - c0
    acts = s['actions'][c0:c0 + T]
    prev = np.concatenate([s['frames'][c0][None], preds[j, :T - 1]])
    e = est[j, :T] - true[j, 1:T + 1]
    d_est = np.diff(np.concatenate([[est[j, 0] - 0], est[j, :T]]), axis=0)
    # 첫 스텝의 '이전 추정'은 context 끝 추정 = est[0] - (첫 스텝 추정 이동)를 알 수 없어, 첫 스텝 오류는 context 오류로 본다
    first = np.flatnonzero(np.abs(e).sum(1) > 0)
    for t in range(T):
      mv = np.array(DELTA[int(acts[t])])
      pm = pixel_move(prev[t], preds[j, t])                          # 모델 세계에서 실제로 밀린 칸
      if mv.any():
        model_obey.append(np.array_equal(pm, mv))
      if t > 0:
        judge_ok.append(np.array_equal(est[j, t] - est[j, t - 1], pm))
    if len(first) == 0:
      where['never'] += 1
      continue
    t = int(first[0])
    if t == 0:
      where['context or step0'] += 1
      continue
    where['imagined'] += 1
    mv = np.array(DELTA[int(acts[t])])
    pm = pixel_move(prev[t], preds[j, t])
    jm = est[j, t] - est[j, t - 1]
    if not np.array_equal(pm, mv):
      kinds['model did not move as action (judge followed model)' if np.array_equal(jm, pm) else 'model off + judge off'] += 1
    else:
      kinds['judge wrong on model frame: ' + ('missed move' if not jm.any() else 'other')] += 1
print(a.model, f'ctx{a.context}', wm.pos_rule)
print(' first error at:', dict(where))
print(' imagined first-error kinds:', dict(kinds))
print(f' model frames move as action: {np.mean(model_obey):.4f} (n={len(model_obey)})')
print(f' judge = model-frame pixel move: {np.mean(judge_ok):.4f} (n={len(judge_ok)})')
