"""Phase 4-C: 모델이 지어낸 세계를 기억하나 — 정답이 필요 없는 자기 일관성.

재방문 시나리오의 행동을 그대로 rollout하고 (eval_revisit.run_batch, 시작 프레임 --context장), 모든 월드 타일을 추적한다.
  출처: image = 주어진 실제 프레임에 보였던 타일, generated = 주어진 프레임에 없어서 모델이 처음 그린 타일
  재방문 = 타일이 시야에서 g프레임 동안 사라졌다가 다시 보인 순간 (g ≥ 1). 사라진 구간마다 한 번 센다.
  self_con = 재방문 때 모델이 그린 재질 == 떠나기 직전 모델이 그린 재질 (eval_revisit의 self_con과 같은 정의, 대상만 모든 타일)
  real    = 재방문 때 모델이 그린 재질 == 실제 프레임 재질. image 타일에서는 정답 기준 keep, generated 타일은 '실제 세계와 우연히 같음'
월드 좌표는 실제 위치로 계산한다 (keep과 같음). 모델 위치가 어긋나면 그만큼 불일치로 센다.
제외: 플레이어 칸, 모델 프레임이나 실제 프레임에서 템플릿과 먼 칸 (d ≥ 1, 소·좀비 같은 object).
정답 기준 지표와의 관계 (image 타일): self_con이 맞을 때/틀릴 때 real 비율 → Phase 4 지표 타당성 근거.
"""
import argparse
import collections
import pathlib
import sys

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src.env import CrafterEnv, VIEW, VIEW_OFFSET  # noqa: E402
from src.eval_revisit import load_model, load_scenarios, run_batch  # noqa: E402
from src.tiles import TileClassifier  # noqa: E402

BINS = [(1, 1), (2, 3), (4, 7), (8, 15), (16, 31), (32, 63), (64, 10 ** 6)]
YY, XX = np.meshgrid(np.arange(VIEW[1]), np.arange(VIEW[0]), indexing='ij')   # 뷰 칸 [Vy, Vx]
CELLS = [(y, x) for y, x in zip(YY.ravel(), XX.ravel()) if (x, y) != tuple(VIEW_OFFSET)]


def scenario_revisits(s, pred, K, clf):
  """시나리오 하나 → 재방문 기록 [(출처, g, self_con, real, 떠나기 전 재질)]."""
  c0 = int(s['start_idx'])
  last = {}                                    # 월드 타일 → [그린 재질, 마지막으로 보인 프레임, 출처]
  for i in range(c0 - K + 1, c0 + 1):          # 주어진 실제 프레임
    m, d = clf.classify_frame(s['frames'][i])
    p = s['player_pos'][i]
    for y, x in CELLS:
      if d[y, x] < 1.0:
        last[(p[0] + x - VIEW_OFFSET[0], p[1] + y - VIEW_OFFSET[1])] = [int(m[y, x]), i, 'image']
  pm, pd = clf.classify_frame(pred)            # [T, Vy, Vx]
  rm, rd = clf.classify_frame(s['frames'][c0 + 1:c0 + 1 + len(pred)])
  out = []
  for t in range(len(pred)):
    i = c0 + 1 + t
    p = s['player_pos'][i]
    for y, x in CELLS:
      w = (p[0] + x - VIEW_OFFSET[0], p[1] + y - VIEW_OFFSET[1])
      if pd[t, y, x] >= 1.0:                   # 모델이 object를 그린 칸: 기록을 바꾸지 않음
        continue
      mat = int(pm[t, y, x])
      if w in last:
        prev, seen, origin = last[w]
        if seen < i - 1 and rd[t, y, x] < 1.0:
          out.append((origin, i - seen - 1, mat == prev, mat == int(rm[t, y, x]), prev))
        last[w] = [mat, i, origin]
      else:
        last[w] = [mat, i, 'generated']
  return out


def main():
  p = argparse.ArgumentParser()
  p.add_argument('--model', required=True)
  p.add_argument('--scenarios', default='data/scenarios')
  p.add_argument('--context', type=int, default=1)
  p.add_argument('--mem_off', action='store_true')
  p.add_argument('--batch', type=int, default=200)
  p.add_argument('--limit', type=int, default=0, help='시나리오 수 제한 (확인용)')
  args = p.parse_args()
  dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
  model, name, *_ = load_model(args.model, dev)
  if args.mem_off:
    model.mem_off = True
    name += '+mem_off'
  name += f'+ctx{args.context}'
  if args.scenarios.rstrip('/') != 'data/scenarios':
    name += f'+sc_{pathlib.Path(args.scenarios).name}'
  env = CrafterEnv(seed=0)
  clf, names = TileClassifier(env), env.material_names()
  scs = load_scenarios(args.scenarios)
  if args.limit:
    scs = scs[::max(1, len(scs) // args.limit)][:args.limit]
  for s in scs:
    s['start_idx'] = int(s['change_idx'])
  scs.sort(key=lambda s: int(s['final_idx'] - s['start_idx']))
  rec = []
  for i in range(0, len(scs), args.batch):
    ch = scs[i:i + args.batch]
    for s, pred in zip(ch, run_batch(model, ch, args.context, dev)):
      rec += scenario_revisits(s, pred, min(args.context, int(s['start_idx']) + 1), clf)
  print(f'{name}: 재방문 {len(rec)}건 (시나리오 {len(scs)}개)')
  grass = collections.Counter(x[4] for x in rec).most_common(1)[0][0]   # 가장 흔한 재질 (풀). 기억 없이 다시 지어내도 맞는 기저율이 크다
  print(f'  출처        사라진 프레임   n       self_con  real   | 떠나기 전 재질 ≠ {names.get(grass, grass)}: n  self_con')
  for origin in ['image', 'generated']:
    for lo, hi in BINS:
      r = [x for x in rec if x[0] == origin and lo <= x[1] <= hi]
      if r:
        a = np.array([x[2:4] for x in r], float)
        ng = np.array([x[2] for x in r if x[4] != grass], float)
        print(f'  {origin:10s} {lo:3d}~{hi if hi < 10 ** 6 else "":<4} {len(r):7d}   {a[:, 0].mean():.3f}    {a[:, 1].mean():.3f}  | {len(ng):6d}  {ng.mean() if len(ng) else float("nan"):.3f}')
    r = np.array([x[2:4] for x in rec if x[0] == origin], float)
    ng = np.array([x[2] for x in rec if x[0] == origin and x[4] != grass], float)
    if len(r):
      print(f'  {origin:10s} 전체      {len(r):7d}   {r[:, 0].mean():.3f}    {r[:, 1].mean():.3f}  | {len(ng):6d}  {ng.mean() if len(ng) else float("nan"):.3f}')
  img = np.array([x[2:4] for x in rec if x[0] == 'image'], bool)
  if len(img):
    c = collections.Counter(map(tuple, img.tolist()))
    print('  image 타일 지표 관계 (self_con, real): 개수', {k: c[k] for k in [(True, True), (True, False), (False, True), (False, False)]})
    print(f'    self_con 맞음 → real {img[img[:, 0], 1].mean():.3f}   self_con 틀림 → real {img[~img[:, 0], 1].mean() if (~img[:, 0]).any() else float("nan"):.3f}')


if __name__ == '__main__':
  main()
