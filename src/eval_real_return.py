"""실제 위치 기준 복귀 평가: 플레이어가 실제 화면을 보고 돌아왔을 때 모델 화면도 같은 곳을 보여주는가.

폐루프 평가(eval_closed_loop.py)는 모델 세계 안에서 길을 찾고 모델 좌표로 채점해 '자기 일관성'을 잰다.
여기서는 길찾기를 실제 Crafter로 하고, 같은 행동을 모델에 넣는다. 재생 평가와 달리 경로는 시나리오의 복귀 경로가 아니다.

측정 (바뀐 칸이 실제 화면에 처음 다시 보이는 프레임):
  same_keep : 모델 화면의 같은 칸(실제 플레이어 기준)이 변화 후 재질인가 ← 주 지표. 플레이 체감과 같다
  pos_err   : 모델이 추정한 위치와 실제 위치의 맨해튼 거리 (memory 모델만)
  own_seen  : 모델 좌표에서 바뀐 칸이 시야 안인가
  own_keep  : 모델 좌표의 칸이 변화 후 재질인가 (시야 안일 때)
맵 튐 (이동 전 프레임과 5가지 평행이동 중 가장 잘 맞출 때 재질이 바뀐 칸의 비율):
  jump_max  : 시나리오 안에서 가장 큰 값, jump_15 : 0.15를 넘은 프레임 수
python src/eval_real_return.py --model outputs/memory_aligned_v3/last.pt --retrieval tile
"""
import argparse
import collections
import csv
import pathlib
import sys

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src.dataset import FrameDataset  # noqa: E402
from src.env import CrafterEnv, tile_patch, world_to_tile  # noqa: E402
from src.eval_closed_loop import LEAVE_LIMIT, MOVE_ACTS, RETURN_LIMIT, RealEnvModel, Walker  # noqa: E402
from src.eval_revisit import init_state, load_model, load_scenarios  # noqa: E402
from src.models.memory_model import estimate_move_robust, estimate_move_walkable  # noqa: E402
from src.rollout import to_uint8  # noqa: E402
from src.tiles import TileClassifier  # noqa: E402

SHIFTS = [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)]


def changed_tiles(prev, cur):
  """[B, 7, 9] 재질 맵 두 장 → 평행이동을 맞춘 뒤 바뀐 칸 비율 [B] (가장 잘 맞는 이동 기준)."""
  best = []
  for dx, dy in SHIFTS:
    a = cur[:, max(0, -dy):7 - max(0, dy), max(0, -dx):9 - max(0, dx)]
    b = prev[:, max(0, dy):7 - max(0, -dy), max(0, dx):9 - max(0, -dx)]
    best.append((a != b).mean((1, 2)))
  return np.stack(best).min(0)


@torch.no_grad()
def run_group(model, scs, K, dev, clf):
  real = RealEnvModel(scs, dev)
  scs = real.scs
  if not scs:
    return [], []
  ctx = np.stack([s['frames'][int(s['change_idx']) - K + 1:int(s['change_idx']) + 1] for s in scs])
  ctx = FrameDataset.to_float(torch.from_numpy(ctx).to(dev))
  state = init_state(model, ctx, scs, [int(s['change_idx']) for s in scs], K, dev)
  has_pos = isinstance(state, dict) and 'pos' in state
  pos0 = state['pos'].clone() if has_pos else None
  prev = ctx[:, -1]
  W = [Walker(s, i) for i, s in enumerate(scs)]
  extra = [dict(same_keep=float('nan'), pos_err=float('nan'), own_seen=float('nan'), own_keep=float('nan'),
                jump_max=0.0, jump_15=0) for _ in scs]
  prev_v = clf.classify_frame(to_uint8(prev))[0]
  for _ in range(LEAVE_LIMIT + int(scs[0]['N']) + RETURN_LIMIT + 2):
    if all(w.done for w in W):
      break
    walk = {a: (estimate_move_walkable(prev, torch.full((len(scs),), a, device=dev)) != 0).any(1).tolist() for a in MOVE_ACTS}
    acts = [w.action({a: walk[a][i] for a in MOVE_ACTS}) for i, w in enumerate(W)]
    at = torch.tensor(acts, device=dev)
    rf, _ = real.step(None, at)
    mf, state = model.step(state, at)
    deltas = estimate_move_robust(prev, rf, at).tolist()
    r_img, m_img = to_uint8(rf), to_uint8(mf)
    v = clf.classify_frame(m_img)[0]
    ch = changed_tiles(prev_v, v)
    prev_v = v
    for i, (w, d) in enumerate(zip(W, deltas)):
      if w.done:
        continue
      extra[i]['jump_max'] = max(extra[i]['jump_max'], float(ch[i]))
      extra[i]['jump_15'] += int(ch[i] > 0.15)
      w.update(d, r_img[i], clf)
      if w.done and w.result['returned']:
        after = int(w.s['after'])
        tt = world_to_tile(w.pos, w.tile)
        extra[i]['same_keep'] = float(int(clf.classify_patches(tile_patch(m_img[i], tt))[0]) == after)
        if has_pos:
          p = (state['pos'][i] - pos0[i]).tolist()
          extra[i]['pos_err'] = abs(p[0] - w.pos[0]) + abs(p[1] - w.pos[1])
          own = world_to_tile(p, w.tile)
          extra[i]['own_seen'] = float(own is not None)
          if own is not None:
            extra[i]['own_keep'] = float(int(clf.classify_patches(tile_patch(m_img[i], own))[0]) == after)
    prev = rf
  for w in W:
    if not w.done:
      w._finish(False)
  return scs, [dict(w.result, **e) for w, e in zip(W, extra)]


def main():
  p = argparse.ArgumentParser()
  p.add_argument('--model', required=True)
  p.add_argument('--retrieval', default=None, help='memory 검색 규칙 덮어쓰기 (예: tile)')
  p.add_argument('--pos_rule', default='robust', choices=['robust', 'walkable', 'shift'], help='memory 위치 추정 규칙 (기본 robust)')
  p.add_argument('--scenarios', default='data/scenarios')
  p.add_argument('--kinds', default='place_stone,place_table')
  p.add_argument('--context', type=int, default=16)
  p.add_argument('--batch', type=int, default=120)
  p.add_argument('--per_cell', type=int, default=None, help='N마다 앞에서 이만큼만 (검증용)')
  p.add_argument('--results', default='outputs/results_real_return.csv')
  args = p.parse_args()
  dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
  clf = TileClassifier(CrafterEnv(seed=0))
  model, name, *_ = load_model(args.model, dev)
  if hasattr(model, 'pos_rule'):
    model.pos_rule = args.pos_rule
    if args.pos_rule != 'robust':
      name += f'+pos_{args.pos_rule}'
    if args.retrieval:
      model.retrieval = args.retrieval
      name += f'+ret_{args.retrieval}'
  if args.context != 16:  # 4-C: 이미지 한 장 시작
    name += f'+ctx{args.context}'
  byN = collections.defaultdict(list)
  for s in load_scenarios(args.scenarios):
    if str(s['kind']) in args.kinds.split(',') and (not args.per_cell or len(byN[int(s['N'])]) < args.per_cell):
      byN[int(s['N'])].append(s)
  new = not pathlib.Path(args.results).exists()
  f = open(args.results, 'a', newline='')
  cols = ['model', 'kind', 'N', 'scenario', 'returned', 'keep', 'revert', 'n_actual', 'steps', 'detour',
          'same_keep', 'pos_err', 'own_seen', 'own_keep', 'jump_max', 'jump_15']
  w = csv.DictWriter(f, cols)
  if new:
    w.writeheader()
  print(f'{name}: N  n  돌아옴  실제keep  같은칸keep  위치틀림  모델좌표 시야안  그중keep  튐>15%시나리오')
  for N in sorted(byN):
    rows = []
    for i in range(0, len(byN[N]), args.batch):
      ch, res = run_group(model, byN[N][i:i + args.batch], args.context, dev, clf)
      for s, r in zip(ch, res):
        rows.append(r)
        w.writerow(dict(model=name, kind=str(s['kind']), N=N, scenario=s['name'], **r))
    f.flush()
    back = [r for r in rows if r['returned']]
    mean = lambda k: float(np.nanmean([r[k] for r in back])) if back else float('nan')  # noqa: E731
    print(f'  {N:2d} {len(rows):3d}  {len(back) / max(1, len(rows)):.2f}  {mean("keep"):.2f}  {mean("same_keep"):.2f}  '
          f'{np.mean([r["pos_err"] > 0 for r in back]) if back else float("nan"):.2f}  {mean("own_seen"):.2f}  {mean("own_keep"):.2f}  '
          f'{np.mean([r["jump_15"] > 0 for r in rows]) if rows else float("nan"):.3f}', flush=True)
  f.close()


if __name__ == '__main__':
  main()
