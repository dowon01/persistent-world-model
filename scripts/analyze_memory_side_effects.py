"""칸별 memory의 부작용 점검 (재학습 없음).

다시 바꾸기 (--check rechange): 돌을 놓은 시나리오에서 떠났다 돌아와 돌을 캐고, 다시 떠났다 돌아온다.
  실제 Crafter에서 경로와 채집이 성공한 시나리오만 쓴다. 칸은 모델 자기 좌표로 찾는다.
  stone_1: 첫 복귀에 돌을 그림 / path_do: 캔 직후 길을 그림 / path_2: 둘째 복귀에 길을 그림 / stone_2: 둘째 복귀에 돌을 되살림

물체 잔상 (--check ghost): 재생 평가의 대조군에서, 실제로는 물체가 없는 칸을 템플릿과 멀게(물체 또는 흐린 칸) 그린 비율.
  실제 물체 칸을 물체로 그린 비율도 함께 낸다. 칸별 입력이 옛 소·좀비를 되살리면 false가 기존 규칙보다 커진다.
python scripts/analyze_memory_side_effects.py --check rechange --model outputs/memory_aligned_v3/last.pt --retrieval tile
"""
import argparse
import pathlib
import sys

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src.dataset import FrameDataset  # noqa: E402
from src.env import A, CrafterEnv, MOVES, VIEW, tile_patch, world_to_tile  # noqa: E402
from src.eval_closed_loop import RealEnvModel  # noqa: E402
from src.eval_revisit import load_model, load_scenarios, run_batch  # noqa: E402
from src.rollout import to_uint8  # noqa: E402
from src.tiles import TileClassifier  # noqa: E402

K = 16
DWELL = 8
OBJECT_DIST = 200.0  # 템플릿 거리 (픽셀당 MSE). 재질 텍스처면 0 근처
TO_ACT = {d: a for a, d in MOVES.items()}


def plan(s):
  """변화 직후부터의 행동 열과 측정 시점. 칸의 반대쪽으로 시야 밖까지 나갔다가 같은 줄로 돌아와 칸을 바라본다."""
  c = int(s['change_idx'])
  d = tuple(int(v) for v in (s['tile'] - s['player_pos'][c]))
  assert abs(d[0]) + abs(d[1]) == 1, d
  L = VIEW[0] // 2 + 1  # 가로·세로 모두 시야 밖으로 나가는 길이 (배치가 같은 시점에 측정되도록 통일)
  away, toward = TO_ACT[(-d[0], -d[1])], TO_ACT[d]
  trip = [away] * L + [A['noop']] * DWELL + [toward] * L
  acts = trip + [A['do'], A['noop']] + trip
  t1, t2, t3 = len(trip), len(trip) + 2, len(acts)
  return acts, t1, t2, t3


@torch.no_grad()
def rechange(model, name, scs, dev, clf, batch):
  ids = {n: i for i, n in CrafterEnv(seed=0).material_names().items()}
  stat = []
  for i in range(0, len(scs), batch):
    real = RealEnvModel(scs[i:i + batch], dev)
    ch = real.scs
    if not ch:
      continue
    plans = [plan(s) for s in ch]
    acts = np.array([p[0] for p in plans])
    t1, t2, t3 = plans[0][1:]
    ctx = np.stack([s['frames'][int(s['change_idx']) - K + 1:int(s['change_idx']) + 1] for s in ch])
    state = model.init_context(FrameDataset.to_float(torch.from_numpy(ctx).to(dev)))
    pos0 = state['pos'].clone()
    tiles = [tuple(int(v) for v in (s['tile'] - s['player_pos'][int(s['change_idx'])])) for s in ch]
    start = [e.player_pos.copy() for e in real.envs]
    ok = [True] * len(ch)
    got = [{} for _ in ch]
    for t in range(acts.shape[1]):
      at = torch.from_numpy(acts[:, t]).to(dev)
      rf, _ = real.step(None, at)
      mf, state = model.step(state, at)
      if t + 1 in (t1, t2, t3):
        r_img, m_img = to_uint8(rf), to_uint8(mf)
        want = {t1: 'stone', t2: 'path', t3: 'path'}[t + 1]
        for b in range(len(ch)):
          rt = world_to_tile(real.envs[b].player_pos - start[b], tiles[b])
          if rt is None or int(clf.classify_patches(tile_patch(r_img[b], rt))[0]) != ids[want]:
            ok[b] = False
            continue
          p = (state['pos'][b] - pos0[b]).tolist()
          own = world_to_tile(p, tiles[b])
          got[b][t + 1] = None if own is None else int(clf.classify_patches(tile_patch(m_img[b], own))[0])
    stat += [(g[t1], g[t2], g[t3]) for g, o in zip(got, ok) if o]
  a = np.array([[-1 if v is None else v for v in r] for r in stat])
  s_, p_ = ids['stone'], ids['path']
  print(f'{name} 다시 바꾸기 (실제 성공 n={len(a)}): stone_1 {(a[:, 0] == s_).mean():.2f}  path_do {(a[:, 1] == p_).mean():.2f}  '
        f'path_2 {(a[:, 2] == p_).mean():.2f}  stone_2 {(a[:, 2] == s_).mean():.2f}  시야밖 {(a[:, 2] == -1).mean():.2f}')
  g = a[(a[:, 0] == s_) & (a[:, 1] == p_)]
  print(f'  처음 두 단계 성공 n={len(g)}: path_2 {(g[:, 2] == p_).mean():.2f}  stone_2 {(g[:, 2] == s_).mean():.2f}', flush=True)


@torch.no_grad()
def ghost(model, name, scs, dev, clf, batch):
  false_n = false_d = det_n = det_d = 0
  for s in scs:
    s['start_idx'] = int(s['change_idx'])
  for i in range(0, len(scs), batch):
    ch = scs[i:i + batch]
    for s, pred in zip(ch, run_batch(model, ch, K, dev)):
      c = int(s['start_idx'])
      _, pd = clf.classify_frame(pred)
      _, rd = clf.classify_frame(s['frames'][c + 1:c + 1 + len(pred)])
      pd, rd = pd.copy(), rd.copy()
      pd[:, VIEW[1] // 2, VIEW[0] // 2] = 0   # 플레이어 칸 제외
      rd[:, VIEW[1] // 2, VIEW[0] // 2] = 0
      obj = rd > 1
      m = pd > OBJECT_DIST
      false_n += int((m & ~obj).sum())
      false_d += int((~obj).sum())
      det_n += int((m & obj).sum())
      det_d += int(obj.sum())
  print(f'{name} 물체 잔상: 없는 칸을 물체로 그림 {false_n / false_d:.4f} (칸 {false_d})  실제 물체 칸을 물체로 그림 {det_n / max(1, det_d):.3f} (칸 {det_d})', flush=True)


def main():
  p = argparse.ArgumentParser()
  p.add_argument('--check', required=True, choices=['rechange', 'ghost'])
  p.add_argument('--model', required=True)
  p.add_argument('--retrieval', default=None)
  p.add_argument('--batch', type=int, default=100)
  p.add_argument('--limit', type=int, default=None)
  args = p.parse_args()
  dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
  clf = TileClassifier(CrafterEnv(seed=0))
  model, name, *_ = load_model(args.model, dev)
  if hasattr(model, 'pos_rule'):
    if args.check == 'rechange':
      model.pos_rule = 'robust'
    if args.retrieval:
      model.retrieval = args.retrieval
      name += f'+ret_{args.retrieval}'
  kind = 'place_stone' if args.check == 'rechange' else 'control'
  scs = [s for s in load_scenarios('data/scenarios') if str(s['kind']) == kind][:args.limit]
  if args.check == 'rechange':
    rechange(model, name, scs, dev, clf, args.batch)
  else:
    ghost(model, name, scs, dev, clf, args.batch)


if __name__ == '__main__':
  main()
