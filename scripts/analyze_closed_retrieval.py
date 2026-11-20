"""폐루프에서 memory 유지율이 재생 평가보다 낮은 이유 분석.
다시 보인 순간 memory가 검색한 프레임이 변화 전인지, 그 위치를 변화 후 지나간 적이 있는지로 나눠 keep을 잰다.
python scripts/analyze_closed_retrieval.py outputs/memory_aligned_v3/last.pt outputs/diffusion_memory_v3/last.pt
"""
import collections
import pathlib
import sys

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import src.eval_closed_loop as C  # noqa: E402
from src.env import CrafterEnv  # noqa: E402
from src.eval_revisit import load_model, load_scenarios  # noqa: E402
from src.models import memory as M  # noqa: E402
from src.tiles import TileClassifier  # noqa: E402

K = 16
dev = torch.device('cuda')
clf = TileClassifier(CrafterEnv(seed=0))
orig = M.FrameMemory._read_recent
last = {}


def spy(self, query, current):
  # 원래 규칙과 같은 계산으로 검색 인덱스만 기록
  n = len(self.frames) - self.exclude_last
  if n > 0:
    frames0 = self.frames
    idxmark = [torch.full_like(f, float(i)) for i, f in enumerate(frames0)]
    self.frames = idxmark
    ex = orig(self, query, current)
    self.frames = frames0
    last['idx'] = ex[:, 0].masked_fill(ex[:, 3] == 0, -1).flatten(1).max(1).values.round().long().tolist()
  else:
    last['idx'] = [-1] * query.shape[0]
  return orig(self, query, current)


M.FrameMemory._read_recent = spy
scs = [s for s in load_scenarios('data/scenarios') if str(s['kind']) in ('place_stone', 'place_table')]
for spec in sys.argv[1:]:
  model, name, *_ = load_model(spec, dev)
  model.pos_rule = 'robust'
  stat = collections.defaultdict(list)
  byN = collections.defaultdict(list)
  for s in scs:
    byN[int(s['N'])].append(s)
  for N, group in sorted(byN.items()):
    ctx = np.stack([s['frames'][int(s['change_idx']) - K + 1:int(s['change_idx']) + 1] for s in group])
    ctx = C.FrameDataset.to_float(torch.from_numpy(ctx).to(dev))
    state, prev = model.init_context(ctx), ctx[:, -1]
    W = [C.Walker(s, i) for i, s in enumerate(group)]
    for _ in range(C.LEAVE_LIMIT + N + C.RETURN_LIMIT + 2):
      if all(w.done for w in W):
        break
      walk = {a: (C.estimate_move_walkable(prev, torch.full((len(group),), a, device=dev)) != 0).any(1).tolist() for a in C.MOVE_ACTS}
      acts = [w.action({a: walk[a][i] for a in C.MOVE_ACTS}) for i, w in enumerate(W)]
      at = torch.tensor(acts, device=dev)
      frame, state = model.step(state, at)
      deltas = C.estimate_move_robust(prev, frame, at).tolist()
      imgs = C.to_uint8(frame)
      for i, (w, d, img) in enumerate(zip(W, deltas, imgs)):
        was = w.done
        w.update(d, img, clf)
        if w.done and not was and w.result['returned']:
          stale = last['idx'][i] < K - 1          # context 16장 중 마지막(변화 직후) 이전 = 변화 전 프레임
          onpath = w.visits[w.pos] > 1            # 변화 후 이 위치를 지나간 적이 있는가 (update에서 1 더해짐)
          stat['stale' if stale else 'fresh', N].append(w.result['keep'])
          stat['path' if onpath else 'off', N].append(w.result['keep'])
      prev = frame
  print(name)
  for a, b, la, lb in [('stale', 'fresh', '변화 전 프레임 검색', '변화 후 프레임 검색'), ('off', 'path', '처음 가 본 위치로 복귀', '지나간 위치로 복귀')]:
    A = [v for (k, _), vs in stat.items() if k == a for v in vs]
    B = [v for (k, _), vs in stat.items() if k == b for v in vs]
    print(f'  {la}: 비율 {len(A) / (len(A) + len(B)):.2f}, keep {np.mean(A):.2f} (n={len(A)}) | {lb}: keep {np.mean(B):.2f} (n={len(B)})')
  print('  N별 변화 전 프레임 검색 비율:', ' '.join(
      f'{N}:{len(stat["stale", N]) / max(1, len(stat["stale", N]) + len(stat["fresh", N])):.2f}' for N in sorted(byN)))
