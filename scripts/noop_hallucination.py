"""4-B 진단: 정지 행동(noop)을 한 스텝 줬을 때 플레이어 옆 칸에 없던 table/furnace/stone/plant가 생기는 비율.
LAM latent 7 = noop·do·place·make (실패한 시도가 대부분이나 성공한 설치도 섞임) → latent 모델이 noop에서 설치를 상상하는가.
시작 상태: 설치 시나리오의 변화 직후 실제 context (재료를 가진 상태). 비교: 실제 행동 모델의 noop.
python scripts/noop_hallucination.py --models outputs/token_mem_k4/last.pt outputs/lat_mem_k4/last.pt
"""
import argparse
import collections
import pathlib
import sys

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src.dataset import FrameDataset  # noqa: E402
from src.env import ACTIONS, MOVES, VIEW_OFFSET, CrafterEnv, tile_patch  # noqa: E402
from src.eval_revisit import load_model, load_scenarios  # noqa: E402
from src.rollout import to_uint8  # noqa: E402
from src.tiles import TileClassifier  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument('--models', nargs='+', required=True)
p.add_argument('--actions', default='noop,do')
p.add_argument('--repeat', type=int, default=4, help='같은 행동을 몇 스텝 연속으로 줄지')
args = p.parse_args()
dev = torch.device('cuda')
env = CrafterEnv(seed=0)
clf, names = TileClassifier(env), env.material_names()
scs = [s for s in load_scenarios('data/scenarios') if str(s['kind']).startswith('place')]
NEW = ('table', 'furnace', 'stone', 'plant')
nb = [VIEW_OFFSET + np.array(d) for d in MOVES.values()]


def around(fr):  # [B, H, W, 3] → 옆 4칸 재질 이름 [B, 4]
  return [[names[int(clf.classify_patches(tile_patch(f, t)[None])[0][0])] for t in nb] for f in fr]


for m in args.models:
  model, name, *_ = load_model(m, dev)
  K = model.net.context
  for an in args.actions.split(','):
    cnt = collections.Counter()
    n = 0
    for i in range(0, len(scs), 120):
      ch = scs[i:i + 120]
      ctx = np.stack([s['frames'][s['change_idx'] - K + 1:s['change_idx'] + 1] for s in ch])
      state = model.init_context(FrameDataset.to_float(torch.from_numpy(ctx).to(dev)))
      before = around(ctx[:, -1])
      act = torch.full((len(ch),), ACTIONS.index(an), device=dev)
      appeared = [set() for _ in ch]
      for _ in range(args.repeat):
        fr, state = model.step(state, act)
        for j, row in enumerate(around(to_uint8(fr))):
          appeared[j] |= {x for x, b in zip(row, before[j]) if x in NEW and x != b}
      for a in appeared:
        cnt.update(a)
        cnt['any'] += bool(a)
      n += len(ch)
    print(f'{name:14s} {an:5s} ×{args.repeat}: 옆 칸에 새로 생김 (시나리오 비율, n={n}) ' +
          '  '.join(f'{k} {cnt[k] / n:.3f}' for k in ('any',) + NEW))
