"""다른 길로 돌아오는 플레이 GIF: 실제 Crafter | 기존 검색 | 칸별 최신 합성 | diffusion + 칸별 최신 합성.

돌을 놓고 → 왼쪽으로 멀리 갔다가 → 위로 돌아서 → 돌을 위에서 다시 보는 키 시퀀스.
모델 결과로 seed를 고르지 않는다: 실제 Crafter에서 경로가 막히지 않은 처음 seed를 쓴다.
python scripts/make_free_route_gif.py --out outputs/play/p2_free_route.gif
"""
import argparse
import pathlib
import sys

import imageio
import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import scripts.make_demo_gif as G  # noqa: E402
from src.env import CrafterEnv, world_to_tile, tile_patch  # noqa: E402
from src.tiles import TileClassifier  # noqa: E402
from src.web_demo import Demo  # noqa: E402

LEAVE = 'd1' + 'a' * 8
ROUND = 'w' * 5 + 'd' * 9
BACK = 'ss'
KEYS = LEAVE + ROUND + BACK + 'nn'
RULES = ['recent', 'tile', 'tile']
G.LABELS = ['Real Crafter', 'Deterministic (old retrieval)', 'Deterministic (per-tile)', 'Diffusion (per-tile)']


def main():
  p = argparse.ArgumentParser()
  p.add_argument('--det', default='outputs/memory_aligned_v3/last.pt')
  p.add_argument('--diff', default='outputs/diffusion_memory_v3/last.pt')
  p.add_argument('--out', default='outputs/play/p2_free_route.gif')
  p.add_argument('--seeds', type=int, default=200)
  args = p.parse_args()
  dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
  clf = TileClassifier(CrafterEnv(seed=0))
  stone = {n: i for i, n in CrafterEnv(seed=0).material_names().items()}['stone']
  demo = None
  for seed in range(3_000_000, 3_000_000 + args.seeds):
    if demo is None:
      demo = Demo([args.det, args.det, args.diff], seed, 16, dev)
      for (m, _), rule in zip(demo.models, RULES):
        m.retrieval = rule
    demo.seed = seed
    demo.reset()
    frames = [G.frame_with_labels([demo.real] + demo.preds)]
    start = tile = None
    for i, k in enumerate(KEYS):
      demo.key(k)
      if i == 1:
        start = demo.env.player_pos.copy()
        tile = start + np.array([1, 0])
      frames.append(G.frame_with_labels([demo.real] + demo.preds))
    want = start + np.array([1, -3])   # 위로 5칸 → 오른쪽 9칸(시작 x+1) → 아래로 2칸
    if not np.array_equal(demo.env.player_pos, want):
      continue
    tt = world_to_tile(demo.env.player_pos, tile)
    mats = [int(clf.classify_patches(tile_patch(img, tt))[0]) == stone for img in [demo.real] + demo.preds]
    if not mats[0]:
      continue
    print(f'seed {seed}: 돌을 그림 ' + ', '.join(f'{n} {m}' for n, m in zip(G.LABELS, mats)))
    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(args.out, frames + [frames[-1]] * 6, duration=0.25, loop=0)
    imageio.imwrite(pathlib.Path(args.out).with_suffix('.png'), frames[-1])
    print('saved', args.out)
    return
  print('경로가 막히지 않은 seed를 찾지 못함')


if __name__ == '__main__':
  main()
