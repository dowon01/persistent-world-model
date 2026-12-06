"""4-C 데모: 이미지 한 장 → 그 안에서 플레이. 실제 Crafter (편집된 월드) | 라벨 없이 학습한 모델 + memory | memory 없음.

시작: 실제 Crafter 월드를 편집 (src/scenarios.py apply_edit: uniform = 시야 전체 모래, ring = table 고리)하고 렌더링한 이미지 한 장.
모델은 이 한 장만 받는다 (context 빈자리는 같은 이미지 반복). 행동은 latent (대응표 act2lat, 4-B).
단, 평가 대응표는 행동마다 '가장 흔한 latent'라 place_table → noop latent (설치 시도 대부분이 실패하므로).
데모의 설치 키는 LAM이 성공한 table 설치에 붙인 latent 중 가장 흔한 것으로 바꾼다 (place_key_latent).
Genie 사용자가 latent마다 무슨 일이 일어나는지 보고 키에 묶는 것과 같은 단계이며, 라벨은 이 표 하나에만 쓴다.
memory 없음 비교: lat_k4의 LAM (lam_8)은 성공 설치를 noop에 합쳐 설치 latent가 없어서, 실제 행동으로 학습한 token_k4를 쓴다.
키 시퀀스: 오른쪽 1 → table 설치 (오른쪽 칸) → 왼쪽 8 → 위 5 → 오른쪽 9 → 아래 2 (다른 길로 돌아와 table을 위에서 다시 봄).
모델 결과로 seed를 고르지 않는다: 실제 Crafter에서 경로가 막히지 않고 table이 놓인 처음 seed를 쓴다.
python scripts/make_p4c_demo_gif.py --edit uniform --out outputs/play/p4c_uniform.gif
"""
import argparse
import pathlib
import sys

import imageio
import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import scripts.make_demo_gif as G  # noqa: E402
from src.dataset import FrameDataset  # noqa: E402
from src.env import A, CrafterEnv, world_to_tile, tile_patch  # noqa: E402
from src.eval_revisit import load_model  # noqa: E402
from src.rollout import to_uint8  # noqa: E402
from src.scenarios import apply_edit  # noqa: E402
from src.tiles import TileClassifier  # noqa: E402
from src.train_lam import list_episodes, split_episodes  # noqa: E402

ROUTE = ['move_right', 'place_table'] + ['move_left'] * 8 + ['move_up'] * 5 + ['move_right'] * 9 + ['move_down'] * 2 + ['noop'] * 2


def place_key_latent(ckpt):
  """체크포인트의 LAM에서 성공한 table 설치 (wood가 줄어든 학습 전이)에 붙은 latent 중 가장 흔한 것."""
  cfg = torch.load(ckpt, map_location='cpu', weights_only=False)['cfg']
  d = pathlib.Path(cfg['model']['latent']['dir'])
  lz = np.load(d / 'latents.npz')
  tr, _ = split_episodes(list_episodes(cfg['data_dir']))
  cnt = np.zeros(64, np.int64)
  for f in tr:
    z = np.load(f)
    t = np.nonzero(z['action'] == A['place_table'])[0]
    t = t[z['inventory'][t + 1, 5].astype(int) < z['inventory'][t, 5]]   # 5 = wood
    np.add.at(cnt, lz[pathlib.Path(f).stem][t], 1)
  print(f'{d}: 성공한 table 설치의 latent 분포', {i: int(c) for i, c in enumerate(cnt) if c})
  return int(cnt.argmax())


def main():
  p = argparse.ArgumentParser()
  p.add_argument('--mem', default='outputs/lat16_mem_k4/last.pt')
  p.add_argument('--nomem', default='outputs/token_k4/last.pt')
  p.add_argument('--edit', default='uniform', choices=['uniform', 'ring', 'lava', 'rare', 'letter'])
  p.add_argument('--out', default=None)
  p.add_argument('--seeds', type=int, default=200)
  args = p.parse_args()
  out = pathlib.Path(args.out or f'outputs/play/p4c_{args.edit}.gif')
  dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
  clf = TileClassifier(CrafterEnv(seed=0))
  table = {n: i for i, n in CrafterEnv(seed=0).material_names().items()}['table']
  models = [load_model(args.mem, dev)[0], load_model(args.nomem, dev)[0]]
  m = models[0]
  m.act2lat = m.act2lat.clone()
  m.act2lat[A['place_table']] = place_key_latent(args.mem)
  G.LABELS = ['Real Crafter (edited)', 'Latent actions + memory', 'Real actions, no memory']
  for seed in range(4_000_000, 4_000_000 + args.seeds):
    env = CrafterEnv(seed=seed, length=10000)
    env.reset()
    env.set_inventory(wood=9, stone=9)
    rng = np.random.default_rng(seed)
    start = env.player_pos.copy()
    tile = start + np.array([2, 0])                        # 오른쪽으로 한 칸 간 뒤 바라보는 칸
    try:
      apply_edit(env, args.edit, tile, rng)
    except Exception:  # noqa: BLE001  편집할 자리가 없음
      continue
    if env._world[tuple(start + np.array([1, 0]))][0] not in ('grass', 'sand', 'path') or env._world[tuple(tile)][0] not in ('grass', 'sand', 'path'):
      continue
    real = env.render()
    states = [m.init_context(FrameDataset.to_float(torch.from_numpy(real[None, None]).to(dev))) for m in models]
    frames, preds = [G.frame_with_labels([real, real, real])], [real, real]
    for a in ROUTE:
      act = torch.tensor([A[a]], device=dev)
      for i, m in enumerate(models):
        f, states[i] = m.step(states[i], act)
        preds[i] = to_uint8(f[0])
      real = env.step(A[a])[0]
      frames.append(G.frame_with_labels([real] + preds))
    if env._world[tuple(tile)][0] != 'table' or not np.array_equal(env.player_pos, start + np.array([2, -3])):
      continue                                                # 실제에서 설치 실패 또는 경로 막힘
    tt = world_to_tile(env.player_pos, tile)
    drawn = [int(clf.classify_patches(tile_patch(img, tt))[0]) == table for img in [real] + preds]
    print(f'seed {seed}: 마지막 프레임 table ' + ', '.join(f'{n} {d}' for n, d in zip(G.LABELS, drawn)))
    out.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(out, [frames[0]] * 6 + frames + [frames[-1]] * 6, duration=0.25, loop=0)
    imageio.imwrite(out.with_suffix('.png'), frames[-1])
    imageio.imwrite(out.with_name(out.stem + '_start.png'), frames[0])
    print('saved', out)
    return
  print('조건에 맞는 seed를 찾지 못함')


if __name__ == '__main__':
  main()
