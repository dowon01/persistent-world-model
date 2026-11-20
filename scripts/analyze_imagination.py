"""Phase 2 분석: 모델은 처음 보는 칸을 어떻게 상상하는가.

재방문 시나리오(변화 직후부터 rollout)에서, 실제 프레임 기준으로 '그때 처음 시야에 들어온 칸'을 모은다
(평가에 넘긴 실제 16프레임과 그 이후 지나온 시야 어디에도 없던 칸). 위치는 실제 위치로 대응시킨다.
  dist      : 모델이 그린 재질 분포 vs 실제 재질 분포 (풀·모래·나무·물·돌 …)
  acc       : 처음 보는 칸을 실제 재질로 맞힌 비율 (정보가 없으므로 높을 수 없다. 분포가 비슷한지가 중요)
  obstacle  : 플레이어가 나중에 실제로 지나가는 칸(=실제로는 걸을 수 있는 칸)인데, 처음 보일 때 장애물로 그린 비율
              (Phase 1에서 긴 N의 위치 오류 원인)
  blur      : 틀린 칸 중 템플릿 거리가 큰(흐린) 비율. 작으면 '확신 있는 오답'
  vary      : (--resample) 같은 입력, 다른 샘플링 seed로 다시 생성했을 때 처음 보는 칸 재질이 달라지는 비율
python scripts/analyze_imagination.py --models outputs/memory_aligned_v3/last.pt outputs/diffusion_memory_v3/last.pt --resample
"""
import argparse
import collections
import pathlib
import sys

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src.env import VIEW, CrafterEnv  # noqa: E402
from src.eval_revisit import load_model, load_scenarios, run_batch  # noqa: E402
from src.tiles import TileClassifier  # noqa: E402

WALKABLE = {'grass', 'sand', 'path'}
BLUR_DIST = 200.0   # 템플릿 거리 (픽셀당 MSE, 0~255 스케일). 실제 텍스처 0, 두 재질 반반 섞으면 약 1,500


def first_seen(s, K=16):
  """[(프레임 idx, 시야 타일 (ty, tx), 월드 좌표)] — 그 프레임에서 처음 보인 칸."""
  pos = s['player_pos'].astype(int)
  start = int(s['start_idx'])
  hx, hy = VIEW[0] // 2, VIEW[1] // 2
  seen = set()
  for i in range(start - K + 1, start + 1):
    seen |= {(pos[i][0] + dx, pos[i][1] + dy) for dx in range(-hx, hx + 1) for dy in range(-hy, hy + 1)}
  out = []
  for i in range(start + 1, int(s['final_idx']) + 1):
    for ty in range(VIEW[1]):
      for tx in range(VIEW[0]):
        w = (pos[i][0] + tx - hx, pos[i][1] + ty - hy)
        if w not in seen:
          out.append((i, ty, tx, w))
    seen |= {(pos[i][0] + dx, pos[i][1] + dy) for dx in range(-hx, hx + 1) for dy in range(-hy, hy + 1)}
  return out


def main():
  p = argparse.ArgumentParser()
  p.add_argument('--models', nargs='+', required=True)
  p.add_argument('--kinds', default='place_stone,place_table,control')
  p.add_argument('--resample', action='store_true', help='diffusion 모델은 seed를 바꿔 한 번 더 생성해 변동성 측정')
  p.add_argument('--steps', type=int, default=None, help='diffusion 생성 스텝 수 덮어쓰기')
  args = p.parse_args()
  dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
  env0 = CrafterEnv(seed=0)
  clf = TileClassifier(env0)
  names = env0.material_names()
  scs = [s for s in load_scenarios('data/scenarios') if str(s['kind']) in args.kinds.split(',')]
  for s in scs:
    s['start_idx'] = int(s['change_idx'])
  fs = [first_seen(s) for s in scs]
  for spec in args.models:
    model, name, *_ = load_model(spec, dev)
    den = getattr(model, 'net', None)
    if args.steps:
      den.steps = args.steps
    runs = [None]
    if args.resample and hasattr(den, 'generator'):
      runs.append(1)
    mats = []
    for seed in runs:
      if seed is not None:
        den.generator = torch.Generator(device=dev).manual_seed(seed)
      got = []
      for i in range(0, len(scs), 100):
        ch = scs[i:i + 100]
        for s, pred, items in zip(ch, run_batch(model, ch, 16, dev), fs[i:i + 100]):
          c0 = int(s['start_idx'])
          pv, pd = clf.classify_frame(pred)            # [T, Vy, Vx]
          rv, rd = clf.classify_frame(s['frames'])
          path = {tuple(q) for q in s['player_pos'].astype(int)}
          for idx, ty, tx, w in items:
            if rd[idx, ty, tx] > 1:                     # 실제 칸에 소·좀비 등 object → 제외
              continue
            got.append((int(pv[idx - c0 - 1, ty, tx]), int(rv[idx, ty, tx]), float(pd[idx - c0 - 1, ty, tx]), w in path))
      mats.append(np.array(got))
    g = mats[0]
    pred_m, real_m, dist, on_path = g[:, 0].astype(int), g[:, 1].astype(int), g[:, 2], g[:, 3].astype(bool)
    wrong = pred_m != real_m
    walk = np.array([names[m] in WALKABLE for m in pred_m])
    print(f'\n{name}  (처음 보는 칸 {len(g)}개)')
    pc, rc = collections.Counter(names[m] for m in pred_m), collections.Counter(names[m] for m in real_m)
    keys = sorted(set(pc) | set(rc), key=lambda k: -rc.get(k, 0))
    print('  재질 분포 (모델 / 실제):', '  '.join(f'{k} {pc.get(k, 0) / len(g):.2f}/{rc.get(k, 0) / len(g):.2f}' for k in keys))
    print(f'  실제 재질을 맞힘 {1 - wrong.mean():.2f}')
    print(f'  나중에 지나갈 길인데 장애물로 그림 {(~walk[on_path]).mean():.3f} (n={on_path.sum()})')
    print(f'  틀린 칸 중 흐림(템플릿 거리>{BLUR_DIST:.0f}) {(dist[wrong] > BLUR_DIST).mean():.3f}, 거리 중앙값 {np.median(dist[wrong]):.1f}')
    if len(mats) > 1:
      print(f'  seed를 바꾸면 처음 보는 칸 재질이 달라지는 비율 {(mats[0][:, 0] != mats[1][:, 0]).mean():.3f}')


if __name__ == '__main__':
  main()
