"""RSSM 진단: 기억을 재기 전에 '그릴 수 있는가'를 먼저 본다. 재방문 시나리오(data/scenarios)를 그대로 쓴다.

시나리오 하나마다 변화 K−1프레임 전부터 다시 보이는 프레임(back)까지 실제 프레임을 전부 posterior로 관측하고,
각 시점에서 두 가지 그림을 만들어 바뀐 칸의 재질을 템플릿으로 판정한다.
  recon  = decode(h_t, z_t posterior)       실제 프레임을 본 상태의 복원 → 디코더가 그 물체를 그릴 수 있는가
  prior1 = decode(imagine(h_t, z_t, a_t))   다음 프레임을 관측 없이 1스텝 상상 → 상상 단계가 그 물체를 그리는가
측정 시점:
  change    변화가 반영된 프레임. prior1은 직전 상태 + 설치/채집 행동으로 변화 자체를 상상
  change+1  변화 직후 한 걸음 (칸은 아직 시야 안). 방금 본 변화를 다음 프레임에도 유지하는가
  back      화면 밖에 N프레임 있다가 다시 들어오는 프레임. prior1은 직전까지 실제를 보며 걸어온 상태
            → 네 번째 평가(관측을 받으며 걷다가 다시 보일 칸 예측)와 같은 측정
정답: change 이후 = after 재질 (control은 원래 재질). real 열은 실제 프레임 판정 (분류기 확인용, 1.00이어야 함).
"""
import argparse
import pathlib
import sys

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src.dataset import FrameDataset  # noqa: E402
from src.env import CrafterEnv, tile_patch, world_to_tile  # noqa: E402
from src.eval_revisit import load_model, load_scenarios  # noqa: E402
from src.rollout import to_uint8  # noqa: E402
from src.tiles import TileClassifier  # noqa: E402


@torch.no_grad()
def run(net, s, K, dev):
  c, b = int(s['change_idx']), int(s['first_back_idx'])
  lo = max(0, c - K + 1)
  frames = FrameDataset.to_float(torch.from_numpy(s['frames'][lo:b + 1]).to(dev))[None]
  acts = torch.from_numpy(s['actions'].astype(np.int64)).to(dev)
  prev = torch.full((1, frames.shape[1]), -1, dtype=torch.long, device=dev)
  prev[0, 1:] = acts[lo:b]                                  # action[t]: frame t → t+1
  with torch.autocast('cuda', torch.bfloat16, enabled=dev.type == 'cuda'):
    hs, zs, _, _ = net.observe(frames, prev)
    recon = net.decode(hs[0], zs[0]).float()                # 시점 lo..b
    h1, z1 = net.imagine(hs[0, :-1], zs[0, :-1], acts[lo:b])  # 시점 lo+1..b 의 1스텝 상상
    prior = net.decode(h1, z1).float()
  recon, prior = to_uint8(recon), to_uint8(prior)
  return {'recon': lambda i: recon[i - lo], 'prior1': lambda i: prior[i - lo - 1],
          'real': lambda i: s['frames'][i]}


def main():
  p = argparse.ArgumentParser()
  p.add_argument('--model', default='outputs/rssm_v2/last.pt')
  p.add_argument('--scenarios', default='data/scenarios')
  p.add_argument('--context', type=int, default=16)
  p.add_argument('--out', default='outputs/diagnose_rssm.csv')
  args = p.parse_args()
  dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
  torch.manual_seed(0)
  model, name, cfg_name, _ = load_model(args.model, dev)
  net = model.net
  clf = TileClassifier(CrafterEnv(seed=0))
  rows = []
  for s in load_scenarios(args.scenarios):
    get = run(net, s, args.context, dev)
    c, b = int(s['change_idx']), int(s['first_back_idx'])
    for point, i in [('change', c), ('change+1', c + 1), ('back', b)]:
      tt = world_to_tile(s['player_pos'][i], s['tile'])
      if tt is None:
        continue
      for src in ['real', 'recon', 'prior1']:
        pm = int(clf.classify_patches(tile_patch(get[src](i), tt))[0])
        rows.append((str(s['kind']), int(s['N']), point, src, float(pm == int(s['after'])),
                     float(pm == int(s['before']))))
  import csv
  with open(args.out, 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['model', 'kind', 'N', 'point', 'src', 'keep', 'revert'])
    w.writerows((cfg_name, *r) for r in rows)
  print(cfg_name, len(load_scenarios.cache) if hasattr(load_scenarios, 'cache') else '', flush=True)
  srcs = ['real', 'recon', 'prior1']

  def table(sel, key, metric):
    groups = sorted({key(r) for r in rows if sel(r)})
    print(f'{"":22s}' + ''.join(f'{s:>8s}' for s in srcs))
    for g in groups:
      vals = [np.mean([r[metric] for r in rows if sel(r) and key(r) == g and r[3] == s] or [np.nan]) for s in srcs]
      print(f'{str(g):22s}' + ''.join(f'{v:8.3f}' for v in vals))

  for name_, m in [('keep', 4), ('revert', 5)]:
    print(f'\n[{name_}] kind, point')
    table(lambda r: True, lambda r: (r[0], r[2]), m)
  print('\n[back keep] N (control 제외)')
  table(lambda r: r[2] == 'back' and r[0] != 'control', lambda r: r[1], 4)

if __name__ == '__main__':
  main()
