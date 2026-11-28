"""네 번째 평가: 관측을 받으며 걷다가, 바뀐 칸이 다시 보이는 프레임을 1스텝 예측.

재생·폐루프·실제 위치 기준 평가는 변화 직후부터 관측 없이 상상만 이어 간다. 그래서 위치가 어긋나면 기억이 있어도 틀린다.
여기서는 변화 15프레임 전부터 다시 보이기 직전 프레임(back − 1)까지 실제 프레임을 모두 주고, 마지막 행동 하나만 상상하게 한다.
  - 위치 어긋남이 생길 수 없다 (직전까지 실제 화면을 봄). 남는 질문은 '화면 밖에 있던 변화를 상태가 담고 있는가' 하나
  - 프레임 context 모델은 마지막 K장만 본다 (바뀐 칸은 N ≥ K면 context 밖). memory 모델은 받은 프레임을 모두 memory에 쓴다
  - RSSM은 받은 프레임을 모두 posterior로 관측해 상태를 만든다 (observe_step을 반복한 것과 같음)
지표 (back 프레임의 바뀐 칸): keep (변화 후 재질), revert (변화 전 재질로 그림).
python src/eval_observe.py --model outputs/rssm_v3/last.pt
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
from src.eval_revisit import init_state, load_model, load_scenarios  # noqa: E402
from src.rollout import to_uint8  # noqa: E402
from src.tiles import TileClassifier  # noqa: E402


@torch.no_grad()
def predict_back(model, scs, K, dev, imagine=1):
  """같은 관측 길이의 시나리오 묶음 → back 프레임 예측 uint8 [B, H, W, 3].
  imagine = k: 실제 프레임은 back−k까지 관측, 그다음 k스텝(back−k+1 … back)을 상상. k=1이 기본 평가."""
  b = [int(s['first_back_idx']) for s in scs]
  lo = [int(s['change_idx']) - K + 1 for s in scs]
  L = b[0] - imagine - lo[0] + 1  # 관측 프레임 수 (lo .. b−k)
  frames = np.stack([s['frames'][l:e - imagine + 1] for s, l, e in zip(scs, lo, b)])
  frames = FrameDataset.to_float(torch.from_numpy(frames).to(dev))
  if getattr(model, 'use_oracle', False):  # 관측 프레임 lo..b−1 + 예측 프레임 b의 실제 위치
    model.oracle_pos = torch.from_numpy(np.stack([s['player_pos'][l:e + 1] for s, l, e in zip(scs, lo, b)]).astype(np.int64)).to(dev)
  state = init_state(model, frames, scs, [e - imagine for e in b], L, dev)
  for j in range(imagine, 0, -1):  # 행동 action[b−j]: frame b−j → b−j+1
    act = torch.tensor([int(s['actions'][e - j]) for s, e in zip(scs, b)], device=dev)
    frame, state = model.step(state, act)
  return to_uint8(frame)


def main():
  p = argparse.ArgumentParser()
  p.add_argument('--model', required=True, help="'b0' 또는 체크포인트 경로")
  p.add_argument('--scenarios', default='data/scenarios')
  p.add_argument('--kinds', default='place_stone,place_table')
  p.add_argument('--context', type=int, default=16, help='변화 프레임까지 포함해 변화 이전에 주는 프레임 수')
  p.add_argument('--batch', type=int, default=120)
  p.add_argument('--mem_off', action='store_true', help='RSSM+메모리 모델의 메모리를 0으로')
  p.add_argument('--oracle_pos', action='store_true', help='메모리 위치에 실제 위치 (상한선)')
  p.add_argument('--imagine', type=int, default=1, help='마지막 k스텝을 상상 (실제 프레임은 back−k까지). 변화 프레임은 항상 관측. 0 = 변화 프레임 다음부터 전부 상상 (재생 평가와 같음)')
  p.add_argument('--no_write', action='store_true', help='상상한 프레임을 메모리에 쓰지 않음 (RSSM+메모리 진단용)')
  p.add_argument('--results', default='outputs/results_observe.csv')
  args = p.parse_args()
  dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
  torch.manual_seed(0)  # RSSM prior 샘플 재현
  model, name, *_ = load_model(args.model, dev)
  if args.mem_off:
    model.mem_off = True
    name += '+mem_off'
  if args.oracle_pos:
    model.use_oracle = True
    name += '+oracle_pos'
  if args.no_write:
    model.write_imagined = False
    name += '+no_write'
  if args.imagine != 1:
    name += f'+imagine{args.imagine}' if args.imagine > 0 else '+imagine_all'
  clf = TileClassifier(CrafterEnv(seed=0))
  groups = collections.defaultdict(list)
  for s in load_scenarios(args.scenarios):
    if str(s['kind']) in args.kinds.split(',') and int(s['first_back_idx']) - args.imagine >= int(s['change_idx']):
      groups[int(s['first_back_idx']) - int(s['change_idx'])].append(s)
  new = not pathlib.Path(args.results).exists()
  f = open(args.results, 'a', newline='')
  w = csv.DictWriter(f, ['model', 'kind', 'N', 'scenario', 'keep', 'revert'])
  if new:
    w.writeheader()
  agg = collections.defaultdict(list)
  for _, scs in sorted(groups.items()):
    for i in range(0, len(scs), args.batch):
      ch = scs[i:i + args.batch]
      k = args.imagine if args.imagine > 0 else int(ch[0]['first_back_idx']) - int(ch[0]['change_idx'])
      for s, img in zip(ch, predict_back(model, ch, args.context, dev, k)):
        bi = int(s['first_back_idx'])
        pm = int(clf.classify_patches(tile_patch(img, world_to_tile(s['player_pos'][bi], s['tile'])))[0])
        r = dict(keep=float(pm == int(s['after'])), revert=float(pm == int(s['before'])))
        w.writerow(dict(model=name, kind=str(s['kind']), N=int(s['N']), scenario=s['name'], **r))
        agg[int(s['N'])].append(r)
  f.close()
  allr = [r for rs in agg.values() for r in rs]
  print(f'{name}: N  keep  revert   (n={len(allr)})')
  for N in sorted(agg):
    print(f'  {N:2d}  {np.mean([r["keep"] for r in agg[N]]):.2f}  {np.mean([r["revert"] for r in agg[N]]):.2f}')
  print(f'  전체 {np.mean([r["keep"] for r in allr]):.2f}  {np.mean([r["revert"] for r in allr]):.2f}', flush=True)


if __name__ == '__main__':
  main()
