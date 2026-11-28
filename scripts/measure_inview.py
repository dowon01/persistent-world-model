"""측정: 변화 직후 상상하는 동안, 바뀐 칸이 아직 화면 안에 있을 때 얼마나 되돌려 그리는가 (메모리 오염의 출발점).

조건은 재생 평가와 같다: 변화 프레임까지 실제(context 16), 그 뒤 back까지 전부 상상.
상상한 프레임마다 실제 위치로 바뀐 칸 자리를 찾고, 칸이 시야 안이면 그 칸 재질을 판정한다.
  inview  변화 후 s스텝째 (칸이 시야 안인 스텝만): keep / revert, bg_acc (나머지 칸이 실제와 맞는 비율 — 화면이 어긋났는지)
  last    칸이 시야를 떠나기 직전 마지막 상상 프레임의 판정 → back 판정과의 관계
          (오염이 원인이면: last가 되돌려졌을 때 back도 되돌려짐, last가 유지됐을 때 back도 유지)
비교 조건: 일반(추정 위치) / --oracle_pos / --oracle_pos --no_write.
python scripts/measure_inview.py --model outputs/rssm_mem_v3/last.pt --oracle_pos
"""
import argparse
import collections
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

VIEW = (9, 7)


@torch.no_grad()
def imagine_from_change(model, scs, K, dev):
  """같은 back−change 묶음 → 상상 프레임 uint8 [B, T, H, W, 3] (index 0 = change+1, 마지막 = back)."""
  c = [int(s['change_idx']) for s in scs]
  T = int(scs[0]['first_back_idx']) - c[0]
  frames = np.stack([s['frames'][ci - K + 1:ci + 1] for s, ci in zip(scs, c)])
  if getattr(model, 'use_oracle', False):
    model.oracle_pos = torch.from_numpy(np.stack(
        [s['player_pos'][ci - K + 1:ci + T + 1] for s, ci in zip(scs, c)]).astype(np.int64)).to(dev)
  state = init_state(model, FrameDataset.to_float(torch.from_numpy(frames).to(dev)), scs, c, K, dev)
  out = []
  for t in range(T):
    act = torch.tensor([int(s['actions'][ci + t]) for s, ci in zip(scs, c)], device=dev)
    frame, state = model.step(state, act)
    out.append(to_uint8(frame))
  return np.stack(out, 1)


def main():
  p = argparse.ArgumentParser()
  p.add_argument('--model', required=True)
  p.add_argument('--scenarios', default='data/scenarios')
  p.add_argument('--kinds', default='place_stone,place_table')
  p.add_argument('--context', type=int, default=16)
  p.add_argument('--batch', type=int, default=120)
  p.add_argument('--oracle_pos', action='store_true')
  p.add_argument('--no_write', action='store_true')
  p.add_argument('--mem_off', action='store_true', help='메모리 0 (상태 h만으로 그리기)')
  args = p.parse_args()
  dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
  torch.manual_seed(0)
  model, name, *_ = load_model(args.model, dev)
  if args.oracle_pos:
    model.use_oracle, name = True, name + '+oracle_pos'
  if args.mem_off:
    model.mem_off, name = True, name + '+mem_off'
  if args.no_write:
    model.write_imagined, name = False, name + '+no_write'
  clf = TileClassifier(CrafterEnv(seed=0))
  groups = collections.defaultdict(list)
  for s in load_scenarios(args.scenarios):
    if str(s['kind']) in args.kinds.split(','):
      groups[int(s['first_back_idx']) - int(s['change_idx'])].append(s)

  inview = collections.defaultdict(list)  # 변화 후 스텝 → (keep, revert, bg_acc)
  pairs = []                              # (N, last 판정, back 판정): 0 keep / 1 revert / 2 기타
  n_inview = []
  for _, scs in sorted(groups.items()):
    for i in range(0, len(scs), args.batch):
      ch = scs[i:i + args.batch]
      for s, pred in zip(ch, imagine_from_change(model, ch, args.context, dev)):
        c, b = int(s['change_idx']), int(s['first_back_idx'])
        after, before = int(s['after']), int(s['before'])
        judge = lambda m: 0 if m == after else 1 if m == before else 2  # noqa: E731
        last, cnt = None, 0
        for t in range(b - c - 1):                       # 상상 프레임 change+1 .. back−1
          idx = c + 1 + t
          tt = world_to_tile(s['player_pos'][idx], s['tile'])
          if tt is None:
            continue
          img = pred[t]
          pm = int(clf.classify_patches(tile_patch(img, tt))[0])
          gt, d = clf.classify_frame(s['frames'][idx])
          pv, _ = clf.classify_frame(img)
          mask = (d < 1.0).copy()
          mask[tt[1], tt[0]] = False
          mask[VIEW[1] // 2, VIEW[0] // 2] = False
          inview[t + 1].append((pm == after, pm == before, float((pv == gt)[mask].mean()) if mask.any() else np.nan))
          last, cnt = judge(pm), cnt + 1
        tb = world_to_tile(s['player_pos'][b], s['tile'])
        pairs.append((int(s['N']), last, judge(int(clf.classify_patches(tile_patch(pred[-1], tb))[0]))))
        n_inview.append(cnt)

  print(f'{name}  (n={len(pairs)}, 상상 중 칸이 시야 안인 스텝 평균 {np.mean(n_inview):.1f})')
  print(' 변화 후 스텝  n    keep  revert  bg_acc   (칸이 시야 안인 상상 프레임)')
  for t in sorted(inview):
    if t > 12 and t not in (16, 24, 32):
      continue
    a = np.array(inview[t], float)
    print(f'  {t:3d}  {len(a):5d}  {a[:, 0].mean():.2f}  {a[:, 1].mean():.2f}  {np.nanmean(a[:, 2]):.2f}')
  lab = ['keep', 'revert', '기타']
  print(' 떠나기 직전 마지막 상상 프레임 → back   (행: last, 열: back 비율)')
  for l in (None, 0, 1, 2):
    sel = [p_ for p_ in pairs if p_[1] == l]
    if not sel:
      continue
    bb = np.array([p_[2] for p_ in sel])
    print(f'  last={"시야 밖(상상 프레임 없음)" if l is None else lab[l]:8s} n={len(sel):4d}  ' +
          '  '.join(f'{lab[k]} {np.mean(bb == k):.2f}' for k in range(3)))
  print(' N별 last keep → back keep')
  for N in sorted({p_[0] for p_ in pairs}):
    sel = [p_ for p_ in pairs if p_[0] == N and p_[1] is not None]
    print(f'  N={N:2d}  last keep {np.mean([p_[1] == 0 for p_ in sel]):.2f}  back keep {np.mean([p_[2] == 0 for p_ in sel]):.2f}', flush=True)


if __name__ == '__main__':
  main()
