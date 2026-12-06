"""Phase 4-D 평가 (miner).

재생 rollout: 변화 직후 프레임까지 실제 --context장 (memory는 모두 씀, dynamics는 마지막 4장), 이후 행동은 모두 모델이 그린다.
측정 (back = 바뀐 칸이 처음 다시 온전히 보이는 프레임, 칸 위치는 실제 위치 기준):
  keep    dig: 모델이 그린 칸이 흙이 아님 (판 칸을 기억). control: 흙 그대로
  revert  dig: 다시 흙으로 그림
  pos_err back에서 모델 추정 위치 ≠ 실제 위치 (위치 memory 모델만, 첫 context 프레임 기준 상대 위치)
  자기 일관성 (--self_con): 모든 칸 3분류 (흙 / 벽 / 그 외)로 '떠나기 전 모델이 그린 분류 = 다시 보였을 때' — 4-C self_consistency와 같은 정의,
    토큰 대신 분류를 쓰는 이유는 파낸 칸 뒤 배경이 시차로 움직여 같은 빈칸도 토큰이 바뀌기 때문.
흙·벽 판정: 템플릿과의 픽셀 MSE < 문턱. 문턱은 실제 context 프레임을 VQ로 왕복시킨 칸에서 정한다 (실제 칸 판정 = 템플릿과 정확히 같음).
python src/eval_miner.py --model outputs/lat_mem_miner/last.pt [--context 1] [--mem_off] [--oracle_pos] [--no_write] [--self_con] [--pos_rule token|pixel]
"""
import argparse
import collections
import csv
import glob
import pathlib
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src.train_token_miner import build, wrap  # noqa: E402

TPL = np.load(pathlib.Path(__file__).resolve().parents[1] / 'data/procgen_miner/templates.npz')
CLASSES = ['dirt', 'wall', 'other']
GAP_BINS = [(1, 1), (2, 3), (4, 7), (8, 15), (16, 31), (32, 63), (64, 10 ** 6)]


def cells(frames):
  """[..., 64, 64, 3] uint8 → 플레이어 기준 ±3칸 (7×7) 패치 [..., 7, 7, 8, 8, 3] (칸 (dy, dx) = 인덱스 (dy+3, dx+3))."""
  f = frames[..., 4:60, 4:60, :].astype(np.float32)
  sh = f.shape[:-3]
  return np.moveaxis(f.reshape(*sh, 7, 8, 7, 8, 3), -4, -3)


def classify(frames, thr):
  """→ 분류 [..., 7, 7] (0 흙, 1 벽, 2 그 외)."""
  c = cells(frames)
  d = np.stack([((c - TPL[k].astype(np.float32)) ** 2).mean((-1, -2, -3)) for k in ('dirt', 'wall')], -1)
  out = np.full(d.shape[:-1], 2)
  best = d.argmin(-1)
  ok = d.min(-1) < thr
  out[ok] = best[ok]
  return out


def calibrate(wm, scs, dev):
  """실제 프레임 → VQ 왕복 프레임에서 흙·벽 판정 문턱. 실제 분류는 템플릿과 정확히 같은지로."""
  fr = np.concatenate([s['frames'][:int(s['change_idx']) + 1:4] for s in scs[:200]])
  x = torch.from_numpy(fr).to(dev).permute(0, 3, 1, 2).float() / 127.5 - 1
  rec = ((torch.cat([wm.decode(wm.encode(x[i:i + 512])) for i in range(0, len(x), 512)]).clamp(-1, 1) + 1) * 127.5)
  rec = rec.round().byte().permute(0, 2, 3, 1).cpu().numpy()
  real = classify(fr, 0.5)                                            # 정확히 같은 칸만 흙·벽 (MSE < 0.5)
  best = (0, None)
  for thr in [25, 50, 100, 150, 200, 300, 400, 600, 800]:
    acc = (classify(rec, thr) == real).mean()
    if acc > best[0]:
      best = (acc, thr)
  print(f'calibration: VQ 왕복 칸 분류 일치 {best[0]:.4f} (문턱 MSE {best[1]}), 칸 {real.size}', flush=True)
  return best[1]


@torch.no_grad()
def run_batch(wm, scs, K, dev, oracle):
  T = max(int(s['final_idx'] - s['change_idx']) for s in scs)
  c0 = [int(s['change_idx']) for s in scs]
  k = [min(K, c + 1) for c in c0]
  assert len(set(k)) == 1
  k = k[0]
  ctx = np.stack([s['frames'][c - k + 1:c + 1] for s, c in zip(scs, c0)])
  cact = np.stack([s['actions'][c - k + 1:c] for s, c in zip(scs, c0)]).astype(np.int64) if k > 1 else None
  acts = np.full((len(scs), T), 4, np.int64)
  for i, (s, c) in enumerate(zip(scs, c0)):
    a = s['actions'][c:int(s['final_idx'])]
    acts[i, :len(a)] = a
  true = np.zeros((len(scs), k + T, 2), np.int64)
  for i, (s, c) in enumerate(zip(scs, c0)):
    p = s['pos'][c - k + 1:int(s['final_idx']) + 1].astype(np.int64) - s['pos'][c - k + 1]
    true[i, :len(p)], true[i, len(p):] = p, p[-1]
  wm.oracle_pos = torch.from_numpy(true).to(dev) if oracle else None
  x = torch.from_numpy(ctx).to(dev).permute(0, 1, 4, 2, 3).float() / 127.5 - 1
  st = wm.init_context(x, torch.from_numpy(cact).to(dev) if cact is not None else None)
  preds, poss = [], []
  at = torch.from_numpy(acts).to(dev)
  for t in range(T):
    f, st = wm.step(st, at[:, t])
    preds.append(((f.clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy())
    poss.append(st['pos'].cpu().numpy() if 'pos' in st else np.zeros((len(scs), 2), int))
  preds, poss = np.stack(preds, 1), np.stack(poss, 1)
  return preds, poss, true[:, k - 1:]                                # true[:, 0] = 변화 프레임의 실제 상대 위치


def score(s, pred, est, true, thr, has_pos):
  """시나리오 하나 → dict (keep, revert, pos_err)."""
  c0 = int(s['change_idx'])
  b = int(s['first_back_idx']) - c0 - 1                               # pred 인덱스 (0 = 변화 다음 프레임)
  d = s['tile'] - s['pos'][int(s['first_back_idx'])]
  cls = classify(pred[b], thr)[d[1] + 3, d[0] + 3]
  dig = str(s['kind']) == 'dig'
  return dict(keep=float(cls != 0) if dig else float(cls == 0), revert=float(cls == 0) if dig else float('nan'),
              pos_err=float(not np.array_equal(est[b], true[b + 1])) if has_pos else float('nan'),   # 둘 다 첫 context 프레임 기준 상대 위치
              cls=int(cls))


def self_con(s, pred, thr, K):
  """모든 칸 추적 (실제 위치 기준): 재방문 [(출처, 사라진 프레임 수, 떠나기 전 분류, 다시 보인 분류, 실제 분류)]."""
  c0 = int(s['change_idx'])
  last = {}
  for i in range(max(0, c0 - K + 1), c0 + 1):
    cl, p = classify(s['frames'][i], 0.5), s['pos'][i]
    for dy in range(-3, 4):
      for dx in range(-3, 4):
        if dx or dy:
          last[(p[0] + dx, p[1] + dy)] = [int(cl[dy + 3, dx + 3]), i, 'image']
  pc = classify(pred, thr)
  rc = classify(s['frames'][c0 + 1:c0 + 1 + len(pred)], 0.5)
  out = []
  for t in range(len(pred)):
    i, p = c0 + 1 + t, s['pos'][c0 + 1 + t]
    for dy in range(-3, 4):
      for dx in range(-3, 4):
        if not (dx or dy):
          continue
        w, m = (p[0] + dx, p[1] + dy), int(pc[t, dy + 3, dx + 3])
        if w in last:
          prev, seen, origin = last[w]
          if seen < i - 1:
            out.append((origin, i - seen - 1, prev, m, int(rc[t, dy + 3, dx + 3])))
          last[w] = [m, i, origin]
        else:
          last[w] = [m, i, 'generated']
  return out


def main():
  p = argparse.ArgumentParser()
  p.add_argument('--model', required=True)
  p.add_argument('--scenarios', default='data/procgen_miner_scenarios')
  p.add_argument('--context', type=int, default=16)
  p.add_argument('--mem_off', action='store_true')
  p.add_argument('--oracle_pos', action='store_true')
  p.add_argument('--no_write', action='store_true')
  p.add_argument('--self_con', action='store_true')
  p.add_argument('--pos_rule', default=None, choices=['token', 'pixel'])  # 기본 = 모델 config (학습 규칙). 다르게 주면 이름에 +{규칙}pos
  p.add_argument('--batch', type=int, default=120)
  p.add_argument('--limit', type=int, default=0)
  p.add_argument('--results', default='outputs/results_miner.csv')
  a = p.parse_args()
  dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
  ck = torch.load(a.model, map_location=dev, weights_only=False)
  cfg = ck['cfg']
  net = build(cfg).to(dev).eval()
  net.load_state_dict(ck['net'])
  wm = wrap(net, cfg, dev)
  name = cfg['name'] + (f'+ctx{a.context}' if a.context != 16 else '')
  if a.mem_off:
    wm.mem_off, name = True, name + '+mem_off'
  if a.oracle_pos:
    name += '+oracle_pos'
  if a.pos_rule and a.pos_rule != wm.pos_rule:
    wm.pos_rule, name = a.pos_rule, name + ('+pixpos' if a.pos_rule == 'pixel' else '+tokpos')
  if a.no_write:
    wm.write_imagined, name = False, name + '+no_write'
  scs = []
  for f in sorted(glob.glob(f'{a.scenarios}/*.npz')):
    z = dict(np.load(f))
    z['name'] = pathlib.Path(f).stem
    scs.append(z)
  if a.limit:
    scs = scs[::max(1, len(scs) // a.limit)][:a.limit]
  scs.sort(key=lambda s: int(s['final_idx'] - s['change_idx']))
  thr = calibrate(wm, scs, dev)
  agg, sc_rec = collections.defaultdict(list), []
  new = not pathlib.Path(a.results).exists()
  fcsv = open(a.results, 'a', newline='')
  w = csv.DictWriter(fcsv, ['model', 'kind', 'N', 'scenario', 'keep', 'revert', 'pos_err', 'cls'])
  if new:
    w.writeheader()
  t0 = time.time()
  for i in range(0, len(scs), a.batch):
    ch = scs[i:i + a.batch]
    preds, est, true = run_batch(wm, ch, a.context, dev, a.oracle_pos)
    for j, s in enumerate(ch):
      L = int(s['final_idx'] - s['change_idx'])
      r = score(s, preds[j, :L], est[j, :L], true[j], thr, wm.memory and wm.mem_key == 'pos')
      w.writerow(dict(model=name, kind=str(s['kind']), N=int(s['N']), scenario=s['name'], **r))
      agg[(str(s['kind']), int(s['N']))].append(r)
      if a.self_con:
        sc_rec += self_con(s, preds[j, :L], thr, a.context)
  fcsv.close()
  print(f'{name}: {len(scs)} scenarios, {time.time() - t0:.0f}s')
  print('  kind     N   n  keep  revert  pos_err')
  for kind in ['dig', 'control']:
    ks = []
    for (k_, N), rs in sorted(agg.items()):
      if k_ != kind:
        continue
      m = {key: np.nanmean([r[key] for r in rs]) if not all(np.isnan(r[key]) for r in rs) else float('nan') for key in ['keep', 'revert', 'pos_err']}
      ks.append(m['keep'])
      print(f'  {kind:7s} {N:3d} {len(rs):3d}  {m["keep"]:.3f}  {m["revert"]:.3f}  {m["pos_err"]:.3f}')
    if ks:
      print(f'  {kind:7s} 전체        {np.mean(ks):.3f}')
  if a.self_con and sc_rec:
    print('  자기 일관성 (떠나기 전 분류 = 다시 보인 분류), 행 = 출처·떠나기 전 분류, 열 = 사라진 프레임 구간')
    for origin in ['image', 'generated']:
      for c in range(3):
        row = []
        for lo, hi in GAP_BINS:
          r = [x for x in sc_rec if x[0] == origin and x[2] == c and lo <= x[1] <= hi]
          row.append(f'{np.mean([x[3] == x[2] for x in r]):.3f}({len(r)})' if r else '-')
        print(f'  {origin:9s} {CLASSES[c]:5s} ' + ' '.join(row))
    img = np.array([(x[3] == x[2], x[3] == x[4]) for x in sc_rec if x[0] == 'image'])
    if len(img):
      print(f'  image 칸 지표 관계: 자기 일관 → 실제와 같음 {img[img[:, 0], 1].mean():.3f}, 불일치 → {img[~img[:, 0], 1].mean() if (~img[:, 0]).any() else float("nan"):.3f}')


if __name__ == '__main__':
  main()
