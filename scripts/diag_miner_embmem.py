"""Phase 4-D 진단: 위치 없는 memory (EmbMemory)가 back 시점 바뀐 칸을 어디서 가져왔나.
칸마다 (채움 여부, 채운 과거 프레임의 정합 d가 실제 상대 위치와 같은가, 그 프레임이 변화 전 프레임인가)와 그때의 keep.
실제 위치(시나리오 pos)는 진단에만 쓴다. 모든 읽기의 채택 후보 정합 정확도도 함께.
python scripts/diag_miner_embmem.py --model outputs/lat_embmem_miner/last.pt [--context 1]
"""
import argparse
import collections
import glob
import pathlib
import sys

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src.eval_miner import calibrate, run_batch, score  # noqa: E402
from src.models.miner_wm import EmbMemory  # noqa: E402
from src.train_token_miner import build, wrap  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument('--model', required=True)
p.add_argument('--context', type=int, default=16)
a = p.parse_args()
dev = torch.device('cuda')
ck = torch.load(a.model, map_location=dev, weights_only=False)
net = build(ck['cfg']).to(dev).eval()
net.load_state_dict(ck['net'])
wm = wrap(net, ck['cfg'], dev)
assert wm.mem_key == 'embed'
scs = [dict(np.load(f)) for f in sorted(glob.glob('data/procgen_miner_scenarios/*.npz'))]
scs.sort(key=lambda s: int(s['final_idx'] - s['change_idx']))
thr = calibrate(wm, scs, dev)

log = []
orig = EmbMemory.read


def read(self, cur, move_d):
  out = orig(self, cur, move_d)
  log.append(tuple(x.cpu() for x in self.last) + (self.n,))
  return out


EmbMemory.read = read
rows = collections.defaultdict(list)                                 # (kind, N) → [(filled, reg_ok, stale, keep)]
reg = collections.Counter()
for i in range(0, len(scs), 120):
  b = scs[i:i + 120]
  log.clear()
  preds, est, true = run_batch(wm, b, a.context, dev, False)
  c0s = [int(s['change_idx']) for s in b]
  k = min(a.context, c0s[0] + 1)
  for j, s in enumerate(b):
    c0 = c0s[j]
    fpos = lambda f: s['pos'][c0 - k + 1 + f]                        # 메모리 프레임 번호 f → 실제 위치
    T = int(s['final_idx']) - c0
    P = s['pos'][c0 - k + 1:c0 + T]                                  # 메모리 프레임 번호 f의 실제 위치 = P[f]
    for t in range(T):                                               # 모든 읽기: 채택 후보 정합 정확도 (자기 자신 제외)
      idx, d, ok = (x[j].numpy() for x in log[t][:3])
      cur = k - 1 + t
      sel = ok & (idx != cur)
      good = (d[sel] == P[idx[sel]] - P[cur]).all(-1)
      reg['ok'] += int(good.sum())
      reg['bad'] += int((~good).sum())
    bi = int(s['first_back_idx']) - c0 - 1
    dd = s['tile'] - s['pos'][int(s['first_back_idx'])]
    ci = (4 + dd[1]) * 9 + (4 + dd[0])
    _, _, _, tm, dc, _ = log[bi]
    f = int(tm[j, ci])
    r = score(s, preds[j, :T], est[j, :T], true[j], thr, False)
    if f < 0:
      rows[(str(s['kind']), int(s['first_back_idx']) - c0)].append((0, np.nan, np.nan, r['keep']))
      continue
    cur = k - 1 + bi
    reg_ok = np.array_equal(dc[j, ci].numpy(), fpos(f) - fpos(cur))
    stale = c0 - k + 1 + f < c0                                       # 변화 전 프레임
    rows[(str(s['kind']), int(s['first_back_idx']) - c0)].append((1, float(reg_ok), float(stale), r['keep']))
print(a.model, f'ctx{a.context}')
print(f' 모든 읽기 채택 후보 정합 정확 {reg["ok"] / max(1, reg["ok"] + reg["bad"]):.4f} (n={reg["ok"] + reg["bad"]})')
by = collections.defaultdict(list)
for (kind, _), v in rows.items():
  by[kind] += v
for kind, v in by.items():
  v = np.array(v, float)
  f = v[:, 0] == 1
  okm = f & (v[:, 1] == 1)
  print(f' {kind}: n {len(v)}, 바뀐 칸 채움 {f.mean():.3f}, 채운 것 중 정합 맞음 {np.nanmean(v[f, 1]):.3f}, 변화 전 프레임 {np.nanmean(v[f, 2]):.3f} | '
        f'keep: 정합 맞음+변화 후 {v[okm & (v[:, 2] == 0), 3].mean():.3f}, 정합 틀림 {v[f & (v[:, 1] == 0), 3].mean() if (f & (v[:, 1] == 0)).any() else float("nan"):.3f}, '
        f'변화 전 {v[f & (v[:, 2] == 1), 3].mean() if (f & (v[:, 2] == 1)).any() else float("nan"):.3f}, 안 채움 {v[~f, 3].mean() if (~f).any() else float("nan"):.3f}')
