"""긴 N에서 추정 위치가 왜 틀어지는지 분석 (N=64에서 유지율이 추정 위치 0.86, 실제 위치 0.97로 차이 나는 이유).

memory 모델을 재방문 시나리오에서 rollout하면서 매 스텝 추정 위치를 실제 위치(상대 좌표)와 비교한다.
  - back 시점에 위치가 틀렸는가, 처음 틀어진 스텝과 그때의 행동
  - 오류 종류: 놓친 이동(실제로 움직였는데 제자리로 판정) / 없는 이동(실제로 막혔는데 움직였다고 판정)
  - 처음 틀어진 스텝의 원인 후보: 모델이 그린 프레임에서 '제자리'와 '이동' 오차 차이가 작았는가 (애매한 화면),
    같은 판정을 실제 프레임에 했어도 틀렸는가 (판정 규칙 자체의 한계)
  - 위치가 맞은 시나리오와 틀린 시나리오의 keep 비교
python scripts/analyze_position.py --model outputs/memory_aligned/last.pt
"""
import argparse
import collections
import pathlib
import sys

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src.dataset import FrameDataset  # noqa: E402
from src.env import ACTIONS, MOVES, VIEW_OFFSET, CrafterEnv, tile_patch, world_to_tile  # noqa: E402
from src.eval_revisit import load_model, load_scenarios  # noqa: E402
from src.models.memory_model import tile_errors  # noqa: E402
from src.rollout import to_uint8  # noqa: E402
from src.tiles import TileClassifier  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument('--model', default='outputs/memory_aligned/last.pt')
p.add_argument('--kinds', default='place_stone,place_table')
p.add_argument('--context', type=int, default=16)
p.add_argument('--steps', type=int, default=None)
p.add_argument('--pos_rule', default=None)
p.add_argument('--lam', default=None, help='LAM config (예: configs/lam_8.yaml). 주면 실제 프레임 쌍의 추론 latent를 구해 놓친 이동과 비교')
p.add_argument('--cond', default='mapped', choices=['mapped', 'inferred'], help='inferred: 대응표 대신 추론 latent로 rollout (--lam 필요)')
args = p.parse_args()
dev = torch.device('cuda')
model, *_ = load_model(args.model, dev)
if args.steps:
  model.net.steps = args.steps
if args.pos_rule:
  model.pos_rule = args.pos_rule
lam = None
if args.lam:
  import yaml
  from src.train_lam import build as build_lam
  lcfg = yaml.safe_load(open(args.lam))
  lam = build_lam(lcfg, model.net.vocab).to(dev).eval()
  lam.load_state_dict(torch.load(pathlib.Path(lcfg['out_dir']) / 'last.pt', map_location=dev)['net'])
  act2lat = model.act2lat.clone()
  if args.cond == 'inferred':
    model.act2lat = torch.arange(lam.codes)                          # 입력을 latent 번호 그대로 쓰게 (lat2move는 그대로)
ctrl_lat = collections.defaultdict(list)   # (대응표 latent == 추론 latent?, 추론 latent) → 이동 성공 여부
_env = CrafterEnv(seed=0)
clf = TileClassifier(_env)
mat_name = _env.material_names()
appear = collections.Counter()   # 모델 프레임의 옆 4칸에 실제엔 없는 table/furnace가 처음 생긴 스텝의 행동
appear_n = collections.Counter()  # 행동별 전체 스텝 수
tile_offsets = collections.Counter()  # 처음 놓친 이동에서 모델이 장애물을 그린 칸 - 바뀐 칸 (월드 좌표)
tile_pairs = collections.Counter()   # 처음 놓친 이동: (모델 직전 프레임의 가려던 칸, 실제 직전 프레임의 그 칸)
scs = [s for s in load_scenarios('data/scenarios') if str(s['kind']) in args.kinds.split(',')]
K = args.context

rows = []
ctrl = collections.defaultdict(list)
for i in range(0, len(scs), 100):
  chunk = scs[i:i + 100]
  T = max(int(s['final_idx'] - s['change_idx']) for s in chunk)
  ctx = np.stack([s['frames'][s['change_idx'] - K + 1:s['change_idx'] + 1] for s in chunk])
  acts = np.zeros((len(chunk), T), np.int64)
  for j, s in enumerate(chunk):
    a = s['actions'][s['change_idx']:s['final_idx']]
    acts[j, :len(a)] = a
  frames0 = FrameDataset.to_float(torch.from_numpy(ctx).to(dev))
  state = model.init_context(frames0)
  est = [state['pos'].cpu().numpy()]
  prev = frames0[:, -1]
  gaps, preds = [], []
  acts_t = torch.from_numpy(acts).to(dev)
  cond = acts_t
  if lam is not None:   # latent[t] = LAM(frame c0+t, frame c0+t+1), 시나리오의 실제 프레임
    fr = np.zeros((len(chunk), T + 1) + chunk[0]['frames'].shape[1:], np.uint8)
    for j, s in enumerate(chunk):
      f = s['frames'][s['change_idx']:s['final_idx'] + 1]
      fr[j, :len(f)] = f
      fr[j, len(f):] = f[-1]
    tk = model.encode(FrameDataset.to_float(torch.from_numpy(fr).to(dev)))  # [B, T+1, 81]
    inf = torch.stack([lam.infer(tk[:, t], tk[:, t + 1]) for t in range(T)], 1).cpu().numpy()
    if args.cond == 'inferred':
      cond = torch.from_numpy(inf).to(dev)
  for t in range(T):
    nxt, state = model.step(state, cond[:, t])
    # 이동 행동일 때 '제자리 - 이동' 오차 차이 (작을수록 화면이 애매)
    g = torch.full((len(chunk),), float('nan'), device=dev)
    for a, d in MOVES.items():
      sel = acts_t[:, t] == a
      if sel.any():
        g[sel] = tile_errors(prev[sel], nxt[sel], (0, 0)) - tile_errors(prev[sel], nxt[sel], d)
    gaps.append(g.cpu().numpy())
    est.append(state['pos'].cpu().numpy())
    preds.append(to_uint8(nxt))
    prev = nxt
  est, gaps, preds = np.stack(est, 1), np.stack(gaps, 1), np.stack(preds, 1)
  for j, s in enumerate(chunk):
    c0, fb = int(s['change_idx']), int(s['first_back_idx'])
    true = s['player_pos'][c0:int(s['final_idx']) + 1].astype(int)
    e = est[j, :len(true)] - est[j, 0] + true[0]     # 추정 위치를 변화 직후 실제 위치에 맞춰 비교
    # context 안(실제 프레임, 행동 없음)에서 이미 틀린 경우도 따로 센다
    ctx_true = s['player_pos'][c0 - K + 1:c0 + 1].astype(int)
    ctx_ok = True  # init_context의 누적 추정은 상대 좌표라 context 끝까지 정확했는지만 본다
    wrong = np.any(e != true, 1)
    first = int(np.argmax(wrong)) if wrong.any() else -1
    kind = ''
    real_gap = np.nan
    a = -1
    acts_s = s['actions'][c0:int(s['final_idx'])]
    blocked = sum(int(x) in MOVES and not np.any(true[t + 1] != true[t]) for t, x in enumerate(acts_s))  # 막힌 이동 수
    if first > 0:
      a = int(s['actions'][c0 + first - 1])
      moved_true = np.any(true[first] != true[first - 1])
      kind = 'missed_move' if moved_true else 'phantom_move'
      if kind == 'missed_move' and a in MOVES:
        from src.env import VIEW_OFFSET
        txy = VIEW_OFFSET + np.array(MOVES[a])
        mp = ctx[j, -1] if first == 1 else preds[j, first - 2]
        rp = s['frames'][c0 + first - 1]
        (mi,), (md,) = clf.classify_patches(tile_patch(mp, txy)[None])
        (ri,), _ = clf.classify_patches(tile_patch(rp, txy)[None])
        if mat_name.get(int(mi)) in ('table', 'stone', 'furnace') and md <= 200:
          off = tuple(int(x) for x in true[first - 1] + np.array(MOVES[a]) - np.asarray(s['tile']).astype(int))
          tile_offsets[off] += 1
        tile_pairs[(mat_name.get(int(mi), str(mi)) + ('?' if md > 200 else ''), mat_name.get(int(ri), str(ri)))] += 1
      if a in MOVES:  # 같은 판정을 실제 프레임에 했을 때의 오차 차이
        fr = FrameDataset.to_float(torch.from_numpy(s['frames'][c0 + first - 1:c0 + first + 1]).to(dev))
        real_gap = float((tile_errors(fr[:1], fr[1:], (0, 0)) - tile_errors(fr[:1], fr[1:], MOVES[a]))[0])
    # back 시점 keep (재판정)
    pf = preds[j, fb - c0 - 1]
    tt = world_to_tile(s['player_pos'][fb], s['tile'])
    keep = int(clf.classify_patches(tile_patch(pf, tt))[0]) == int(s['after'])
    for t, x in enumerate(acts_s):   # 실제로 움직인 이동 스텝: 모델 위치도 그 스텝에 움직였는가 (행동별 조종 성공률)
      if int(x) in MOVES and np.any(true[t + 1] != true[t]):
        ok = bool(np.all(est[j, t + 1] - est[j, t] == true[t + 1] - true[t]))
        ctrl[int(x)].append(ok)
        if lam is not None:
          ctrl_lat[(int(act2lat[int(x)]) == int(inf[j, t]), int(inf[j, t]))].append(ok)
    seen = False
    for t in range(len(true) - 1):
      x = int(s['actions'][c0 + t])
      appear_n[ACTIONS[x]] += 1
      if seen:
        continue
      for d in MOVES.values():
        txy = VIEW_OFFSET + np.array(d)
        (mi,), (md,) = clf.classify_patches(tile_patch(preds[j, t], txy)[None])
        (ri,), _ = clf.classify_patches(tile_patch(s['frames'][c0 + t + 1], txy)[None])
        if mat_name.get(int(mi)) in ('table', 'furnace') and md <= 200 and int(mi) != int(ri):
          appear[ACTIONS[x]] += 1
          seen = True
          break
    rows.append(dict(N=int(s['N']), wrong_back=bool(wrong[fb - c0]), wrong_any=bool(wrong.any()), first=first,
                     kind=kind, gap=float(gaps[j, first - 1]) if first > 0 else np.nan, real_gap=real_gap,
                     keep=keep, steps=len(true) - 1, blocked=blocked,
                     first_act='move' if a in MOVES else ('none' if a < 0 else 'other')))

by = collections.defaultdict(list)
for r in rows:
  by[r['N']].append(r)
print('N   시나리오  back에서 위치 틀림  keep(위치 맞음)  keep(위치 틀림)  평균 rollout 길이')
for N in sorted(by):
  rs = by[N]
  ok = [r['keep'] for r in rs if not r['wrong_back']]
  bad = [r['keep'] for r in rs if r['wrong_back']]
  print(f'{N:2d}  {len(rs):6d}    {np.mean([r["wrong_back"] for r in rs]):.2f}            '
        f'{np.mean(ok) if ok else float("nan"):.2f} (n={len(ok)})     {np.mean(bad) if bad else float("nan"):.2f} (n={len(bad)})'
        f'      {np.mean([r["steps"] for r in rs]):.0f}')
errs = [r for r in rows if r['first'] > 0]
print(f'\n처음 틀어진 스텝 {len(errs)}건: ', dict(collections.Counter(r['kind'] for r in errs)))
g = np.array([r['gap'] for r in errs])
rg = np.array([r['real_gap'] for r in errs])
print('  (종류, 그 스텝 행동):', dict(collections.Counter((r['kind'], r['first_act']) for r in errs)))
for N in sorted(by):
  rs = by[N]
  print(f'  N={N:2d} 막힌 이동 수 평균 {np.mean([r["blocked"] for r in rs]):.1f}, '
        f'막힌 이동 있음/없음 → back 위치 틀림 {np.mean([r["wrong_back"] for r in rs if r["blocked"]] or [np.nan]):.2f} / '
        f'{np.mean([r["wrong_back"] for r in rs if not r["blocked"]] or [np.nan]):.2f}')
from src.env import ACTIONS  # noqa: E402
print('  행동별 이동 성공률 (실제로 움직인 스텝 중 모델 위치도 같은 방향으로 움직인 비율):',
      {ACTIONS[a]: f'{np.mean(v):.3f} (n={len(v)})' for a, v in sorted(ctrl.items())})
print('  옆 칸에 없는 table/furnace가 처음 생긴 스텝의 행동 (건수 / 그 행동 전체 스텝):',
      {k: f'{v}/{appear_n[k]}' for k, v in appear.most_common()}, f'시나리오 {sum(appear.values())}/{len(rows)}')
print('  모델이 table/stone/furnace를 그린 칸 - 바뀐 칸 (월드 좌표 차이):', dict(tile_offsets.most_common(10)))
print('  처음 놓친 이동의 가려던 칸 (모델 직전 프레임, 실제 직전 프레임; ?=템플릿과 멂):', dict(tile_pairs.most_common(15)))
if lam is not None:
  print('  (대응표 latent == 추론 latent, 추론 latent) → 이동 성공률:')
  for k in sorted(ctrl_lat):
    print(f'    {k}: {np.mean(ctrl_lat[k]):.3f} (n={len(ctrl_lat[k])})')
  for same in (True, False):
    v = sum((ctrl_lat[k] for k in ctrl_lat if k[0] == same), [])
    print(f'  일치={same}: 이동 성공률 {np.mean(v):.3f} (n={len(v)})')
print(f'  모델 프레임의 (제자리 - 이동) 오차 차이: 중앙값 {np.nanmedian(g):.4f}  (판정 margin 0.001, 음수면 제자리로 판정)')
print(f'  같은 스텝 실제 프레임의 차이: 중앙값 {np.nanmedian(rg):.4f}, 실제 프레임으로도 틀렸을 비율 '
      f'{np.mean([(x < -1e-3) == (r["kind"] == "missed_move") for x, r in zip(rg, errs) if not np.isnan(x)]):.2f}')
print('  처음 틀어진 시점 (rollout 몇 스텝째) 분포:', np.percentile([r['first'] for r in errs], [10, 50, 90]).round())
