"""4-B 진단: 1스텝 이동 조종 성공률. 실제 context K장 → 한 스텝 상상, 실제로 움직인 이동 전이만.
rollout 누적·위치 오차와 떼어서 '이동 조건을 줬을 때 화면이 그 방향으로 밀리는가'를 잰다 (판정은 위치 규칙과 같은 estimate_move).
python scripts/move_control.py --models outputs/token_mem_k4/last.pt outputs/lat_mem_k4/last.pt [--lam configs/lam_8.yaml]
"""
import argparse
import pathlib
import sys

import torch
import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src.dataset import FrameDataset, list_episodes, split_episodes  # noqa: E402
from src.env import ACTIONS, MOVES  # noqa: E402
from src.eval_revisit import load_model  # noqa: E402
from src.models.memory_model import estimate_move  # noqa: E402
from src.train_lam import build as build_lam  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument('--models', nargs='+', required=True)
p.add_argument('--lam', default='configs/lam_8.yaml')
p.add_argument('--n', type=int, default=16384)
args = p.parse_args()
dev = torch.device('cuda')
cfg0 = torch.load(args.models[0], map_location='cpu')['cfg']
_, va = split_episodes(list_episodes(cfg0['data_dir']))
val = FrameDataset(va, dev)
K = cfg0['model']['context']
g = torch.Generator(device=dev).manual_seed(7)
frames, actions = val.sample(args.n, K, 1, generator=g)
a = actions[:, 0]
real_mv = estimate_move(frames[:, K - 1], frames[:, K], a)
sel = torch.tensor([int(x) in MOVES for x in a.tolist()], device=dev) & real_mv.abs().sum(1).bool()
frames, a = frames[sel], a[sel]
print(f'실제로 움직인 이동 전이 {len(a)}개 (검증, K={K})')
lcfg = yaml.safe_load(open(args.lam))
lam = None
for m in args.models:
  model, name, *_ = load_model(m, dev)
  modes = ['mapped']
  if getattr(model, 'act2lat', None) is not None:
    modes.append('inferred')
    if lam is None:
      lam = build_lam(lcfg, model.net.vocab).to(dev).eval()
      lam.load_state_dict(torch.load(pathlib.Path(lcfg['out_dir']) / 'last.pt', map_location=dev)['net'])
    act2lat = model.act2lat.clone()
  for mode in modes:
    ok, tok = [], []
    for i in range(0, len(a), 1024):
      f, ai = frames[i:i + 1024], a[i:i + 1024]
      cond = ai
      if mode == 'inferred':
        tk = model.encode(f[:, K - 1:])
        cond = lam.infer(tk[:, 0], tk[:, 1])
        model.act2lat = torch.arange(lam.codes)
      state = model.init_context(f[:, :K])
      pred, _ = model.step(state, cond)
      if mode == 'inferred':
        model.act2lat = act2lat
      mv = estimate_move(f[:, K - 1], pred, ai)
      ok.append((mv == estimate_move(f[:, K - 1], f[:, K], ai)).all(1))
      tok.append((model.encode(pred) == model.encode(f[:, K])).float().mean(1))
    ok, tok = torch.cat(ok), torch.cat(tok)
    per = {ACTIONS[x]: f'{ok[a == x].float().mean():.3f}' for x in MOVES}
    print(f'{name:14s} {mode:8s} 이동 성공 {ok.float().mean():.4f}  실패 {(~ok).sum():4d}  토큰 일치 {tok.mean():.4f}  {per}')
