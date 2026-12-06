"""Phase 4-B 진단: 행동 대응표(act2lat) 대신 실제 프레임 쌍에서 LAM이 추론한 latent로 rollout MSE.
학습 중 검증과 같은 샘플 (src/train_token.py evaluate, seed 123). 대응표로 잃는 정보가 얼마인지 본다.
python scripts/rollout_inferred_latent.py --model outputs/lat_mem_k4/last.pt --lam configs/lam_8.yaml
"""
import argparse
import pathlib
import sys

import torch
import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src.dataset import FrameDataset, list_episodes, split_episodes  # noqa: E402
from src.eval_revisit import load_model  # noqa: E402
from src.rollout import rollout  # noqa: E402
from src.train_lam import build as build_lam  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument('--model', required=True)
p.add_argument('--lam', default='configs/lam_8.yaml')
args = p.parse_args()
dev = torch.device('cuda')
model, name, *_ = load_model(args.model, dev)
cfg = torch.load(args.model, map_location='cpu')['cfg']
lcfg = yaml.safe_load(open(args.lam))
lam = build_lam(lcfg, model.net.vocab).to(dev).eval()
lam.load_state_dict(torch.load(pathlib.Path(lcfg['out_dir']) / 'last.pt', map_location=dev)['net'])

_, va = split_episodes(list_episodes(cfg['data_dir']))
val = FrameDataset(va, dev)
K, T = cfg['model']['context'], cfg['eval']['rollout_len']
g = torch.Generator(device=dev).manual_seed(123)
frames, actions = val.sample(cfg['eval']['num_rollouts'], K, T, generator=g)
real = frames[:, K:]
tk = model.encode(frames)                                            # [B, K+T, 81]
inferred = torch.stack([lam.infer(tk[:, K - 1 + t], tk[:, K + t]) for t in range(T)], 1)
mapped = model.act2lat.to(dev)[actions]
print(f'{name}: 대응표 latent = 추론 latent 비율 {(mapped == inferred).float().mean():.3f}')
for tag in ('mapped', 'inferred'):
  if tag == 'inferred':
    model.act2lat, cond = torch.arange(lam.codes), inferred
  else:
    cond = actions
  pred = rollout(model, frames[:, :K], cond)
  mse = ((pred - real) ** 2).mean((0, 2, 3, 4)).cpu().numpy()
  print(f'  {tag:8s} rollout MSE ' + '  '.join(f'@{h} {mse[h - 1]:.4f}' for h in cfg['eval']['horizons']))
