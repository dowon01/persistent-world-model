"""MinerWorldModel.encode가 묶음 크기와 상관없이 저장 토큰과 같은지 확인.
TF32를 켜 두면 cuDNN이 큰 묶음(패치 65,535개 초과)에서 다른 알고리즘을 골라 토큰이 달라진다 (codebook에 거의 같은 코드가 많음).
python scripts/check_encode_path.py
"""
import pathlib
import sys

import numpy as np
import torch
import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src.train_token_miner import build, wrap  # noqa: E402

cfg = yaml.safe_load(open('configs/lat_mem_miner.yaml'))
dev = torch.device('cuda')
wm = wrap(build(cfg).to(dev), cfg, dev)
obs = np.load('data/procgen_miner/val/ep000000.npz')['obs'][:1000]
tok = np.load(f"{cfg['model']['token_dir']}/val/ep000000.npy")[:1000].reshape(1000, -1)
x = torch.from_numpy(obs).to(dev).permute(0, 3, 1, 2).float() / 127.5 - 1
for B in (1, 8, 120, 500, 1000):
  ids = torch.cat([wm.encode(x[i:i + B]) for i in range(0, 1000, B)]).cpu().numpy()
  print(f'batch {B:4d}: 저장 토큰과 일치 {(ids == tok).mean():.4f}')
