"""4-D 점검: 토큰으로 판정한 화면 이동 (train_lam_procgen.token_shift) vs 픽셀로 판정한 화면 이동 (8px 밀었을 때 겹치는 영역 MSE 최소).
라벨 없는 이동 판정이 정확해야 lat2move 표와 memory 위치 추정을 믿을 수 있다.
python scripts/check_token_shift.py data/procgen_miner_tokens_fp32
"""
import glob
import pathlib
import sys

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src.train_lam_procgen import NAMES, SHIFT_OF, SHIFTS, token_shift  # noqa: E402


def pixel_shift(o0, o1):
  """o [B, 64, 64, 3] uint8 → SHIFTS 중 겹치는 영역 MSE가 가장 작은 것."""
  a, b = o0.astype(np.float32), o1.astype(np.float32)
  err = []
  for m in SHIFTS:
    dx, dy = (8 * v for v in SHIFT_OF[m])
    A = a[:, max(0, dy):64 + min(0, dy), max(0, dx):64 + min(0, dx)]
    B = b[:, max(0, -dy):64 - max(0, dy), max(0, -dx):64 - max(0, dx)]
    err.append(((A - B) ** 2).mean((1, 2, 3)))
  return np.array(SHIFTS)[np.argmin(np.stack(err, 1), 1)]


def main():
  tdir = sys.argv[1] if len(sys.argv) > 1 else 'data/procgen_miner_tokens_fp32'
  conf = np.zeros((15, 15), int)
  for f in sorted(glob.glob('data/procgen_miner/val/*.npz')):
    obs = np.load(f)['obs']
    tok = torch.from_numpy(np.load(f'{tdir}/val/{pathlib.Path(f).stem}.npy').astype(np.int64).reshape(-1, 81))
    ts = token_shift(tok[:-1], tok[1:])[0].numpy()
    ps = pixel_shift(obs[:-1], obs[1:])
    np.add.at(conf, (ps, ts), 1)
  tot = conf.sum()
  print(f'전이 {tot}, 토큰 판정 = 픽셀 판정 {np.trace(conf) / tot:.4f}')
  print('행 = 픽셀, 열 = 토큰:', [NAMES[m] for m in SHIFTS])
  for m in SHIFTS:
    print(f'  {NAMES[m]:6s}', [int(conf[m, n]) for n in SHIFTS])


if __name__ == '__main__':
  main()
