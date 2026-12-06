"""Phase 4-A 토크나이저 (칸 단위 정확 코드북).

Crafter 72×72 렌더링은 8px 칸 격자에 딱 맞고 낮밤을 고정했으므로, 칸 하나의 8×8 패치 종류가 유한하다
(학습 데이터 1.2만 프레임에서 화면 전체 151종, 월드 시야 53종). 그래서 학습 없이 '패치 → 번호' 표로 손실 없이 토큰화한다.
  - 토큰 격자 9×9: 위 7줄 = 월드 시야 (플레이어 칸 포함), 아래 2줄 = 인벤토리
  - 코드 0..V−1: 학습 데이터 빈도순. 표에 없는 패치는 가장 가까운(L2) 코드로 (encode의 unknown 수로 보고)
학습형 VQ-VAE를 쓰지 않은 이유: 토크나이저 복원 오차가 기억 실패와 섞이지 않게 (Phase 2에서 흐림과 망각을 나눈 것과 같은 이유).
python src/tokenizer.py build                # data/train → data/tokens/codebook.npy + 에피소드별 토큰
python src/tokenizer.py check                # 검증 에피소드·재방문 시나리오에서 왕복이 정확한지
"""
import argparse
import collections
import pathlib
import sys

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src.dataset import list_episodes, split_episodes  # noqa: E402
from src.env import TILE  # noqa: E402

GRID = 9  # 72 / 8


def to_patches(frames):
  """uint8 [..., 72, 72, 3] → [..., 81, 192] (칸 순서: 행 우선)."""
  lead = frames.shape[:-3]
  p = frames.reshape(*lead, GRID, TILE, GRID, TILE, 3)
  p = np.moveaxis(p, -4, -3)  # [..., gy, gx, TILE, TILE, 3]
  return p.reshape(*lead, GRID * GRID, TILE * TILE * 3)


def from_patches(patches):
  """[..., 81, 192] → uint8 [..., 72, 72, 3]."""
  lead = patches.shape[:-2]
  p = patches.reshape(*lead, GRID, GRID, TILE, TILE, 3)
  p = np.moveaxis(p, -3, -4)
  return p.reshape(*lead, GRID * TILE, GRID * TILE, 3)


class TileTokenizer:
  """패치 표. codebook uint8 [V, 192]."""

  def __init__(self, codebook):
    self.codebook = np.asarray(codebook, np.uint8)
    self.lookup = {c.tobytes(): i for i, c in enumerate(self.codebook)}
    self._cb_t = None

  @property
  def vocab(self):
    return len(self.codebook)

  @classmethod
  def load(cls, path='data/tokens/codebook.npy'):
    return cls(np.load(path))

  def encode(self, frames, return_unknown=False):
    """uint8 [..., 72, 72, 3] → int16 [..., 9, 9]. 표에 없는 패치는 가장 가까운 코드."""
    p = to_patches(np.asarray(frames, np.uint8))
    flat = np.ascontiguousarray(p.reshape(-1, p.shape[-1]))
    uniq, inv = np.unique(flat.view(np.dtype((np.void, flat.shape[1]))).ravel(), return_inverse=True)
    uniq = uniq.view(np.uint8).reshape(len(uniq), -1)  # 서로 다른 패치만 표에서 찾는다
    code = np.array([self.lookup.get(u.tobytes(), -1) for u in uniq], np.int64)
    miss = np.flatnonzero(code < 0)
    if len(miss):
      d = ((uniq[miss, None].astype(np.int32) - self.codebook[None].astype(np.int32)) ** 2).sum(-1)
      code[miss] = d.argmin(1)
    ids = code[inv.ravel()].astype(np.int16).reshape(*p.shape[:-2], GRID, GRID)
    n_unknown = int(np.isin(inv.ravel(), miss).sum())
    return (ids, n_unknown) if return_unknown else ids

  def decode(self, ids):
    """정수 [..., 9, 9] (numpy 또는 torch) → uint8 [..., 72, 72, 3] numpy."""
    if isinstance(ids, torch.Tensor):
      ids = ids.cpu().numpy()
    ids = np.asarray(ids)
    p = self.codebook[ids.reshape(*ids.shape[:-2], GRID * GRID)]
    return from_patches(p)

  def decode_torch(self, ids):
    """정수 tensor [..., 9, 9] → float [..., 3, 72, 72] (−1..1), 같은 device. 모델 출력 → WorldModel 프레임."""
    if self._cb_t is None or self._cb_t.device != ids.device:
      self._cb_t = torch.from_numpy(self.codebook).to(ids.device)
    lead = ids.shape[:-2]
    p = self._cb_t[ids.reshape(*lead, GRID * GRID).long()]                    # [..., 81, 192]
    p = p.view(*lead, GRID, GRID, TILE, TILE, 3).movedim(-3, -4)              # [..., gy, TILE, gx, TILE, 3]
    img = p.reshape(*lead, GRID * TILE, GRID * TILE, 3).movedim(-1, -3)       # [..., 3, 72, 72]
    return img.float() / 127.5 - 1


def build(data_dir, out_dir):
  files = list_episodes(data_dir)
  train, _ = split_episodes(files)
  cnt = collections.Counter()
  for f in train:  # 코드북은 학습 에피소드에서만
    p = to_patches(np.load(f)['obs'])
    for row in p.reshape(-1, p.shape[-1]):
      cnt[row.tobytes()] += 1
  codebook = np.stack([np.frombuffer(k, np.uint8) for k, _ in cnt.most_common()])
  out = pathlib.Path(out_dir)
  out.mkdir(parents=True, exist_ok=True)
  np.save(out / 'codebook.npy', codebook)
  tot = sum(cnt.values())
  print(f'codebook {len(codebook)} codes from {tot // 81} frames; top-64 cover {sum(c for _, c in cnt.most_common(64)) / tot:.4f}')
  tok = TileTokenizer(codebook)
  unknown = 0
  for f in files:  # 모든 에피소드 (검증 포함) 토큰 변환. 프레임 외 키는 그대로 복사
    z = dict(np.load(f))
    ids, u = tok.encode(z.pop('obs'), return_unknown=True)
    unknown += u
    z.pop('material', None), z.pop('semantic', None)  # 큰 배열은 원본에서 읽는다
    np.savez_compressed(out / pathlib.Path(f).name, tokens=ids, **z)
  print(f'tokenized {len(files)} episodes -> {out}, unknown patches {unknown}')


def check(data_dir, tok_dir, scen_dir):
  tok = TileTokenizer.load(f'{tok_dir}/codebook.npy')
  _, val = split_episodes(list_episodes(data_dir))
  n = bad = unk = 0
  for f in val:
    obs = np.load(f)['obs']
    ids, u = tok.encode(obs, return_unknown=True)
    bad += int((tok.decode(ids) != obs).any((1, 2, 3)).sum())
    n, unk = n + len(obs), unk + u
  print(f'val: {n} frames, unknown patches {unk}, frames not reproduced exactly {bad}')
  n = bad = unk = 0
  for f in sorted(pathlib.Path(scen_dir).glob('*.npz')):
    fr = np.load(f)['frames']
    ids, u = tok.encode(fr, return_unknown=True)
    bad += int((tok.decode(ids) != fr).any((1, 2, 3)).sum())
    n, unk = n + len(fr), unk + u
  print(f'scenarios: {n} frames, unknown patches {unk}, frames not reproduced exactly {bad}')


def main():
  p = argparse.ArgumentParser()
  p.add_argument('cmd', choices=['build', 'check'])
  p.add_argument('--data_dir', default='data/train')
  p.add_argument('--out_dir', default='data/tokens')
  p.add_argument('--scenarios', default='data/scenarios')
  a = p.parse_args()
  if a.cmd == 'build':
    build(a.data_dir, a.out_dir)
  else:
    check(a.data_dir, a.out_dir, a.scenarios)


if __name__ == '__main__':
  main()
