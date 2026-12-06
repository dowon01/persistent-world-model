"""4-D 토크나이저 점검: 카메라가 정확히 한 칸(8px) 움직인 연속 프레임 쌍에서, 겹치는 칸의 토큰이 그대로 옮겨 가는 비율.
칸 지도 memory는 칸마다 토큰을 저장하므로, 같은 내용의 칸이 위치만 바뀌어도 같은 코드를 받아야 한다.
쌍 고르기: 픽셀로 (dx, dy) ∈ {(±8,0),(0,±8)} 밀었을 때 겹치는 영역이 정확히 같은 전이 (플레이어 칸 등 바뀐 칸이 있으면 제외되지 않도록 칸 단위로 비교).
비교: 두 프레임의 픽셀 패치가 같은 칸만 대상으로, 토큰이 같은 비율 (가장자리 반 칸 토큰 제외).
python scripts/check_vq_shift.py [토큰 폴더, 기본 data/procgen_miner_tokens (vqvae_miner)]
"""
import glob
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))


def main():
  tdir = sys.argv[1] if len(sys.argv) > 1 else 'data/procgen_miner_tokens'
  files = sorted(glob.glob('data/procgen_miner/val/*.npz'))
  same = tot = pairs = 0
  stat = {'interior_same_px': 0, 'interior_same_tok': 0}
  for f in files:
    obs = np.pad(np.load(f)['obs'], ((0, 0), (4, 4), (4, 4), (0, 0)))           # 72×72, 칸 격자 정렬
    tok = np.load(f.replace('data/procgen_miner/', tdir.rstrip('/') + '/').replace('.npz', '.npy')).astype(int)
    P = obs.reshape(len(obs), 9, 8, 9, 8, 3).transpose(0, 1, 3, 2, 4, 5).reshape(len(obs), 9, 9, -1)
    for t in range(len(obs) - 1):
      for dx, dy in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
        # 다음 프레임의 칸 (y, x) = 이번 프레임의 칸 (y+dy, x+dx) (카메라가 (dx, dy)칸 이동)
        ys, xs = slice(max(0, -dy), 9 - max(0, dy)), slice(max(0, -dx), 9 - max(0, dx))
        ys0, xs0 = slice(max(0, dy), 9 + min(0, dy)), slice(max(0, dx), 9 + min(0, dx))
        a, b = P[t][ys0, xs0], P[t + 1][ys, xs]
        eq = (a == b).all(-1)
        if eq[1:-1, 1:-1].mean() < 0.9:     # 이 방향 이동이 아님
          continue
        pairs += 1
        ta, tb = tok[t][ys0, xs0], tok[t + 1][ys, xs]
        inner = np.zeros_like(eq)
        inner[1:-1, 1:-1] = True
        m = eq & inner
        stat['interior_same_px'] += int(m.sum())
        stat['interior_same_tok'] += int((ta == tb)[m].sum())
  print(f'한 칸 이동 쌍 {pairs}, 픽셀이 같은 안쪽 칸 {stat["interior_same_px"]}, 그중 토큰도 같음 {stat["interior_same_tok"] / max(1, stat["interior_same_px"]):.4f}')


if __name__ == '__main__':
  main()
