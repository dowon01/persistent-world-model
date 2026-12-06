"""Phase 4-D 재방문 시나리오 (miner, conda env `procgen`). Crafter src/scenarios.py와 같은 구조, 변화 = 흙 파기.

시나리오 하나 = 실제 env에서 실행·검증된 행동 시퀀스와 실제 프레임.
  1. warm-up: 성공한 이동 16스텝 이상 (context 16장 확보)
  2. 변화 (dig): 옆 칸이 흙이면 들어갔다 (파냄) 돌아온다 → 그 칸이 빈칸. control: 옆 흙 칸을 그대로 둔다 (같은 왕복 대신 noop 2번)
  3. 이탈: 그 칸이 시야 밖으로 나갈 때까지 한 방향으로 이동. 시야 = 온전히 보이는 칸 (플레이어 기준 ±3칸, 7×7).
     9×9 토큰 격자의 가장자리 줄은 반 칸(4px)만 보여 판정할 수 없으므로 '보임'에서 뺀다 (반만 보이는 동안도 시야 밖으로 센다)
  4. 체류: 칸이 다시 보이지 않는 이동·noop으로 N을 맞춘다 (N = 칸이 연속으로 시야 밖인 프레임 수)
  5. 복귀: 성공한 이동을 역순으로
모든 이동은 실제로 성공해야 한다 (화면이 행동 방향으로 8px 밀림, 픽셀 판정). 막히거나 죽으면 버린다.
  (평가 대응표가 '성공한 이동'의 latent라서)
위치 = 픽셀 판정 이동의 누적 (실제 카메라 좌표, 상대). 평가의 정답 위치(oracle)로만 쓴다.
흙 판정 = 흙 템플릿과 픽셀이 같음 (data/procgen_miner/templates.npz, 학습 프레임 최빈 패치). 측정 시점에 실제 칸이 흙이 아니어야 (dig) / 흙이어야 (control) 유효.
python src/scenarios_miner.py --per_cell 60
"""
import argparse
import multiprocessing as mp
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src.collect_procgen import DOWN, LEFT, MOVES, NOOP, OPPOSITE, RIGHT, UP, ends, make_env  # noqa: E402

NS = [1, 2, 3, 4, 8, 16, 32, 64]
KINDS = ['dig', 'control']
LEVEL_BASE = 2_000_000
DELTA = {LEFT: (-1, 0), RIGHT: (1, 0), UP: (0, -1), DOWN: (0, 1), NOOP: (0, 0)}
DIRT = np.load(pathlib.Path(__file__).resolve().parents[1] / 'data/procgen_miner/templates.npz')['dirt']


class Failed(Exception):
  pass


def cell(frame, dx, dy):
  """플레이어 기준 (dx, dy) 칸의 8×8 패치 (64×64 프레임, 칸 격자는 4px 어긋남). |dx|, |dy| ≤ 3만 온전한 칸."""
  y0, x0 = 28 + 8 * dy, 28 + 8 * dx
  return frame[y0:y0 + 8, x0:x0 + 8]


def is_dirt(frame, dx, dy):
  return np.array_equal(cell(frame, dx, dy), DIRT)


def pixel_move(f0, f1):
  """화면이 몇 칸 밀렸나 → 플레이어 이동 (dx, dy) (8px 단위 후보 중 겹침 MSE 최소)."""
  a, b = f0.astype(np.float32), f1.astype(np.float32)
  best, arg = None, (0, 0)
  for dx, dy in DELTA.values():
    A = a[max(0, 8 * dy):64 + min(0, 8 * dy), max(0, 8 * dx):64 + min(0, 8 * dx)]
    B = b[max(0, -8 * dy):64 - max(0, 8 * dy), max(0, -8 * dx):64 - max(0, 8 * dx)]
    e = ((A - B) ** 2).mean()
    if best is None or e < best:
      best, arg = e, (dx, dy)
  return np.array(arg)


class Runner:

  def __init__(self, env):
    self.env = env
    self.frames, self.actions, self.pos = [env.observe()[1]['rgb'][0].copy()], [], [np.zeros(2, int)]

  def step(self, a, must_move=None):
    """must_move: True면 행동 방향으로 실제로 움직여야, False면 안 움직여야 한다."""
    self.env.act(np.array([a]))
    _, o, first = self.env.observe()
    if first[0]:
      raise Failed('died')
    f = o['rgb'][0].copy()
    mv = pixel_move(self.frames[-1], f)
    if must_move is True and tuple(mv) != DELTA[a]:
      raise Failed('blocked')
    if must_move is False and mv.any():
      raise Failed('moved')
    self.frames.append(f)
    self.actions.append(a)
    self.pos.append(self.pos[-1] + mv)
    return mv

  def safe(self, a, look=6):
    st = self.env.callmethod('get_state')
    return not ends(self.env, st, [a] + [NOOP] * (look - 1))

  def try_move(self, a):
    """a 방향 이동이 안전하고 실제로 성공하면 True (실패하면 상태를 되돌림)."""
    if not self.safe(a):
      return False
    st = self.env.callmethod('get_state')
    n = len(self.frames)
    try:
      self.step(a, must_move=True)
      return True
    except Failed:
      self.env.callmethod('set_state', st)
      del self.frames[n:], self.actions[n - 1:], self.pos[n:]
      return False


def in_view(pos, tile):
  d = np.asarray(tile) - np.asarray(pos)
  return abs(d[0]) <= 3 and abs(d[1]) <= 3


def generate(args):
  kind, N, idx, K = args
  level = LEVEL_BASE + (KINDS.index(kind) * len(NS) + NS.index(N)) * 100_000 + idx
  rng = np.random.default_rng(level)
  env = make_env(level)
  run = Runner(env)
  try:
    while len(run.frames) < K + 1 + int(rng.integers(0, 6)):        # warm-up: 성공한 이동만
      if not any(run.try_move(int(a)) for a in rng.permutation(MOVES)):
        raise Failed('stuck')
    # 변화: 옆 흙 칸
    cand = [a for a in rng.permutation(MOVES) if is_dirt(run.frames[-1], *DELTA[int(a)])]
    if not cand:
      raise Failed('no dirt')
    a = int(cand[0])
    home = run.pos[-1].copy()
    tile = home + np.array(DELTA[a])
    if kind == 'dig':
      if not run.try_move(a):
        raise Failed('dig blocked')
      if not run.try_move(OPPOSITE[a]):
        raise Failed('dig return blocked')
      if is_dirt(run.frames[-1], *DELTA[a]):
        raise Failed('still dirt')
    else:
      for _ in range(2):
        if not run.safe(NOOP):
          raise Failed('unsafe noop')
        run.step(NOOP, must_move=False)
      if not is_dirt(run.frames[-1], *DELTA[a]):
        raise Failed('dirt gone')
    change_idx = len(run.frames) - 1
    # 이탈: 칸에서 멀어지는 방향 (반대 방향부터 시도)
    path = []
    for b in [OPPOSITE[a]] + [int(m) for m in rng.permutation(MOVES) if int(m) not in (a, OPPOSITE[a])]:
      path = []
      while in_view(run.pos[-1], tile):
        if not run.try_move(b):
          break
        path.append(b)
      if not in_view(run.pos[-1], tile):
        break
      for c in reversed(path):
        if not run.try_move(OPPOSITE[c]):
          raise Failed('leave reset')
      path = []
    if in_view(run.pos[-1], tile):
      raise Failed('cannot leave')
    last_visible_idx = len(run.frames) - 2
    # 체류: 1 + D + S = N (Crafter와 같은 셈법)
    D = S = 0
    dwell = []
    while 1 + D + S < N:
      opts = [int(m) for m in rng.permutation(MOVES) if not in_view(run.pos[-1] + np.array(DELTA[int(m)]), tile)]
      moved = False
      if 1 + D + S + 2 <= N and rng.random() < 0.8:
        for m in opts:
          if run.try_move(m):
            dwell.append(m)
            moved = True
            break
      if moved:
        D, S = D + 1, S + 1
      else:
        if not run.safe(NOOP):
          raise Failed('unsafe noop')
        run.step(NOOP, must_move=False)
        D += 1
    for c in reversed(path + dwell):                                 # 복귀
      if not run.try_move(OPPOSITE[c]):
        raise Failed('return blocked')
    if not np.array_equal(run.pos[-1], home):
      raise Failed('not home')
    final_idx = len(run.frames) - 1
  except Failed as e:
    return None, str(e)
  pos = np.array(run.pos)
  vis = np.array([in_view(p, tile) for p in pos])
  first_back = change_idx + int(np.flatnonzero(~vis[change_idx:])[0]) + N
  if int((~vis[change_idx:]).sum()) != N or not vis[first_back] or vis[first_back - 1]:
    return None, 'N mismatch'
  d = tile - pos[first_back]
  dirt_back = is_dirt(run.frames[first_back], *d) if max(abs(d)) <= 3 else None
  if dirt_back is None or dirt_back != (kind == 'control'):
    return None, 'tile state at back'
  return dict(kind=kind, N=N, level=level, K=K, frames=np.array(run.frames, np.uint8), actions=np.array(run.actions, np.uint8),
              pos=pos.astype(np.int16), tile=tile.astype(np.int16), change_idx=change_idx, last_visible_idx=last_visible_idx,
              first_back_idx=first_back, final_idx=final_idx), 'ok'


def main():
  p = argparse.ArgumentParser()
  p.add_argument('--out_dir', default='data/procgen_miner_scenarios')
  p.add_argument('--per_cell', type=int, default=60)
  p.add_argument('--context', type=int, default=16)
  p.add_argument('--workers', type=int, default=12)
  a = p.parse_args()
  out = pathlib.Path(a.out_dir)
  out.mkdir(parents=True, exist_ok=True)
  with mp.Pool(a.workers) as pool:
    for kind in KINDS:
      for N in NS:
        got, idx, why = 0, 0, {}
        while got < a.per_cell and idx < a.per_cell * 40:
          jobs = [(kind, N, i, a.context) for i in range(idx, idx + a.per_cell * 2)]
          idx += len(jobs)
          for sc, w in pool.imap(generate, jobs):
            why[w] = why.get(w, 0) + 1
            if sc is not None and got < a.per_cell:
              np.savez_compressed(out / f'{kind}_N{N:02d}_{got:03d}.npz', **sc)
              got += 1
        print(kind, N, got, why, flush=True)


if __name__ == '__main__':
  main()
