"""Phase 4-D 데이터 수집: Procgen miner (memory 분포 모드). conda env `procgen`에서 실행 (pcwm에는 procgen이 없다).

에피소드 파일 (data/procgen_miner/<split>/ep{번호:06d}.npz):
  obs     uint8 [T+1, 64, 64, 3]   에피소드 첫 관측부터 (gym3는 끝난 에피소드의 마지막 관측을 주지 않으므로 마지막 행동은 버린다)
  action  uint8 [T]                procgen 행동 번호 (obs[t] → obs[t+1]). 라벨은 분석에만 쓴다 (4-B와 같음)
  reward  float32 [T]
  level   int32                    이 에피소드의 레벨 seed (재현·분기 재생용)
행동: miner에서 실제로 다른 효과를 내는 5개만 쓴다 (noop 4, 왼쪽 1, 오른쪽 7, 위 5, 아래 3).
  대각선은 좌우와 같고 9~14는 noop과 같다 (같은 상태에서 15개 행동을 하나씩 실행해 프레임 비교).
정책: 행동을 1~6스텝 반복하는 무작위 이동 (noop 10%) + 확률 0.15로 '최근 이동 되짚기' (최근 2~20개 이동을 역순으로)
  → 떠났다 돌아오는 전이가 학습 데이터에 들어가게 한다 (Crafter 데이터의 policies.py와 같은 목적).
  + 죽음 회피 (--lookahead L): 행동마다 상태를 저장하고 그 행동 + noop (L-1)번을 미리 실행해 에피소드가 끝나면
    다른 행동을 고른다. 없으면 noop 쪽 계획대로. 회피 없이는 대부분 바위에 깔려 끝나 에피소드 길이 중앙값 61.
    env 내부 접근은 수집 정책에만 쓴다 (Crafter 스크립트 정책이 인벤토리를 직접 넣는 것과 같은 수준).
레벨: 학습 0~ , 검증 1,000,000~ , 시나리오는 2,000,000~ (겹치지 않음). 에피소드마다 레벨을 하나씩 정해 따로 실행한다.
python src/collect_procgen.py --split train --episodes 1200 --workers 12
"""
import argparse
import multiprocessing as mp
import pathlib

import numpy as np

NOOP, LEFT, RIGHT, UP, DOWN = 4, 1, 7, 5, 3
MOVES = [LEFT, RIGHT, UP, DOWN]
OPPOSITE = {LEFT: RIGHT, RIGHT: LEFT, UP: DOWN, DOWN: UP}
LEVEL_BASE = {'train': 0, 'val': 1_000_000}


def make_env(level, game='miner'):
  from procgen import ProcgenGym3Env
  return ProcgenGym3Env(num=1, env_name=game, start_level=int(level), num_levels=1, distribution_mode='memory', rand_seed=int(level))


class Policy:
  """반복 무작위 이동 + 되짚기."""

  def __init__(self, rng):
    self.rng, self.plan, self.hist = rng, [], []

  def act(self):
    if not self.plan:
      r = self.rng.random()
      if r < 0.15 and len(self.hist) >= 2:
        k = int(self.rng.integers(2, min(20, len(self.hist)) + 1))
        self.plan = [OPPOSITE[a] for a in reversed(self.hist[-k:])]
      elif r < 0.25:
        self.plan = [NOOP] * int(self.rng.integers(1, 4))
      else:
        self.plan = [int(self.rng.choice(MOVES))] * int(self.rng.integers(1, 7))
    a = self.plan.pop(0)
    if a != NOOP:
      self.hist = (self.hist + [a])[-40:]
    return a


def ends(env, state, seq):
  """state에서 seq를 실행하면 에피소드가 끝나는가. 실행 후 state로 되돌린다."""
  env.callmethod('set_state', state)
  dead = False
  for a in seq:
    env.act(np.array([a]))
    if env.observe()[2][0]:
      dead = True
      break
  env.callmethod('set_state', state)
  return dead


def run_episode(args):
  split, idx, out, max_len, game, look = args
  path = pathlib.Path(out) / f'ep{idx:06d}.npz'
  if path.exists():
    return idx, -1
  level = LEVEL_BASE[split] + idx
  env = make_env(level, game)
  pol = Policy(np.random.default_rng(level))
  obs, acts, rews = [env.observe()[1]['rgb'][0].copy()], [], []
  for _ in range(max_len):
    a = pol.act()
    if look:
      st = env.callmethod('get_state')
      if ends(env, st, [a] + [NOOP] * (look - 1)):
        for b in pol.rng.permutation([NOOP] + MOVES):
          if b != a and not ends(env, st, [int(b)] + [NOOP] * (look - 1)):
            a, pol.plan = int(b), []
            break
    env.act(np.array([a]))
    rew, o, first = env.observe()
    if first[0]:                      # 에피소드 끝 (죽음·출구·시간 제한): 마지막 행동의 결과 프레임은 없다
      break
    obs.append(o['rgb'][0].copy())
    acts.append(a)
    rews.append(float(rew[0]))
  np.savez_compressed(path, obs=np.array(obs, np.uint8), action=np.array(acts, np.uint8),
                      reward=np.array(rews, np.float32), level=np.int32(level))
  return idx, len(acts)


def main():
  p = argparse.ArgumentParser()
  p.add_argument('--split', default='train', choices=list(LEVEL_BASE))
  p.add_argument('--episodes', type=int, default=1200)
  p.add_argument('--start', type=int, default=0)
  p.add_argument('--max_len', type=int, default=1000)
  p.add_argument('--game', default='miner')
  p.add_argument('--out', default=None)
  p.add_argument('--workers', type=int, default=12)
  p.add_argument('--lookahead', type=int, default=4, help='죽음 회피 미리보기 스텝 (0 = 끔)')
  args = p.parse_args()
  out = pathlib.Path(args.out or f'data/procgen_{args.game}/{args.split}')
  out.mkdir(parents=True, exist_ok=True)
  jobs = [(args.split, i, str(out), args.max_len, args.game, args.lookahead) for i in range(args.start, args.start + args.episodes)]
  lens = []
  with mp.Pool(args.workers) as pool:
    for i, n in pool.imap_unordered(run_episode, jobs):
      if n >= 0:
        lens.append(n)
      if len(lens) % 100 == 0 and lens:
        print(f'{len(lens)} episodes, frames {sum(lens)}, mean len {np.mean(lens):.0f}', flush=True)
  if lens:
    print(f'done {len(lens)} episodes, transitions {sum(lens)}, len min/median/max {min(lens)}/{int(np.median(lens))}/{max(lens)}')


if __name__ == '__main__':
  main()
