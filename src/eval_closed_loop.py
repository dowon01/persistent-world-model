"""폐루프 재방문 평가.

재생 평가(eval_revisit.py)는 실제 세계에서 검증한 행동을 그대로 넣는다. 그래서 모델이 처음 보는 곳에 그럴듯한
나무를 그려 경로가 막히면, 기억과 상관없이 실패로 잡힌다. 여기서는 모델이 그린 세계 안에서 길을 찾아 돌아오게 한다.

프로토콜 (재방문 시나리오의 변화 직후 실제 프레임에서 시작, 이후 모델 출력만 사용):
  1. 이탈: 시나리오의 첫 이동 방향으로 나간다. 가려던 칸이 막혀 있으면(모델이 그린 직전 프레임 기준) 다른 방향.
  2. 체류: 바뀐 칸이 시야 밖에 있는 프레임 수가 목표 N이 되도록 무작위로 돌아다닌다.
  3. 복귀: 시야에 들어오는 쪽으로 이동하고, 막히면 돌아간다 (덜 가 본 칸 우선).
  측정: 바뀐 칸이 처음 다시 보이는 프레임. 위치는 모델이 그린 프레임에서 추정한다 (estimate_move_robust, 모델 세계의 좌표).
  복귀가 돌아다니면서 길어지면 실제 N은 목표보다 커질 수 있어 함께 기록한다.

지표: returned (제한 안에 돌아옴), keep (돌아왔을 때 변화 후 재질), keep_all (못 돌아오면 실패로 침),
      n_actual (실제 시야 밖 프레임 수), steps (rollout 길이), detour (복귀에 쓴 스텝 − 최단 거리).
python src/eval_closed_loop.py --model outputs/memory_aligned_v3/last.pt
"""
import argparse
import collections
import csv
import pathlib
import sys

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src.dataset import FrameDataset  # noqa: E402
from src.env import A, CrafterEnv, MOVES, VIEW, tile_patch, world_to_tile  # noqa: E402
from src.eval_revisit import init_state, load_model, load_scenarios  # noqa: E402
from src.models.memory_model import estimate_move_robust, estimate_move_walkable  # noqa: E402
from src.rollout import to_uint8  # noqa: E402
from src.tiles import TileClassifier  # noqa: E402

MOVE_ACTS = list(MOVES)
HX, HY = VIEW[0] // 2, VIEW[1] // 2
RETURN_LIMIT = 80   # 체류가 끝난 뒤 복귀에 허용하는 스텝
LEAVE_LIMIT = 30


def to_view(pos, tile):
  """시야 안으로 들어오는 데 필요한 최소 이동 수 (0이면 보임)."""
  return max(0, abs(tile[0] - pos[0]) - HX) + max(0, abs(tile[1] - pos[1]) - HY)


class Walker:
  """시나리오 하나의 이탈 → 체류 → 복귀 상태 기계. 좌표는 변화 직후 위치 (0, 0) 기준의 상대 좌표."""

  def __init__(self, s, idx):
    c0 = int(s['change_idx'])
    self.s, self.N = s, int(s['N'])
    self.tile = tuple(int(v) for v in (s['tile'] - s['player_pos'][c0]))
    self.pref = next((int(a) for a in s['actions'][c0:] if int(a) in MOVES), MOVE_ACTS[0])
    self.rng = np.random.default_rng(int(s['seed']) + idx)
    self.pos = (0, 0)
    self.phase = 'leave'
    self.out = self.steps = self.leave_steps = self.ret_steps = 0
    self.ret_dist = 0
    self.visits = collections.Counter({(0, 0): 1})
    self.last_move = None
    self.done = False
    self.result = None

  def _next(self, a):
    d = MOVES[a]
    return (self.pos[0] + d[0], self.pos[1] + d[1])

  def action(self, walk):
    """walk: {행동: bool} 모델이 그린 직전 프레임에서 그 방향 칸이 걸을 수 있는가."""
    if self.done:
      return A['noop']
    free = [a for a in MOVE_ACTS if walk[a] and self._next(a) != self.tile]
    if self.phase == 'leave':
      # 바뀐 칸에서 멀어지는 방향을 우선한다
      away = sorted(free, key=lambda a: (a != self.pref, to_view(self._next(a), self.tile) * -1, self.visits[self._next(a)]))
      return away[0] if away else A['noop']
    if self.phase == 'dwell':
      opts = [a for a in free if to_view(self._next(a), self.tile) > 0]
      # 복귀 거리를 늘리면 목표 N을 넘으므로, 남은 프레임이 허용할 때만 멀어진다
      budget = self.N - self.out
      opts = [a for a in opts if to_view(self._next(a), self.tile) <= budget]
      return int(self.rng.choice(opts)) if opts and self.rng.random() < 0.8 else A['noop']
    # 복귀: 시야에 가까워지는 칸, 덜 가 본 칸 우선
    order = sorted(free, key=lambda a: (self.visits[self._next(a)], to_view(self._next(a), self.tile)))
    near = [a for a in order if to_view(self._next(a), self.tile) < to_view(self.pos, self.tile)]
    if near:
      near.sort(key=lambda a: self.visits[self._next(a)])
      if self.visits[self._next(near[0])] <= 1:
        return near[0]
    return order[0] if order else A['noop']

  def update(self, delta, frame, clf):
    """모델이 다음 프레임을 그린 뒤 호출. delta: 추정 이동 (dx, dy)."""
    if self.done:
      return
    self.steps += 1
    self.pos = (self.pos[0] + int(delta[0]), self.pos[1] + int(delta[1]))
    self.visits[self.pos] += 1
    dist = to_view(self.pos, self.tile)
    if self.phase == 'leave':
      self.leave_steps += 1
      if dist > 0:
        self.phase, self.out = 'dwell', 1
      elif self.leave_steps >= LEAVE_LIMIT:
        return self._finish(False)
    elif dist == 0:  # 체류 또는 복귀 중 처음 다시 보임
      tt = world_to_tile(self.pos, self.tile)
      mat = int(clf.classify_patches(tile_patch(frame, tt))[0])
      return self._finish(True, mat)
    else:
      self.out += 1
      if self.phase == 'return':
        self.ret_steps += 1
        if self.ret_steps >= RETURN_LIMIT:
          return self._finish(False)
    if self.phase == 'dwell' and self.out + to_view(self.pos, self.tile) - 1 >= self.N:
      self.phase = 'return'
      self.ret_dist = to_view(self.pos, self.tile)

  def _finish(self, returned, mat=None):
    self.done = True
    self.result = dict(returned=returned, keep=float(mat == int(self.s['after'])) if returned else float('nan'),
                       revert=float(mat == int(self.s['before'])) if returned else float('nan'),
                       n_actual=self.out, steps=self.steps, detour=self.ret_steps + 1 - self.ret_dist if returned else -1)


@torch.no_grad()
def run_group(model, scs, K, dev, clf):
  """같은 N의 시나리오 묶음을 lockstep으로 진행."""
  ctx = np.stack([s['frames'][int(s['change_idx']) - K + 1:int(s['change_idx']) + 1] for s in scs])
  ctx = FrameDataset.to_float(torch.from_numpy(ctx).to(dev))
  state = init_state(model, ctx, scs, [int(s['change_idx']) for s in scs], K, dev)
  prev = ctx[:, -1]
  walkers = [Walker(s, i) for i, s in enumerate(scs)]
  limit = LEAVE_LIMIT + int(scs[0]['N']) + RETURN_LIMIT + 2
  for _ in range(limit):
    if all(w.done for w in walkers):
      break
    walk = {a: (estimate_move_walkable(prev, torch.full((len(scs),), a, device=dev)) != 0).any(1).tolist() for a in MOVE_ACTS}
    acts = [w.action({a: walk[a][i] for a in MOVE_ACTS}) for i, w in enumerate(walkers)]
    acts_t = torch.tensor(acts, device=dev)
    frame, state = model.step(state, acts_t)
    deltas = estimate_move_robust(prev, frame, acts_t).tolist()
    imgs = to_uint8(frame)
    for w, d, img in zip(walkers, deltas, imgs):
      w.update(d, img, clf)
    prev = frame
  for w in walkers:
    if not w.done:
      w._finish(False)
  return [w.result for w in walkers]


class RealEnvModel:
  """검증용: 실제 Crafter를 WorldModel처럼 쓴다. 길찾기와 판정이 맞다면 keep ≈ 1이어야 한다."""

  def __init__(self, scs, dev):
    self.dev = dev
    self.envs, self.scs = [], []
    for s in scs:
      env = CrafterEnv(seed=int(s['seed']), length=10000)
      env.reset()
      env.set_inventory(stone=9, wood=9, sapling=3, wood_pickaxe=1, stone_pickaxe=1)
      frame = None
      for a in s['actions'][:int(s['change_idx'])]:
        frame = env.step(int(a))[0]
      if np.array_equal(frame, s['frames'][int(s['change_idx'])]):  # 재현되는 시나리오만 쓴다
        self.envs.append(env)
        self.scs.append(s)

  def init_context(self, frames, actions=None):
    return None

  def step(self, state, action):
    frames = np.stack([e.step(int(a))[0] for e, a in zip(self.envs, action.tolist())])
    return FrameDataset.to_float(torch.from_numpy(frames).to(self.dev)), None


def main():
  p = argparse.ArgumentParser()
  p.add_argument('--model', required=True, help="체크포인트 경로 또는 'real' (검증용)")
  p.add_argument('--scenarios', default='data/scenarios')
  p.add_argument('--kinds', default='place_stone,place_table')
  p.add_argument('--steps', type=int, default=None, help='diffusion 생성 스텝 수 덮어쓰기')
  p.add_argument('--retrieval', default=None, help='memory 검색 규칙 덮어쓰기 (예: tile, 진단용)')
  p.add_argument('--context', type=int, default=16)
  p.add_argument('--batch', type=int, default=120)
  p.add_argument('--per_cell', type=int, default=None, help='(종류, N)마다 앞에서 이만큼만 (검증용)')
  p.add_argument('--results', default='outputs/results_closed_loop.csv')
  args = p.parse_args()
  dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
  clf = TileClassifier(CrafterEnv(seed=0))
  scs = [s for s in load_scenarios(args.scenarios) if str(s['kind']) in args.kinds.split(',')]
  if args.per_cell:
    seen = collections.Counter()
    keep = []
    for s in scs:
      key = (str(s['kind']), int(s['N']))
      seen[key] += 1
      if seen[key] <= args.per_cell:
        keep.append(s)
    scs = keep
  model, name = None, 'real'
  if args.model != 'real':
    model, name, *_ = load_model(args.model, dev)
    if hasattr(model, 'pos_rule'):
      model.pos_rule = 'robust'  # memory 위치도 길찾기와 같은 판정을 쓴다
    if args.steps:
      model.net.steps = args.steps
      name += f'+steps{args.steps}'
    if args.retrieval:
      model.retrieval = args.retrieval
      name += f'+ret_{args.retrieval}'
    if args.context != 16:  # 4-C: 이미지 한 장 시작
      name += f'+ctx{args.context}'
  byN = collections.defaultdict(list)
  for s in scs:
    byN[int(s['N'])].append(s)
  new = not pathlib.Path(args.results).exists()
  f = open(args.results, 'a', newline='')
  w = csv.DictWriter(f, ['model', 'kind', 'N', 'scenario', 'returned', 'keep', 'revert', 'n_actual', 'steps', 'detour'])
  if new:
    w.writeheader()
  print(f'{name}: N  돌아옴  keep(돌아온 경우)  keep(전체)  revert  실제N  rollout길이  우회')
  for N in sorted(byN):
    rows = []
    for i in range(0, len(byN[N]), args.batch):
      ch = byN[N][i:i + args.batch]
      m = model
      if args.model == 'real':
        m = RealEnvModel(ch, dev)
        print(f'    N={N}: 재현된 시나리오 {len(m.scs)}/{len(ch)}')
        ch = m.scs
        if not ch:
          continue
      for s, r in zip(ch, run_group(m, ch, args.context, dev, clf)):
        rows.append(r)
        w.writerow(dict(model=name, kind=str(s['kind']), N=N, scenario=s['name'], **r))
    f.flush()
    ret = np.array([r['returned'] for r in rows])
    keep = np.array([r['keep'] for r in rows], float)
    print(f'  {N:2d}  {ret.mean():.2f}  {np.nanmean(keep) if ret.any() else float("nan"):.2f}  {np.nan_to_num(keep).mean():.2f}  '
          f'{np.nanmean([r["revert"] for r in rows]) if ret.any() else float("nan"):.2f}  '
          f'{np.mean([r["n_actual"] for r in rows]):.1f}  {np.mean([r["steps"] for r in rows]):.0f}  '
          f'{np.mean([r["detour"] for r in rows if r["returned"]] or [float("nan")]):.1f}', flush=True)
  f.close()


if __name__ == '__main__':
  main()
