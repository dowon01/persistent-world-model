"""memory를 쓰는 WorldModel 래퍼 + 모델이 그린 화면으로 위치 추정.

위치 추정: Crafter에서 이동이 성공하면 월드 뷰가 정확히 한 타일(8px) 밀린다.
  새 프레임이 '직전 프레임을 d만큼 민 모습'과 얼마나 가까운지 타일 단위 오차로 비교해 d를 고른다.
  - 이동 행동일 때 후보 = {제자리, 행동 방향}. 오차 차이가 작으면(풀밭처럼 밀어도 똑같아 보이는 경우) 이동 성공으로 본다.
  - context(실제 프레임)끼리는 행동을 모르므로 후보 = {제자리, 4방향}.
  정답 위치를 쓰지 않으므로 baseline과 같은 정보(프레임 + 행동)만 쓴다.
  oracle_pos를 주면 실제 위치를 쓴다 (상한선 분석용).
"""
import torch

from src.env import MOVES, TILE, VIEW
from src.models.memory import FrameMemory

DIRS = [(0, 0)] + list(MOVES.values())


def tile_errors(prev, nxt, d, trim=0):
  """d만큼 이동했다는 가정에서 nxt와 (밀린) prev의 타일별 MSE 평균 [B].
  nxt 타일 u ↔ prev 타일 u + d. 두 프레임의 플레이어 타일은 뺀다."""
  dx, dy = d
  vx, vy = VIEW
  x0, x1 = max(0, -dx), min(vx, vx - dx)
  y0, y1 = max(0, -dy), min(vy, vy - dy)
  a = nxt[:, :, y0 * TILE:y1 * TILE, x0 * TILE:x1 * TILE]
  b = prev[:, :, (y0 + dy) * TILE:(y1 + dy) * TILE, (x0 + dx) * TILE:(x1 + dx) * TILE]
  B = a.shape[0]
  e = ((a - b) ** 2).reshape(B, 3, y1 - y0, TILE, x1 - x0, TILE).mean((1, 3, 5))  # [B, ty, tx]
  keep = torch.ones_like(e, dtype=torch.bool)
  for cx, cy in [(vx // 2, vy // 2), (vx // 2 - dx, vy // 2 - dy)]:  # nxt의 플레이어, prev 플레이어가 옮겨진 자리
    if x0 <= cx < x1 and y0 <= cy < y1:
      keep[:, cy - y0, cx - x0] = False
  if trim:  # 오차가 가장 큰 타일을 뺀다 (소·좀비처럼 움직이는 물체)
    flat = (e * keep).flatten(1)
    return (flat.sum(1) - flat.topk(trim, 1).values.sum(1)) / (keep.sum((1, 2)) - trim)
  return (e * keep).sum((1, 2)) / keep.sum((1, 2))


def estimate_move(prev, nxt, action=None, margin=1e-3):
  """반환: 추정 이동 [B, 2] (long)."""
  B = prev.shape[0]
  dev = prev.device
  if action is None:
    errs = torch.stack([tile_errors(prev, nxt, d) for d in DIRS], 1)  # [B, 5]
    return torch.tensor(DIRS, device=dev)[errs.argmin(1)]
  out = torch.zeros(B, 2, dtype=torch.long, device=dev)
  for a, d in MOVES.items():
    sel = action == a
    if sel.any():
      stay = tile_errors(prev[sel], nxt[sel], (0, 0))
      move = tile_errors(prev[sel], nxt[sel], d)
      moved = ~(stay + margin < move)  # 애매하면 이동 성공
      out[sel] = moved[:, None].long() * torch.tensor(d, device=dev)
  return out


_TEMPLATES = {}


def estimate_move_walkable(prev, action, blocked_dist=200.0):
  """직전 프레임에서 가려던 칸이 걸을 수 있는 칸이면 이동 성공으로 본다 (Crafter의 실제 이동 규칙).

  화면 밀림 규칙과 달리 모델이 '안 움직인 프레임'을 생성해도 위치가 그대로 진행되고,
  정렬된 memory가 모델을 원래 경로로 되돌릴 수 있다. 정답 위치는 쓰지 않는다 (입력은 모델이 그린 프레임과 행동).
  템플릿과 멀면(blocked_dist 초과, 픽셀당 MSE) 소·좀비 같은 object가 있는 칸으로 보고 막힘으로 판정한다.
  """
  from src.tiles import build_templates
  dev = prev.device
  if dev not in _TEMPLATES:
    ids, temps = build_templates()
    env_names = {i: n for i, n in __import__('src.env', fromlist=['CrafterEnv']).CrafterEnv(seed=0).material_names().items()}
    walk = torch.tensor([env_names[int(i)] in ('grass', 'sand', 'path', 'lava') for i in ids], device=dev)
    _TEMPLATES[dev] = (torch.as_tensor(temps, device=dev).reshape(len(ids), -1), walk)
  flat, walk = _TEMPLATES[dev]
  out = torch.zeros(prev.shape[0], 2, dtype=torch.long, device=dev)
  px = (prev.clamp(-1, 1) + 1) * 127.5
  for a, d in MOVES.items():
    sel = torch.nonzero(action == a)[:, 0]
    if len(sel) == 0:
      continue
    tx, ty = VIEW[0] // 2 + d[0], VIEW[1] // 2 + d[1]
    patch = px[sel][:, :, ty * TILE:(ty + 1) * TILE, tx * TILE:(tx + 1) * TILE].permute(0, 2, 3, 1).reshape(len(sel), -1)
    dist = ((patch[:, None] - flat[None]) ** 2).mean(-1)
    best, k = dist.min(1)
    ok = walk[k] & (best <= blocked_dist)
    out[sel] = ok[:, None].long() * torch.tensor(d, device=dev)
  return out


def estimate_move_robust(prev, nxt, action, margin=1e-3, trim=3):
  """폐루프 평가용 위치 판정. 막힌 칸이면 제자리, 걸을 수 있으면 이동으로 보되,
  움직이는 물체 타일을 빼고도 '제자리'가 뚜렷하게 더 맞을 때만 제자리로 본다 (모델이 안 움직인 프레임을 그린 경우)."""
  out = estimate_move_walkable(prev, action)
  for a, d in MOVES.items():
    sel = torch.nonzero((action == a) & (out != 0).any(1))[:, 0]
    if len(sel):
      stay = tile_errors(prev[sel], nxt[sel], (0, 0), trim)
      move = tile_errors(prev[sel], nxt[sel], d, trim)
      out[sel[stay + margin < move]] = 0
  return out


def action_delta(action):
  d = torch.zeros(action.shape[0], 2, dtype=torch.long, device=action.device)
  for a, v in MOVES.items():
    d[action == a] = torch.tensor(v, device=action.device)
  return d


class MemoryWorldModel:

  def __init__(self, net, mode, oracle_pos=None, retrieval='overlap'):
    self.net, self.mode, self.K = net, mode, net.context
    self.retrieval = retrieval  # FrameMemory rule
    self.pos_rule = 'shift'     # shift: 화면 밀림, walkable: 가려던 칸이 걸을 수 있는지, robust: 둘을 결합 (폐루프 평가)
    self.oracle_pos = oracle_pos  # [B, T, 2] 실제 위치 (init_context에 준 프레임부터) 또는 None
    self.use_oracle = oracle_pos is not None  # 평가 하네스가 배치마다 oracle_pos를 채운다

  @torch.no_grad()
  def init_context(self, frames, actions=None):
    B, k = frames.shape[:2]
    mem = FrameMemory(self.mode, exclude_last=self.K, rule=self.retrieval)
    pos = torch.zeros(B, 2, dtype=torch.long, device=frames.device)
    self.t = 0
    if self.oracle_pos is not None:
      pos = self.oracle_pos[:, 0].clone()
    mem.write(frames[:, 0], pos)
    for i in range(1, k):
      self.t += 1
      pos = self.oracle_pos[:, i].clone() if self.oracle_pos is not None else \
          pos + estimate_move(frames[:, i - 1], frames[:, i])
      mem.write(frames[:, i], pos)
    ctx = frames[:, -self.K:]
    if ctx.shape[1] < self.K:
      ctx = torch.cat([ctx[:, :1].expand(-1, self.K - ctx.shape[1], -1, -1, -1), ctx], 1)
    return dict(ctx=ctx, mem=mem, pos=pos)

  @torch.no_grad()
  def step(self, state, action):
    ctx, mem, pos = state['ctx'], state['mem'], state['pos']
    query = pos + action_delta(action)  # 다음 프레임의 예상 위치 (학습 때와 같은 규칙, src/memory_index.py)
    extra = mem.read(query, current=pos)
    with torch.autocast('cuda', torch.bfloat16, enabled=ctx.is_cuda):
      nxt = self.net(ctx, action, extra=extra).float().clamp(-1, 1)
    self.t += 1
    if self.oracle_pos is not None:
      pos = self.oracle_pos[:, self.t].clone()
    else:
      est = {'walkable': lambda: estimate_move_walkable(ctx[:, -1], action),
             'robust': lambda: estimate_move_robust(ctx[:, -1], nxt, action),
             'shift': lambda: estimate_move(ctx[:, -1], nxt, action)}[self.pos_rule]
      pos = pos + est()
    mem.write(nxt, pos)
    return nxt, dict(ctx=torch.cat([ctx[:, 1:], nxt[:, None]], 1), mem=mem, pos=pos)
