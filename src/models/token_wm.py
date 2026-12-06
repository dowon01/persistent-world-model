"""Phase 4-A: 토큰 dynamics (MaskGIT transformer) + 칸별 토큰 memory.

입력: 과거 K프레임 토큰 [B, K, 9, 9] (칸 단위 정확 코드북, src/tokenizer.py) + 행동 → 다음 프레임 토큰 [B, 9, 9].
  ① 전체 attention: (K+1)×81 토큰이 서로를 모두 본다 (K=4 405개, K=16 1,377개라 분리 attention의 효율 이득이 작음)
  ② 행동 조건: 예측할 프레임의 81개 토큰 입력에 행동 임베딩을 더한다 (Genie가 latent action을 넣는 방식, 4-B에서 그대로 교체)
  ③ MaskGIT: 예측 프레임 토큰 일부를 [MASK]로 가리고 맞히는 cross-entropy (비율 = cos(π/2·u), u ~ U(0,1)).
     생성은 전부 가린 상태에서 확신도 높은 토큰부터 steps번에 나눠 채운다 (greedy: 가장 확률 높은 토큰)
  ④ memory: 다음 시야 9×7칸마다 그 칸의 가장 최근 토큰 + 나이를, 그 칸을 예측하는 토큰 입력에 더한다
     (Phase 1~3의 채널 concat과 같은 정렬 구조). 출처(실제/상상) 임베딩은 0으로 두고 학습하지 않는다 (자리만)
"""
import math

import torch
import torch.nn.functional as F
from torch import nn

from src.env import VIEW, VIEW_OFFSET

GRID = 9
NT = GRID * GRID                   # 프레임당 토큰 81
NV = VIEW[0] * VIEW[1]             # 월드 시야 칸 63 (위 7줄)
AGE_BINS = [1, 2, 3, 4, 8, 16, 32, 64]  # 나이 구간 경계: 1, 2, 3, 4, 5–8, 9–16, 17–32, 33–64, 65+ → 구간 번호 1..9 (0 = 비어 있음)


def age_bucket(age):
  """나이 (스텝, 정수 tensor) → 구간 번호. age ≤ 0이면 0 (비어 있음)."""
  b = torch.bucketize(age.clamp(min=1), torch.tensor(AGE_BINS, device=age.device), right=False) + 1
  return torch.where(age > 0, b, torch.zeros_like(b))


class Block(nn.Module):

  def __init__(self, d, heads):
    super().__init__()
    self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
    self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
    self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
    self.heads = heads

  def forward(self, x):
    B, L, D = x.shape
    q, k, v = self.qkv(self.n1(x)).view(B, L, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
    a = F.scaled_dot_product_attention(q, k, v)                     # 전체 attention (마스크 없음)
    x = x + self.proj(a.transpose(1, 2).reshape(B, L, D))
    return x + self.mlp(self.n2(x))


class TokenDynamics(nn.Module):

  def __init__(self, vocab, context=4, dim=384, layers=10, heads=8, num_actions=17, memory=False, steps=8, mem_cells=NV):
    super().__init__()
    self.vocab, self.context, self.memory, self.steps = vocab, context, memory, steps
    self.mem_cells = mem_cells                                       # memory를 더하는 앞쪽 칸 수 (Crafter 63 = 위 7줄, 4-D miner 81 = 전부)
    self.mask_id = vocab                                             # [MASK]
    self.tok = nn.Embedding(vocab + 1, dim)
    self.pos_s = nn.Parameter(torch.zeros(NT, dim))                  # 칸 위치
    self.pos_t = nn.Parameter(torch.zeros(context + 1, dim))         # 프레임 위치 (마지막 = 예측 프레임)
    self.act = nn.Embedding(num_actions, dim)
    if memory:
      self.mem_tok = nn.Embedding(vocab + 1, dim)                    # 마지막 = 비어 있음
      self.mem_age = nn.Embedding(len(AGE_BINS) + 2, dim)
      self.mem_src = nn.Embedding(2, dim)                            # 출처 자리: 0으로 고정, 학습 안 함
      nn.init.zeros_(self.mem_src.weight)
      self.mem_src.weight.requires_grad_(False)
    self.blocks = nn.ModuleList([Block(dim, heads) for _ in range(layers)])
    self.norm = nn.LayerNorm(dim)
    self.head = nn.Linear(dim, vocab)
    nn.init.normal_(self.pos_s, std=0.02)
    nn.init.normal_(self.pos_t, std=0.02)

  def forward(self, ctx, target_in, action, mem=None):
    """ctx [B, K, 81] long, target_in [B, 81] long ([MASK] 포함), action [B] long,
    mem = (토큰 [B, 63] long, 비어 있으면 vocab; 나이 [B, 63] long; 출처 [B, 63] long) 또는 None → logits [B, 81, vocab]."""
    B, K, _ = ctx.shape
    x = self.tok(torch.cat([ctx, target_in[:, None]], 1))           # [B, K+1, 81, d]
    x = x + self.pos_s + self.pos_t[-K - 1:, None]
    tgt = x[:, -1] + self.act(action)[:, None]                       # ② 행동은 예측 프레임 토큰에만
    if self.memory and mem is not None:                              # ④ 같은 칸 위치에 memory를 더한다 (위 7줄)
      m_tok, m_age, m_src = mem
      m = self.mem_tok(m_tok) + self.mem_age(age_bucket(m_age)) + self.mem_src(m_src)
      tgt = torch.cat([tgt[:, :self.mem_cells] + m, tgt[:, self.mem_cells:]], 1)
    x = torch.cat([x[:, :-1].flatten(1, 2), tgt], 1)                 # [B, (K+1)·81, d]
    for blk in self.blocks:
      x = blk(x)
    return self.head(self.norm(x[:, -NT:]))

  def loss(self, ctx, target, action, mem=None, weight=None, generator=None):
    """③ MaskGIT 손실. target [B, 81], weight [B, 81] (바뀐 칸 가중치) → 가려진 토큰의 가중 CE 평균."""
    B = target.shape[0]
    r = torch.cos(math.pi / 2 * torch.rand(B, 1, device=target.device, generator=generator))  # 가리는 비율
    score = torch.rand(B, NT, device=target.device, generator=generator)
    n = (r * NT).ceil().clamp(min=1)
    masked = score.argsort(1).argsort(1) < n                         # 무작위 n개
    logits = self(ctx, torch.where(masked, self.mask_id, target), action, mem)
    ce = F.cross_entropy(logits.float().transpose(1, 2), target, reduction='none')  # [B, 81]
    w = masked.float() * (1 if weight is None else weight)
    return (ce * w).sum() / masked.sum(), (logits.argmax(-1) == target)[masked].float().mean()

  @torch.no_grad()
  def generate(self, ctx, action, mem=None):
    """greedy MaskGIT: 전부 가린 뒤 steps번에 걸쳐, 남은 [MASK] 중 확신도 높은 것부터 채운다 → [B, 81]."""
    B = ctx.shape[0]
    cur = torch.full((B, NT), self.mask_id, dtype=torch.long, device=ctx.device)
    for s in range(1, self.steps + 1):
      logits = self(ctx, cur, action, mem).float()
      prob, pred = logits.softmax(-1).max(-1)                        # [B, 81]
      still = cur == self.mask_id
      keep_masked = int(NT * math.cos(math.pi / 2 * s / self.steps))  # 이번 단계 뒤에도 가려 둘 수
      conf = torch.where(still, prob, torch.full_like(prob, float('inf')))  # 이미 채운 토큰은 그대로
      rank = conf.argsort(1).argsort(1)                              # 확신도 낮은 순위
      fill = still & (rank >= keep_masked)
      cur = torch.where(fill, pred, cur)
    return cur


class TileMapMemory:
  """④ 칸별 토큰 memory (배치). 월드 좌표 지도에 칸마다 가장 최근 토큰과 그 시각을 저장한다.
  쓰기: 프레임 토큰의 월드 시야 9×7칸 (플레이어 칸 제외, src/models/memory.py tile 규칙과 같음).
  읽기: 다음 시야 위치 query에서 칸마다 (토큰, 나이 = 지금 시각 − 본 시각). 본 적 없으면 (vocab, 0).
  좌표는 상대 좌표도 되도록 지도 가운데를 원점으로 둔다."""

  def __init__(self, B, vocab, device, size=512):
    self.vocab, self.SIZE = vocab, size                              # 평가는 추정(상대) 좌표라 넉넉히, 학습 사전 계산은 실제 좌표라 작게
    self.tok = torch.full((B, size, size), vocab, dtype=torch.long, device=device)
    self.time = torch.full((B, size, size), -1, dtype=torch.long, device=device)
    self.src = torch.zeros(B, size, size, dtype=torch.long, device=device)
    self.t = 0                                                       # 지금까지 쓴 프레임 수
    vy, vx = torch.meshgrid(torch.arange(VIEW[1], device=device), torch.arange(VIEW[0], device=device), indexing='ij')
    self.off = torch.stack([vx, vy], -1).view(-1, 2) - torch.as_tensor(VIEW_OFFSET, device=device)  # [63, 2] 시야 칸 → 월드 차
    self.center = (VIEW[1] // 2) * VIEW[0] + VIEW[0] // 2
    self.b = torch.arange(B, device=device)[:, None]

  def _idx(self, pos):
    w = pos[:, None] + self.off + self.SIZE // 2                     # [B, 63, 2]
    return w[..., 0].clamp(0, self.SIZE - 1), w[..., 1].clamp(0, self.SIZE - 1)

  def write(self, tokens, pos, source=0):
    """tokens [B, 81], pos [B, 2] 월드(또는 상대) 좌표."""
    x, y = self._idx(pos)
    keep = torch.ones(NV, dtype=torch.bool, device=tokens.device)
    keep[self.center] = False                                        # 플레이어 칸은 쓰지 않는다
    xs, ys = x[:, keep], y[:, keep]
    self.tok[self.b, ys, xs] = tokens[:, :NV][:, keep]
    self.time[self.b, ys, xs] = self.t
    self.src[self.b, ys, xs] = source
    self.t += 1

  def read(self, query):
    """query [B, 2] → (토큰 [B, 63], 나이 [B, 63], 출처 [B, 63]). 나이는 다음 프레임 시각(t) 기준, 최소 1."""
    x, y = self._idx(query)
    tm = self.time[self.b, y, x]
    has = tm >= 0
    tok = torch.where(has, self.tok[self.b, y, x], torch.full_like(tm, self.vocab))
    age = torch.where(has, self.t - tm, torch.zeros_like(tm))
    return tok, age, torch.where(has, self.src[self.b, y, x], torch.zeros_like(tm))


class TokenWorldModel:
  """WorldModel 래퍼: 프레임 (−1..1) ↔ 토큰. 평가 하네스는 프레임만 주고받는다."""

  def __init__(self, net, tokenizer):
    self.net, self.tokz, self.K = net, tokenizer, net.context
    self.act2lat = self.lat2move = None                              # 4-B: 실제 행동 → latent 대응표, latent → 이동 행동

  def _cond(self, action):
    """하네스의 행동 → (dynamics에 넣을 행동, memory 위치·이동 판정에 쓸 이동 행동).
    4-A: 둘 다 실제 행동. 4-B: latent = act2lat[행동], 이동 = lat2move[latent] (라벨 없이 만든 표)."""
    if self.act2lat is None:
      return action, action
    lat = self.act2lat.to(action.device)[action]
    return lat, self.lat2move.to(action.device)[lat]

  def encode(self, frames):
    """float [..., 3, 72, 72] (−1..1) → long [..., 81] (같은 device)."""
    u8 = ((frames.detach().float().clamp(-1, 1) + 1) * 127.5).round().byte().movedim(-3, -1).cpu().numpy()
    ids = self.tokz.encode(u8)
    return torch.from_numpy(ids.astype('int64')).to(frames.device).flatten(-2)

  def decode(self, ids):
    return self.tokz.decode_torch(ids.view(*ids.shape[:-1], GRID, GRID))

  def _ctx(self, toks):
    if toks.shape[1] < self.K:
      toks = torch.cat([toks[:, :1].expand(-1, self.K - toks.shape[1], -1), toks], 1)
    return toks[:, -self.K:]

  @torch.no_grad()
  def init_context(self, frames, actions=None):
    return dict(ctx=self._ctx(self.encode(frames)))

  @torch.no_grad()
  def step(self, state, action):
    action, _ = self._cond(action)
    with torch.autocast('cuda', torch.bfloat16, enabled=state['ctx'].is_cuda):
      nxt = self.net.generate(state['ctx'], action)
    return self.decode(nxt), dict(ctx=torch.cat([state['ctx'][:, 1:], nxt[:, None]], 1))


class TokenMemoryWorldModel(TokenWorldModel):
  """+ 칸별 토큰 memory. 위치는 Phase 1~3과 같다: context(실제 프레임)는 화면 밀림으로 추정, 상상 중에는 pos_rule.
  memory 내용은 받은 모든 프레임 (context 포함, 나이 ≥ 1) — 학습과 같은 규칙 (src/train_token.py precompute_memory).
  mem_off: memory를 비움. write_imagined = False: 상상한 프레임을 memory에 쓰지 않음 (진단용). oracle_pos: 실제 위치."""

  def __init__(self, net, tokenizer, oracle_pos=None):
    super().__init__(net, tokenizer)
    self.pos_rule = 'shift'
    self.oracle_pos = oracle_pos
    self.use_oracle = oracle_pos is not None
    self.mem_off = False
    self.write_imagined = True

  def _move(self, prev, nxt, action):
    from src.models.memory_model import estimate_move, estimate_move_robust, estimate_move_walkable
    return {'walkable': lambda: estimate_move_walkable(prev, action),
            'robust': lambda: estimate_move_robust(prev, nxt, action),
            'shift': lambda: estimate_move(prev, nxt, action)}[self.pos_rule]()

  @torch.no_grad()
  def init_context(self, frames, actions=None):
    from src.models.memory_model import estimate_move
    toks = self.encode(frames)                                       # [B, k, 81]
    B, k = toks.shape[:2]
    frames = self.decode(toks)                                       # 토큰으로 왕복한 프레임 (실제 프레임과 같음)
    mem = TileMapMemory(B, self.net.vocab, frames.device)
    self.t = 0
    pos = self.oracle_pos[:, 0].clone() if self.oracle_pos is not None else \
        torch.zeros(B, 2, dtype=torch.long, device=frames.device)
    mem.write(toks[:, 0], pos)
    for i in range(1, k):
      self.t += 1
      pos = self.oracle_pos[:, i].clone() if self.oracle_pos is not None else pos + estimate_move(frames[:, i - 1], frames[:, i])
      mem.write(toks[:, i], pos)
    return dict(ctx=self._ctx(toks), mem=mem, pos=pos, last=frames[:, -1])

  @torch.no_grad()
  def step(self, state, action):
    from src.models.memory_model import action_delta
    action, move = self._cond(action)
    mem = state['mem'].read(state['pos'] + action_delta(move))
    if self.mem_off:  # 학습의 memory drop과 같은 '빈 memory' 입력 (토큰 = vocab, 나이 0)
      mem = (torch.full_like(mem[0], self.net.vocab), torch.zeros_like(mem[1]), mem[2])
    with torch.autocast('cuda', torch.bfloat16, enabled=state['ctx'].is_cuda):
      nxt = self.net.generate(state['ctx'], action, mem)
    frame = self.decode(nxt)
    self.t += 1
    pos = self.oracle_pos[:, self.t].clone() if self.oracle_pos is not None else \
        state['pos'] + self._move(state['last'], frame, move)
    if self.write_imagined:
      state['mem'].write(nxt, pos, source=1)
    else:
      state['mem'].t += 1                                            # 시각은 흐른다 (나이 계산)
    return frame, dict(ctx=torch.cat([state['ctx'][:, 1:], nxt[:, None]], 1), mem=state['mem'], pos=pos, last=frame)
