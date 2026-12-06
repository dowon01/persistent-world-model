"""Phase 4-D: miner용 칸 지도 memory, 라벨 없는 위치 규칙, WorldModel 래퍼.

Crafter와 다른 점:
  시야  9×9 전부가 월드 (인벤토리 줄 없음, 가장자리는 반 칸 + 4px 패딩). 플레이어는 가운데 칸 (4, 4).
  위치  플레이어 위치 라벨이 없다. 후보 2개 판정: 주어진 이동(latent면 lat2move, 실제 행동이면 그 행동)과 정지 중
        어느 쪽이 두 프레임을 더 잘 맞추는가 (동률이면 정지). 규칙은 두 가지:
          token  토큰 격자를 한 칸 밀었을 때 겹치는 칸 일치율 (judge_move)
          pixel  VQ 복원 프레임을 8px 밀었을 때 겹치는 영역 MSE (pixel_judge, 최종 모델의 기본)
        miner는 이동의 40~54%가 막히므로 '이동했다고 믿기'는 쓸 수 없다.
        학습 memory 사전 계산과 평가가 config의 같은 규칙을 쓴다 (실제 프레임 / 모델 프레임).
  내용  칸마다 가장 최근 토큰 + 나이 (4-A와 같음). 파낸 칸 뒤 배경은 시차로 움직여 저장된 토큰이 낡지만 그대로 둔다.
"""
import torch

from src.models.token_wm import AGE_BINS, NT  # noqa: F401
from src.train_lam_procgen import NOOP, SHIFT_OF

G = 9
CENTER = 4 * G + 4


_VALID = None


def shift_score(x0, x1, move):
  """x0, x1 [B, 81], move [B] (procgen 행동 번호) → move 방향으로 밀었을 때 겹치는 칸 일치율 [B].
  플레이어 칸 (가운데)은 두 프레임 모두에서 뺀다: 넣으면 '정지' 가설만 플레이어 칸이 항상 맞아 한 칸 앞서
  (픽셀 판정과 일치 0.969 → 빼면 0.979, val 이동 행동 18,841개. 남은 오판은 큰 단색 배경·벽 + 떨어지는 바위가 있는 화면)."""
  global _VALID
  if _VALID is None or _VALID.device != x0.device:
    _VALID = torch.ones(G, G, device=x0.device)
    _VALID[4, 4] = 0
  a, b = x0.view(-1, G, G), x1.view(-1, G, G)
  out = torch.zeros(len(a), device=a.device)
  for m, (dx, dy) in SHIFT_OF.items():
    sel = move == m
    if not sel.any():
      continue
    ya, yb = slice(max(0, dy), G + min(0, dy)), slice(max(0, -dy), G - max(0, dy))
    xa, xb = slice(max(0, dx), G + min(0, dx)), slice(max(0, -dx), G - max(0, dx))
    w = _VALID[ya, xa] * _VALID[yb, xb]
    out[sel] = ((a[sel][:, ya, xa] == b[sel][:, yb, xb]).float() * w).sum((1, 2)) / w.sum()
  return out


def move_delta(move):
  """procgen 행동 번호 [B] → 칸 이동 (dx, dy) [B, 2] (이동이 아니면 0)."""
  d = torch.zeros(len(move), 2, dtype=torch.long, device=move.device)
  for m, (dx, dy) in SHIFT_OF.items():
    d[move == m] = torch.tensor([dx, dy], device=move.device)
  return d


def judge_move(x0, x1, move):
  """후보 이동 vs 정지 → 실제로 움직인 칸 (dx, dy) [B, 2]."""
  stay = shift_score(x0, x1, torch.full_like(move, NOOP))
  moved = (shift_score(x0, x1, move) > stay) & (move != NOOP)
  return move_delta(move) * moved[:, None]


@torch.no_grad()
def decode_tokens(vq, ids):
  """VQ 토큰 [..., 81] → 복원 프레임 [B, 3, 64, 64] (−1..1)."""
  from src.models.vqvae import unpad_frames
  return unpad_frames(vq.decode(ids.reshape(-1, G, G))).clamp(-1, 1)


def _shift_mse(f0, f1, dx, dy):
  """f0, f1 [B, 3, 64, 64]: 플레이어가 (dx, dy) 칸 움직였다면 f0[y + 8dy, x + 8dx] = f1[y, x]. 겹치는 영역 MSE [B]."""
  A = f0[..., max(0, 8 * dy):64 + min(0, 8 * dy), max(0, 8 * dx):64 + min(0, 8 * dx)]
  B = f1[..., max(0, -8 * dy):64 - max(0, 8 * dy), max(0, -8 * dx):64 - max(0, 8 * dx)]
  return ((A - B) ** 2).mean((1, 2, 3))


def pixel_judge(f0, f1, move):
  """픽셀 위치 규칙: judge_move와 같은 '후보 이동 vs 정지' 판정을 VQ 복원 프레임의 8px 밀림 MSE로.
  f0, f1 [B, 3, 64, 64] (복원 프레임), move [B] → 실제로 움직인 칸 (dx, dy) [B, 2]. 동률이면 정지.
  근거: VQ 복원 실제 프레임에서 실제 이동과 일치 0.9997 (토큰 judge_move 0.9863). 토큰 판정을 쓰면 상상 구간 첫 위치 오류의 대부분이
  '모델은 행동대로 밀었는데 판정이 정지로 봄'이었다 (scripts/diag_miner_pos.py)."""
  stay = _shift_mse(f0, f1, 0, 0)
  out = torch.zeros(len(move), 2, dtype=torch.long, device=move.device)
  for m, (dx, dy) in SHIFT_OF.items():
    sel = move == m
    if not sel.any():
      continue
    moved = _shift_mse(f0[sel], f1[sel], dx, dy) < stay[sel]
    out[sel] = torch.tensor([dx, dy], device=move.device) * moved[:, None]
  return out


class MinerMemory:
  """칸 지도 memory (배치). 9×9 시야 전부 (플레이어 칸 제외)를 쓰고, 다음 시야 81칸을 읽는다. 좌표는 상대 좌표 (첫 프레임 = 원점)."""

  def __init__(self, B, vocab, device, size=512):
    self.vocab, self.SIZE = vocab, size
    self.tok = torch.full((B, size, size), vocab, dtype=torch.long, device=device)
    self.time = torch.full((B, size, size), -1, dtype=torch.long, device=device)
    self.t = 0
    vy, vx = torch.meshgrid(torch.arange(G, device=device), torch.arange(G, device=device), indexing='ij')
    self.off = torch.stack([vx, vy], -1).view(-1, 2) - 4
    self.b = torch.arange(B, device=device)[:, None]
    self.keep = torch.ones(NT, dtype=torch.bool, device=device)
    self.keep[CENTER] = False

  def _idx(self, pos):
    w = pos[:, None] + self.off + self.SIZE // 2
    return w[..., 0].clamp(0, self.SIZE - 1), w[..., 1].clamp(0, self.SIZE - 1)

  def write(self, tokens, pos):
    x, y = self._idx(pos)
    xs, ys = x[:, self.keep], y[:, self.keep]
    self.tok[self.b, ys, xs] = tokens[:, self.keep]
    self.time[self.b, ys, xs] = self.t
    self.t += 1

  def read(self, query):
    """→ (토큰 [B, 81], 나이 [B, 81], 출처 0 [B, 81]). 본 적 없으면 (vocab, 0)."""
    x, y = self._idx(query)
    tm = self.time[self.b, y, x]
    has = tm >= 0
    tok = torch.where(has, self.tok[self.b, y, x], torch.full_like(tm, self.vocab))
    age = torch.where(has, self.t - tm, torch.zeros_like(tm))
    return tok, age, torch.zeros_like(tm)


def _offsets(rmax, min_overlap):
  """정합 후보 상대 위치 d = (dx, dy) (과거 프레임의 플레이어 - 현재 플레이어, 칸). 겹치는 칸 ≥ min_overlap, |d| 작은 순 (동률이면 작은 이동 우선)."""
  ds = [(dx, dy) for dy in range(-rmax, rmax + 1) for dx in range(-rmax, rmax + 1) if (G - abs(dx)) * (G - abs(dy)) >= min_overlap]
  return sorted(ds, key=lambda d: (abs(d[0]) + abs(d[1]), d[1], d[0]))


def _remap(dx, dy, device):
  """현재 시야 칸 c → 같은 월드 칸이 있는 과거 프레임 칸 c - d (없으면 -1). [81]. 플레이어 칸은 두 프레임 모두에서 뺀다."""
  y, x = torch.meshgrid(torch.arange(G, device=device), torch.arange(G, device=device), indexing='ij')
  sx, sy = x - dx, y - dy
  ok = (sx >= 0) & (sx < G) & (sy >= 0) & (sy < G)
  src = torch.where(ok, sy * G + sx, torch.full_like(sx, -1)).view(-1)
  src[CENTER] = -1
  src[src == CENTER] = -1
  return src


class EmbMemory:
  """위치 없는 memory: key = 프레임의 VQ 코드 벡터 평균 (플레이어 칸 제외, L2 정규화).
  읽기: ① 현재 프레임 key와 cosine 상위 topk장 ② 각 후보를 현재 프레임과 토큰 격자로 정합 (상대 위치 d, |dx|,|dy| ≤ rmax, 겹침 ≥ min_overlap칸,
  겹치는 칸 일치율 최대, 플레이어 칸 제외) → 일치율 ≥ min_match인 후보만 ③ 다음 시야 칸 c = 현재 칸 c + move → 후보 칸 c + move - d,
  여러 후보가 덮으면 가장 최근 프레임 (Phase 1 '변화 전 프레임 검색' 방지). 누적 위치가 없어 드리프트가 없지만, 반복 지형에서 정합을 잘못할 수 있다.
  출력 형식은 MinerMemory.read와 같다 (토큰, 나이 = 지금 - 쓴 시각, 출처 0) → dynamics 입력은 위치 memory 모델과 같다."""

  def __init__(self, B, vocab, codebook, device, cap=1024, topk=16, rmax=6, min_overlap=27, min_match=0.6, sim_round=0.0):
    self.vocab, self.topk, self.min_match, self.sim_round = vocab, topk, min_match, sim_round
    self.code = torch.nn.functional.normalize(codebook.float(), dim=1)
    self.tok = torch.zeros(B, cap, NT, dtype=torch.int16, device=device)
    self.key = torch.zeros(B, cap, self.code.shape[1], device=device)
    self.n = self.t = 0
    self.wtime = torch.zeros(cap, dtype=torch.long, device=device)   # 칸 i에 쓴 시각 (no_write면 t만 오르고 칸은 안 쓴다)
    self.ds = torch.tensor(_offsets(rmax, min_overlap), device=device)           # [O, 2]
    self.src = torch.stack([_remap(int(dx), int(dy), device) for dx, dy in self.ds])  # [O, 81]
    self.keep = torch.ones(NT, dtype=torch.bool, device=device)
    self.keep[CENTER] = False
    self.b = torch.arange(B, device=device)
    self.last = None                                                  # 진단용 (read 참고)

  def embed(self, tokens):
    return torch.nn.functional.normalize(self.code[tokens[:, self.keep]].mean(1), dim=1)

  def write(self, tokens):
    self.tok[:, self.n] = tokens.to(torch.int16)
    self.key[:, self.n] = self.embed(tokens)
    self.wtime[self.n] = self.t
    self.n += 1
    self.t += 1

  def register(self, cur, cand):
    """cur [B, 81], cand [B, k, 81] → (정합 d [B, k, 2], 일치율 [B, k])."""
    s = self.src.clamp(min=0)                                         # [O, 81]
    c = cand[:, :, s]                                                 # [B, k, O, 81]
    valid = (self.src >= 0)                                           # [O, 81]
    eq = (c == cur[:, None, None, :].to(c.dtype)) & valid
    rate = eq.sum(-1).float() / valid.sum(-1).float()                 # [B, k, O]
    best, oi = rate.max(-1)                                           # 동률이면 앞쪽 = |d| 작은 쪽
    return self.ds[oi], best

  def read(self, cur, move_d):
    """cur [B, 81] 현재 프레임 토큰, move_d [B, 2] 후보 이동 → (토큰 [B, 81], 나이 [B, 81], 출처 0)."""
    B, k = len(cur), min(self.topk, self.n)
    sim = torch.einsum('bnc,bc->bn', self.key[:, :self.n], self.embed(cur))
    if self.sim_round > 0:                                            # 유사도가 거의 같으면 (sim_round 단위로 같음) 최근 프레임 우선
      sim = (sim / self.sim_round).round() + self.wtime[:self.n] / (self.t + 1)
    idx = sim.topk(k, dim=1).indices                                  # [B, k]
    cand = self.tok[self.b[:, None], idx]                             # [B, k, 81]
    d, rate = self.register(cur, cand)
    ok = rate >= self.min_match
    # 다음 시야 칸 c → 후보 칸 c + move - d
    y, x = torch.meshgrid(torch.arange(G, device=cur.device), torch.arange(G, device=cur.device), indexing='ij')
    sh = move_d[:, None, :] - d                                       # [B, k, 2]
    sx, sy = x.reshape(1, 1, -1) + sh[..., :1], y.reshape(1, 1, -1) + sh[..., 1:]
    inb = (sx >= 0) & (sx < G) & (sy >= 0) & (sy < G)
    ci = (sy.clamp(0, G - 1) * G + sx.clamp(0, G - 1))               # [B, k, 81]
    valid = inb & (ci != CENTER) & ok[..., None]
    when = torch.where(valid, self.wtime[idx][..., None].expand_as(ci), torch.full_like(ci, -1))
    tm, j = when.max(1)                                               # 가장 최근 후보 [B, 81]
    has = tm >= 0
    self.last = (idx, d, ok, tm, torch.gather(d, 1, j[..., None].expand(-1, -1, 2)))   # 진단: + 칸별 쓴 시각, 칸별 정합 d
    pick = torch.gather(torch.gather(cand.long(), 2, ci), 1, j[:, None]).squeeze(1)
    tok = torch.where(has, pick, torch.full_like(pick, self.vocab))
    age = torch.where(has, self.t - tm, torch.zeros_like(tm))
    return tok, age, torch.zeros_like(tm)


class MinerWorldModel:
  """WorldModel 래퍼. 프레임 float [B, 3, 64, 64] (−1..1) ↔ VQ 토큰. 행동은 procgen 행동 번호.
  latent 모델: dynamics 입력 = act2lat[행동], 위치 후보 = lat2move[latent]. 실제 행동 모델: 둘 다 행동 그대로."""

  def __init__(self, net, vq, act2lat=None, lat2move=None):
    self.net, self.vq, self.K = net, vq, net.context
    self.act2lat, self.lat2move = act2lat, lat2move
    self.memory = net.memory
    self.mem_off = False
    self.write_imagined = True
    self.oracle_pos = None
    self.pos_rule = 'token'                                          # 'token' = judge_move, 'pixel' = pixel_judge (복원 프레임). wrap이 config 값으로 정함
    self.mem_key = 'pos'                                             # 'pos' = 칸 지도 (MinerMemory), 'embed' = EmbMemory (위치 없음)
    self.emb_args = {}

  def _cond(self, action):
    if self.act2lat is None:
      return action, action
    lat = self.act2lat.to(action.device)[action]
    return lat, self.lat2move.to(action.device)[lat]

  @torch.no_grad()
  def encode(self, frames):
    """저장 토큰과 같은 FP32 경로 (VQVAE.encode). 묶음 크기와 상관없이 같은 토큰 (scripts/check_encode_path.py)."""
    from src.models.vqvae import pad_frames
    lead = frames.shape[:-3]
    x = pad_frames(frames.reshape(-1, *frames.shape[-3:]).float())
    return torch.cat([self.vq.encode(x[i:i + 1024]) for i in range(0, len(x), 1024)]).reshape(*lead, NT)

  def decode(self, ids):
    return decode_tokens(self.vq, ids)

  def _ctx(self, toks):
    if toks.shape[1] < self.K:
      toks = torch.cat([toks[:, :1].expand(-1, self.K - toks.shape[1], -1), toks], 1)
    return toks[:, -self.K:]

  def _judge(self, x0, x1, move, dec=None, i=None):
    """위치 판정: token = judge_move (토큰), pixel = 두 토큰 프레임을 VQ 복원해 pixel_judge. dec [B, k, ...]가 있으면 context 복원을 재사용."""
    if self.pos_rule == 'token':
      return judge_move(x0, x1, move)
    f0, f1 = (dec[:, i - 1], dec[:, i]) if dec is not None else (self.decode(x0), self.decode(x1))
    return pixel_judge(f0.float(), f1.float(), move)

  @torch.no_grad()
  def init_context(self, frames, actions=None):
    """frames [B, k, 3, 64, 64], actions [B, k-1] (context 프레임 사이 행동, 위치 판정 후보용; 없으면 다섯 방향 비교)."""
    toks = self.encode(frames)
    B, k = toks.shape[:2]
    st = dict(ctx=self._ctx(toks), last=toks[:, -1])
    if self.memory and self.mem_key == 'embed':
      assert self.oracle_pos is None, 'embed memory는 위치를 쓰지 않는다'
      mem = EmbMemory(B, self.net.vocab, self.vq.vq.embed, toks.device, **self.emb_args)
      for i in range(k):
        mem.write(toks[:, i])
      st.update(mem=mem)
    elif self.memory:
      mem = MinerMemory(B, self.net.vocab, toks.device)
      pos = torch.zeros(B, 2, dtype=torch.long, device=toks.device)
      self.t = 0
      dec = self.decode(toks).view(B, k, 3, 64, 64) if self.pos_rule == 'pixel' and actions is not None else None
      if self.oracle_pos is not None:
        pos = self.oracle_pos[:, 0].clone()
      mem.write(toks[:, 0], pos)
      for i in range(1, k):
        self.t += 1
        if self.oracle_pos is not None:
          pos = self.oracle_pos[:, i].clone()
        elif actions is not None:
          pos = pos + self._judge(toks[:, i - 1], toks[:, i], self._cond(actions[:, i - 1])[1], dec, i)
        else:
          from src.train_lam_procgen import token_shift
          pos = pos + move_delta(token_shift(toks[:, i - 1], toks[:, i])[0])
        mem.write(toks[:, i], pos)
      st.update(mem=mem, pos=pos)
    return st

  @torch.no_grad()
  def step(self, state, action):
    a, move = self._cond(action)
    mem = None
    if self.memory:
      if self.mem_key == 'embed':
        mem = state['mem'].read(state['last'], move_delta(move))
      else:
        mem = state['mem'].read(state['pos'] + move_delta(move))
      if self.mem_off:
        mem = (torch.full_like(mem[0], self.net.vocab), torch.zeros_like(mem[1]), mem[2])
    with torch.autocast('cuda', torch.bfloat16, enabled=state['ctx'].is_cuda):
      nxt = self.net.generate(state['ctx'], a, mem)
    out = dict(ctx=torch.cat([state['ctx'][:, 1:], nxt[:, None]], 1), last=nxt)
    if self.memory and self.mem_key == 'embed':
      if self.write_imagined:
        state['mem'].write(nxt)
      else:
        state['mem'].t += 1
      out.update(mem=state['mem'])
    elif self.memory:
      self.t += 1
      pos = self.oracle_pos[:, self.t].clone() if self.oracle_pos is not None else state['pos'] + self._judge(state['last'], nxt, move)
      if self.write_imagined:
        state['mem'].write(nxt, pos)
      else:
        state['mem'].t += 1
      out.update(mem=state['mem'], pos=pos)
    return self.decode(nxt), out
