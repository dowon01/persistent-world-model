"""Phase 3: RSSM world model (~/dev/dreamer/models/world_model.py에서 이식).

바뀌는 것은 과거를 저장하는 방식 하나: 프레임 context → 고정 크기 recurrent 상태.
  h_t = GRU(h_{t-1}, [z_{t-1}, a_{t-1}])             결정적 상태 (512)
  prior     p(z_t | h_t)                             관측 없이 상상할 때
  posterior q(z_t | h_t, enc(x_t))                    실제 프레임을 볼 때
  z_t = 64개 categorical(32) 샘플 (straight-through)
  x̂_t = dec(h_t, z_t)

Crafter에 맞춘 변경 (dreamer 원본 대비):
  - 72×72 입력: 인코더 72→36→18→9, 디코더 9→18→36→72 (칸 1개 = 8px 유지, 모든 지표가 그대로 동작)
  - 행동: 17개 이산 행동 one-hot. 시퀀스 첫 프레임처럼 직전 행동이 없으면 0 벡터
  - 보상·종료 예측은 뺀다 (3-A는 기억만 잰다. 3-B 에이전트 학습 때 추가)
  - (rssm_mem, 2026-11-24 사용자 확인) mem_channels > 0이면 디코더 마지막 72×72 단계에 칸별 메모리 5채널을 이어붙인다.
    Phase 1·2 UNet이 메모리를 입력에 받은 것과 같은 방식. 상태 (h, z)는 그대로라 메모리는 그림에만 쓰인다.
학습 손실은 src/train_rssm.py.
"""
import torch
import torch.nn.functional as F
from torch import nn
from torch.distributions import OneHotCategorical

NUM_ACTIONS = 17


def log_probs(logits, stoch, discrete, unimix=0.0):
  """logits [..., stoch*discrete] → log 확률 [..., stoch, discrete].
  unimix > 0 (DreamerV3): p = (1 − u)·softmax + u/discrete. 확률이 0으로 붙지 않아 KL이 폭주하지 않는다."""
  logits = logits.float().clamp(-20.0, 20.0)
  logits = logits.reshape(*logits.shape[:-1], stoch, discrete)
  if unimix <= 0:
    return logits.log_softmax(-1)
  return ((1 - unimix) * logits.softmax(-1) + unimix / discrete).log()


def categorical_state(logits, stoch, discrete, unimix=0.0):
  """logits [..., stoch*discrete] → STE 샘플 [..., stoch*discrete]. 샘플은 one-hot, 그래디언트는 확률로 흐른다."""
  dist = OneHotCategorical(logits=log_probs(logits, stoch, discrete, unimix))
  sample = dist.sample()
  return (sample + dist.probs - dist.probs.detach()).flatten(-2)


class Encoder(nn.Module):

  def __init__(self, embed=1024):
    super().__init__()
    self.net = nn.Sequential(
        nn.Conv2d(3, 32, 4, 2, 1), nn.ELU(),      # 72 → 36
        nn.Conv2d(32, 64, 4, 2, 1), nn.ELU(),     # 36 → 18
        nn.Conv2d(64, 128, 4, 2, 1), nn.ELU(),    # 18 → 9 (칸 하나 = 위치 하나)
        nn.Conv2d(128, 64, 3, 1, 1), nn.ELU(),    # 채널을 줄여 flatten 크기를 줄임 (64·9·9 = 5184)
        nn.Flatten(),
        nn.Linear(64 * 9 * 9, embed))

  def forward(self, x):
    return self.net(x)


class Decoder(nn.Module):

  def __init__(self, latent, mem_ch=0):
    super().__init__()
    self.mem_ch = mem_ch
    self.fc = nn.Linear(latent, 64 * 9 * 9)
    self.net = nn.Sequential(
        nn.Conv2d(64, 128, 3, 1, 1), nn.ELU(),
        nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.ELU(),   # 9 → 18
        nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.ELU(),    # 18 → 36
        nn.ConvTranspose2d(32, 32 if mem_ch else 3, 4, 2, 1))   # 36 → 72
    if mem_ch:  # 72×72 특징 32채널 + 메모리 → 3×3 conv 2층. 칸 하나(8px)를 그대로 옮겨 그릴 수 있는 해상도
      self.head = nn.Sequential(nn.ELU(), nn.Conv2d(32 + mem_ch, 32, 3, 1, 1), nn.ELU(), nn.Conv2d(32, 3, 3, 1, 1))

  def forward(self, latent, mem=None):
    x = self.net(self.fc(latent).view(-1, 64, 9, 9))
    if not self.mem_ch:
      return x
    if mem is None:  # 메모리 없음 = 0 입력 (학습의 memory drop과 같은 모양)
      mem = x.new_zeros(x.shape[0], self.mem_ch, *x.shape[2:])
    return self.head(torch.cat([x, mem.to(x.dtype)], 1))


class RSSMNet(nn.Module):

  def __init__(self, stoch=64, discrete=32, determ=512, hidden=512, embed=1024, num_actions=NUM_ACTIONS,
               unimix=0.0, mem_channels=0):
    super().__init__()
    self.stoch, self.discrete, self.determ, self.num_actions = stoch, discrete, determ, num_actions
    self.unimix = unimix  # rssm_v2 = 0, rssm_v3 = 0.01 (DreamerV3)
    z_dim = stoch * discrete
    self.encoder = Encoder(embed)
    self.gru_input = nn.Sequential(nn.Linear(z_dim + num_actions, hidden), nn.ELU())
    self.gru = nn.GRUCell(hidden, determ)
    self.prior_net = nn.Sequential(nn.Linear(determ, hidden), nn.ELU(), nn.Linear(hidden, z_dim))
    self.post_net = nn.Sequential(nn.Linear(determ + embed, hidden), nn.ELU(), nn.Linear(hidden, z_dim))
    self.mem_channels = mem_channels
    self.decoder = Decoder(determ + z_dim, mem_channels)

  def initial(self, B, device):
    return torch.zeros(B, self.determ, device=device), torch.zeros(B, self.stoch * self.discrete, device=device)

  def one_hot(self, action):
    """action [B] long, -1 = 직전 행동 없음 → [B, num_actions]."""
    return F.one_hot(action.clamp(min=0), self.num_actions).float() * (action >= 0).float()[:, None]

  def transition(self, h, z, action):
    """(h_{t-1}, z_{t-1}, a_{t-1}) → h_t, prior logits."""
    h = self.gru(self.gru_input(torch.cat([z, self.one_hot(action)], -1)), h)
    return h, self.prior_net(h)

  def posterior(self, h, embed):
    return self.post_net(torch.cat([h, embed], -1))

  def observe(self, frames, prev_actions, h=None, z=None):
    """frames [B, T, 3, H, W], prev_actions [B, T] (t번째 프레임에 도달하게 한 행동, 없으면 -1).
    반환: hs, zs [B, T, ...] (posterior), prior_logits, post_logits [B, T, stoch*discrete]."""
    B, T = frames.shape[:2]
    if h is None:
      h, z = self.initial(B, frames.device)
    embeds = self.encoder(frames.flatten(0, 1)).view(B, T, -1).float()
    hs, zs, priors, posts = [], [], [], []
    for t in range(T):
      h, prior = self.transition(h, z, prev_actions[:, t])
      post = self.posterior(h, embeds[:, t])
      z = categorical_state(post, self.stoch, self.discrete, self.unimix)
      hs.append(h)
      zs.append(z)
      priors.append(prior)
      posts.append(post)
    st = lambda xs: torch.stack(xs, 1)  # noqa: E731
    return st(hs), st(zs), st(priors), st(posts)

  def imagine(self, h, z, action):
    """관측 없이 한 스텝: prior에서 z를 샘플한다."""
    h, prior = self.transition(h, z, action)
    return h, categorical_state(prior, self.stoch, self.discrete, self.unimix)

  def decode(self, h, z, mem=None):
    return self.decoder(torch.cat([h, z], -1), mem)


class RSSMWorldModel:
  """RSSMNet → WorldModel 인터페이스 (평가·데모 공용).

  init_context: 실제 프레임 k장을 posterior로 걸러 상태를 만든다 (context 프레임 사이 행동을 주면 쓰고, 없으면 noop).
  step: 관측 없이 prior로 상상하고 디코드한다.
  observe_step: 실제 프레임을 받아 posterior로 상태를 보정한다 (관측을 받으며 걷는 평가용).
  """

  def __init__(self, net):
    self.net = net
    self.K = None  # 프레임 context 모델과 달리 받은 context를 모두 쓴다

  @torch.no_grad()
  def init_context(self, frames, actions=None):
    B, k = frames.shape[:2]
    prev = torch.full((B, k), -1, dtype=torch.long, device=frames.device)
    if k > 1:
      prev[:, 1:] = actions if actions is not None else 0  # 행동 0 = noop
    with torch.autocast('cuda', torch.bfloat16, enabled=frames.is_cuda):
      hs, zs, _, _ = self.net.observe(frames, prev)
    return dict(h=hs[:, -1].float(), z=zs[:, -1].float())

  @torch.no_grad()
  def step(self, state, action):
    with torch.autocast('cuda', torch.bfloat16, enabled=state['h'].is_cuda):
      h, z = self.net.imagine(state['h'], state['z'], action)
      frame = self.net.decode(h, z).float().clamp(-1, 1)
    return frame, dict(h=h.float(), z=z.float())

  @torch.no_grad()
  def observe_step(self, state, action, frame):
    with torch.autocast('cuda', torch.bfloat16, enabled=frame.is_cuda):
      hs, zs, _, _ = self.net.observe(frame[:, None], action[:, None], state['h'], state['z'])
    return dict(h=hs[:, -1].float(), z=zs[:, -1].float())


class RSSMMemoryWorldModel(RSSMWorldModel):
  """RSSM + 칸별 메모리 (rssm_mem). 위치 추정과 메모리 읽기는 Phase 2 MemoryWorldModel과 같은 규칙.

  위치: context(실제 프레임)는 화면 밀림으로 추정 (estimate_move). 상상 중에는 pos_rule (평가 하네스가 robust로 설정),
        관측 중(observe_step)에는 실제 프레임 밀림. oracle_pos를 주면 실제 위치 (상한선 분석용).
  메모리: 지금까지 쓴 모든 프레임에서 다음 시야의 칸마다 가장 최근 모습 (FrameMemory rule='tile', 제외 없음, 나이 ≥ 1).
          학습 때 tile_composite_seq와 같은 내용. 생성한 프레임도 쓴다.
  mem_off = True: 메모리를 0으로 넣는다 (prior 복원 손실 효과와 메모리 효과를 나누는 비교용).
  """

  def __init__(self, net, oracle_pos=None):
    super().__init__(net)
    self.pos_rule = 'shift'
    self.oracle_pos = oracle_pos
    self.use_oracle = oracle_pos is not None
    self.mem_off = False
    self.write_imagined = True  # False: 상상한 프레임을 메모리에 쓰지 않음 (메모리 오염과 상태 h 효과를 나누는 진단용)

  def _move(self, prev, nxt, action):
    from src.models.memory_model import estimate_move, estimate_move_robust, estimate_move_walkable
    return {'walkable': lambda: estimate_move_walkable(prev, action),
            'robust': lambda: estimate_move_robust(prev, nxt, action),
            'shift': lambda: estimate_move(prev, nxt, action)}[self.pos_rule]()

  @torch.no_grad()
  def init_context(self, frames, actions=None):
    from src.models.memory import FrameMemory
    from src.models.memory_model import estimate_move
    state = super().init_context(frames, actions)
    B, k = frames.shape[:2]
    mem = FrameMemory('aligned', exclude_last=0, rule='tile')
    self.t = 0
    pos = self.oracle_pos[:, 0].clone() if self.oracle_pos is not None else \
        torch.zeros(B, 2, dtype=torch.long, device=frames.device)
    mem.write(frames[:, 0], pos)
    for i in range(1, k):
      self.t += 1
      pos = self.oracle_pos[:, i].clone() if self.oracle_pos is not None else pos + estimate_move(frames[:, i - 1], frames[:, i])
      mem.write(frames[:, i], pos)
    return dict(state, mem=mem, pos=pos, last=frames[:, -1])

  def _read(self, state, action):
    from src.models.memory_model import action_delta
    if self.mem_off:
      return None
    return state['mem'].read(state['pos'] + action_delta(action))  # 다음 프레임의 예상 위치 (학습과 같은 규칙)

  def _next_pos(self, state, nxt, action, observed):
    self.t += 1
    if self.oracle_pos is not None:
      return self.oracle_pos[:, self.t].clone()
    from src.models.memory_model import estimate_move
    d = estimate_move(state['last'], nxt, action) if observed else self._move(state['last'], nxt, action)
    return state['pos'] + d

  @torch.no_grad()
  def step(self, state, action):
    mem = self._read(state, action)
    with torch.autocast('cuda', torch.bfloat16, enabled=state['h'].is_cuda):
      h, z = self.net.imagine(state['h'], state['z'], action)
      frame = self.net.decode(h, z, mem).float().clamp(-1, 1)
    pos = self._next_pos(state, frame, action, observed=False)
    if self.write_imagined:
      state['mem'].write(frame, pos)
    return frame, dict(h=h.float(), z=z.float(), mem=state['mem'], pos=pos, last=frame)

  @torch.no_grad()
  def observe_step(self, state, action, frame):
    new = super().observe_step(state, action, frame)
    pos = self._next_pos(state, frame, action, observed=True)
    state['mem'].write(frame, pos)
    return dict(new, mem=state['mem'], pos=pos, last=frame)
