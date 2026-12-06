"""Phase 4-B: latent action 모델 (LAM). 2단계 학습 (LAM을 먼저 학습·고정, Genie와 같은 구조).

행동 라벨 없이 연속 프레임 쌍 (x_t, x_{t+1})의 토큰에서 소수의 이산 latent action을 배운다.
  encoder: [x_t 81토큰, x_{t+1} 81토큰, 읽기 토큰 1개] → transformer → 읽기 토큰 출력 → code_dim 벡터 → EMA VQ (코드 n개)
  decoder: x_t 81토큰 + latent 벡터 (모든 토큰에 더함) → transformer → x_{t+1} 81칸 logits (한 번에, CE)
  decoder는 x_t 한 장만 보므로 '무엇이 바뀌었는가'는 latent로만 전달된다. 코드가 n개(8 또는 16)라 latent가 담을 수 있는 정보는 log2(n)비트.
학습이 끝나면 encoder + VQ만 쓴다: 학습 데이터 전체에 latent를 붙이고 (src/train_lam.py label), 4-A dynamics를 그 latent로 학습한다.
"""
import torch
import torch.nn.functional as F
from torch import nn

from src.models.token_wm import NT, Block


class EMAVectorQuantizer(nn.Module):
  """EMA VQ (VQ-VAE의 EMA 코드북 갱신)를 벡터 [B, D] 입력용으로.
  코드북은 gradient가 아니라 지수이동평균(배정된 입력의 평균)으로 갱신. 사용량이 dead 미만인 코드는 현재 배치의 입력으로 다시 살린다."""

  def __init__(self, n, dim, beta=0.25, decay=0.99, eps=1e-5, dead=1.0):
    super().__init__()
    self.n, self.beta, self.decay, self.eps, self.dead = n, beta, decay, eps, dead
    self.register_buffer('embed', torch.randn(n, dim) * 0.5)
    self.register_buffer('ema_size', torch.ones(n))
    self.register_buffer('ema_w', self.embed.clone())

  def codes(self, z):
    """z [B, D] → 가장 가까운 코드 번호 [B]."""
    return torch.cdist(z.float(), self.embed).argmin(1)

  def forward(self, z):
    """반환: (straight-through 양자화 벡터 [B, D], 코드 번호 [B], commitment 손실, perplexity)."""
    z = z.float()
    idx = self.codes(z)
    onehot = F.one_hot(idx, self.n).float()
    if self.training:
      with torch.no_grad():
        self.ema_size.mul_(self.decay).add_(onehot.sum(0), alpha=1 - self.decay)
        tot = self.ema_size.sum()
        size = (self.ema_size + self.eps) / (tot + self.n * self.eps) * tot   # Laplace smoothing (0으로 나누기 방지)
        self.ema_w.mul_(self.decay).add_(onehot.t() @ z, alpha=1 - self.decay)
        self.embed.copy_(self.ema_w / size[:, None])
        dead = self.ema_size < self.dead
        if dead.any():                                               # 안 쓰이는 코드 → 배치의 무작위 입력으로
          pick = z[torch.randint(len(z), (int(dead.sum()),), device=z.device)]
          self.embed[dead] = pick
          self.ema_w[dead] = pick
          self.ema_size[dead] = 1.0
    q = self.embed[idx]
    commit = self.beta * F.mse_loss(z, q.detach())
    p = onehot.mean(0)
    perplexity = torch.exp(-(p * (p + 1e-10).log()).sum())
    return z + (q - z).detach(), idx, commit, perplexity


class LatentActionModel(nn.Module):

  def __init__(self, vocab, codes=8, dim=256, layers=4, heads=8, code_dim=32):
    super().__init__()
    self.vocab, self.codes = vocab, codes
    self.tok = nn.Embedding(vocab, dim)
    self.pos_s = nn.Parameter(torch.randn(NT, dim) * 0.02)
    self.pos_f = nn.Parameter(torch.randn(2, dim) * 0.02)           # encoder: x_t / x_{t+1} 구분
    self.read = nn.Parameter(torch.randn(1, 1, dim) * 0.02)          # 읽기 토큰
    self.enc = nn.ModuleList([Block(dim, heads) for _ in range(layers)])
    self.enc_out = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, code_dim))
    self.vq = EMAVectorQuantizer(codes, code_dim)
    self.lat_in = nn.Linear(code_dim, dim)
    self.dec = nn.ModuleList([Block(dim, heads) for _ in range(layers)])
    self.norm = nn.LayerNorm(dim)
    self.head = nn.Linear(dim, vocab)

  def encode(self, x0, x1):
    """x0, x1 [B, 81] long → 양자화 전 벡터 [B, code_dim]."""
    x = self.tok(torch.stack([x0, x1], 1)) + self.pos_s + self.pos_f[:, None]   # [B, 2, 81, d]
    x = torch.cat([self.read.expand(len(x0), -1, -1), x.flatten(1, 2)], 1)
    for blk in self.enc:
      x = blk(x)
    return self.enc_out(x[:, 0])

  @torch.no_grad()
  def infer(self, x0, x1):
    """프레임 쌍 → latent 코드 번호 [B]."""
    return self.vq.codes(self.encode(x0, x1))

  def decode(self, x0, q):
    x = self.tok(x0) + self.pos_s + self.lat_in(q.to(self.lat_in.weight.dtype))[:, None]
    for blk in self.dec:
      x = blk(x)
    return self.head(self.norm(x))

  def loss(self, x0, x1, lam=10.0, norm=False):
    """바뀐 칸 가중 CE: w = 1 + lam·[x_t ≠ x_{t+1}] (토큰이 바뀐 칸). 배치 전체 Σ w·ce / Σ w + commitment.
    norm: 바뀐 칸 가중치를 전이마다 나눠 합이 lam이 되게 한다
      w = 1 + lam·[바뀜] / (그 전이의 바뀐 칸 수). 화면 전체가 밀리는 이동(바뀐 칸 수십 개)과
      한두 칸만 바뀌는 설치가 같은 무게를 갖는다. 코드 8개 LAM이 설치를 noop latent에 합친 문제를 겨냥했지만,
      대조 실험(lat16_mem_k4)에서 효과는 norm이 아니라 코드 16개 + 설치 분리 선택 기준 쪽이었다.
    반환: (손실, 정보 dict: 전체 정확도, 바뀐 칸 정확도, perplexity)."""
    q, idx, commit, ppl = self.vq(self.encode(x0, x1))
    logits = self.decode(x0, q)
    ce = F.cross_entropy(logits.float().transpose(1, 2), x1, reduction='none')    # [B, 81]
    changed = x0 != x1
    if norm:
      w = 1 + lam * changed.float() / changed.sum(1, keepdim=True).clamp(min=1)
    else:
      w = 1 + lam * changed.float()
    rec = (ce * w).sum() / w.sum()
    hit = logits.argmax(-1) == x1
    info = dict(acc=hit.float().mean(), chg_acc=hit[changed].float().mean() if changed.any() else hit.new_ones(()).float(),
                ppl=ppl, commit=commit)
    return rec + commit, info
