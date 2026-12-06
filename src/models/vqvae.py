"""Phase 4-D 토크나이저: VQ-VAE.

Crafter는 칸 단위 정확 코드북(src/tokenizer.py)을 썼지만, miner는 파낸 칸 뒤의 우주 배경이 연속으로 움직여
같은 칸 위치에도 무늬가 계속 달라진다 (정렬된 8×8 패치가 1,000프레임에 939종). 그래서 학습형 코드북을 쓴다.
입력 정렬: miner의 칸 경계는 프레임 가장자리에서 4px 어긋나 있다 (4px 어긋난 격자에서만 고유 패치 수가 크게 준다).
  → 사방 4px 0 패딩으로 72×72를 만들면 칸 경계와 토큰 경계가 맞고, 토큰 9×9 = 81개로 Crafter와 같다 (dynamics·LAM·memory 코드 재사용).
구조 (일반적인 conv VQ-VAE, downsample 3번): encoder conv 4×4 s2 ×3 (72→36→18→9) + 3×3 conv + residual 2층
  → 1×1 conv (embedding_dim) → EMA VQ (죽은 코드는 배치 입력으로 재시작) → decoder 대칭 (conv transpose ×3).
encoder='patch': 각 8×8 칸을 따로 인코딩 (칸을 배치 축으로 펼쳐 conv, 이웃 칸 정보 없음).
  conv encoder는 수용 영역이 이웃 칸까지라, 픽셀이 똑같은 칸도 카메라가 한 칸 움직이면 토큰이 30% 바뀌었다 (scripts/check_vq_shift.py 0.70).
  칸 단위면 같은 칸 = 같은 토큰이 구조적으로 보장된다 (Crafter 정확 코드북과 같은 성질). decoder는 그대로 이웃을 본다.
손실: 픽셀 MSE + commitment (EMA라 코드북 손실은 없음). LPIPS는 쓰지 않는다 (miner는 경계가 뚜렷한 픽셀 아트라 MSE로 충분).
"""
import torch
import torch.nn.functional as F
from torch import nn

PAD = 4


def pad_frames(x):
  """[..., 3, 64, 64] → [..., 3, 72, 72] (0 패딩, 칸 격자 정렬)."""
  return F.pad(x, (PAD, PAD, PAD, PAD))


def unpad_frames(x):
  return x[..., PAD:-PAD, PAD:-PAD]


class EMAQuantizer(nn.Module):
  """공간 격자용 EMA VQ. 입력 [B, C, H, W] → (양자화 [B, C, H, W] straight-through, 코드 [B, H, W], commitment, perplexity)."""

  def __init__(self, n, dim, beta=0.25, decay=0.99, eps=1e-5, dead=1.0):
    super().__init__()
    self.n, self.dim, self.beta, self.decay, self.eps, self.dead = n, dim, beta, decay, eps, dead
    self.register_buffer('embed', torch.randn(n, dim) * 0.5)
    self.register_buffer('ema_size', torch.ones(n))
    self.register_buffer('ema_w', self.embed.clone())

  def codes(self, z):
    """z [B, C, H, W] → [B, H, W] 가장 가까운 코드."""
    flat = z.permute(0, 2, 3, 1).reshape(-1, self.dim).float()
    d = flat.pow(2).sum(1, keepdim=True) - 2 * flat @ self.embed.t() + self.embed.pow(2).sum(1)
    return d.argmin(1).view(z.shape[0], z.shape[2], z.shape[3])

  def lookup(self, idx):
    """[B, H, W] 코드 → [B, C, H, W]."""
    return self.embed[idx].permute(0, 3, 1, 2)

  def forward(self, z):
    z = z.float()
    idx = self.codes(z)
    flat = z.permute(0, 2, 3, 1).reshape(-1, self.dim)
    onehot = F.one_hot(idx.view(-1), self.n).float()
    if self.training:
      with torch.no_grad():
        self.ema_size.mul_(self.decay).add_(onehot.sum(0), alpha=1 - self.decay)
        tot = self.ema_size.sum()
        size = (self.ema_size + self.eps) / (tot + self.n * self.eps) * tot
        self.ema_w.mul_(self.decay).add_(onehot.t() @ flat, alpha=1 - self.decay)
        self.embed.copy_(self.ema_w / size[:, None])
        dead = self.ema_size < self.dead
        if dead.any():
          pick = flat[torch.randint(len(flat), (int(dead.sum()),), device=z.device)]
          self.embed[dead] = pick
          self.ema_w[dead] = pick
          self.ema_size[dead] = 1.0
    q = self.lookup(idx)
    commit = self.beta * F.mse_loss(z, q.detach())
    p = onehot.mean(0)
    ppl = torch.exp(-(p * (p + 1e-10).log()).sum())
    return z + (q - z).detach(), idx, commit, ppl


class Res(nn.Module):
  def __init__(self, c, h):
    super().__init__()
    self.f = nn.Sequential(nn.ReLU(), nn.Conv2d(c, h, 3, padding=1, bias=False), nn.ReLU(), nn.Conv2d(h, c, 1, bias=False))

  def forward(self, x):
    return x + self.f(x)


class PatchEncoder(nn.Module):
  """[B, 3, 72, 72] → [B, dim, 9, 9]. 칸마다 독립: [B·81, 3, 8, 8] → conv 3×3 → 4×4 s2 (4×4) → 4×4 s2 (2×2) → 2×2 (1×1) + 1×1 MLP."""

  def __init__(self, dim, h):
    super().__init__()
    self.net = nn.Sequential(
        nn.Conv2d(3, h // 2, 3, padding=1), nn.ReLU(),
        nn.Conv2d(h // 2, h, 4, 2, 1), nn.ReLU(),
        nn.Conv2d(h, h, 4, 2, 1), nn.ReLU(),
        nn.Conv2d(h, h, 2), nn.ReLU(),
        nn.Conv2d(h, h, 1), nn.ReLU(),
        nn.Conv2d(h, dim, 1))

  def forward(self, x):
    B = x.shape[0]
    p = x.unfold(2, 8, 8).unfold(3, 8, 8)                       # [B, 3, 9, 9, 8, 8]
    p = p.permute(0, 2, 3, 1, 4, 5).reshape(B * 81, 3, 8, 8)
    return self.net(p).view(B, 9, 9, -1).permute(0, 3, 1, 2)


class VQVAE(nn.Module):

  def __init__(self, codes=512, dim=64, hidden=128, res_hidden=64, res_layers=2, beta=0.25, encoder='conv'):
    super().__init__()
    h = hidden
    self.enc = PatchEncoder(dim, h) if encoder == 'patch' else nn.Sequential(
        nn.Conv2d(3, h // 2, 4, 2, 1), nn.ReLU(),
        nn.Conv2d(h // 2, h, 4, 2, 1), nn.ReLU(),
        nn.Conv2d(h, h, 4, 2, 1), nn.ReLU(),
        nn.Conv2d(h, h, 3, padding=1),
        *[Res(h, res_hidden) for _ in range(res_layers)], nn.ReLU(),
        nn.Conv2d(h, dim, 1))
    self.vq = EMAQuantizer(codes, dim, beta)
    self.dec = nn.Sequential(
        nn.Conv2d(dim, h, 3, padding=1),
        *[Res(h, res_hidden) for _ in range(res_layers)], nn.ReLU(),
        nn.ConvTranspose2d(h, h, 4, 2, 1), nn.ReLU(),
        nn.ConvTranspose2d(h, h // 2, 4, 2, 1), nn.ReLU(),
        nn.ConvTranspose2d(h // 2, 3, 4, 2, 1))

  def forward(self, x):
    """x [B, 3, 72, 72] (−1..1) → (복원, 코드 [B, 9, 9], commitment, perplexity)."""
    q, idx, commit, ppl = self.vq(self.enc(x))
    return self.dec(q.to(x.dtype)), idx, commit, ppl

  @torch.no_grad()
  def encode(self, x):
    """FP32로 고정 (TF32 끔). cuDNN은 패치 수가 65,535를 넘으면 TF32 알고리즘을 골라, 묶음 크기에 따라 토큰이 달라졌다
    (codebook에 거의 같은 코드가 많음: 1·2위 거리 차 < 1e-3인 칸 35%). 모든 토큰화·평가가 이 경로."""
    with torch.backends.cudnn.flags(enabled=True, allow_tf32=False), torch.autocast(x.device.type, enabled=False):
      tf32 = torch.backends.cuda.matmul.allow_tf32
      torch.backends.cuda.matmul.allow_tf32 = False
      try:
        return self.vq.codes(self.enc(x.float()))
      finally:
        torch.backends.cuda.matmul.allow_tf32 = tf32

  @torch.no_grad()
  def decode(self, idx):
    return self.dec(self.vq.lookup(idx))

  def loss(self, x):
    rec, idx, commit, ppl = self(x)
    mse = F.mse_loss(rec.float(), x.float())
    return mse + commit, dict(mse=mse.detach(), commit=commit.detach(), ppl=ppl.detach(), used=idx.unique().numel())
