"""Phase 2: EDM diffusion denoiser (Karras et al., 2022; 설정은 DIAMOND 공식 config를 따름).

Phase 1의 UNet을 그대로 쓰고 목적함수만 바꾼다.
  학습: 다음 프레임 x에 노이즈를 섞고  x_σ = x + σ·(ε + 0.3·ε_offset)
        D(x_σ; σ) = c_skip(σ)·x_σ + c_out(σ)·F(c_in(σ)·x_σ, c_noise(σ), context, 행동, memory)
        손실 = λ(σ)·‖D − x‖² (× Phase 1의 바뀐 칸 가중치),  λ(σ) = (σ² + σ_d²) / (σ·σ_d)²
        c_in = 1/√(σ² + σ_d²), c_skip = σ_d²/(σ² + σ_d²), c_out = σ·σ_d/√(σ² + σ_d²), c_noise = ln(σ)/4
        σ ~ log-normal(loc −0.4, scale 1.2), [0.002, 20]로 자름
  생성: σ 5 → 0.002 (ρ=7) 3단계 + 마지막 0, Euler. 순수 노이즈에서 시작해 노이즈를 걷어낸다.

UNet 입력 = [context K프레임, c_in·x_σ (3채널), memory (있으면)], σ는 UNet의 sigma 입력(행동 임베딩에 더해짐)으로 들어간다.
생성 호출 방식이 Phase 1 UNet과 같아서 (context, 행동, extra) → 다음 프레임,
FrameContextModel·MemoryWorldModel·평가·데모 코드를 그대로 쓴다.
"""

import torch
from torch import nn


class EDMDenoiser(nn.Module):

  def __init__(self, net, sigma_data=0.5, offset_noise=0.3, loc=-0.4, scale=1.2, train_sigma_min=2e-3,
               train_sigma_max=20.0, steps=3, sigma_min=2e-3, sigma_max=5.0, rho=7.0):
    super().__init__()
    self.net = net
    self.context = net.context
    self.sd, self.offset = sigma_data, offset_noise
    self.loc, self.scale = loc, scale
    self.tmin, self.tmax = train_sigma_min, train_sigma_max
    self.steps, self.smin, self.smax, self.rho = steps, sigma_min, sigma_max, rho
    self.generator = None  # 평가 재현성용 (torch.Generator), None이면 전역 난수

  def denoise(self, x_noisy, sigma, ctx, action, extra=None):
    """D(x_σ; σ). sigma [B]."""
    s = sigma.float().view(-1, 1, 1, 1)
    c_in = 1 / torch.sqrt(s ** 2 + self.sd ** 2)
    c_skip = self.sd ** 2 / (s ** 2 + self.sd ** 2)
    c_out = s * self.sd / torch.sqrt(s ** 2 + self.sd ** 2)
    inp = c_in * x_noisy
    inp = torch.cat([inp, extra], 1) if extra is not None else inp
    f = self.net(ctx, action, sigma=sigma.float(), extra=inp).float()
    return c_skip * x_noisy + c_out * f

  def loss(self, ctx, action, target, extra=None, weight=None):
    B = target.shape[0]
    dev = target.device
    sigma = torch.exp(torch.randn(B, device=dev) * self.scale + self.loc).clamp(self.tmin, self.tmax)
    noise = torch.randn_like(target) + self.offset * torch.randn(B, target.shape[1], 1, 1, device=dev)
    x_noisy = target + noise * sigma.view(-1, 1, 1, 1)
    d = self.denoise(x_noisy, sigma, ctx, action, extra)
    lam = ((sigma ** 2 + self.sd ** 2) / (sigma * self.sd) ** 2).view(-1, 1, 1, 1)
    err = (d - target) ** 2
    if weight is not None:
      err = err * weight
    return (lam * err).mean()

  def sigmas(self, device):
    i = torch.arange(self.steps, device=device, dtype=torch.float32)
    lo, hi = self.smin ** (1 / self.rho), self.smax ** (1 / self.rho)
    s = (hi + i / max(self.steps - 1, 1) * (lo - hi)) ** self.rho
    return torch.cat([s, torch.zeros(1, device=device)])

  @torch.no_grad()
  def forward(self, ctx, action, sigma=None, extra=None):
    """생성 (Euler). Phase 1 UNet과 같은 호출 방식."""
    B, H, W = ctx.shape[0], ctx.shape[-2], ctx.shape[-1]
    sig = self.sigmas(ctx.device)
    x = torch.randn(B, 3, H, W, device=ctx.device, generator=self.generator) * sig[0]
    for i in range(self.steps):
      s = sig[i].expand(B)
      d = self.denoise(x, s, ctx, action, extra)
      x = x + (x - d) / sig[i] * (sig[i + 1] - sig[i])
    return x


def extra_channels():
  return 3  # c_in·x_σ
