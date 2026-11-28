"""Phase 3 RSSM 학습. python src/train_rssm.py --config configs/rssm_v2.yaml

손실 (~/dev/dreamer/utils/train_world_model.py와 같은 형태, 보상·종료 제외):
  복원  = obs_weight · mean_픽셀[ w · (x̂ − x)² / (2·obs_std²) ]   (Normal(x̂, obs_std) 음의 로그우도에서 상수 제외)
          w = 1 + λ·(바뀐 칸) : Phase 1 v2와 같은 바뀐 칸 가중치. 없으면 변화를 그리지 못했다
  KL    = max(α·KL(sg(post) ‖ prior) + (1−α)·KL(post ‖ sg(prior)), free_bits)   (KL balancing, t ≥ 1)
  kl_mode: v3 (DreamerV3, rssm_v3):
    복원 = obs_weight · mean_(B,T) Σ_픽셀 w·(x̂ − x)²   ([0,1] 픽셀 기준. [-1,1] 오차²/4)
    KL   = dyn · mean max(KL(sg(post) ‖ prior), free) + rep · mean max(KL(post ‖ sg(prior)), free)
           KL은 변수 64개 합 (nats), free bits는 (배치, 시점)마다. 확률은 unimix 섞은 것
    v2의 '변수 평균 KL + 픽셀 평균 복원'을 그대로 두고 KL 계수만 바꾸면 복원 대비 KL 비중이 원본 V3와 달라져서 단위까지 V3에 맞춘다.
메모리 (rssm_mem, 2026-11-24 사용자 확인, 설계 ①A ②a β):
  디코더 입력에 칸별 메모리 (시점 t = 시퀀스 안 프레임 0..t−1의 칸별 최신 합성, 실제 위치, src/models/memory.py tile_composite_seq).
  query[t] = 위치[t−1] + 행동[t−1] 방향 (평가 때도 다음 프레임 위치를 모르고 같은 규칙). 샘플마다 memory_drop 확률로 메모리 전체를 0으로.
  prior 복원 손실: posterior는 x_t를 이미 봐서 메모리 없이도 복원할 수 있다 → 디코더가 메모리를 무시하도록 배울 위험.
    상상 때와 같은 입력 decode(h_t, prior 샘플 ẑ_t, 메모리)로도 x_t를 복원하게 한다 (가중치는 posterior 쪽과 같음, t ≥ 1).
    h와 prior는 detach: 이 손실은 디코더만 학습시켜 RSSM 상태 학습(복원 + KL)은 rssm_v3와 같게 둔다.
시퀀스 샘플링: 길이 T 구간을 뽑되, mix 비율만큼은 상호작용(성공·실패)이 들어간 구간을 뽑는다 (상호작용 위치는 구간 안 무작위).
"""
import argparse
import csv
import json
import os
import pathlib
import sys
import time

os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')  # rssm_mem 배치 32가 기본 할당으로는 16GB를 넘어 멈춤
import numpy as np
import torch
import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src.dataset import FrameDataset, list_episodes, split_episodes  # noqa: E402
from src.rollout import save_side_by_side_gif, to_uint8  # noqa: E402
from src.env import TILE, VIEW  # noqa: E402
from src.models.memory import AGE_SCALE, tile_composite_seq  # noqa: E402
from src.models.memory_model import action_delta  # noqa: E402
from src.models.rssm import categorical_state, log_probs  # noqa: E402
from src.train import build_model, device, wrap_model  # noqa: E402


def kl_v3(post, prior, stoch, discrete, unimix, dyn, rep, free):
  """DreamerV3 KL. 반환: (손실, dyn KL 평균 nats)."""
  lp, lq = log_probs(post, stoch, discrete, unimix), log_probs(prior, stoch, discrete, unimix)
  kl = lambda a, b: (a.exp() * (a - b)).sum((-2, -1))  # noqa: E731  [B, T], 변수 64개 합
  k_dyn, k_rep = kl(lp.detach(), lq), kl(lp, lq.detach())
  loss = dyn * k_dyn.clamp(min=free).mean() + rep * k_rep.clamp(min=free).mean()
  return loss, k_dyn.mean()


def kl_balancing(post, prior, stoch, discrete, alpha):
  post = post.float().reshape(*post.shape[:-1], stoch, discrete)
  prior = prior.float().reshape(*prior.shape[:-1], stoch, discrete)
  lp, lq = post.log_softmax(-1), prior.log_softmax(-1)
  kl = lambda a, b: (a.exp() * (a - b)).sum(-1).mean()  # noqa: E731  변수 64개·시간·배치 평균
  return alpha * kl(lp.detach(), lq) + (1 - alpha) * kl(lp, lq.detach())


class SequenceSampler:
  """길이 T 시퀀스: frames [B, T, 3, H, W], prev_actions [B, T] (첫 칸 −1), weight [B, T, 1, H, W]."""

  def __init__(self, ds, T, mix, lam):
    self.ds, self.T, self.lam = ds, T, lam
    starts = ds.valid_starts(T)
    self.starts = starts
    self.valid = torch.zeros(len(ds), dtype=torch.bool, device=ds.device)
    self.valid[starts] = True
    self.pools = {}
    if len(mix) > 1:
      ds.load_interact_index(pathlib.Path(ds.files[0]).parent / 'interact_index.npz')
      t = torch.arange(len(ds) - 1, device=ds.device)
      self.pools = {'inter_ok': t[ds.inter[t] == 1], 'inter_fail': t[ds.inter[t] >= 2]}
    self.mix = mix

  def sample(self, B, generator=None):
    dev = self.ds.device
    names = list(self.mix)
    counts = [int(round(B * self.mix[n])) for n in names]
    counts[names.index('all')] = B - sum(c for n, c in zip(names, counts) if n != 'all')
    s = []
    for n, c in zip(names, counts):
      if n == 'all':
        s.append(self.starts[torch.randint(len(self.starts), (c,), device=dev, generator=generator)])
        continue
      pool = self.pools[n]
      t = pool[torch.randint(len(pool), (c,), device=dev, generator=generator)]
      # 상호작용 t → t+1이 구간 안 무작위 위치에 오도록 시작점을 고른다. 에피소드 경계를 넘으면 일반 구간으로 대체
      st = t - torch.randint(0, self.T - 1, (c,), device=dev, generator=generator)
      ok = (st >= 0) & self.valid[st.clamp(min=0)]
      st[~ok] = self.starts[torch.randint(len(self.starts), (int((~ok).sum()),), device=dev, generator=generator)]
      s.append(st)
    st = torch.cat(s)
    idx = st[:, None] + torch.arange(self.T, device=dev)
    frames = self.ds.to_float(self.ds.obs[idx])
    prev = torch.full((B, self.T), -1, dtype=torch.long, device=dev)
    prev[:, 1:] = self.ds.actions[idx[:, :-1]]   # action[t]는 obs[t] → obs[t+1]
    weight = None
    if self.lam > 0:
      w = self.ds.change_weight(idx[:, :-1].flatten(), self.lam)   # 전이 t → t+1의 가중치는 t+1 프레임에
      weight = torch.ones(B, self.T, 1, 72, 72, device=dev)
      weight[:, 1:] = w.view(B, self.T - 1, 1, 72, 72)
    pos = self.ds.extra['player_pos'][idx] if 'player_pos' in self.ds.extra else None   # [B, T, 2]
    return frames, prev, weight, pos


def sequence_memory(frames, prev, pos, drop, old=False):
  """[B, T, 5, H, W] 학습용 메모리. 시점 t의 예상 위치 = 위치[t−1] + 행동[t−1] 방향.
  old = True: (메모리, 같은 칸을 처음 본 모습 메모리) 쌍을 돌려준다 (corrupt_memory용). drop은 둘에 똑같이."""
  B, T = prev.shape
  query = pos.clone()
  query[:, 1:] = pos[:, :-1] + action_delta(prev[:, 1:].flatten()).view(B, T - 1, 2)
  mem = tile_composite_seq(frames, pos, query)
  keep = (torch.rand(B, device=frames.device) >= drop).to(mem.dtype).view(B, 1, 1, 1, 1)
  if old:
    return mem * keep, tile_composite_seq(frames, pos, query, first=True) * keep
  return mem * keep


def corrupt_memory(mem, mem_old, p, max_age, old_frac):
  """1안 (2026-11-26 확인): 메모리 오염 흉내. 상상할 때 디코더는 자기가 그린 프레임을 나이 1 메모리로 받는다.
  학습 메모리는 늘 실제 프레임이라 '최근 메모리 = 정답'으로 배우는 것을 막는다.
  대상: 나이 ≤ max_age인 칸 (h가 확인할 수 있는 칸). 그중 비율 p를 바꾼다:
    old_frac 확률로 그 칸을 처음 본 모습 (mem_old, 되돌림 흉내), 나머지는 같은 시점 시야의 무작위 다른 칸.
  RGB만 바꾸고 mask·나이 채널은 그대로 둔다 (오염된 칸도 최근에 본 칸처럼 보이게).
  mem, mem_old [B, T, 5, H, W] → [B, T, 5, H, W]"""
  B, T = mem.shape[:2]
  vx, vy = VIEW
  tiles = lambda m: m[:, :, :3, :vy * TILE, :vx * TILE].reshape(B, T, 3, vy, TILE, vx, TILE) \
      .permute(0, 1, 3, 5, 2, 4, 6).reshape(B, T, vy * vx, 3, TILE, TILE)  # noqa: E731
  cur, old = tiles(mem), tiles(mem_old)
  has = mem[:, :, 3, :vy * TILE:TILE, :vx * TILE:TILE].reshape(B, T, vy * vx) > 0
  age = (mem[:, :, 4, :vy * TILE:TILE, :vx * TILE:TILE].reshape(B, T, vy * vx) * AGE_SCALE).round()
  sel = has & (age <= max_age) & (torch.rand(B, T, vy * vx, device=mem.device) < p)
  use_old = torch.rand(B, T, vy * vx, device=mem.device) < old_frac
  idx = torch.randint(0, vy * vx, (B, T, vy * vx), device=mem.device)
  other = cur.gather(2, idx[..., None, None, None].expand_as(cur))
  new = torch.where(sel[..., None, None, None], torch.where(use_old[..., None, None, None], old, other), cur)
  out = mem.clone()
  out[:, :, :3, :vy * TILE, :vx * TILE] = new.view(B, T, vy, vx, 3, TILE, TILE).permute(0, 1, 4, 2, 5, 3, 6) \
      .reshape(B, T, 3, vy * TILE, vx * TILE)
  out[:, :, :3] *= out[:, :, 3:4]
  return out


@torch.no_grad()
def evaluate(net, val, cfg, dev, out_dir, step):
  """검증 구간에서 실제 context K장(행동 포함)으로 상태를 만든 뒤 T스텝 상상. horizon별 MSE + B0."""
  net.eval()
  model = wrap_model(net, cfg)
  K, T = cfg['model']['context'], cfg['eval']['rollout_len']
  g = torch.Generator(device=dev).manual_seed(123)
  frames, actions = val.sample(cfg['eval']['num_rollouts'], 1, K + T - 1, generator=g)  # 프레임 K+T장, 전이 K+T−1개
  torch.manual_seed(0)  # prior 샘플 재현
  state = model.init_context(frames[:, :K], actions[:, :K - 1])
  preds = []
  for t in range(T):
    f, state = model.step(state, actions[:, K - 1 + t])
    preds.append(f)
  pred, real = torch.stack(preds, 1), frames[:, K:]
  mse = ((pred - real) ** 2).mean((0, 2, 3, 4)).cpu().numpy()
  b0 = ((frames[:, K - 1:K] - real) ** 2).mean((0, 2, 3, 4)).cpu().numpy()
  res = {f'rollout_mse@{h}': float(mse[h - 1]) for h in cfg['eval']['horizons'] if h <= T}
  res.update({f'b0_mse@{h}': float(b0[h - 1]) for h in cfg['eval']['horizons'] if h <= T})
  save_side_by_side_gif(out_dir / f'rollout_{step:07d}.gif', to_uint8(real[0]), to_uint8(pred[0]))
  net.train()
  return res


def main():
  p = argparse.ArgumentParser()
  p.add_argument('--config', required=True)
  p.add_argument('--resume', default=None)
  p.add_argument('--overfit', type=int, default=0, help='>0이면 고정 배치 하나로 이만큼 학습 (sanity check)')
  args = p.parse_args()
  cfg = yaml.safe_load(open(args.config))
  tc = cfg['train']
  torch.manual_seed(cfg['seed'])
  np.random.seed(cfg['seed'])
  dev = device()
  out_dir = pathlib.Path(cfg['out_dir'])
  out_dir.mkdir(parents=True, exist_ok=True)
  yaml.safe_dump(cfg, open(out_dir / 'config.yaml', 'w'))

  t0 = time.time()
  tr_files, va_files = split_episodes(list_episodes(cfg['data_dir']))
  train = FrameDataset(tr_files, dev)
  val = FrameDataset(va_files, dev)
  sampler = SequenceSampler(train, tc['seq_len'], tc['mix'], tc.get('change_weight', 0.0))
  print(f'data: train {len(train)} frames / {len(tr_files)} eps, val {len(val)} / {len(va_files)} eps '
        f'({time.time() - t0:.0f}s)', flush=True)

  net = build_model(cfg).to(dev)
  print(f'params {sum(p.numel() for p in net.parameters()) / 1e6:.1f}M', flush=True)
  opt = torch.optim.Adam(net.parameters(), lr=tc['lr'], eps=tc.get('eps', 1e-8))
  step = 0
  if args.resume:
    ck = torch.load(args.resume, map_location=dev)
    net.load_state_dict(ck['net'])
    opt.load_state_dict(ck['opt'])
    step = ck['step']

  S, D = net.stoch, net.discrete
  steps = args.overfit or tc['steps']
  fixed = sampler.sample(tc['batch']) if args.overfit else None
  log_f = open(out_dir / ('overfit.csv' if args.overfit else 'log.csv'), 'a', newline='')
  log = csv.writer(log_f)
  amp = dev.type == 'cuda'
  t0, run = time.time(), []
  while step < steps:
    frames, prev, weight, pos = fixed if fixed else sampler.sample(tc['batch'])
    mcfg = tc.get('memory')
    cc = mcfg.get('corrupt') if mcfg else None
    mem, mem_old = sequence_memory(frames, prev, pos, mcfg['drop'], old=True) if cc else \
        (sequence_memory(frames, prev, pos, mcfg['drop']) if mcfg else None, None)
    with torch.autocast(dev.type, torch.bfloat16, enabled=amp):
      hs, zs, prior, post = net.observe(frames, prev)
      recon = net.decode(hs.flatten(0, 1), zs.flatten(0, 1), None if mem is None else mem.flatten(0, 1)).float().view_as(frames)
      recon_p = None
      if mcfg and mcfg.get('prior_recon'):  # 상상 때와 같은 입력: prior 샘플 + 메모리 (t ≥ 1)
        zp = categorical_state(prior[:, 1:].detach(), S, D, net.unimix)
        mem_p = mem[:, 1:]
        if cc:  # 1안: prior 복원 쪽 메모리만 오염 (posterior 쪽은 현재 프레임을 봐서 배울 게 없음)
          mem_p = corrupt_memory(mem_p, mem_old[:, 1:], cc['p'], cc['max_age'], cc['old_frac'])
        recon_p = net.decode(hs[:, 1:].detach().flatten(0, 1), zp.flatten(0, 1),
                             mem_p.flatten(0, 1)).float().view_as(frames[:, 1:])
    v3 = tc.get('kl_mode') == 'v3'
    if v3:
      err = (recon - frames) ** 2 / 4  # [0,1] 픽셀 기준 제곱 오차
      loss_obs = tc['obs_weight'] * (err if weight is None else err * weight).sum((2, 3, 4)).mean()
      loss_kl, kl_raw = kl_v3(post[:, 1:], prior[:, 1:], S, D, net.unimix, tc['kl_dyn'], tc['kl_rep'], tc['free_bits'])
      loss = loss_obs + loss_kl
      if recon_p is not None:
        err_p = (recon_p - frames[:, 1:]) ** 2 / 4
        loss_obs_p = tc['obs_weight'] * (err_p if weight is None else err_p * weight[:, 1:]).sum((2, 3, 4)).mean()
        loss = loss + loss_obs_p
    else:
      err = (recon - frames) ** 2 / (2 * tc['obs_std'] ** 2)
      loss_obs = tc['obs_weight'] * (err if weight is None else err * weight).mean()
      kl_raw = kl_balancing(post[:, 1:], prior[:, 1:], S, D, tc['kl_alpha'])
      loss_kl = torch.clamp(kl_raw, min=tc['free_bits'])
      loss = loss_obs + tc['kl_weight'] * loss_kl
    opt.zero_grad(set_to_none=True)
    loss.backward()
    gn = torch.nn.utils.clip_grad_norm_(net.parameters(), tc['grad_clip'])
    opt.step()
    step += 1
    if step % 10 == 0:
      mse = float(((recon - frames) ** 2).mean())
      mse_p = float(((recon_p - frames[:, 1:]) ** 2).mean()) if recon_p is not None else float('nan')
      run.append((loss.item(), loss_obs.item(), kl_raw.item(), mse, mse_p))

    if step % tc['log_every'] == 0:
      m = np.mean(run, 0)
      rate = tc['log_every'] / (time.time() - t0)
      print(f'step {step} loss {m[0]:.4f} obs {m[1]:.4f} kl {m[2]:.3f} mse {m[3]:.5f} prior_mse {m[4]:.5f} gn {gn:.2f} {rate:.2f} it/s',
            flush=True)
      log.writerow(['train', step, *[float(v) for v in m], float(gn), time.time()])
      log_f.flush()
      run, t0 = [], time.time()
    if not args.overfit and (step % tc['eval_every'] == 0 or step == steps):
      res = evaluate(net, val, cfg, dev, out_dir, step)
      print(f'eval {step} ' + json.dumps({k: round(v, 5) for k, v in res.items()}), flush=True)
      log.writerow(['eval', step, json.dumps(res), '', time.time()])
      log_f.flush()
      t0 = time.time()
    if not args.overfit and (step % tc['ckpt_every'] == 0 or step == steps):
      torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), step=step, cfg=cfg), out_dir / 'last.pt')


if __name__ == '__main__':
  main()
