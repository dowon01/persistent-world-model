"""Phase 4-A 학습: 토큰 dynamics (MaskGIT). python src/train_token.py --config configs/token_k4.yaml

데이터: data/tokens (src/tokenizer.py build). 샘플링·바뀐 칸 가중치는 Phase 1 v3와 같은 FrameDataset 코드를 그대로 쓴다
  (상호작용 풀, memory 풀 비율, 실패 장면 가중치). 픽셀 가중치 지도는 칸 중심에서 읽어 칸(토큰) 가중치로 바꾼다.
memory 모델: 학습 전에 에피소드마다 '다음 프레임을 예측할 때의 memory'를 실제 위치로 미리 계산해 둔다 (precompute_memory).
  평가의 TileMapMemory와 같은 코드라 학습과 평가 규칙이 같다 (받은 모든 프레임, 나이 ≥ 1).
context 토큰 노이즈: 샘플마다 비율 p ~ U(0, ctx_noise)로 context 토큰을 무작위 토큰으로 바꾼다 (Phase 1 context 노이즈 0.1에 해당).
"""
import argparse
import csv
import json
import math
import pathlib
import sys
import time

import numpy as np
import torch
import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src.dataset import FrameDataset, list_episodes, split_episodes  # noqa: E402
from src.models.memory_model import action_delta  # noqa: E402
from src.models.token_wm import NV, TileMapMemory  # noqa: E402
from src.rollout import rollout, save_side_by_side_gif, to_uint8  # noqa: E402
from src.train import build_model, device, wrap_model  # noqa: E402


class TokenDataset(FrameDataset):
  """FrameDataset과 같은 인덱스 체계. obs 대신 tokens [N, 81] (long). self.files는 원본 에피소드 경로 (색인 파일 키가 같음)."""

  def __init__(self, files, token_dir, device, latents=None):
    """latents: 4-B. {에피소드 이름: latent [T]} (src/train_lam.py label) → 행동 대신 latent를 쓴다."""
    toks, acts, pos, starts = [], [], [], []
    n = 0
    for f in files:
      z = np.load(pathlib.Path(token_dir) / pathlib.Path(f).name)
      toks.append(z['tokens'].reshape(len(z['tokens']), -1))
      if latents is None:
        acts.append(np.append(z['action'], 0))  # action[t]: t → t+1, 길이 맞춤용 dummy
      else:
        acts.append(latents[pathlib.Path(f).stem])                   # 같은 길이 (마지막 자리는 0, 쓰이지 않음)
      pos.append(z['player_pos'])
      starts.append((n, len(z['tokens'])))
      n += len(z['tokens'])
    self.device = device
    self.obs = torch.from_numpy(np.concatenate(toks).astype(np.int64)).to(device)
    self.actions = torch.from_numpy(np.concatenate(acts).astype(np.int64)).to(device)
    self.extra = {'player_pos': torch.from_numpy(np.concatenate(pos).astype(np.int64)).to(device)}
    self.episodes, self.files, self.load_actions = starts, list(files), True
    self.move_actions = self.actions                                 # memory 위치를 정하는 이동 (4-B: lat2move[latent])

  @torch.no_grad()
  def precompute_memory(self, vocab, size=160):
    """mem_tok[t], mem_age[t] [N, 63]: 프레임 t+1을 예측할 때의 memory.
    에피소드 안 프레임 0..t를 실제 위치에 쓰고, 예상 위치 pos[t] + 행동 방향에서 읽는다 (평가 step과 같은 순서)."""
    N, dev = len(self.obs), self.device
    self.mem_tok = torch.full((N, NV), vocab, dtype=torch.long, device=dev)
    self.mem_age = torch.zeros(N, NV, dtype=torch.long, device=dev)
    E = len(self.episodes)
    start = torch.tensor([s for s, _ in self.episodes], device=dev)
    length = torch.tensor([l for _, l in self.episodes], device=dev)
    mem = TileMapMemory(E, vocab, dev, size=size)
    pos = self.extra['player_pos']
    for t in range(int(length.max())):
      on = t < length                                                # 이 시각에 프레임이 있는 에피소드
      g = torch.where(on, start + t, start)                                  # 끝난 에피소드는 아무 인덱스 (결과는 버림)
      mem.write(self.obs[g], pos[g])
      q = pos[g] + action_delta(getattr(self, 'move_actions', self.actions)[g])
      tok, age, _ = mem.read(q)
      self.mem_tok[g[on]], self.mem_age[g[on]] = tok[on], age[on]

  def sample_tokens(self, batch, K, mix, lam, fail_target, memory, drop):
    """반환: ctx [B, K, 81], target [B, 81], action [B], weight [B, 81] 또는 None, mem (tok, age, src) 또는 None."""
    if not hasattr(self, '_mixed') or self._mixed_K != K:
      self._mixed, self._mixed_K = self.mixed_pools(K), K
    names = list(mix)
    counts = [int(round(batch * mix[n])) for n in names]
    counts[names.index('all')] = batch - sum(c for n, c in zip(names, counts) if n != 'all')
    t = torch.cat([self._mixed[n][torch.randint(len(self._mixed[n]), (c,), device=self.device)]
                   for n, c in zip(names, counts)])
    ctx = self.obs[t[:, None] + torch.arange(-K + 1, 1, device=self.device)]
    weight = None
    if lam > 0:  # Phase 1 픽셀 가중치 지도 [B, 1, 72, 72] → 칸 중심 값 [B, 81]
      weight = self.change_weight(t, lam, fail_target)[:, 0, 4::8, 4::8].reshape(len(t), -1)
    mem = None
    if memory:
      tok, age = self.mem_tok[t].clone(), self.mem_age[t].clone()
      off = torch.rand(len(t), device=self.device) < drop            # memory를 비우는 샘플
      tok[off], age[off] = self.vocab_size, 0
      mem = (tok, age, torch.zeros_like(tok))
    return ctx, self.obs[t + 1], self.actions[t], weight, mem


@torch.no_grad()
def evaluate(net, val, cfg, dev, out_dir, step):
  """Phase 1~3과 같은 검증: 실제 context K장 → 50스텝 상상, horizon별 MSE (프레임 공간) + B0."""
  net.eval()
  model = wrap_model(net, cfg)
  K, T = cfg['model']['context'], cfg['eval']['rollout_len']
  g = torch.Generator(device=dev).manual_seed(123)
  frames, actions = val.sample(cfg['eval']['num_rollouts'], K, T, generator=g)
  pred = rollout(model, frames[:, :K], actions)
  real = frames[:, K:]
  mse = ((pred - real) ** 2).mean((0, 2, 3, 4)).cpu().numpy()
  b0 = ((frames[:, K - 1:K] - real) ** 2).mean((0, 2, 3, 4)).cpu().numpy()
  res = {f'rollout_mse@{h}': float(mse[h - 1]) for h in cfg['eval']['horizons']}
  res.update({f'b0_mse@{h}': float(b0[h - 1]) for h in cfg['eval']['horizons']})
  save_side_by_side_gif(out_dir / f'rollout_{step:07d}.gif', to_uint8(real[0]), to_uint8(pred[0]))
  net.train()
  return res


def main():
  p = argparse.ArgumentParser()
  p.add_argument('--config', required=True)
  p.add_argument('--resume', default=None)
  p.add_argument('--max_steps', type=int, default=None, help='속도 측정용')
  args = p.parse_args()
  cfg = yaml.safe_load(open(args.config))
  tc, mc = cfg['train'], cfg['model']
  torch.manual_seed(cfg['seed'])
  np.random.seed(cfg['seed'])
  dev = device()
  out_dir = pathlib.Path(cfg['out_dir'])
  out_dir.mkdir(parents=True, exist_ok=True)
  (out_dir / 'config.yaml').write_text(yaml.safe_dump(cfg, allow_unicode=True))

  t0 = time.time()
  tr_files, va_files = split_episodes(list_episodes(cfg['data_dir']))
  lat = mc.get('latent')
  if lat:  # 4-B: 행동 라벨 대신 고정된 LAM의 latent. memory 위치도 라벨 없는 lat2move 표로
    lz = np.load(pathlib.Path(lat['dir']) / 'latents.npz')
    train = TokenDataset(tr_files, mc['token_dir'], dev, latents={k: lz[k] for k in lz.files})
    lat2move = torch.from_numpy(np.load(pathlib.Path(lat['dir']) / 'tables.npz')['lat2move']).to(dev)
    train.move_actions = lat2move[train.actions]
  else:
    train = TokenDataset(tr_files, mc['token_dir'], dev)
  val = FrameDataset(va_files, dev)                                  # 검증 MSE는 프레임 공간에서 (Phase 1~3과 같은 기준)
  train.load_interact_index(pathlib.Path(cfg['data_dir']) / 'interact_index.npz')
  if any(k.startswith('mem_') for k in tc['mix']):                   # memory 풀 (Phase 1 v3와 같은 색인)
    train.load_memory_index(pathlib.Path(cfg['data_dir']) / tc['memory_index'])
  net = build_model(cfg).to(dev)
  memory = bool(mc.get('memory'))
  if memory:
    train.vocab_size = net.vocab
    train.precompute_memory(net.vocab)
  print(f'data: train {len(train)} frames / {len(tr_files)} eps, val {len(val)} ({time.time() - t0:.0f}s)', flush=True)
  print(f'params {sum(p.numel() for p in net.parameters()) / 1e6:.1f}M', flush=True)
  opt = torch.optim.AdamW([q for q in net.parameters() if q.requires_grad], lr=tc['lr'], weight_decay=tc['weight_decay'])
  steps = tc['steps']
  sched = torch.optim.lr_scheduler.LambdaLR(
      opt, lambda s: min(1, (s + 1) / tc['warmup']) * 0.5 * (1 + math.cos(math.pi * min(1, s / steps))))
  step = 0
  if args.resume:
    ck = torch.load(args.resume, map_location=dev)
    net.load_state_dict(ck['net'])
    opt.load_state_dict(ck['opt'])
    sched.load_state_dict(ck['sched'])
    step = ck['step']

  K = mc['context']
  log_f = open(out_dir / 'log.csv', 'a', newline='')
  log = csv.writer(log_f)
  amp = dev.type == 'cuda'
  t0, run = time.time(), []
  stop = min(steps, args.max_steps) if args.max_steps else steps
  while step < stop:
    ctx, target, action, weight, mem = train.sample_tokens(
        tc['batch'], K, tc['mix'], tc.get('change_weight', 0.0), tc.get('fail_target_weight', False),
        memory, mc['memory']['drop'] if memory else 0.0)
    if tc.get('ctx_noise', 0) > 0:  # context 토큰 일부를 무작위 토큰으로
      p_ = torch.rand(len(ctx), 1, 1, device=dev) * tc['ctx_noise']
      flip = torch.rand(ctx.shape, device=dev) < p_
      ctx = torch.where(flip, torch.randint_like(ctx, net.vocab), ctx)
    with torch.autocast(dev.type, torch.bfloat16, enabled=amp):
      loss, acc = net.loss(ctx, target, action, mem, weight)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    gn = torch.nn.utils.clip_grad_norm_(net.parameters(), tc['grad_clip'])
    opt.step()
    sched.step()
    step += 1
    if step % 10 == 0:
      run.append((loss.item(), acc.item()))
    if step % tc['log_every'] == 0:
      rate = tc['log_every'] / (time.time() - t0)
      l, a = np.mean([r[0] for r in run]), np.mean([r[1] for r in run])
      print(f'step {step} loss {l:.4f} masked_acc {a:.4f} gn {gn:.3f} lr {sched.get_last_lr()[0]:.2e} {rate:.2f} it/s', flush=True)
      log.writerow(['train', step, float(l), float(a), float(gn), time.time()])
      log_f.flush()
      run, t0 = [], time.time()
    if step % tc['eval_every'] == 0 or step == steps:
      res = evaluate(net, val, cfg, dev, out_dir, step)
      print(f'eval {step} ' + json.dumps({k: round(v, 5) for k, v in res.items()}), flush=True)
      log.writerow(['eval', step, json.dumps(res), '', '', time.time()])
      log_f.flush()
      t0 = time.time()
    if step % tc['ckpt_every'] == 0 or step == steps:
      torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), step=step, cfg=cfg),
                 out_dir / 'last.pt')


if __name__ == '__main__':
  main()
