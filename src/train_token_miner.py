"""Phase 4-D: miner 토큰 dynamics 학습.

모델 구조는 4-A·4-B와 같다 (TokenDynamics: MaskGIT, context 4, d384 10층). miner에 맞춘 것:
  행동     latent (LAM 고정, lam_miner_chosen) 또는 실제 행동 (procgen 번호 15개, 라벨 상한 비교용)
  샘플링   전이 균일 (Crafter의 상호작용·memory 풀은 라벨로 만든 것이라 쓰지 않음)
  손실     가중치 없는 MaskGIT CE (miner는 이동마다 흙을 파서 변화가 흔하다)
  memory   9×9 전부 (mem_cells 81), 칸별 최근 토큰 + 나이 (배경 시차 그대로). memory drop 0.2
           memory.key: pos = 칸 지도 (위치 필요), embed = EmbMemory (위치 없이 생김새로 과거 프레임 검색)
  위치     라벨 없이: 실제 프레임 쌍에 config memory.pos_rule 규칙 (token = judge_move, pixel = pixel_judge;
           후보 = lat2move[latent] 또는 실제 행동 vs 정지). 평가에서 모델 프레임에 쓰는 규칙과 같다 (src/models/miner_wm.py)
  검증     val 에피소드에서 실제 context 4장 → 50스텝 상상: 토큰 일치율과 픽셀 MSE (VQ 복원 프레임 vs 실제 프레임)
python src/train_token_miner.py --config configs/lat_mem_miner.yaml [--resume]
"""
import argparse
import json
import math
import pathlib
import sys
import time

import numpy as np
import torch
import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src.models.miner_wm import EmbMemory, MinerMemory, MinerWorldModel, decode_tokens, judge_move, move_delta, pixel_judge  # noqa: E402
from src.models.token_wm import TokenDynamics  # noqa: E402
from src.models.vqvae import VQVAE  # noqa: E402
from src.train_lam_procgen import Tokens, episode_files  # noqa: E402


def device():
  return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def load_vq(cfg, dev):
  ck = torch.load(pathlib.Path(cfg['model']['vq_dir']) / 'last.pt', map_location=dev, weights_only=False)
  vq = VQVAE(**ck['cfg']['model']).to(dev).eval()
  vq.load_state_dict(ck['model'])
  return vq


def tables(cfg):
  lat = cfg['model'].get('latent')
  if not lat:
    return None, None
  tb = np.load(pathlib.Path(lat['dir']) / 'tables.npz')
  return torch.from_numpy(tb['act2lat']).long(), torch.from_numpy(tb['lat2move']).long()


def build(cfg):
  m = cfg['model']
  n_act = len(tables(cfg)[1]) if m.get('latent') else 15
  return TokenDynamics(m['vocab'], context=m['context'], num_actions=n_act, memory=bool(m.get('memory')),
                       mem_cells=81, **m['transformer'])


def wrap(net, cfg, dev):
  a2l, l2m = tables(cfg)
  wm = MinerWorldModel(net, load_vq(cfg, dev), a2l, l2m)
  mm = cfg['model'].get('memory') or {}
  wm.pos_rule = mm.get('pos_rule', 'token')                          # 학습 사전 계산과 같은 규칙 (config에 없으면 token)
  wm.mem_key = mm.get('key', 'pos')
  wm.emb_args = mm.get('embed', {})
  return wm


class MinerData(Tokens):
  """Tokens + 조건 행동 cond [N] (latent 또는 실제 행동) + 위치 후보 move [N] + 라벨 없는 상대 위치 pos [N, 2]."""

  def __init__(self, cfg, split, dev):
    m = cfg['model']
    super().__init__(episode_files(cfg, split), m['token_dir'], dev, split)
    if m.get('latent'):
      lz = np.load(pathlib.Path(m['latent']['dir']) / 'latents.npz')
      self.cond = torch.from_numpy(np.concatenate([lz[f'{split}/{n}'] for n in self.names]).astype(np.int64)).to(dev)
      self.move = tables(cfg)[1].to(dev)[self.cond]
    else:
      self.cond, self.move = self.actions, self.actions
    ti = self.transitions()
    d = torch.zeros(len(self.obs), 2, dtype=torch.long, device=dev)
    mm = m.get('memory') or {}
    if mm.get('pos_rule', 'token') == 'pixel':                       # 평가와 같은 복원 프레임 픽셀 판정
      vq = load_vq(cfg, dev)
      for i in range(0, len(ti), 4096):
        t = ti[i:i + 4096]
        d[t + 1] = pixel_judge(decode_tokens(vq, self.obs[t]), decode_tokens(vq, self.obs[t + 1]), self.move[t])
    else:
      for i in range(0, len(ti), 65536):                             # 프레임 t → t+1 이동 (라벨 없음)
        t = ti[i:i + 65536]
        d[t + 1] = judge_move(self.obs[t], self.obs[t + 1], self.move[t])
    self.pos = torch.zeros_like(d)
    for s, l in self.episodes:                                       # 에피소드마다 누적 (첫 프레임 = 원점)
      self.pos[s:s + l] = d[s:s + l].cumsum(0)

  @torch.no_grad()
  def precompute_memory_embed(self, vocab, codebook, args):
    """EmbMemory (위치 없는 memory) 사전 계산 (평가 step과 같은 순서: 프레임 0..t를 쓰고 현재 프레임 t + 후보 이동으로 읽음). 에피소드마다 독립 bank."""
    N, dev = len(self.obs), self.device
    self.mem_tok = torch.full((N, 81), vocab, dtype=torch.long, device=dev)
    self.mem_age = torch.zeros(N, 81, dtype=torch.long, device=dev)
    start = torch.tensor([s for s, _ in self.episodes], device=dev)
    length = torch.tensor([l for _, l in self.episodes], device=dev)
    mem = EmbMemory(len(self.episodes), vocab, codebook, dev, cap=int(length.max()), **args)
    self.reg_stats = []
    for t in range(int(length.max())):
      on = t < length
      g = torch.where(on, start + t, start)
      mem.write(self.obs[g])
      tok, age, _ = mem.read(self.obs[g], move_delta(self.move[g]))
      self.mem_tok[g[on]], self.mem_age[g[on]] = tok[on], age[on]
      if t % 50 == 0 and t > 0:                                       # 정합 점검: 채택된 후보의 d가 라벨 없는 누적 상대 위치와 같은 비율
        idx, d, ok = mem.last[:3]
        pj = self.pos[(start[:, None] + idx).clamp(max=N - 1)]
        true = pj - self.pos[g][:, None]
        sel = ok & on[:, None]
        self.reg_stats.append(((d == true).all(-1)[sel].float().sum().item(), sel.sum().item(), ok[on].float().mean().item()))

  @torch.no_grad()
  def precompute_memory(self, vocab, size=256):
    """mem_tok[t], mem_age[t] [N, 81]: 프레임 t+1을 예측할 때의 memory (프레임 0..t를 쓰고 pos[t] + 후보 이동에서 읽음 = 평가 step과 같은 순서)."""
    N, dev = len(self.obs), self.device
    self.mem_tok = torch.full((N, 81), vocab, dtype=torch.long, device=dev)
    self.mem_age = torch.zeros(N, 81, dtype=torch.long, device=dev)
    start = torch.tensor([s for s, _ in self.episodes], device=dev)
    length = torch.tensor([l for _, l in self.episodes], device=dev)
    mem = MinerMemory(len(self.episodes), vocab, dev, size=size)
    for t in range(int(length.max())):
      on = t < length
      g = torch.where(on, start + t, start)
      mem.write(self.obs[g], self.pos[g])
      tok, age, _ = mem.read(self.pos[g] + move_delta(self.move[g]))
      self.mem_tok[g[on]], self.mem_age[g[on]] = tok[on], age[on]

  def valid_t(self, K):
    """예측할 수 있는 t: context t-K+1..t와 목표 t+1이 같은 에피소드 안."""
    return torch.cat([torch.arange(s + K - 1, s + l - 1, device=self.device) for s, l in self.episodes])


@torch.no_grad()
def evaluate(net, cfg, val, dev, n=32, T=50, horizons=(1, 5, 10, 20, 50)):
  net.eval()
  wm = wrap(net, cfg, dev)
  K = cfg['model']['context']
  g = torch.Generator(device='cpu').manual_seed(123)
  eps = [(s, l) for s, l in val.episodes if l > K + T]
  pick = torch.randint(len(eps), (n,), generator=g)
  starts = torch.tensor([eps[i][0] + int(torch.randint(eps[i][1] - K - T, (1,), generator=g)) for i in pick.tolist()], device=dev)
  idx = starts[:, None] + torch.arange(K + T, device=dev)
  frames = torch.from_numpy(val.frames_u8[idx.cpu().numpy()]).to(dev).permute(0, 1, 4, 2, 3).float() / 127.5 - 1
  st = wm.init_context(frames[:, :K], val.actions[idx[:, :K - 1]])
  acc, mse = [], []
  for t in range(T):
    f, st = wm.step(st, val.actions[idx[:, K - 1 + t]])
    acc.append(float((st['ctx'][:, -1] == val.obs[idx[:, K + t]]).float().mean()))
    mse.append(float(((f - frames[:, K + t]) / 2).pow(2).mean()))
  net.train()
  res = {f'tok_acc@{h}': round(acc[h - 1], 4) for h in horizons}
  res.update({f'mse@{h}': round(mse[h - 1], 5) for h in horizons})
  return res


def main():
  p = argparse.ArgumentParser()
  p.add_argument('--config', required=True)
  p.add_argument('--resume', action='store_true')
  p.add_argument('--max_steps', type=int, default=None)
  a = p.parse_args()
  cfg = yaml.safe_load(open(a.config))
  tc, mc = cfg['train'], cfg['model']
  torch.manual_seed(cfg['seed'])
  dev = device()
  out = pathlib.Path(cfg['out_dir'])
  out.mkdir(parents=True, exist_ok=True)
  (out / 'config.yaml').write_text(yaml.safe_dump(cfg, allow_unicode=True))
  t0 = time.time()
  train, val = MinerData(cfg, 'train', dev), MinerData(cfg, 'val', dev)
  val.frames_u8 = np.concatenate([np.load(f)['obs'] for f in episode_files(cfg, 'val')])
  net = build(cfg).to(dev)
  memory = bool(mc.get('memory'))
  if memory and (mc['memory'].get('key', 'pos') == 'embed'):
    train.precompute_memory_embed(net.vocab, load_vq(cfg, dev).vq.embed, mc['memory'].get('embed', {}))
    c, n, acc = np.sum([r[0] for r in train.reg_stats]), np.sum([r[1] for r in train.reg_stats]), np.mean([r[2] for r in train.reg_stats])
    print(f'embed memory: 채택 후보 정합 = 누적 위치 {c / max(n, 1):.4f} (n={int(n)}), 후보 채택률 {acc:.3f}', flush=True)
  elif memory:
    train.precompute_memory(net.vocab)
  K = mc['context']
  vt = train.valid_t(K)
  print(f'data train {len(train.obs)} frames ({len(vt)} samples), val {len(val.obs)} ({time.time() - t0:.0f}s), '
        f'params {sum(q.numel() for q in net.parameters()) / 1e6:.1f}M', flush=True)
  opt = torch.optim.AdamW([q for q in net.parameters() if q.requires_grad], lr=tc['lr'], weight_decay=tc['weight_decay'])
  steps = tc['steps']
  sched = torch.optim.lr_scheduler.LambdaLR(
      opt, lambda s: min(1, (s + 1) / tc['warmup']) * 0.5 * (1 + math.cos(math.pi * min(1, s / steps))))
  step = 0
  if a.resume and (out / 'last.pt').exists():
    ck = torch.load(out / 'last.pt', map_location=dev, weights_only=False)
    net.load_state_dict(ck['net'])
    opt.load_state_dict(ck['opt'])
    sched.load_state_dict(ck['sched'])
    step = ck['step']
    print(f'resume from {step}', flush=True)
  stop = min(steps, a.max_steps) if a.max_steps else steps
  ar = torch.arange(-K + 1, 1, device=dev)
  t0, run = time.time(), []
  while step < stop:
    t = vt[torch.randint(len(vt), (tc['batch'],), device=dev)]
    ctx, target, cond = train.obs[t[:, None] + ar], train.obs[t + 1], train.cond[t]
    mem = None
    if memory:
      tok, age = train.mem_tok[t].clone(), train.mem_age[t].clone()
      off = torch.rand(len(t), device=dev) < mc['memory']['drop']
      tok[off], age[off] = net.vocab, 0
      mem = (tok, age, torch.zeros_like(tok))
    if tc.get('ctx_noise', 0) > 0:
      p_ = torch.rand(len(ctx), 1, 1, device=dev) * tc['ctx_noise']
      ctx = torch.where(torch.rand(ctx.shape, device=dev) < p_, torch.randint_like(ctx, net.vocab), ctx)
    with torch.autocast(dev.type, torch.bfloat16, enabled=dev.type == 'cuda'):
      loss, acc = net.loss(ctx, target, cond, mem)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    gn = torch.nn.utils.clip_grad_norm_(net.parameters(), tc['grad_clip'])
    opt.step()
    sched.step()
    step += 1
    if step % 10 == 0:
      run.append((loss.item(), acc.item()))
    if step % tc['log_every'] == 0:
      l, ac = np.mean(run, 0)
      print(f'step {step} loss {l:.4f} masked_acc {ac:.4f} gn {gn:.3f} lr {sched.get_last_lr()[0]:.2e} '
            f'{tc["log_every"] / (time.time() - t0):.2f} it/s', flush=True)
      run, t0 = [], time.time()
    if step % tc['eval_every'] == 0 or step == steps:
      print(f'eval {step} ' + json.dumps(evaluate(net, cfg, val, dev)), flush=True)
      t0 = time.time()
    if step % tc['ckpt_every'] == 0 or step == steps or step == stop:
      torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), step=step, cfg=cfg), out / 'last.pt')


if __name__ == '__main__':
  main()
