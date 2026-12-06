"""Phase 4-D: Procgen miner latent action 모델 학습 · 라벨 · 분석 · 선택.

LAM 모델·손실은 4-B와 같다 (src/models/lam.py). 이 파일은 데이터와 분석만 miner에 맞춘다:
  데이터  토큰 = VQ-VAE 칸 단위 토큰 (data/procgen_miner_tokens_fp32/<split>/<에피소드>.npy uint16 [T+1, 9, 9], vocab = 코드 수)
          행동 라벨 = data/procgen_miner/<split>/<에피소드>.npz action (분석·대응표에만)
  이동 판정 (라벨 없음): 카메라가 플레이어를 칸 단위로 따라가므로, 연속 토큰 격자를 한 칸 밀었을 때 겹치는 칸이 가장 많이 같은 방향
          = 화면 이동 (token_shift). 칸 단위 토크나이저라 같은 칸은 항상 같은 토큰이어서 정확히 판정된다.
          (Crafter의 estimate_move는 디코딩한 프레임의 8px 밀림 오차를 비교 — 같은 생각을 토큰에서 한다.)
  선택 기준 (4-B와 같음): 실제로 화면이 움직인 검증 전이에서 네 방향 이동 각각, latent의 이동 방향 표(lat2move)가 그 행동과 같은 비율 ≥ 0.9.
          둘 다 통과하면 16 (4-B 교훈: 코드 8개 LAM은 드문 사건을 noop latent에 합쳤다). Crafter의 설치 분리 기준은 miner에 대응 행동이 없어 쓰지 않는다.
python src/train_lam_procgen.py train  --config configs/lam_miner_16.yaml
python src/train_lam_procgen.py label  --config configs/lam_miner_16.yaml
python src/train_lam_procgen.py choose outputs/lam_miner_8 outputs/lam_miner_16 --link outputs/lam_miner_chosen
"""
import argparse
import glob
import json
import math
import pathlib
import sys
import time

import numpy as np
import torch
import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src.collect_procgen import DOWN, LEFT, NOOP, RIGHT, UP  # noqa: E402
from src.models.lam import LatentActionModel  # noqa: E402
from src.train_lam import nmi  # noqa: E402

NAMES = {NOOP: 'noop', LEFT: 'left', RIGHT: 'right', UP: 'up', DOWN: 'down'}
MOVES = [LEFT, RIGHT, UP, DOWN]
# 플레이어가 (dx, dy) 칸 움직이면 화면 내용은 반대로 밀린다: x1[y, x] = x0[y + dy, x + dx]
SHIFT_OF = {NOOP: (0, 0), LEFT: (-1, 0), RIGHT: (1, 0), UP: (0, -1), DOWN: (0, 1)}
SHIFTS = [NOOP, LEFT, RIGHT, UP, DOWN]


def device():
  return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class Tokens:
  """에피소드 토큰을 이어 붙인 것. obs [N, 81] long, actions [N] long (에피소드 마지막 프레임 자리는 noop), episodes [(시작, 길이)]."""

  def __init__(self, files, token_dir, dev, split):
    obs, act, self.episodes, self.names, s = [], [], [], [], 0
    for f in files:
      t = np.load(pathlib.Path(token_dir) / split / (pathlib.Path(f).stem + '.npy')).astype(np.int64).reshape(-1, 81)
      a = np.load(f)['action'].astype(np.int64)
      obs.append(t)
      act.append(np.concatenate([a, [NOOP]]))
      self.episodes.append((s, len(t)))
      self.names.append(pathlib.Path(f).stem)
      s += len(t)
    self.obs = torch.from_numpy(np.concatenate(obs)).to(dev)
    self.actions = torch.from_numpy(np.concatenate(act)).to(dev)
    self.device = dev

  def transitions(self):
    return torch.cat([torch.arange(s, s + l - 1, device=self.device) for s, l in self.episodes])


def episode_files(cfg, split):
  return sorted(glob.glob(f"{cfg['data_dir']}/{split}/*.npz"))


@torch.no_grad()
def token_shift(x0, x1):
  """x0, x1 [B, 81] → 화면 이동으로 판정한 행동 번호 [B] (SHIFTS 중 겹치는 칸 일치율이 가장 높은 것) 와 그 일치율.
  같으면 (0, 0)을 우선 (동률일 때 argmax가 앞 번호를 고르고 NOOP이 첫 번째)."""
  a, b = x0.view(-1, 9, 9), x1.view(-1, 9, 9)
  score = []
  for m in SHIFTS:
    dx, dy = SHIFT_OF[m]
    ya, yb = slice(max(0, dy), 9 + min(0, dy)), slice(max(0, -dy), 9 - max(0, dy))
    xa, xb = slice(max(0, dx), 9 + min(0, dx)), slice(max(0, -dx), 9 - max(0, dx))
    score.append((a[:, ya, xa] == b[:, yb, xb]).float().mean((1, 2)))
  score = torch.stack(score, 1)
  best = score.argmax(1)
  return torch.tensor(SHIFTS, device=x0.device)[best], score.max(1).values


@torch.no_grad()
def infer_all(net, ds, ti, batch=4096):
  net.eval()
  out = []
  for i in range(0, len(ti), batch):
    t = ti[i:i + batch]
    with torch.autocast(ds.device.type, torch.bfloat16, enabled=ds.device.type == 'cuda'):
      out.append(net.infer(ds.obs[t], ds.obs[t + 1]))
  net.train()
  return torch.cat(out)


def moves_of(ds, ti, batch=8192):
  return torch.cat([token_shift(ds.obs[ti[i:i + batch]], ds.obs[ti[i:i + batch] + 1])[0] for i in range(0, len(ti), batch)])


@torch.no_grad()
def evaluate(net, vds, vidx, vmove):
  lat = infer_all(net, vds, vidx)
  act = vds.actions[vidx]
  pur = {}
  for a in MOVES:
    sel = (act == a) & (vmove == a)                                  # 행동대로 화면이 움직인 전이
    v = torch.bincount(lat[sel], minlength=net.codes)
    pur[NAMES[a]] = (int(v.argmax()), round(float(v.max() / v.sum().clamp(min=1)), 3))
  use = torch.bincount(lat, minlength=net.codes).float() / len(lat)
  return dict(nmi=round(nmi(act.cpu().numpy(), lat.cpu().numpy()), 4), purity={k: v[1] for k, v in pur.items()},
              argmax={k: v[0] for k, v in pur.items()}, usage=[round(float(u), 3) for u in use])


def train(cfg, resume=False):
  dev = device()
  torch.manual_seed(cfg['seed'])
  out = pathlib.Path(cfg['out_dir'])
  out.mkdir(parents=True, exist_ok=True)
  (out / 'config.yaml').write_text(yaml.safe_dump(cfg, allow_unicode=True))
  tc, mc = cfg['train'], cfg['model']
  ds = Tokens(episode_files(cfg, 'train'), mc['token_dir'], dev, 'train')
  vds = Tokens(episode_files(cfg, 'val'), mc['token_dir'], dev, 'val')
  idx, vidx = ds.transitions(), vds.transitions()
  vmove = moves_of(vds, vidx)
  net = LatentActionModel(mc['vocab'], **mc['lam']).to(dev)
  print(f'train {len(idx)} transitions, val {len(vidx)}, params {sum(p.numel() for p in net.parameters()) / 1e6:.2f}M', flush=True)
  opt = torch.optim.AdamW(net.parameters(), lr=tc['lr'], weight_decay=tc['weight_decay'])
  steps = tc['steps']
  sched = torch.optim.lr_scheduler.LambdaLR(
      opt, lambda s: min(1, (s + 1) / tc['warmup']) * 0.5 * (1 + math.cos(math.pi * min(1, s / steps))))
  step, t0, run = 0, time.time(), []
  if resume and (out / 'last.pt').exists():
    ck = torch.load(out / 'last.pt', map_location=dev, weights_only=False)
    net.load_state_dict(ck['net'])
    opt.load_state_dict(ck['opt'])
    sched.load_state_dict(ck['sched'])
    step = ck['step']
    print(f'resume from step {step}', flush=True)
  while step < steps:
    t = idx[torch.randint(len(idx), (tc['batch'],), device=dev)]
    with torch.autocast(dev.type, torch.bfloat16, enabled=dev.type == 'cuda'):
      loss, info = net.loss(ds.obs[t], ds.obs[t + 1], tc['change_weight'], tc.get('change_norm', False))
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), tc['grad_clip'])
    opt.step()
    sched.step()
    step += 1
    run.append([loss.item(), info['acc'].item(), info['chg_acc'].item(), info['ppl'].item()])
    if step % tc['log_every'] == 0:
      m = np.mean(run, 0)
      print(f'step {step} loss {m[0]:.4f} acc {m[1]:.4f} chg_acc {m[2]:.4f} ppl {m[3]:.2f} '
            f'{tc["log_every"] / (time.time() - t0):.1f} it/s', flush=True)
      run, t0 = [], time.time()
    if step % tc['eval_every'] == 0 or step == steps:
      print(f'eval {step} ' + json.dumps(evaluate(net, vds, vidx, vmove)), flush=True)
      t0 = time.time()
    if step % tc.get('ckpt_every', 1000) == 0 or step == steps:
      torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), step=step, cfg=cfg), out / 'last.pt')


@torch.no_grad()
def label(cfg):
  dev = device()
  out = pathlib.Path(cfg['out_dir'])
  mc = cfg['model']
  net = LatentActionModel(mc['vocab'], **mc['lam']).to(dev)
  net.load_state_dict(torch.load(out / 'last.pt', map_location=dev, weights_only=False)['net'])
  lat_by_ep, parts = {}, {}
  for split in ['train', 'val']:
    ds = Tokens(episode_files(cfg, split), mc['token_dir'], dev, split)
    ti = ds.transitions()
    lat = infer_all(net, ds, ti)
    full = torch.zeros(len(ds.obs), dtype=torch.long, device=dev)
    full[ti] = lat
    for name, (s, l) in zip(ds.names, ds.episodes):
      lat_by_ep[f'{split}/{name}'] = full[s:s + l].cpu().numpy().astype(np.int16)
    parts[split] = (ds, ti, lat, moves_of(ds, ti))
  np.savez_compressed(out / 'latents.npz', **lat_by_ep)
  ds, ti, lat, mv = parts['train']
  # 평가용 대응표 (라벨은 여기서만)
  act = ds.actions[ti]
  conf_tr = torch.zeros(15, net.codes, dtype=torch.long, device=dev)
  conf_tr.index_put_((act, lat), torch.ones_like(act), accumulate=True)
  act2lat_freq = conf_tr.argmax(1)                                   # 4-B 정의 (행동별 최빈 latent). 기록용
  # 효과 기준 대응표: 행동마다 '그 행동대로 화면이 움직인 전이' (noop은 화면이 안 움직인 noop 전이)에서 최빈 latent.
  # miner는 이동의 40~54%가 막히고 성공한 이동은 latent 여러 개로 나뉘어, 최빈 정의는 lam_16 right → 정지 latent, lam_8 up → 정지 latent가 됐다.
  # 평가 시나리오는 실제 환경에서 이동이 모두 성공하는 경로로만 만든다 (이동 latent를 줬는데 실제로 막힌 경우가 없게).
  eff = (act == mv)
  conf_eff = torch.zeros(15, net.codes, dtype=torch.long, device=dev)
  conf_eff.index_put_((act[eff], lat[eff]), torch.ones_like(act[eff]), accumulate=True)
  act2lat = conf_eff.argmax(1)
  act2lat[conf_eff.sum(1) == 0] = act2lat[NOOP].clone()
  # latent → 이동 (라벨 없음): 토큰 화면 이동 다수결
  dir_cnt = torch.zeros(net.codes, 15, device=dev)
  dir_cnt.index_put_((lat, mv), torch.ones_like(lat, dtype=torch.float), accumulate=True)
  lat2move = dir_cnt.argmax(1)
  # 분석 (검증 전이)
  vds, vti, vlat, vmv = parts['val']
  vact = vds.actions[vti]
  conf = torch.zeros(15, net.codes, dtype=torch.long, device=dev)
  conf.index_put_((vact, vlat), torch.ones_like(vact), accumulate=True)
  dpur = {NAMES[a]: round(float((lat2move[vlat[(vact == a) & (vmv == a)]] == a).float().mean()), 4) for a in MOVES}
  shift_acc = {NAMES[a]: round(float((vmv[vact == a] == a).float().mean()), 4) for a in SHIFTS}   # 행동대로 화면이 움직인 비율 (막힘 포함)
  rep = dict(nmi=nmi(vact.cpu().numpy(), vlat.cpu().numpy()), direction_purity=dpur, shift_follows_action=shift_acc,
             map_acc=float((act2lat[vact] == vlat).float().mean()),
             act2lat={NAMES[a]: int(act2lat[a]) for a in SHIFTS}, act2lat_freq={NAMES[a]: int(act2lat_freq[a]) for a in SHIFTS},
             lat2move={int(z): NAMES.get(int(lat2move[z]), str(int(lat2move[z]))) for z in range(net.codes)},
             lat_dir_frac=[round(float(dir_cnt[z].max() / dir_cnt[z].sum().clamp(min=1)), 3) for z in range(net.codes)],
             usage=[round(float(u), 4) for u in torch.bincount(vlat, minlength=net.codes).float() / len(vlat)])
  np.savez(out / 'tables.npz', act2lat=act2lat.cpu().numpy(), act2lat_freq=act2lat_freq.cpu().numpy(), lat2move=lat2move.cpu().numpy(), confusion_val=conf.cpu().numpy(),
           confusion_train=conf_tr.cpu().numpy(), dir_count=dir_cnt.cpu().numpy())
  (out / 'analysis.json').write_text(json.dumps(rep, indent=1, ensure_ascii=False))
  print(json.dumps(rep, indent=1, ensure_ascii=False))
  print('confusion (val, 행 = 실제 행동, 열 = latent)')
  for a in SHIFTS:
    print(f'  {NAMES[a]:6s} ' + ' '.join(f'{int(c):6d}' for c in conf[a]))


def choose(dirs, link):
  """dirs 중 방향 순도 ≥ 0.9를 통과한 것. 여럿이면 마지막(코드가 많은 것) — dirs는 코드 수 오름차순으로 준다."""
  ok = []
  for d in dirs:
    rep = json.loads((pathlib.Path(d) / 'analysis.json').read_text())
    p = all(v >= 0.9 for v in rep['direction_purity'].values())
    print(d, '방향 순도', rep['direction_purity'], 'pass' if p else 'fail', flush=True)
    if p:
      ok.append(d)
  if not ok:
    return 1
  link = pathlib.Path(link)
  if link.is_symlink() or link.exists():
    link.unlink()
  link.symlink_to(pathlib.Path(ok[-1]).name)
  print('chosen', ok[-1])
  return 0


def main():
  p = argparse.ArgumentParser()
  p.add_argument('cmd', choices=['train', 'label', 'choose'])
  p.add_argument('--config')
  p.add_argument('--resume', action='store_true')
  p.add_argument('--link', default='outputs/lam_miner_chosen')
  p.add_argument('dirs', nargs='*')
  a = p.parse_intermixed_args()
  if a.cmd == 'choose':
    sys.exit(choose(a.dirs, a.link))
  cfg = yaml.safe_load(open(a.config))
  train(cfg, a.resume) if a.cmd == 'train' else label(cfg)


if __name__ == '__main__':
  main()
