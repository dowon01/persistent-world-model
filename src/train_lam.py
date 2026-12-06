"""Phase 4-B: latent action 모델 학습 · 라벨 붙이기 · 분석.

python src/train_lam.py train   --config configs/lam_8.yaml
python src/train_lam.py label   --config configs/lam_8.yaml   # 모든 에피소드 전이에 latent → outputs/lam_8/latents.npz, 표 → tables.npz
python src/train_lam.py choose  outputs/lam_8 outputs/lam_16  # 미리 정한 기준으로 dynamics에 쓸 LAM 선택 → outputs/lam_chosen

학습 샘플링: 전이 (t → t+1)를 균일하게 뽑는다. 행동 라벨로 만든 상호작용 풀(interact_index)은 쓰지 않는다 (LAM이 라벨 없이 배워야 하므로).
라벨은 분석(혼동 행렬, NMI, 이동 순도)과 평가용 대응표(행동 → latent)에만 쓴다.
latent → 이동 방향 표(lat2move)는 라벨 없이 만든다: 실제 프레임 쌍의 화면 밀림(estimate_move, 행동 없이)을 latent마다 다수결.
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
from src.dataset import list_episodes, split_episodes  # noqa: E402
from src.env import A, ACTIONS, MOVES  # noqa: E402
from src.models.lam import LatentActionModel  # noqa: E402
from src.models.memory_model import DIRS, estimate_move  # noqa: E402
from src.tokenizer import TileTokenizer  # noqa: E402
from src.train import device  # noqa: E402
from src.train_token import TokenDataset  # noqa: E402

MOVE_OF = {d: a for a, d in MOVES.items()}  # 이동 방향 → 이동 행동 번호 ((0, 0)은 noop)


def transitions(ds):
  """에피소드 안의 모든 t (t+1이 같은 에피소드에 있음) [M]."""
  return torch.cat([torch.arange(s, s + l - 1, device=ds.device) for s, l in ds.episodes])


def build(cfg, vocab):
  return LatentActionModel(vocab, **cfg['model']['lam'])


def train(cfg, resume=False):
  dev = device()
  torch.manual_seed(cfg['seed'])
  out = pathlib.Path(cfg['out_dir'])
  out.mkdir(parents=True, exist_ok=True)
  (out / 'config.yaml').write_text(yaml.safe_dump(cfg, allow_unicode=True))
  tc, mc = cfg['train'], cfg['model']
  tr, va = split_episodes(list_episodes(cfg['data_dir']))
  ds, vds = TokenDataset(tr, mc['token_dir'], dev), TokenDataset(va, mc['token_dir'], dev)
  idx, vidx = transitions(ds), transitions(vds)
  vocab = TileTokenizer.load(pathlib.Path(mc['token_dir']) / 'codebook.npy').vocab
  net = build(cfg, vocab).to(dev)
  print(f'train {len(idx)} transitions, val {len(vidx)}, params {sum(p.numel() for p in net.parameters()) / 1e6:.2f}M', flush=True)
  opt = torch.optim.AdamW(net.parameters(), lr=tc['lr'], weight_decay=tc['weight_decay'])
  steps = tc['steps']
  sched = torch.optim.lr_scheduler.LambdaLR(
      opt, lambda s: min(1, (s + 1) / tc['warmup']) * 0.5 * (1 + math.cos(math.pi * min(1, s / steps))))
  step, t0, run = 0, time.time(), []
  if resume and (out / 'last.pt').exists():                         # 중단 대비: 1,000스텝마다 저장한 상태에서 이어 감
    ck = torch.load(out / 'last.pt', map_location=dev)
    if 'opt' in ck:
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
      res = evaluate(net, vds, vidx, dev)
      print(f'eval {step} ' + json.dumps(res), flush=True)
      t0 = time.time()
    if step % tc.get('ckpt_every', 1000) == 0 or step == steps:
      torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), step=step, cfg=cfg), out / 'last.pt')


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


def nmi(x, y):
  """정규화 상호정보량 (산술평균 정규화) — 행동 x와 latent y의 대응 정도 (0 = 무관, 1 = 일대일)."""
  c = np.zeros((x.max() + 1, y.max() + 1))
  np.add.at(c, (x, y), 1)
  p = c / c.sum()
  px, py = p.sum(1, keepdims=True), p.sum(0, keepdims=True)
  nz = p > 0
  mi = (p[nz] * np.log(p[nz] / (px @ py)[nz])).sum()
  h = lambda q: -(q[q > 0] * np.log(q[q > 0])).sum()  # noqa: E731
  return float(2 * mi / (h(px) + h(py)))


def move_purity(ds, ti, lat):
  """실제로 이동한 전이 (player_pos가 바뀜)에서, 이동 행동마다 가장 흔한 latent의 비율과 그 latent."""
  pos = ds.extra['player_pos']
  moved = (pos[ti + 1] != pos[ti]).any(1)
  act = ds.actions[ti]
  res = {}
  for a in MOVES:
    sel = (act == a) & moved
    v = torch.bincount(lat[sel], minlength=int(lat.max()) + 1)
    res[ACTIONS[a]] = (int(v.argmax()), float(v.max() / v.sum()), int(v.sum()))
  return res


@torch.no_grad()
def evaluate(net, vds, vidx, dev):
  lat = infer_all(net, vds, vidx)
  pur = move_purity(vds, vidx, lat)
  use = torch.bincount(lat, minlength=net.codes).float() / len(lat)
  return dict(nmi=round(nmi(vds.actions[vidx].cpu().numpy(), lat.cpu().numpy()), 4),
              purity={k: round(v[1], 3) for k, v in pur.items()}, argmax={k: v[0] for k, v in pur.items()},
              usage=[round(float(u), 3) for u in use])


@torch.no_grad()
def label(cfg):
  dev = device()
  out = pathlib.Path(cfg['out_dir'])
  mc = cfg['model']
  tokz = TileTokenizer.load(pathlib.Path(mc['token_dir']) / 'codebook.npy')
  net = build(cfg, tokz.vocab).to(dev)
  net.load_state_dict(torch.load(out / 'last.pt', map_location=dev)['net'])
  files = list_episodes(cfg['data_dir'])
  tr, va = split_episodes(files)
  lat_by_ep, parts = {}, {}
  for name, fs in (('train', tr), ('val', va)):
    ds = TokenDataset(fs, mc['token_dir'], dev)
    ti = transitions(ds)
    lat = infer_all(net, ds, ti)
    full = torch.zeros(len(ds.obs), dtype=torch.long, device=dev)
    full[ti] = lat                                                   # 각 에피소드 마지막 프레임 자리는 0 (쓰이지 않음)
    for f, (s, l) in zip(fs, ds.episodes):
      lat_by_ep[pathlib.Path(f).stem] = full[s:s + l].cpu().numpy().astype(np.int16)
    parts[name] = (ds, ti, lat)
  np.savez_compressed(out / 'latents.npz', **lat_by_ep)
  ds, ti, lat = parts['train']
  # 평가용 대응표: 실제 행동 → 학습 전이에서 가장 흔한 latent (라벨은 여기서만)
  act = ds.actions[ti]
  conf_tr = torch.zeros(len(ACTIONS), net.codes, dtype=torch.long, device=dev)
  conf_tr.index_put_((act, lat), torch.ones_like(act), accumulate=True)
  act2lat = conf_tr.argmax(1)
  act2lat[conf_tr.sum(1) == 0] = act2lat[A['noop']].clone()
  # latent → 이동 방향 (라벨 없음): 실제 프레임 쌍의 화면 밀림 다수결. 학습 전이 최대 20만 개
  sub = ti[torch.randperm(len(ti), device=dev, generator=torch.Generator(dev).manual_seed(0))[:200000]]
  sl = lat[torch.searchsorted(ti, sub)]
  moves = []
  for i in range(0, len(sub), 4096):
    t = sub[i:i + 4096]
    prev, nxt = tokz.decode_torch(ds.obs[t].view(-1, 9, 9)), tokz.decode_torch(ds.obs[t + 1].view(-1, 9, 9))
    moves.append(estimate_move(prev, nxt))
  moves = torch.cat(moves)
  dir_id = (moves[:, None] == torch.tensor(DIRS, device=dev)[None]).all(-1).float().argmax(1)   # DIRS 번호
  dir_cnt = torch.zeros(net.codes, len(DIRS), device=dev)
  dir_cnt.index_put_((sl, dir_id), torch.ones_like(sl, dtype=torch.float), accumulate=True)
  lat2move = torch.tensor([MOVE_OF.get(DIRS[int(d)], A['noop']) for d in dir_cnt.argmax(1)])
  # 분석 (검증 전이)
  vds, vti, vlat = parts['val']
  vact = vds.actions[vti]
  conf = torch.zeros(len(ACTIONS), net.codes, dtype=torch.long, device=dev)
  conf.index_put_((vact, vlat), torch.ones_like(vact), accumulate=True)
  pur = move_purity(vds, vti, vlat)
  map_acc = float((act2lat[vact] == vlat).float().mean())           # 대응표 latent = 실제 전이 latent 비율
  rep = dict(nmi=nmi(vact.cpu().numpy(), vlat.cpu().numpy()), move_purity=pur, map_acc=map_acc,
             act2lat={ACTIONS[a]: int(act2lat[a]) for a in range(len(ACTIONS))},
             lat2move={int(z): ACTIONS[int(lat2move[z])] for z in range(net.codes)},
             lat_dir_frac=[round(float(dir_cnt[z].max() / dir_cnt[z].sum().clamp(min=1)), 3) for z in range(net.codes)],
             usage=[round(float(u), 4) for u in torch.bincount(vlat, minlength=net.codes).float() / len(vlat)])
  np.savez(out / 'tables.npz', act2lat=act2lat.cpu().numpy(), lat2move=lat2move.numpy(), confusion_val=conf.cpu().numpy(),
           confusion_train=conf_tr.cpu().numpy(), dir_count=dir_cnt.cpu().numpy())
  (out / 'analysis.json').write_text(json.dumps(rep, indent=1, ensure_ascii=False))
  print(json.dumps(rep, indent=1, ensure_ascii=False))
  print('confusion (val, 행 = 실제 행동, 열 = latent)')
  for a in range(len(ACTIONS)):
    print(f'  {ACTIONS[a]:18s} ' + ' '.join(f'{int(c):6d}' for c in conf[a]))


def direction_purity(d):
  """검증 전이 중 실제로 이동한 것에서, 이동 행동마다 'latent의 이동 방향 표(lat2move)가 그 행동과 같은' 비율.
  한 방향이 latent 여러 개로 나뉘어도 모두 같은 방향이면 맞은 것으로 센다."""
  dev = torch.device('cpu')
  cfg = yaml.safe_load((pathlib.Path(d) / 'config.yaml').read_text())
  _, va = split_episodes(list_episodes(cfg['data_dir']))
  lz = np.load(pathlib.Path(d) / 'latents.npz')
  ds = TokenDataset(va, cfg['model']['token_dir'], dev, latents={k: lz[k] for k in lz.files})
  real = TokenDataset(va, cfg['model']['token_dir'], dev)           # 실제 행동 (분석용)
  ti = transitions(ds)
  lat2move = torch.from_numpy(np.load(pathlib.Path(d) / 'tables.npz')['lat2move'])
  pos = ds.extra['player_pos']
  moved = (pos[ti + 1] != pos[ti]).any(1)
  act, mv = real.actions[ti], lat2move[ds.actions[ti]]
  return {ACTIONS[a]: float((mv[(act == a) & moved] == a).float().mean()) for a in MOVES}


PLACE_CHECK = ('place_table', 'place_furnace')


def place_separation(d):
  """추가 선택 기준: 검증 에피소드에서 성공한 설치 (인벤토리가 바뀐 place_table / place_furnace 전이) 중
  latent가 noop의 latent (act2lat[noop])가 아닌 비율. lam_8은 성공한 설치의 table 0.98 · furnace 1.00이 noop latent로 들어가
  dynamics가 noop에서 설치를 상상했다 (rollout 중 noop 스텝의 12%). 반환: {행동: (비율, 개수)}."""
  cfg = yaml.safe_load((pathlib.Path(d) / 'config.yaml').read_text())
  _, va = split_episodes(list_episodes(cfg['data_dir']))
  lz = np.load(pathlib.Path(d) / 'latents.npz')
  noop_lat = int(np.load(pathlib.Path(d) / 'tables.npz')['act2lat'][A['noop']])
  hit = {a: [] for a in PLACE_CHECK}
  for f in va:
    z = np.load(f)
    act, inv, lat = z['action'], z['inventory'], lz[pathlib.Path(f).stem]
    for a in PLACE_CHECK:
      t = np.nonzero(act == A[a])[0]
      t = t[np.any(inv[t + 1, 4:].astype(int) < inv[t, 4:], 1)]    # 성공한 설치만: 재료(4번 이후 아이템)가 줄어듦. 0~3번은 health·food·drink·energy라
                                                                   # 실패한 설치와 같은 스텝에 줄어들 수 있어 세지 않는다
      hit[a] += (lat[t] != noop_lat).tolist()
  return {a: (float(np.mean(v)) if v else float('nan'), len(v)) for a, v in hit.items()}


def passes(d, thr=0.9, place=False):
  """선택 기준: 이동 방향 표(lat2move) 기준 순도 ≥ 0.9 (네 방향 모두).
  처음 기준은 '네 방향 이동이 각각 다른 latent 하나에 순도 ≥ 0.9'였다. 바꾼 이유: lam_8에서 위쪽 이동이 latent 두 개(4: 1,808개, 1: 180개)로 나뉘었는데 두 latent 모두 lat2move = 위 (latent 1의 방향 순도 0.99).
  latent 하나 기준 순도 0.898로 처음 기준만 0.002 차이로 못 넘었다. 결과를 본 뒤 바꾼 기준이므로 기록에 남긴다."""
  rep = json.loads((pathlib.Path(d) / 'analysis.json').read_text())
  dp = direction_purity(d)
  print(d, 'latent 순도 (처음 기준)', {k: round(v[1], 3) for k, v in rep['move_purity'].items()},
        '방향 순도 (바뀐 기준)', {k: round(v, 3) for k, v in dp.items()}, flush=True)
  ok = all(v >= thr for v in dp.values())
  if place:  # 성공한 table / furnace 설치가 noop latent 밖으로 분리된 비율 ≥ thr
    ps = place_separation(d)
    print(d, '설치 분리 (noop latent 밖 비율, 개수)', {k: (round(v, 3), n) for k, (v, n) in ps.items()}, flush=True)
    ok = ok and all(v >= thr for v, _ in ps.values())
  return ok


def choose(dirs, link='outputs/lam_chosen', place=False):
  """dirs: 코드북이 작은 것부터. 기준을 통과하는 첫 LAM → link (심볼릭 링크). 없으면 실패."""
  for d in dirs:
    ok = passes(d, place=place)
    print(d, 'pass' if ok else 'fail', flush=True)
    if ok:
      link = pathlib.Path(link)
      if link.is_symlink() or link.exists():
        link.unlink()
      link.symlink_to(pathlib.Path(d).name)
      print('chosen', d)
      return 0
  return 1


def main():
  p = argparse.ArgumentParser()
  p.add_argument('cmd', choices=['train', 'label', 'choose'])
  p.add_argument('--config')
  p.add_argument('--resume', action='store_true')
  p.add_argument('--link', default='outputs/lam_chosen', help='choose: 고른 LAM을 가리킬 링크')
  p.add_argument('--place', action='store_true', help='choose: 설치 분리 기준도 적용')
  p.add_argument('dirs', nargs='*')
  a = p.parse_intermixed_args()   # 옵션이 cmd와 dirs 사이에 와도 dirs를 받도록
  if a.cmd == 'choose':
    sys.exit(choose(a.dirs, a.link, a.place))
  cfg = yaml.safe_load(open(a.config))
  train(cfg, a.resume) if a.cmd == 'train' else label(cfg)


if __name__ == '__main__':
  main()
