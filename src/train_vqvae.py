"""Phase 4-D VQ-VAE 학습·토큰화 (src/models/vqvae.py).

python src/train_vqvae.py train --config configs/vqvae_miner.yaml [--resume]
python src/train_vqvae.py encode --config configs/vqvae_miner.yaml      # 모든 에피소드 → <token_dir>/<split>/<에피소드>.npy uint16 [T+1, 9, 9]
학습: 학습 에피소드 프레임 전체를 uint8로 GPU에 올리고 무작위 프레임 배치. 평가: 검증 프레임 MSE·PSNR·코드 사용 수, 복원 그림.
"""
import argparse
import glob
import pathlib
import sys
import time

import numpy as np
import torch
import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src.models.vqvae import VQVAE, pad_frames, unpad_frames  # noqa: E402


def load_frames(files, dev):
  return torch.from_numpy(np.concatenate([np.load(f)['obs'] for f in files])).to(dev)   # uint8 [N, 64, 64, 3]


def to_input(u8):
  """uint8 [B, 64, 64, 3] → float [B, 3, 72, 72] (−1..1, 칸 격자 정렬 패딩)."""
  return pad_frames(u8.permute(0, 3, 1, 2).float() / 127.5 - 1)


def to_u8(x):
  return ((unpad_frames(x).clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1)


@torch.no_grad()
def evaluate(net, val, dev, n=4096, bs=512):
  net.eval()
  idx = torch.linspace(0, len(val) - 1, n).long()
  mse, used = [], set()
  for i in range(0, n, bs):
    x = val[idx[i:i + bs]]
    rec, codes, _, _ = net(to_input(x))
    mse.append(((to_u8(rec).float() - x.float()) / 255).pow(2).mean((1, 2, 3)))
    used |= set(codes.unique().tolist())
  net.train()
  m = torch.cat(mse)
  return dict(mse=float(m.mean()), psnr=float((-10 * torch.log10(m.clamp(min=1e-10))).mean()), mse_max=float(m.max()), used=len(used))


def save_recon(net, val, path, k=8):
  from PIL import Image
  with torch.no_grad():
    x = val[torch.linspace(0, len(val) - 1, k).long()]
    net.eval()
    rec = to_u8(net(to_input(x))[0])
    net.train()
  img = torch.cat([torch.cat(list(x), 1), torch.cat(list(rec), 1)], 0).cpu().numpy()
  Image.fromarray(img).resize((img.shape[1] * 3, img.shape[0] * 3), Image.NEAREST).save(path)


def train(cfg, resume):
  dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
  torch.manual_seed(cfg['seed'])
  out = pathlib.Path(cfg['out_dir'])
  out.mkdir(parents=True, exist_ok=True)
  (out / 'config.yaml').write_text(yaml.safe_dump(cfg))
  tr = load_frames(sorted(glob.glob(f"{cfg['data_dir']}/train/*.npz")), dev)
  va = load_frames(sorted(glob.glob(f"{cfg['data_dir']}/val/*.npz")), dev)
  print(f'frames train {len(tr)}, val {len(va)}', flush=True)
  net = VQVAE(**cfg['model']).to(dev)
  tc = cfg['train']
  opt = torch.optim.Adam(net.parameters(), lr=tc['lr'])
  step = 0
  if resume and (out / 'last.pt').exists():
    ck = torch.load(out / 'last.pt', map_location=dev, weights_only=False)
    net.load_state_dict(ck['model'])
    opt.load_state_dict(ck['opt'])
    step = ck['step']
    print(f'resume from {step}', flush=True)
  print(f'params {sum(p.numel() for p in net.parameters()) / 1e6:.2f}M', flush=True)
  g = torch.Generator(device=dev).manual_seed(cfg['seed'] + step)
  t0 = time.time()
  while step < tc['steps']:
    x = to_input(tr[torch.randint(len(tr), (tc['batch'],), device=dev, generator=g)])
    with torch.autocast('cuda', torch.bfloat16, enabled=dev.type == 'cuda'):
      loss, info = net.loss(x)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    step += 1
    if step % tc['log_every'] == 0:
      print(f"step {step} loss {loss.item():.5f} mse {info['mse']:.5f} commit {info['commit']:.5f} ppl {info['ppl']:.1f} "
            f"used {info['used']} {tc['log_every'] / (time.time() - t0):.1f} it/s", flush=True)
      t0 = time.time()
    if step % tc['ckpt_every'] == 0 or step == tc['steps']:
      torch.save(dict(model=net.state_dict(), opt=opt.state_dict(), step=step, cfg=cfg), out / 'last.pt')
    if step % tc['eval_every'] == 0 or step == tc['steps']:
      print(f'eval {step} ' + yaml.safe_dump(evaluate(net, va, dev), default_flow_style=True).strip(), flush=True)
      save_recon(net, va, out / f'recon_{step:06d}.png')


@torch.no_grad()
def encode(cfg):
  dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
  ck = torch.load(pathlib.Path(cfg['out_dir']) / 'last.pt', map_location=dev, weights_only=False)
  net = VQVAE(**ck['cfg']['model']).to(dev).eval()
  net.load_state_dict(ck['model'])
  for split in ['train', 'val']:
    d = pathlib.Path(cfg['token_dir']) / split
    d.mkdir(parents=True, exist_ok=True)
    for f in sorted(glob.glob(f"{cfg['data_dir']}/{split}/*.npz")):
      obs = torch.from_numpy(np.load(f)['obs']).to(dev)
      codes = torch.cat([net.encode(to_input(obs[i:i + 1024])) for i in range(0, len(obs), 1024)])
      np.save(d / (pathlib.Path(f).stem + '.npy'), codes.cpu().numpy().astype(np.uint16))
    print(split, 'encoded', flush=True)


def main():
  p = argparse.ArgumentParser()
  p.add_argument('cmd', choices=['train', 'encode'])
  p.add_argument('--config', required=True)
  p.add_argument('--resume', action='store_true')
  a = p.parse_args()
  cfg = yaml.safe_load(open(a.config))
  train(cfg, a.resume) if a.cmd == 'train' else encode(cfg)


if __name__ == '__main__':
  main()
