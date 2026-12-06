"""Phase 4-D 데모 (miner): 이미지 한 장 → 같은 행동을 재생. 실제 | 위치 memory | 위치 없는 memory | memory 없음.

시작은 흙을 판 직후의 실제 프레임 한 장 (context 1, 빈자리는 같은 이미지 반복). 이후 행동은 시나리오의 실제 행동을 대응표 latent로 넣는다.
판 칸의 월드 위치에 상자를 그린다 (시나리오의 실제 위치로 계산 — 모델이 행동대로 움직였다면 모델 화면에서도 같은 칸).
다시 보이는 첫 프레임(back)에는 상자를 굵게 그린다. 시나리오는 결과로 고르지 않는다: 이름순 첫 번째 (기본 dig_N32_000).
python scripts/make_p4d_demo_gif.py [--scenario dig_N32_000] [--out outputs/play/p4d_miner.gif]
"""
import argparse
import pathlib
import sys

import imageio
import numpy as np
import torch
from PIL import Image, ImageDraw

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src.eval_miner import run_batch  # noqa: E402
from src.train_token_miner import build, wrap  # noqa: E402

MODELS = [('position memory', 'outputs/lat_mem_miner/last.pt'), ('no-position memory', 'outputs/lat_embmem_miner/last.pt'),
          ('no memory', 'outputs/lat_miner/last.pt')]
S = 4                                                                # 확대 배율


def rollout(path, sc, dev):
  ck = torch.load(path, map_location=dev, weights_only=False)
  net = build(ck['cfg']).to(dev).eval()
  net.load_state_dict(ck['net'])
  preds, _, _ = run_batch(wrap(net, ck['cfg'], dev), [sc], 1, dev, False)
  return preds[0]


def panel(img, title, box, bold):
  im = Image.fromarray(img).resize((64 * S, 64 * S), Image.NEAREST)
  canvas = Image.new('RGB', (64 * S, 64 * S + 22), 'white')
  canvas.paste(im, (0, 22))
  d = ImageDraw.Draw(canvas)
  d.text((4, 4), title, fill='black')
  if box is not None:
    x0, y0 = box
    d.rectangle([x0 * S, 22 + y0 * S, (x0 + 8) * S - 1, 22 + (y0 + 8) * S - 1], outline=(255, 40, 40), width=4 if bold else 2)
  return canvas


def main():
  p = argparse.ArgumentParser()
  p.add_argument('--scenario', default='dig_N32_000')
  p.add_argument('--models', nargs='*', default=None, help='제목=경로 (기본 MODELS)')
  p.add_argument('--out', default='outputs/play/p4d_miner.gif')
  a = p.parse_args()
  dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
  sc = dict(np.load(f'data/procgen_miner_scenarios/{a.scenario}.npz'))
  models = [tuple(m.split('=', 1)) for m in a.models] if a.models else MODELS
  c0, back, T = int(sc['change_idx']), int(sc['first_back_idx']), int(sc['final_idx']) - int(sc['change_idx'])
  real = sc['frames'][c0:c0 + T + 1]
  runs = [np.concatenate([real[:1], rollout(path, sc, dev)[:T]]) for _, path in models]
  frames = []
  for t in range(T + 1):
    d = sc['tile'] - sc['pos'][c0 + t]
    box = (28 + 8 * int(d[0]), 28 + 8 * int(d[1])) if np.abs(d).max() <= 3 else None
    bold = c0 + t == back
    row = [panel(real[t], 'real', box, bold)] + [panel(r[t], name, box, bold) for (name, _), r in zip(models, runs)]
    W = sum(im.width for im in row) + 8 * (len(row) - 1)
    img = Image.new('RGB', (W, row[0].height + 20), 'white')
    x = 0
    for im in row:
      img.paste(im, (x, 0))
      x += im.width + 8
    tag = 'start: one image (cell just dug)' if t == 0 else ('BACK: dug cell visible again' if bold else f'step {t}')
    ImageDraw.Draw(img).text((4, row[0].height + 4), f'{a.scenario}  {tag}', fill='black')
    frames.append(np.array(img))
    if bold or t == 0:
      frames += [np.array(img)] * 6                                  # 시작·back 프레임에서 잠시 멈춤
  out = pathlib.Path(a.out)
  out.parent.mkdir(parents=True, exist_ok=True)
  imageio.mimsave(out, frames, duration=0.15, loop=0)
  Image.fromarray(frames[-1]).save(out.with_suffix('.png'))
  bi = back - c0
  Image.fromarray(np.concatenate([frames[0], frames[min(len(frames) - 1, bi + 6)]], 0)).save(out.with_name(out.stem + '_start_back.png'))
  print('saved', out, len(frames), 'frames')


if __name__ == '__main__':
  main()
