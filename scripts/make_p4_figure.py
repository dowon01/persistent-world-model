"""Phase 4 그림 두 장.
  phase4_crafter.png  Crafter (돌·table 960개): 재생 back keep vs N (16장 시작 실선, 한 장 시작 점선) |
                      한 장 시작 자기 일관성 (풀이 아닌 칸, image / generated 출처, 사라진 프레임 구간)
  phase4_miner.png    Procgen miner (흙 파기 480개): dig keep vs N (16장 / 한 장 시작) | 자기 일관성 (흙·벽이 아닌 칸, image 출처)
python scripts/make_p4_figure.py [--only crafter|miner]
"""
import argparse
import collections
import csv
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

NS = [1, 2, 3, 4, 8, 16, 32, 64]
GAPS = ['1', '2~3', '4~7', '8~15', '16~31', '32~63']
INK, MUTED, BG = '#0b0b0b', '#52514e', '#fcfcfb'
CRAFTER = [  # (모델, 범례, 색, 마커)
    ('token_mem_k4', 'tokens + action labels + memory', '#2a78d6', 'o'),
    ('lat_n_mem_k4', 'tokens + latent actions + memory', '#8a4fd8', 'P'),
    ('token_k4', 'tokens + action labels', '#1baf7a', '^'),
    ('lat_k4', 'tokens + latent actions', '#eb6834', 's'),
]
MINER = [
    ('lat_mem_miner', 'latent + position memory', '#8a4fd8', 'P'),
    ('lat_embmem_miner', 'latent + no-position memory', '#c0397a', 'D'),
    ('token_mem_miner', 'action labels + position memory', '#2a78d6', 'o'),
    ('lat_miner', 'latent, no memory', '#eb6834', 's'),
]


def style(ax, title, xlabel, ylabel=None):
  ax.set_title(title, fontsize=10, color=INK)
  ax.set_xlabel(xlabel, color=MUTED)
  if ylabel:
    ax.set_ylabel(ylabel, color=MUTED)
  ax.set_ylim(-0.03, 1.03)
  ax.grid(alpha=0.25)
  ax.tick_params(colors=MUTED)
  for s in ('top', 'right'):
    ax.spines[s].set_visible(False)


def logx(ax):
  ax.set_xscale('log', base=2)
  ax.set_xticks(NS, [str(n) for n in NS])
  ax.minorticks_off()


def keep_by_n(path, kinds, filt=lambda r: True):
  g = collections.defaultdict(list)
  for r in csv.DictReader(open(path)):
    if r['kind'] in kinds and filt(r):
      g[r['model'], int(r['N'])].append(float(r['keep']))
  return g


def crafter_selfcon(path):
  """self_consistency.log → {모델: {('image'|'generated', 구간): 풀이 아닌 칸 self_con}}."""
  out, cur = {}, None
  for line in open(path):
    m = re.match(r'^(\S+): 재방문', line)
    if m:
      cur = out.setdefault(m.group(1), {})
      continue
    m = re.match(r'^\s+(image|generated)\s+(\S+)\s+\d+\s+[\d.]+\s+[\d.]+\s+\|\s+\d+\s+([\d.]+)', line)
    if cur is not None and m:
      cur[m.group(1), m.group(2).replace('1~1', '1')] = float(m.group(3))
  return out


def crafter(out):
  g = keep_by_n('outputs/results.csv', ('place_stone', 'place_table'), lambda r: r['point'] == 'back')
  sc = crafter_selfcon('outputs/self_consistency.log')
  fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
  for name, label, color, marker in CRAFTER:
    for suffix, ls, lab in (('', '-', label), ('+ctx1', '--', None)):
      ys = [np.mean(g[name + suffix, n]) if g[name + suffix, n] else np.nan for n in NS]
      a1.plot(NS, ys, ls, label=lab, color=color, marker=marker, lw=2, ms=6, mec=BG, mew=1)
    d = sc.get(name + '+ctx1', {})
    for src, ls in (('image', '-'), ('generated', ':')):
      a2.plot(range(len(GAPS)), [d.get((src, k), np.nan) for k in GAPS], ls, color=color, marker=marker, lw=2, ms=6, mec=BG, mew=1)
  logx(a1)
  style(a1, 'Replay: placed block kept on return\n(solid: 16 real frames, dashed: one image)', 'N = frames out of view', 'kept')
  a2.set_xticks(range(len(GAPS)), GAPS)
  style(a2, 'Self-consistency from one image (non-grass tiles)\nsolid: tiles from the image, dotted: tiles the model invented',
        'frames out of view before revisit', 'same as before leaving')
  h, lb = a1.get_legend_handles_labels()
  fig.legend(h, lb, loc='lower center', ncol=4, frameon=False, fontsize=9)
  fig.tight_layout(rect=(0, 0.08, 1, 1))
  fig.savefig(out, dpi=150, facecolor=BG)
  print('saved', out)


def miner_selfcon(path):
  """eval_miner 로그 → {이름: [image other 구간별 값]} (블록 머리 '이름: 960 scenarios')."""
  out, cur = {}, None
  for line in open(path):
    m = re.match(r'^(\S+): \d+ scenarios', line)
    if m:
      cur = m.group(1)
      continue
    m = re.match(r'^\s+image\s+other\s+(.*)$', line)
    if cur and m:
      out[cur] = [float(x.split('(')[0]) if x != '-' else np.nan for x in m.group(1).split()][:len(GAPS)]
  return out


def miner(out):
  g = keep_by_n('outputs/results_miner.csv', ('dig',))
  fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
  for name, label, color, marker in MINER:
    for suffix, ls, lab in (('', '-', label), ('+ctx1', '--', None)):
      ys = [np.mean(g[name + suffix, n]) if g[name + suffix, n] else np.nan for n in NS]
      a1.plot(NS, ys, ls, label=lab, color=color, marker=marker, lw=2, ms=6, mec=BG, mew=1)
    sc = miner_selfcon(f'outputs/eval_miner_{name}.log')
    for suffix, ls in (('', '-'), ('+ctx1', '--')):
      if name + suffix in sc:
        a2.plot(range(len(GAPS)), sc[name + suffix], ls, color=color, marker=marker, lw=2, ms=6, mec=BG, mew=1)
  logx(a1)
  style(a1, 'Procgen miner replay: dug cell still empty on return\n(solid: 16 real frames, dashed: one image)', 'N = frames out of view', 'kept')
  a2.set_xticks(range(len(GAPS)), GAPS)
  style(a2, 'Self-consistency (cells that are neither dirt nor wall,\nfrom the given frames; solid: 16 frames, dashed: one image)',
        'frames out of view before revisit', 'same class as before leaving')
  h, lb = a1.get_legend_handles_labels()
  fig.legend(h, lb, loc='lower center', ncol=4, frameon=False, fontsize=9)
  fig.tight_layout(rect=(0, 0.08, 1, 1))
  fig.savefig(out, dpi=150, facecolor=BG)
  print('saved', out)


if __name__ == '__main__':
  p = argparse.ArgumentParser()
  p.add_argument('--only', choices=['crafter', 'miner'])
  a = p.parse_args()
  if a.only != 'miner':
    crafter('assets/phase4_crafter.png')
  if a.only != 'crafter':
    miner('assets/phase4_miner.png')
