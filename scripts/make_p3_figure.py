"""Phase 3 그림 두 장 (돌·table 960개).
  phase3_four_evals.png  네 가지 평가에서 N별 keep: UNet·diffusion memory (tile_all), RSSM + memory, RSSM, UNet baseline
  phase3_inview.png      변화 직후 칸이 아직 시야 안일 때의 keep (재생과 같은 조건, 정답 위치):
                         UNet·diffusion + memory, RSSM + memory (상상 프레임을 메모리에 씀 / 안 씀), 메모리 끔, 메모리 없는 RSSM
python scripts/make_p3_figure.py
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
PLACE = ('place_stone', 'place_table')
INK, MUTED, BG = '#0b0b0b', '#52514e', '#fcfcfb'
LINES = [  # (모델 이름: 재생·폐루프·실제 위치 / 관측 받으며 걷기, 범례, 색, 마커)
    (('memory_aligned_v3+ret_tile_all', 'memory_aligned_v3'), 'UNet + memory', '#2a78d6', 'o'),
    (('diffusion_memory_v3+ret_tile_all', 'diffusion_memory_v3'), 'Diffusion + memory', '#eb6834', 's'),
    (('rssm_mem_v3', 'rssm_mem_v3'), 'RSSM + memory', '#8a4fd8', 'P'),
    (('rssm_v3', 'rssm_v3'), 'RSSM', '#c0397a', 'X'),
    (('baseline_v2', 'baseline_v2'), 'UNet baseline', '#1baf7a', '^'),
]


def collect(paths, keep_col, filt=lambda r: True):
  g = collections.defaultdict(list)
  for path in paths:
    for r in csv.DictReader(open(path)):
      if r['kind'] in PLACE and filt(r):
        g[r['model'], int(r['N'])].append(float(r[keep_col]))
  return g


def style(ax, title, xlabel):
  ax.set_title(title, fontsize=10, color=INK)
  ax.set_xlabel(xlabel, color=MUTED)
  ax.set_ylim(-0.03, 1.03)
  ax.grid(alpha=0.25)
  ax.tick_params(colors=MUTED)
  for s in ('top', 'right'):
    ax.spines[s].set_visible(False)


def four_evals(out):
  back = lambda r: r['point'] == 'back'  # noqa: E731
  returned = lambda r: r['returned'] == 'True'  # noqa: E731
  panels = [
      ('Walk while observing,\nthen predict the return frame', collect(['outputs/results_observe.csv'], 'keep'), 1),
      ('Replay: imagine the recorded path', collect(['outputs/results.csv'], 'keep', back), 0),
      ('Closed loop: scored in the model\'s world',
       collect(['outputs/results_closed_loop.csv', 'outputs/results_closed_loop_tile_all.csv'], 'keep', returned), 0),
      ('Steered by the real game:\nsame tile as real', collect(['outputs/results_real_return.csv'], 'same_keep', returned), 0),
  ]
  fig, axes = plt.subplots(1, 4, figsize=(14, 3.8), sharey=True)
  for ax, (title, g, which) in zip(axes, panels):
    for names, label, color, marker in LINES:
      ys = [np.mean(g[names[which], n]) if g[names[which], n] else np.nan for n in NS]
      ax.plot(NS, ys, label=label, color=color, marker=marker, lw=2, ms=6, mec=BG, mew=1)
    ax.set_xscale('log', base=2)
    ax.set_xticks(NS, [str(n) for n in NS])
    ax.minorticks_off()
    style(ax, title, 'N = frames out of view')
  axes[0].set_ylabel('block remembered on return', color=MUTED)
  h, lb = axes[0].get_legend_handles_labels()
  fig.legend(h, lb, loc='lower center', ncol=5, frameon=False, fontsize=9)
  fig.tight_layout(rect=(0, 0.08, 1, 1))
  fig.savefig(out, dpi=150, facecolor=BG)
  print('saved', out)


def parse_inview(path, name):
  """measure_inview.py 로그에서 한 조건의 '변화 후 스텝 → keep'."""
  rows, on = {}, False
  for line in open(path):
    if line.startswith(name + '  ('):
      on = True
      continue
    if on:
      m = re.match(r'\s+(\d+)\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)', line)
      if m:
        rows[int(m[1])] = float(m[3])
      elif rows:
        break
  return rows


def inview(out):
  cur = [  # (로그, 조건 이름, 범례, 색, 선 모양)
      ('outputs/measure_inview_unet.log', 'memory_aligned_v3', 'UNet + memory', '#2a78d6', '-'),
      ('outputs/measure_inview_unet.log', 'diffusion_memory_v3', 'Diffusion + memory', '#eb6834', '-'),
      ('outputs/measure_inview.log', 'rssm_mem_v3+oracle_pos+no_write', 'RSSM + memory, imagined frames not written', '#8a4fd8', '--'),
      ('outputs/measure_inview.log', 'rssm_mem_v3+oracle_pos', 'RSSM + memory (as evaluated)', '#8a4fd8', '-'),
      ('outputs/measure_inview_memoff.log', 'rssm_v3', 'RSSM without memory', '#c0397a', '-'),
      ('outputs/measure_inview_memoff.log', 'rssm_mem_v3+oracle_pos+mem_off', 'RSSM + memory, memory switched off', '#c0397a', ':'),
  ]
  fig, ax = plt.subplots(figsize=(6.2, 4.6))
  for path, name, label, color, ls in cur:
    r = parse_inview(path, name)
    ts = [t for t in sorted(r) if t <= 12]
    ax.plot(ts, [r[t] for t in ts], label=label, color=color, ls=ls, lw=2, marker='o', ms=4, mec=BG, mew=1)
  ax.set_xticks(range(1, 13))
  style(ax, 'Changed block still in view, right after the change', 'imagined steps since the change')
  ax.set_ylabel('block drawn as changed', color=MUTED)
  ax.legend(frameon=False, fontsize=8, loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=2)
  fig.tight_layout()
  fig.savefig(out, dpi=150, facecolor=BG)
  print('saved', out)


def main():
  p = argparse.ArgumentParser()
  p.add_argument('--out_dir', default='assets')
  args = p.parse_args()
  four_evals(f'{args.out_dir}/phase3_four_evals.png')
  inview(f'{args.out_dir}/phase3_inview.png')


if __name__ == '__main__':
  main()
