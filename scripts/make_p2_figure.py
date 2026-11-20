"""Phase 2 그림: 같은 네 모델을 세 가지 평가로 비교 (돌·table 960개, 돌아온 경우의 keep).
memory는 칸별 최신 합성(tile_all) 입력을 쓴다.
python scripts/make_p2_figure.py --out assets/phase2_three_evals.png
"""
import argparse
import collections
import csv

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

NS = [1, 2, 3, 4, 8, 16, 32, 64]
PLACE = ('place_stone', 'place_table')
LINES = [  # (모델 이름 앞부분, 범례, 색, 마커)
    ('memory_aligned_v3', 'Memory, MSE', '#2a78d6', 'o'),
    ('diffusion_memory_v3', 'Memory, diffusion', '#eb6834', 's'),
    ('baseline_v2', 'Baseline, MSE', '#1baf7a', '^'),
    ('diffusion_baseline_v2', 'Baseline, diffusion', '#eda100', 'D'),
]


def collect(path, keep_col, filt=lambda r: True):
  g = collections.defaultdict(list)
  for r in csv.DictReader(open(path)):
    if r['kind'] in PLACE and filt(r):
      g[r['model'], int(r['N'])].append(float(r[keep_col]))
  return g


def name(model):
  return model + '+ret_tile_all' if 'memory' in model else model


def main():
  p = argparse.ArgumentParser()
  p.add_argument('--out', default='assets/phase2_three_evals.png')
  args = p.parse_args()
  back = lambda r: r['point'] == 'back'  # noqa: E731
  returned = lambda r: r['returned'] == 'True'  # noqa: E731
  closed = collect('outputs/results_closed_loop.csv', 'keep', returned)
  closed.update(collect('outputs/results_closed_loop_tile_all.csv', 'keep', returned))
  panels = [
      ('Replay: same path as recorded', collect('outputs/results.csv', 'keep', back)),
      ('Closed loop: scored in the model\'s world', closed),
      ('Steered by the real game: same tile as real', collect('outputs/results_real_return.csv', 'same_keep', returned)),
  ]
  fig, axes = plt.subplots(1, 3, figsize=(11, 3.5), sharey=True)
  ink, muted = '#0b0b0b', '#52514e'
  for ax, (title, g) in zip(axes, panels):
    for model, label, color, marker in LINES:
      ys = [np.mean(g[name(model), n]) for n in NS]
      ax.plot(NS, ys, label=label, color=color, marker=marker, lw=2, ms=6, mec='#fcfcfb', mew=1)
    ax.set_xscale('log', base=2)
    ax.set_xticks(NS, [str(n) for n in NS])
    ax.minorticks_off()
    ax.set_ylim(-0.03, 1.03)
    ax.set_title(title, fontsize=10, color=ink)
    ax.set_xlabel('N = frames out of view', color=muted)
    ax.grid(alpha=0.25)
    ax.tick_params(colors=muted)
    for s in ('top', 'right'):
      ax.spines[s].set_visible(False)
  axes[0].set_ylabel('block remembered on return', color=muted)
  h, lb = axes[0].get_legend_handles_labels()
  fig.legend(h, lb, loc='lower center', ncol=4, frameon=False, fontsize=9)
  fig.tight_layout(rect=(0, 0.08, 1, 1))
  fig.savefig(args.out, dpi=150, facecolor='#fcfcfb')
  print('saved', args.out)


if __name__ == '__main__':
  main()
