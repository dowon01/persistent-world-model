#!/bin/bash
# Phase 4-C: 편집 맵 시나리오 (place_stone·table × N 8개 × 20 = 편집당 320개) → data/scenarios_edit/<편집>
cd "$(dirname "$0")/.."
for e in ring lava rare uniform letter; do
  [ -d data/scenarios_edit/$e ] && [ $(ls data/scenarios_edit/$e | wc -l) -ge 320 ] && continue
  python -W ignore src/scenarios.py --edit $e --kinds place_stone,place_table --per_cell 20 --workers 6 --out_dir data/scenarios_edit/$e
done
echo EDIT_SC_DONE
