#!/usr/bin/env bash
# Reproduce every full-study number, table and figure on CPU from the saved, text-free decisions
# (final/results/decisions.parquet). No GPU, no model download, no gated Arena-2023 text needed.
#   cd chatbot_arena && python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
#   bash final/reproduce.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-$( [ -x .venv/bin/python ] && echo .venv/bin/python || { [ -x ../.venv/bin/python ] && echo ../.venv/bin/python || echo python3; } )}
export PYTHONPATH=src
echo "[1/2] statistics + figures from final/results/decisions.parquet -> report/full/"
FULL_DECISIONS=final/results/decisions.parquet "$PY" scripts/full_study_stats.py > /dev/null
echo "[2/2] results pack PDF -> share/DSC261_G3_full_study_results_pack.pdf"
if command -v pdflatex > /dev/null; then "$PY" scripts/make_full_pack.py; else echo "      pdflatex not found: skipped"; fi
for f in results_position.csv results_format.csv runs.csv checks.csv cohorts.csv thinking_paired.csv results_by_source.csv; do
  cmp -s "report/full/$f" "final/results/$f" && echo "  matches final/results/$f" || echo "  DIFFERS from final/results/$f"
done
