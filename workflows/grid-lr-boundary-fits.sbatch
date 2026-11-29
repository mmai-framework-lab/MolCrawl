#!/bin/bash
#SBATCH --job-name=mc-lr-boundary-fits
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=4
#SBATCH --time=00:10:00
#SBATCH --output=workflows/slurm-logs/%x-%j.out
#SBATCH --error=workflows/slurm-logs/%x-%j.out
# Draw the collapse boundary against model size, fitted with and without xl.
#
# It only reads the summary TSV, so no GPU is requested and nothing is re-derived
# from the checkpoints -- but drawing does not belong on the login node either.
#
#   sbatch --export=ALL,GRID_CONFIG=<file.json>,GRID_TSV=<file.tsv>,GRID_FIG_DIR=<dir> \
#          workflows/grid-lr-boundary-fits.sbatch
#
# GRID_MODALITY is needed only when the config carries more than one group.
set -eo pipefail

: "${GRID_CONFIG:?set GRID_CONFIG to the JSON carrying the title and the caption}"
: "${GRID_TSV:?set GRID_TSV to the one-row-per-arm summary to read}"
: "${GRID_FIG_DIR:?set GRID_FIG_DIR to the directory the figure is written into}"
[ -f "${GRID_TSV}" ] || { echo "no summary at ${GRID_TSV}" >&2; exit 1; }

REPO="${SLURM_SUBMIT_DIR:-$PWD}"
if [ -x "${REPO}/miniconda/bin/python" ]; then
  PYROOT="${REPO}"
else
  PYROOT="$(cd "$(git -C "${REPO}" rev-parse --git-common-dir)/.." && pwd)"
fi
PYTHON="${PYTHON:-${PYROOT}/miniconda/bin/python}"
[ -x "${PYTHON}" ] || {
  echo "no interpreter at ${PYTHON}; export PYTHON=<main checkout>/miniconda/bin/python" >&2; exit 1; }

export PYTHONPATH="${REPO}:${REPO}/scripts:${PYTHONPATH:-}"
export LD_LIBRARY_PATH="${PYROOT}/miniconda/lib:${LD_LIBRARY_PATH:-}"
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg
cd "${REPO}"; mkdir -p workflows/slurm-logs

echo "=== lr boundary fits on ${SLURMD_NODENAME} @ $(date -Is) ==="
echo "summary: ${GRID_TSV}"
rc=0
"${PYTHON}" scripts/plot_grid_lr_boundary_fits.py \
    --summary "${GRID_TSV}" --config "${GRID_CONFIG}" --out-dir "${GRID_FIG_DIR}" \
    ${GRID_MODALITY:+--modality "${GRID_MODALITY}"} || rc=$?
echo "=== rc=${rc} @ $(date -Is) ==="
exit "${rc}"
