#!/bin/bash
#SBATCH --job-name=mc-gpu-usage-figure
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=4
#SBATCH --time=00:10:00
#SBATCH --output=workflows/slurm-logs/%x-%j.out
#SBATCH --error=workflows/slurm-logs/%x-%j.out
# Draw how much GPU time each modality used on each day.
#
# The sacct dump is taken before submitting, because a compute node is not where
# the accounting database is queried from:
#
#   sacct -S <from> -E now -X -P \
#         -o JobID,JobName,State,Start,End,ElapsedRaw,AllocTRES > <dump.psv>
#   sbatch --export=ALL,GPU_SACCT=<dump.psv>,GPU_CONFIG=<file.json>,GPU_OUT_DIR=<dir>[,GPU_FROM=<date>,GPU_TO=<date>] \
#          workflows/gpu-usage-figure.sbatch
#
# No GPU is requested -- it only reads a text dump -- but drawing does not belong
# on the login node either.
set -eo pipefail

: "${GPU_SACCT:?set GPU_SACCT to the sacct -P dump to read}"
: "${GPU_CONFIG:?set GPU_CONFIG to the JSON carrying the title and the caption}"
: "${GPU_OUT_DIR:?set GPU_OUT_DIR to the directory the figure is written into}"
[ -f "${GPU_SACCT}" ] || { echo "no dump at ${GPU_SACCT}" >&2; exit 1; }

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

echo "=== gpu usage figure on ${SLURMD_NODENAME} @ $(date -Is) ==="
echo "dump: ${GPU_SACCT}"
rc=0
"${PYTHON}" scripts/plot_gpu_usage_by_day.py \
    --sacct "${GPU_SACCT}" --config "${GPU_CONFIG}" --out-dir "${GPU_OUT_DIR}" \
    ${GPU_FROM:+--from "${GPU_FROM}"} ${GPU_TO:+--to "${GPU_TO}"} \
    ${GPU_NOW:+--now "${GPU_NOW}"} || rc=$?
echo "=== rc=${rc} @ $(date -Is) ==="
exit "${rc}"
