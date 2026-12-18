#!/bin/bash
#SBATCH --job-name=mc-gpu-hours
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=4
#SBATCH --time=00:10:00
#SBATCH --output=workflows/slurm-logs/%x-%j.out
#SBATCH --error=workflows/slurm-logs/%x-%j.out
# Reduce a sacct dump to GPU-hours per modality, cumulative and by month.
#
# No GPU is requested -- it reads a text file -- but compute does not belong on the
# login node here. Take the dump first, from wherever sacct is available:
#
#   sacct -S 2026-07-01 -E now -X -P -o JobID,JobName,State,Start,End,ElapsedRaw,AllocTRES > <dump>
#   sbatch --export=ALL,HOURS_SACCT=<dump>,HOURS_TSV=<rt1-....tsv> \
#          workflows/gpu-hours-by-modality.sbatch
set -eo pipefail

: "${HOURS_SACCT:?set HOURS_SACCT to the sacct dump to read}"
: "${HOURS_TSV:?set HOURS_TSV to the rt1- TSV to write}"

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
export PYTHONUNBUFFERED=1
cd "${REPO}"; mkdir -p workflows/slurm-logs

echo "=== gpu hours by modality on ${SLURMD_NODENAME} @ $(date -Is) ==="
"${PYTHON}" -I scripts/gpu_hours_by_modality.py \
    --sacct "${HOURS_SACCT}" --out "${HOURS_TSV}" --audit "${HOURS_AUDIT:-1.0}"
echo "=== done @ $(date -Is) ==="
