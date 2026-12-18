#!/bin/bash
#SBATCH --job-name=mc-gpu-util-summary
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=4
#SBATCH --time=00:10:00
#SBATCH --output=workflows/slurm-logs/%x-%j.out
#SBATCH --error=workflows/slurm-logs/%x-%j.out
# Reduce the samples workflows/sample-gpu-utilization.sh took to one row per GPU.
#
# No GPU is requested -- it reads CSVs -- but compute does not belong on the login
# node here. The sampling itself is the one part that cannot be a batch job: it has
# to run inside the allocation being measured.
#
#   sbatch --export=ALL,UTIL_SAMPLES=<dir>,UTIL_TSV=<rt1-....tsv>[,UTIL_LABELS=<a=b;c=d>] \
#          workflows/gpu-utilization-summary.sbatch
set -eo pipefail

: "${UTIL_SAMPLES:?set UTIL_SAMPLES to the directory holding gpu-util-*.csv}"
: "${UTIL_TSV:?set UTIL_TSV to the rt1- TSV to write}"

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

# UTIL_LABELS is split on ';' and not on ',', because --export itself splits on
# commas and a label list written with them never reaches this script whole.
args=(--samples "${UTIL_SAMPLES}" --out "${UTIL_TSV}")
if [ -n "${UTIL_LABELS:-}" ]; then
  _old_ifs="${IFS}"; IFS=';'
  for pair in ${UTIL_LABELS}; do
    [ -n "${pair}" ] && args+=(--label "${pair}")
  done
  IFS="${_old_ifs}"
fi

echo "=== gpu utilization summary on ${SLURMD_NODENAME} @ $(date -Is) ==="
"${PYTHON}" -I scripts/summarize_gpu_utilization.py "${args[@]}"
echo "=== done @ $(date -Is) ==="
