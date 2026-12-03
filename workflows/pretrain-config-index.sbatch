#!/bin/bash
#SBATCH --job-name=mc-config-index
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=2
#SBATCH --time=00:30:00
#SBATCH --output=workflows/slurm-logs/%x-%j.out
#SBATCH --error=workflows/slurm-logs/%x-%j.out
# Regenerate molcrawl/tasks/pretrain/configs/README.md and its Japanese version
# README.ja.md, the index of which config was
# launched on which day.
#
# No GPU is requested -- it reads Slurm accounting and the jobs' stdout logs -- but
# reading a few thousand logs on Lustre does not belong on the login node.
#
# The sacct dump and the per-job TSV name log paths and job names, so they go to
# INDEX_OUT_DIR, outside any checkout. The README itself is written into the checkout
# the job was submitted from.
#
#   sbatch --account=<account> --export=ALL,INDEX_OUT_DIR=<dir outside the checkout> \
#          workflows/pretrain-config-index.sbatch
set -eo pipefail

: "${INDEX_OUT_DIR:?set INDEX_OUT_DIR to a directory outside the checkout for the sacct dump and the per-job TSV}"
mkdir -p "${INDEX_OUT_DIR}"
INDEX_SINCE="${INDEX_SINCE:-2025-01-01}"

if [ -x "./miniconda/bin/python" ]; then
    PYROOT="$PWD"
else
    PYROOT="$(cd "$(git rev-parse --git-common-dir 2>/dev/null)/.." 2>/dev/null && pwd)"
fi
PY="${PYROOT}/miniconda/bin/python"
[ -x "${PY}" ] || { echo "no python under ${PYROOT}/miniconda -- set PYROOT"; exit 1; }

STAMP="$(date +%Y%m%d)"
SACCT="${INDEX_OUT_DIR}/sacct-${STAMP}.json"
echo "=== sacct since ${INDEX_SINCE} -> ${SACCT} ==="
sacct -X -u "${USER}" -S "${INDEX_SINCE}" -E now --json > "${SACCT}"

echo "=== README.md and README.ja.md -> $PWD/molcrawl/tasks/pretrain/configs/ ==="
"${PY}" scripts/pretrain_config_index.py \
    --sacct-json "${SACCT}" \
    --jobs-tsv "${INDEX_OUT_DIR}/pretrain-config-index-jobs-${STAMP}.tsv"
