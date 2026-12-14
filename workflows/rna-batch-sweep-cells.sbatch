#!/bin/bash
#SBATCH --job-name=mc-rna-bsweep-cells
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:20:00
#SBATCH --output=workflows/slurm-logs/%x-%j.out
#SBATCH --error=workflows/slurm-logs/%x-%j.out
#
# Item 5 of the judgment of 2026-12-14: the per-cell table of the rna BERT
# batch-size grid, and the companion per-arm table. Item 1's reading rule for
# the GPT-2 grid -- the largest consumed fraction at which all 20 arms have a
# value -- is computed in the same pass.
#
#   BERT_RUNS=... GPT2_RUNS=... OUTDIR=... sbatch workflows/rna-batch-sweep-cells.sbatch
#
# Env:
#   BERT_RUNS  the BERT output tree, one directory per arm (required)
#   GPT2_RUNS  the GPT-2 tree, one directory per arm (optional; skipped if unset)
#   OUTDIR     where the TSVs go (default: beside this job's log, which outlives
#              the job; a session scratchpad under /tmp is node-local and is lost)
#   DATE       the date stamp in the TSV names (default: today)
#
# Nothing is trained and nothing is written into a run directory: this opens
# finished outputs and writes tables. One GPU because the partition requires one.

set -u

# Slurm runs a copy of this file out of its spool, so BASH_SOURCE points at the
# copy and not at the checkout it was submitted from.
REPO="${SLURM_SUBMIT_DIR:-$PWD}"
if [ -x "${REPO}/miniconda/bin/python" ]; then PYROOT="${REPO}"; else
  PYROOT="$(cd "${REPO}" && cd "$(git rev-parse --git-common-dir)/.." && pwd)"; fi
PYTHON="${PYROOT}/miniconda/bin/python"
[ -x "${PYTHON}" ] || { echo "no python under ${PYROOT}/miniconda" >&2; exit 1; }

[ -n "${BERT_RUNS:-}" ] || { echo "BERT_RUNS is required" >&2; exit 2; }

DATE="${DATE:-$(date +%F)}"
OUTDIR="${OUTDIR:-${REPO}/workflows/slurm-logs}"
mkdir -p "${OUTDIR}"

cd "${REPO}" || exit 1
echo "=== checkout: ${REPO} ($(git rev-parse --short HEAD)) ==="
echo "=== run at:   $(date -Is) on $(hostname) ==="
echo

rc=0
echo "=== BERT: per-cell and per-arm tables ==="
PYTHONPATH="${REPO}" "${PYTHON}" scripts/rna_batch_sweep_cells.py \
  --runs "${BERT_RUNS}" \
  --cells-out "${OUTDIR}/rt1-rna-batch-sweep-cells-bert-${DATE}.tsv" \
  --arms-out  "${OUTDIR}/rt1-rna-batch-sweep-armtable-bert-${DATE}.tsv" || rc=1

if [ -n "${GPT2_RUNS:-}" ]; then
  echo
  echo "=== GPT-2: the fraction at which all 20 arms can be read ==="
  PYTHONPATH="${REPO}" "${PYTHON}" scripts/rna_gpt2_grid_consumption.py \
    --runs "${GPT2_RUNS}" \
    --out "${OUTDIR}/rt1-rna-gpt2-grid-consumption-${DATE}.tsv" || rc=1
fi

echo
echo "=== exit ${rc} ==="
exit "${rc}"
