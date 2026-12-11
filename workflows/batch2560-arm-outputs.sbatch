#!/bin/bash
#SBATCH --job-name=mc-batch2560-arm-outputs
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=2
#SBATCH --time=01:00:00
#SBATCH --output=workflows/slurm-logs/%x-%j.out
#SBATCH --error=workflows/slurm-logs/%x-%j.out
# Write the table of arms at one effective batch -- 2,560 unless ARM_OUTPUTS_BATCH says
# otherwise -- (scripts/batch2560_arm_outputs.py) on a compute node. It reads configs,
# run directories and Slurm logs and launches nothing; no GPU is requested, but
# compute does not belong on the login node here.
#
#   sbatch --export=ALL,ARM_OUTPUTS_DIR=<dir>[,ARM_OUTPUTS_BATCH=2560][,ARM_OUTPUTS_SEARCH=<dir>] \
#          workflows/batch2560-arm-outputs.sbatch
#
# The TSV is named for the day it ran: <dir>/rt1-batch<N>-arm-outputs-<date>.tsv.
# ARM_OUTPUTS_SEARCH replaces the default search directory (the one holding this
# checkout); the script's --search takes more than one when called directly.
set -eo pipefail

: "${ARM_OUTPUTS_DIR:?set ARM_OUTPUTS_DIR to the directory the TSV is written into}"

REPO="${SLURM_SUBMIT_DIR:-$PWD}"

# A git worktree holds only tracked files, so the interpreter is not inside it.
if [ -x "${REPO}/miniconda/bin/python" ]; then
  PYROOT="${REPO}"
else
  PYROOT="$(cd "$(git -C "${REPO}" rev-parse --git-common-dir)/.." && pwd)"
fi
PYTHON="${PYTHON:-${PYROOT}/miniconda/bin/python}"
[ -x "${PYTHON}" ] || {
  echo "no interpreter at ${PYTHON}; export PYTHON=<main checkout>/miniconda/bin/python" >&2; exit 1; }

export PYTHONPATH="${REPO}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
cd "${REPO}"; mkdir -p workflows/slurm-logs

echo "=== batch arm outputs ${SLURM_JOB_ID} on ${SLURMD_NODENAME} @ $(date -Is) ==="
echo "tree: ${REPO}  $(git -C "${REPO}" rev-parse --abbrev-ref HEAD) $(git -C "${REPO}" rev-parse --short HEAD)"
rc=0
"${PYTHON}" scripts/batch2560_arm_outputs.py --out-dir "${ARM_OUTPUTS_DIR}" \
  ${ARM_OUTPUTS_BATCH:+--batch "${ARM_OUTPUTS_BATCH}"} \
  ${ARM_OUTPUTS_SEARCH:+--search "${ARM_OUTPUTS_SEARCH}"} || rc=$?
echo "=== rc=${rc} @ $(date -Is) ==="
exit "${rc}"
