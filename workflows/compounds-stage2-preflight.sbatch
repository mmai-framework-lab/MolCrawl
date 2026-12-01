#!/bin/bash
#SBATCH --job-name=mc-cmp-stage2-preflight
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=4
#SBATCH --time=00:20:00
#SBATCH --output=workflows/slurm-logs/%x-%j.out
#SBATCH --error=workflows/slurm-logs/%x-%j.out
# What a stage of the 2026-11-27b additions is checked against before it is submitted:
# the submitter's own tests, the linter, and a dry run of the exact command, printed so
# the arm list can be read before anything is queued.
#
# No GPU: it runs pytest and prints a plan. It runs here rather than on the login node
# because compute on the login node is not allowed here.
#
#   sbatch --export=ALL,TREE=<run worktree>,ARMS=<...>.tsv,SIZES=medium,BATCHES="...",STAGE=2 \
#          workflows/compounds-stage2-preflight.sbatch
#
# TREE is the worktree the arms will actually be submitted from, pinned to the commit
# EXPECT_COMMIT will hold them to. The dry run uses that tree's submitter, not this
# one's, because the two can differ and the queued jobs read only the pinned tree.
# A value passed through --export must not contain a comma: sbatch splits the export
# list on commas and the value is truncated there.
set -uo pipefail

: "${TREE:?set TREE to the worktree the arms will be submitted from}"
: "${ARMS:?set ARMS to the derived arm inventory TSV}"
: "${STAGE:?set STAGE to the stage being launched}"
SIZES="${SIZES:-}"
BATCHES="${BATCHES:-}"

REPO="${SLURM_SUBMIT_DIR:-$PWD}"
if [ -x "${REPO}/miniconda/bin/python" ]; then
  PYROOT="${REPO}"
else
  PYROOT="$(cd "$(git -C "${REPO}" rev-parse --git-common-dir)/.." && pwd)"
fi
PYTHON="${PYTHON:-${PYROOT}/miniconda/bin/python}"
[ -x "${PYTHON}" ] || {
  echo "no interpreter at ${PYTHON}; export PYTHON=<main checkout>/miniconda/bin/python" >&2; exit 1; }

export PYTHONPATH="${REPO}:${PYTHONPATH:-}" PYTHONUNBUFFERED=1
cd "${REPO}"; mkdir -p workflows/slurm-logs

echo "=== compounds stage ${STAGE} preflight on ${SLURMD_NODENAME} @ $(date -Is) ==="
echo "this tree: ${REPO}  $(git rev-parse --abbrev-ref HEAD) $(git rev-parse --short HEAD)"
echo "run tree:  ${TREE}  $(git -C "${TREE}" rev-parse HEAD)"
[ -s "${ARMS}" ] || { echo "missing inventory: ${ARMS}" >&2; exit 1; }

echo
echo "########## 1. the submitter's tests ##########"
"${PYTHON}" -m pytest -q -p no:cacheprovider tests/unit/test_compounds_submitter_filters.py
trc=$?
echo "-- pytest rc=${trc}"

echo
echo "########## 2. ruff ##########"
"${PYTHON}" -m ruff check scripts tests workflows
rrc=$?
echo "-- ruff rc=${rrc}"

echo
echo "########## 3. the dry run, from the run tree ##########"
# The optional filters are built as arguments to env rather than written in front of
# the command: a NAME=VALUE that arrives by expansion is not read as an assignment, and
# ONLY_SIZES=medium was run as a command instead (job 419627).
filters=()
[ -n "${SIZES}" ] && filters+=(ONLY_SIZES="${SIZES}")
[ -n "${BATCHES}" ] && filters+=(ONLY_BATCHES="${BATCHES}")
[ -n "${FIRST_SEGMENT_TIME:-}" ] && filters+=(FIRST_SEGMENT_TIME="${FIRST_SEGMENT_TIME}")
( cd "${TREE}" && env DRY=1 ARCH=bert ARMS="${ARMS}" \
  ${filters[@]+"${filters[@]}"} ONLY_STAGES="${STAGE}" \
  LEARNING_SOURCE_DIR=/data1/rkp00024/matsubara/MolCrawl/learning_source_20260805_compounds_packed \
  MODEL_OUTPUT_ROOT=/data1/rkp00024/matsubara/MolCrawl/learning_source_compounds_runs \
  SUBMIT_RECORD=/dev/null workflows/submit-compounds-batch-sweep.sh )
drc=$?
echo "-- dry run rc=${drc}"

echo
echo "=== preflight rc: pytest ${trc} ruff ${rrc} dry ${drc} ==="
[ "${trc}" -eq 0 ] && [ "${rrc}" -eq 0 ] && [ "${drc}" -eq 0 ]
