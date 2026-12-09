#!/bin/bash
#SBATCH --job-name=mc-cmp-bsweep-daily
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=4
#SBATCH --time=00:20:00
#SBATCH --output=workflows/slurm-logs/%x-%j.out
#SBATCH --error=workflows/slurm-logs/%x-%j.out
#
# One day's unattended check on the compounds batch-size grid. It reports and never
# acts: nothing here submits, cancels or deletes.
#
# The rna and molnl grids have had one of these since 2026-11; compounds did not, so
# an arm that reached budget overnight was noticed whenever somebody next looked. The
# arms of this grid run for days and a cell settling is what makes a decision
# possible, so the gap was measured in half-days.
#
#   WATCH_FILE=... ARMS="a.tsv b.tsv" RUNS=... LOGS="d1 d2" RECORDS="r.tsv" \
#     sbatch --begin=2026-12-09T09:00 --export=ALL,WATCH_FILE=...,ARMS=...,RUNS=...,LOGS=...,RECORDS=... \
#            workflows/compounds-bsweep-daily-check.sbatch
#
# Queued several days ahead with --begin rather than resubmitting itself: a chain
# that re-submits itself keeps going when nobody wants it to, and stops for good if
# one link fails to queue. A day that fails to run does not stop the days after it.
#
# Env:
#   WATCH_FILE  append-only file the snapshots land in (default beside this log)
#   ARMS        space-separated derived arm inventories; the grid's and a
#               directive's additions live in separate files and both are needed
#   RUNS        the directory holding the run output directories
#   LOGS        space-separated run log trees; without them a collapse-stop cannot
#               be told from an arm still running, and a spare segment's refusal
#               cannot be told from a job that broke
#   RECORDS     space-separated submission record TSVs, for job outcomes
#   HANDLED     TSV of job ids already dealt with: `job_id<TAB>why`
#
# A value passed through --export must not contain a comma: sbatch splits the export
# list on commas and the value is truncated there.
#
# No GPU work is done here. It reads finished files, squeue and sacct, which is not
# computation, but it runs on a compute node because that is the rule for this
# cluster.
set -u

WATCH_FILE="${WATCH_FILE:-workflows/slurm-logs/compounds-daily.log}"

REPO="${SLURM_SUBMIT_DIR:-$PWD}"
# A worktree holds only tracked files, so the interpreter is not inside it.
if [ -x "${REPO}/miniconda/bin/python" ]; then
  PYROOT="${REPO}"
else
  PYROOT="$(cd "$(git -C "${REPO}" rev-parse --git-common-dir)/.." && pwd)"
fi
PYTHON="${PYTHON:-${PYROOT}/miniconda/bin/python}"
[ -x "${PYTHON}" ] || {
  echo "no interpreter at ${PYTHON}; export PYTHON=<main checkout>/miniconda/bin/python" >&2
  exit 1; }

cd "${REPO}"
mkdir -p "$(dirname "${WATCH_FILE}")" workflows/slurm-logs

# ARMS and LOGS are deliberately unquoted where they are used: each may name several
# paths, separated by spaces. The paths here hold no spaces.
{
  echo "================ $(date -Is)  job ${SLURM_JOB_ID:-none}  $(git rev-parse --short HEAD) ================"

  echo "-- queue, by size --"
  for size in small medium large xl; do
    r=$(squeue -u "$USER" -h -t R -o "%j" 2>/dev/null | grep -cE "^mc-cmp-bert-${size}-b")
    p=$(squeue -u "$USER" -h -t PD -o "%j" 2>/dev/null | grep -cE "^mc-cmp-bert-${size}-b")
    printf '   %-8s running %3d  pending %4d\n' "${size}" "${r}" "${p}"
  done

  echo
  if [ -n "${ARMS:-}" ] && [ -n "${RUNS:-}" ]; then
    logs_arg=""
    [ -n "${LOGS:-}" ] && logs_arg="--logs ${LOGS}"
    # shellcheck disable=SC2086
    PYTHONPATH="${REPO}" "${PYTHON}" -I scripts/compounds_daily_snapshot.py \
        --arms ${ARMS} --runs "${RUNS}" ${logs_arg} 2>&1
  else
    echo "-- not read: set ARMS and RUNS --"
  fi

  echo
  echo "-- outcomes, from the submission records --"
  args=()
  for rec in ${RECORDS:-}; do [ -f "${rec}" ] && args+=(--record "${rec}"); done
  if [ "${#args[@]}" -gt 0 ]; then
    [ -n "${HANDLED:-}" ] && [ -f "${HANDLED}" ] && args+=(--handled "${HANDLED}")
    # The same log trees LOGS names, and this check's own. A spare segment is only
    # recognisable from the refusal its launcher printed, so the checker has to be
    # given the directory that refusal landed in. Passing the submit directory's
    # own workflows/slurm-logs alone looked right and found nothing: the arms are
    # submitted from the run worktrees, and their logs are there, not here. Every
    # one of the 34 refusals the check reported on 2026-12-09 was a spare.
    for d in ${LOGS:-} workflows/slurm-logs; do
      [ -d "${d}" ] && args+=(--logs "${d}")
    done
    PYTHONPATH="${REPO}" "${PYTHON}" scripts/check_job_outcomes.py "${args[@]}" \
        2>&1 | grep -vE "^\s*$" | head -60
  else
    echo "   no record to check (set RECORDS)"
  fi
  echo
} >> "${WATCH_FILE}" 2>&1

echo "appended one snapshot to ${WATCH_FILE}"
tail -40 "${WATCH_FILE}"
