#!/bin/bash
#SBATCH --job-name=mc-rna-gpt2-retention
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=1
#SBATCH --time=00:10:00
#SBATCH --output=workflows/slurm-logs/%x-%j.out
#SBATCH --error=workflows/slurm-logs/%x-%j.out
#
# Record what the GPT-2 xl arms' run directories hold, once periodic saving has
# had time to write its first checkpoint and prune.
#
# The question this answers: enabling save_checkpoint_steps turns on the
# retention pass, which keeps three checkpoints. The call passes the evaluation
# history and the best-val step, so the best is meant to survive and only the
# superseded middle ones go. That is read off the source; this writes down what
# actually happened, and whether the per-rank RNG files now exist -- their
# absence is what sent every rank onto one stream and cost each arm a segment.
#
# Env:
#   RUNS_ROOT   runs root holding the rna-gpt2-* directories
#   WATCH_FILE  file to append to
#
# Reads directory listings only. Nothing here cancels, resubmits or deletes.

set -u
RUNS_ROOT="${RUNS_ROOT:?set RUNS_ROOT}"
WATCH_FILE="${WATCH_FILE:?set WATCH_FILE}"
mkdir -p "$(dirname "${WATCH_FILE}")"

# The checkpoint each arm resumed from on 2026-12-09, which is also its best-val
# one: every one of those segments ended without beating the value it started at.
declare -A BEST=(
  [rna-gpt2-xl-b256-lr1p9e4]=322560
  [rna-gpt2-xl-b512-lr2p68e4]=163968
  [rna-gpt2-xl-b1024-lr3p79e4]=81984
  [rna-gpt2-xl-b2048-lr5p37e4]=40992
  [rna-gpt2-xl-b4096-lr7p59e4]=19824
)

{
  echo "================ $(date -Is)  job ${SLURM_JOB_ID:-none}  GPT-2 xl retention ================"
  for arm in "${!BEST[@]}"; do
    dir="${RUNS_ROOT}/${arm}"
    [ -d "${dir}" ] || { printf '   %-30s (no directory)\n' "${arm}"; continue; }
    steps=$(ls -d "${dir}"/checkpoint-* 2>/dev/null | sed 's/.*checkpoint-//' | sort -n | tr '\n' ' ')
    n=$(ls -d "${dir}"/checkpoint-* 2>/dev/null | wc -l)
    rng=$(find "${dir}" -name 'rng_state_*.pth' 2>/dev/null | wc -l)
    if [ -d "${dir}/checkpoint-${BEST[$arm]}" ]; then kept="残っている"; else kept="★消えた"; fi
    printf '   %-30s %2d 個  最良 %-8s %s  rank 乱数 %d 個\n' \
           "${arm}" "${n}" "${BEST[$arm]}" "${kept}" "${rng}"
    printf '       %s\n' "${steps}"
  done
} >> "${WATCH_FILE}" 2>&1

echo "appended to ${WATCH_FILE}"
tail -14 "${WATCH_FILE}"
