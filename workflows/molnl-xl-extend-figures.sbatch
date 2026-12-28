#!/bin/bash
#SBATCH --job-name=mc-molnl-xl36k-figs
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH --output=workflows/slurm-logs/%x-%j.out
#SBATCH --error=workflows/slurm-logs/%x-%j.out
# The curve file and the figures for one resumed BERT run, as the 2026-12-23 order's
# item 6 asks for them.
#
# No GPU: it reads trainer_state.json and a safetensors header and draws two PNGs. It
# still goes through the scheduler -- nothing computes on the login node.
#
#   sbatch --export=ALL,RUN_DIR=<.../bert_xl_24k_lr6e5_extm36k>,OUT_DIR=<report dir>,\
#          RESUMED_AT=24000 workflows/molnl-xl-extend-figures.sbatch
#
# The figure configs name run paths, so they are written into OUT_DIR rather than kept
# in the repository, which is public. Optional: STAMP, PYTHON, SIZE, SEED,
# AGG_CHANGED_AT (the step the evaluation stopped being rank 0's share and became all
# four ranks' -- drawn as a line, because points either side of it are not the same
# measurement).
set -eo pipefail

: "${RUN_DIR:?set RUN_DIR to the finished run directory}"
: "${OUT_DIR:?set OUT_DIR to the directory the TSV and figures are written to}"
: "${RESUMED_AT:?set RESUMED_AT to the last step of the original schedule}"
STAMP="${STAMP:-$(date +%Y%m%d)}"
SIZE="${SIZE:-xl}"
SEED="${SEED:-42}"
AGG_CHANGED_AT="${AGG_CHANGED_AT:-0}"

REPO="${SLURM_SUBMIT_DIR:-$PWD}"
if [ -x "${REPO}/miniconda/bin/python" ]; then
  PYROOT="${REPO}"
else
  PYROOT="$(cd "$(git -C "${REPO}" rev-parse --git-common-dir)/.." && pwd)"
fi
PYTHON="${PYTHON:-${PYROOT}/miniconda/bin/python}"
[ -x "${PYTHON}" ] || { echo "no interpreter at ${PYTHON}" >&2; exit 1; }

[ -d "${RUN_DIR}" ] || { echo "not a directory: ${RUN_DIR}" >&2; exit 1; }
[ -d "${OUT_DIR}" ] || { echo "not a directory: ${OUT_DIR}" >&2; exit 1; }

export PYTHONPATH="${REPO}:${REPO}/scripts:${PYTHONPATH:-}"
export LD_LIBRARY_PATH="${PYROOT}/miniconda/lib:${LD_LIBRARY_PATH:-}"
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg
cd "${REPO}"; mkdir -p workflows/slurm-logs

echo "=== molnl xl extension figures on ${SLURMD_NODENAME} @ $(date -Is) ==="
echo "    run:     ${RUN_DIR}"
echo "    outputs: ${OUT_DIR}"
echo "    resumed at step ${RESUMED_AT}"

LAST="$(ls -d "${RUN_DIR}"/checkpoint-* | sed 's#.*checkpoint-##' | sort -n | tail -1)"
CKPT="${RUN_DIR}/checkpoint-${LAST}"
echo "    reading  ${CKPT}"

TSV="${OUT_DIR}/rt1-molnl-xl-extend-36k-curves-${STAMP}.tsv"

echo "=== 1. the curve file ==="
"${PYTHON}" scripts/molnl_extension_series.py \
  --state "${CKPT}/trainer_state.json" --tsv "${TSV}" \
  --arch bert --size "${SIZE}" --seed "${SEED}" --resumed-at "${RESUMED_AT}"

echo "=== 2. the figure configs ==="
RUN_DIR="${RUN_DIR}" OUT_DIR="${OUT_DIR}" CKPT="${CKPT}" TSV="${TSV}" \
STAMP="${STAMP}" RESUMED_AT="${RESUMED_AT}" AGG_CHANGED_AT="${AGG_CHANGED_AT}" \
"${PYTHON}" scripts/molnl_xl_extend_figure_configs.py

echo "=== 3. the figures ==="
rc=0
for cfg in "${OUT_DIR}/molnl-xl-36k-whole-${STAMP}.json" \
           "${OUT_DIR}/molnl-xl-36k-extension-${STAMP}.json"; do
  echo "--- ${cfg##*/} ---"
  "${PYTHON}" scripts/plot_eval_loss_series.py --config "${cfg}" --out-dir "${OUT_DIR}" || rc=$?
done

echo "=== rc=${rc} @ $(date -Is) ==="
exit "${rc}"
