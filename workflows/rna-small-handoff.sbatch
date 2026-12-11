#!/bin/bash
#SBATCH --job-name=mc-rna-small-handoff
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=4
#SBATCH --time=00:40:00
#SBATCH --output=workflows/slurm-logs/%x-%j.out
#SBATCH --error=workflows/slurm-logs/%x-%j.out
#
# Build the weights-only handoff for the two rna small ladder models
# (rna-order-2026-12-10). Reads two checkpoints, the gene token table and one
# packed split; writes a new directory. It deletes nothing and touches no run.
#
# No GPU is used. It is a batch job because compute does not belong on the login
# node, not because it needs an accelerator.
#
# Env:
#   RUNS_ROOT        runs root holding rna/bert-output/ and gpt2-grid/
#   RNA_SOURCE_ROOT  learning_source root holding rna/training_ready_bin and
#                    rna/custom_tokenizer_bert
#   HANDOFF_OUT      directory to write the handoff into
#   CELL_JSONL       optional: a JSONL of already-tokenised single cells, one
#                    record of which is copied out as the one-cell-one-row example
#   BERT_CKPT_STEP   adopted BERT checkpoint step
#   GPT2_CKPT_STEP   adopted GPT-2 checkpoint step
#   PYTHON           interpreter; defaults to the main checkout's miniconda

set -euo pipefail

: "${RUNS_ROOT:?set RUNS_ROOT to the runs root holding rna/bert-output and gpt2-grid}"
: "${RNA_SOURCE_ROOT:?set RNA_SOURCE_ROOT to the learning_source root holding rna/}"
: "${HANDOFF_OUT:?set HANDOFF_OUT to the directory to write}"
BERT_RUN="${BERT_RUN:-rna-small-lr3e4}"
GPT2_RUN="${GPT2_RUN:-rna-gpt2-small-lr1p2e3-9ep}"
: "${BERT_CKPT_STEP:?set BERT_CKPT_STEP to the adopted BERT step}"
: "${GPT2_CKPT_STEP:?set GPT2_CKPT_STEP to the adopted GPT-2 step}"

# Slurm runs a copy of this file out of its spool, so BASH_SOURCE points at the
# copy and not at the checkout it was submitted from. The submission directory is
# the only thing that still names the checkout.
REPO="${SLURM_SUBMIT_DIR:-$PWD}"
# A worktree holds only tracked files, so miniconda lives in the main checkout.
if [ -x "${REPO}/miniconda/bin/python" ]; then
  PYROOT="${REPO}"
else
  PYROOT="$(cd "${REPO}" && cd "$(git rev-parse --git-common-dir)/.." && pwd)"
fi
PYTHON="${PYTHON:-${PYROOT}/miniconda/bin/python}"
[ -x "${PYTHON}" ] || { echo "no interpreter at ${PYTHON}; export PYTHON" >&2; exit 1; }

BERT_CKPT="${RUNS_ROOT}/rna/bert-output/${BERT_RUN}/checkpoint-${BERT_CKPT_STEP}"
GPT2_CKPT="${RUNS_ROOT}/gpt2-grid/${GPT2_RUN}/checkpoint-${GPT2_CKPT_STEP}"
TOKDIR="${RNA_SOURCE_ROOT}/rna/custom_tokenizer_bert"
BINDIR="${RNA_SOURCE_ROOT}/rna/training_ready_bin"

for d in "${BERT_CKPT}" "${GPT2_CKPT}" "${TOKDIR}" "${BINDIR}"; do
  [ -d "${d}" ] || { echo "missing input: ${d}" >&2; exit 1; }
done
# Named but absent is a mistake; absent and unnamed is the default.
[ -z "${CELL_JSONL:-}" ] || [ -f "${CELL_JSONL}" ] || {
  echo "CELL_JSONL=${CELL_JSONL} is not a file" >&2; exit 1; }

export PYTHONPATH="${REPO}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false

# An array, not a bare ${VAR:+...}: that expansion is word-split and the quotes
# inside it do not survive, so a path would break at its first space.
CELL_ARGS=()
[ -z "${CELL_JSONL:-}" ] || CELL_ARGS=(--cell-jsonl "${CELL_JSONL}" --cell-record "${CELL_RECORD:-0}")

echo "=== repo:     ${REPO}"
echo "=== python:   ${PYTHON}"
echo "=== bert:     ${BERT_CKPT}"
echo "=== gpt2:     ${GPT2_CKPT}"
echo "=== tokens:   ${TOKDIR}"
echo "=== bin:      ${BINDIR}"
echo "=== outputs:  ${HANDOFF_OUT}"

"${PYTHON}" "${REPO}/scripts/rna_small_handoff.py" \
  --bert-ckpt "${BERT_CKPT}" \
  --gpt2-ckpt "${GPT2_CKPT}" \
  --tokenizer-dir "${TOKDIR}" \
  --bin-dir "${BINDIR}" \
  --out "${HANDOFF_OUT}" \
  --example-split "${EXAMPLE_SPLIT:-valid}" \
  --example-row "${EXAMPLE_ROW:-0}" \
  "${CELL_ARGS[@]}"

echo "=== done; ${HANDOFF_OUT} holds:"
ls -la "${HANDOFF_OUT}"
