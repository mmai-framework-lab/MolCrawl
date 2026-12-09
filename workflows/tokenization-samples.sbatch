#!/bin/bash
#SBATCH --job-name=mc-tok-samples
#SBATCH --partition=gpu
#SBATCH --gpus=0
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=workflows/slurm-logs/%x-%j.out
#SBATCH --error=workflows/slurm-logs/%x-%j.out
# Dump concrete tokenization samples for every modality (read-only, CPU only).
# Arguments are passed straight to scripts/tokenization_samples.py, so no value
# goes through --export (which splits on commas):
#
#   sbatch workflows/tokenization-samples.sbatch --out <json> --compounds-root <dir> ...
set -uo pipefail
REPO="${SLURM_SUBMIT_DIR:-$PWD}"
if [ -x "${REPO}/miniconda/bin/python" ]; then PYROOT="${REPO}"; else
  PYROOT="$(cd "$(git -C "${REPO}" rev-parse --git-common-dir)/.." && pwd)"; fi
PYTHON="${PYTHON:-${PYROOT}/miniconda/bin/python}"
export PYTHONPATH="${REPO}:${PYTHONPATH:-}" PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export GPT2_TOKENIZER_DIR="${GPT2_TOKENIZER_DIR:-${PYROOT}/assets/tokenizers/gpt2}"
cd "${REPO}"; mkdir -p workflows/slurm-logs
echo "=== tokenization samples on ${SLURMD_NODENAME:-?} @ $(date -Is) ==="
echo "code: $(git rev-parse --abbrev-ref HEAD) $(git rev-parse --short HEAD)"
"${PYTHON}" scripts/tokenization_samples.py "$@"
rc=$?
echo "=== rc=${rc} @ $(date -Is) ==="
exit "${rc}"
