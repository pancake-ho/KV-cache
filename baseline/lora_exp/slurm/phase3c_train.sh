#!/usr/bin/env bash
#SBATCH -J lora-p3c-train
#SBATCH -p batch_eebme_ugrad
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=29G
#SBATCH --time=1-0
#SBATCH -o runs/phase3c_train/slurm-%j.out
#SBATCH -e runs/phase3c_train/slurm-%j.err

set -euo pipefail

PROJECT_DIR="/data/${USER}/repos/lab/kv_cache/baseline/lora_exp"
HF_ROOT="/local_datasets/${USER}/hf_cache/phase3c_train_${SLURM_JOB_ID}"
CONFIG_FILE="${1:-configs/phase3c_cross_domain.yaml}"
if (( $# > 1 )); then
  echo "Usage: sbatch slurm/phase3c_train.sh [config.yaml]" >&2
  exit 2
fi

cd "${PROJECT_DIR}"
if [[ ! -r "${CONFIG_FILE}" ]]; then
  echo "Cannot read training config: ${CONFIG_FILE}" >&2
  exit 2
fi

if [[ "${HF_HUB_OFFLINE:-0}" == "1" ]]; then
  HF_ROOT="${HF_HOME:-/data/${USER}/hf_cache}"
  TMP_BASE="/data/${USER}/tmp/lora-qkv"
  export XDG_CACHE_HOME="/data/${USER}/cache"
  mkdir -p -- "${TMP_BASE}" "${XDG_CACHE_HOME}"
  TMPDIR=$(mktemp -d "${TMP_BASE}/job-${SLURM_JOB_ID}.XXXXXX")
  export TMPDIR
fi
mkdir -p runs/phase3c_train "${HF_ROOT}"

source /data/"$USER"/anaconda3/etc/profile.d/conda.sh
conda activate lab
export PYTHONPATH="${PROJECT_DIR}/src${PYTHONPATH:+:${PYTHONPATH}}"
export HF_HOME="${HF_ROOT}"
if [[ "${HF_HUB_OFFLINE:-0}" == "1" ]]; then
  export HF_HUB_CACHE="${HF_HUB_CACHE:-${HF_HOME}/hub}"
  export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${HF_HOME}/datasets}"
  unset TRANSFORMERS_CACHE PYTORCH_TRANSFORMERS_CACHE PYTORCH_PRETRAINED_BERT_CACHE
fi
export TOKENIZERS_PARALLELISM=false

echo "============================================================"
echo "[SBATCH-START] $(date --iso-8601=seconds)"
echo "job=${SLURM_JOB_ID} host=$(hostname)"
echo "branch=$(git rev-parse --abbrev-ref HEAD)"
echo "commit=$(git rev-parse HEAD)"
echo "config=${CONFIG_FILE}"
git status --short
echo "============================================================"

nvidia-smi
python - <<'PY'
import torch
if not torch.cuda.is_available():
    raise RuntimeError("CUDA unavailable; CPU fallback forbidden.")
print("GPU:", torch.cuda.get_device_name(0))
print("Torch:", torch.__version__, "CUDA:", torch.version.cuda)
PY

python -u scripts/12_train_cross_domain.py --config "${CONFIG_FILE}"

echo "[SBATCH-END] $(date --iso-8601=seconds)"
