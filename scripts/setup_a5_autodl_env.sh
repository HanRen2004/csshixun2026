#!/usr/bin/env bash
set -euo pipefail

# Configure a Python environment for A5 inference experiments on AutoDL.
#
# Defaults target RTX 50-series/Blackwell servers by installing PyTorch from
# the CUDA 12.8 wheel index. Override TORCH_INDEX_URL if your image already
# uses another CUDA/PyTorch stack.
#
# Examples:
#   bash scripts/setup_a5_autodl_env.sh
#   ENV_NAME=verl CREATE_CONDA_ENV=false bash scripts/setup_a5_autodl_env.sh
#   TORCH_INDEX_URL=https://download.pytorch.org/whl/cu129 bash scripts/setup_a5_autodl_env.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

ENV_NAME="${ENV_NAME:-a5}"
PYTHON_VERSION="${PYTHON_VERSION:-3.10}"
CREATE_CONDA_ENV="${CREATE_CONDA_ENV:-true}"
TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu128}"
REQ_FILE="${REQ_FILE:-requirements-a5-server.txt}"

echo "[SETUP] project root: ${PROJECT_ROOT}"
echo "[SETUP] env name: ${ENV_NAME}"
echo "[SETUP] python: ${PYTHON_VERSION}"
echo "[SETUP] torch index: ${TORCH_INDEX_URL}"

if command -v conda >/dev/null 2>&1; then
  eval "$(conda shell.bash hook)"
  if [[ "${CREATE_CONDA_ENV}" == "true" ]]; then
    if ! conda env list | awk '{print $1}' | grep -Fxq "${ENV_NAME}"; then
      conda create -y -n "${ENV_NAME}" "python=${PYTHON_VERSION}"
    fi
  fi
  conda activate "${ENV_NAME}"
else
  echo "[SETUP] conda not found; using current python: $(command -v python)"
fi

python -m pip install --upgrade pip setuptools wheel

echo "[SETUP] installing PyTorch..."
python -m pip install --upgrade torch torchvision torchaudio --index-url "${TORCH_INDEX_URL}"

echo "[SETUP] installing A5 requirements..."
python -m pip install --upgrade -r "${REQ_FILE}"

echo "[SETUP] environment check"
python - <<'PY'
import torch
import transformers
import pandas
import pyarrow
import tqdm

print("torch:", torch.__version__)
print("torch cuda:", torch.version.cuda)
print("cuda available:", torch.cuda.is_available())
print("gpu count:", torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    print(f"gpu[{i}]:", torch.cuda.get_device_name(i))
print("transformers:", transformers.__version__)
print("pandas:", pandas.__version__)
print("pyarrow:", pyarrow.__version__)
PY

echo "[SETUP] done"
