#!/usr/bin/env bash
# Install the conda environment of the seismic facies XAI project.
# Keep this file next to environment.yml.
#
# Examples:
#   bash install_env.sh --cpu                     # laptop without NVIDIA GPU
#   bash install_env.sh --cuda cu126              # machine with NVIDIA GPU
#   bash install_env.sh --cpu --update            # update an existing environment

set -Eeuo pipefail

usage() {
    cat <<'HELP'
Usage: bash install_env.sh [--cpu | --cuda cu118|cu126|cu128] [--name NAME] [--update]

  --cpu           CPU-only PyTorch (default).
  --cuda VARIANT  PyTorch for NVIDIA GPUs with the given CUDA variant.
                  Needs a working NVIDIA driver; drivers are not installed here.
  --name NAME     Conda environment name (default: facies-xai).
  --update        Update an existing environment instead of creating it.
  -h, --help      Show this help.
HELP
}

die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }
trap 'printf "Failed at line %s. The installation did not finish.\n" "$LINENO" >&2' ERR

ENV_NAME='facies-xai'
BACKEND='cpu'
UPDATE=0
while (($#)); do
    case "$1" in
        --cpu) BACKEND='cpu'; shift ;;
        --cuda)
            (($# >= 2)) || die 'Give a CUDA variant: --cuda cu118, cu126, cu128, cu130 or cu132.'
            case "$2" in
                cu118|cu126|cu128|cu130|cu132) BACKEND="$2" ;;
                *) die 'Invalid CUDA variant. Use cu118, cu126, cu128, cu130 or cu132.' ;;
            esac
            shift 2 ;;
        --name)
            (($# >= 2)) || die 'Give a name after --name.'
            ENV_NAME="$2"; shift 2 ;;
        --update) UPDATE=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) die "Unknown option: $1 (see --help)." ;;
    esac
done
[[ "$ENV_NAME" =~ ^[A-Za-z0-9][A-Za-z0-9_-]*$ ]] || die 'Invalid environment name.'
[[ "$(uname -s)" == 'Linux' && "$(uname -m)" == 'x86_64' ]] || die 'This installer targets Linux x86_64.'

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
YAML_FILE="${SCRIPT_DIR}/environment.yml"
[[ -f "$YAML_FILE" ]] || die "File not found: $YAML_FILE"

# Find conda without changing the user's shell configuration.
CONDA_BIN="${CONDA_EXE:-}"
if [[ -z "$CONDA_BIN" ]]; then
    CONDA_BIN="$(type -P conda || true)"
fi
if [[ -z "$CONDA_BIN" ]]; then
    for candidate in "$HOME/miniforge3/bin/conda" "$HOME/miniconda3/bin/conda" "$HOME/anaconda3/bin/conda"; do
        if [[ -x "$candidate" ]]; then CONDA_BIN="$candidate"; break; fi
    done
fi
[[ -n "$CONDA_BIN" && -x "$CONDA_BIN" ]] || die 'conda not found. Install Miniforge, Miniconda or Anaconda first.'

if [[ "$BACKEND" != 'cpu' ]]; then
    command -v nvidia-smi >/dev/null 2>&1 || die 'nvidia-smi not found. --cuda needs an NVIDIA GPU with its driver.'
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || die 'The NVIDIA driver did not answer.'
fi

WORK_DIR="$(mktemp -d -t facies-xai-env.XXXXXXXX)"
trap 'rm -rf -- "$WORK_DIR"' EXIT
INSTALL_YAML="${WORK_DIR}/environment.yml"
if [[ "$BACKEND" == 'cpu' ]]; then
    cp -- "$YAML_FILE" "$INSTALL_YAML"
else
    # Only the PyTorch index and wheel suffix change; environment.yml itself is untouched.
    sed -e "s|https://download.pytorch.org/whl/cpu|https://download.pytorch.org/whl/${BACKEND}|g" \
        -e "s|+cpu|+${BACKEND}|g" "$YAML_FILE" > "$INSTALL_YAML"
fi

printf '\nEnvironment: %s | PyTorch backend: %s\n' "$ENV_NAME" "$BACKEND"
if "$CONDA_BIN" run -n "$ENV_NAME" python -c 'import sys' >/dev/null 2>&1; then
    ((UPDATE == 1)) || die "Environment $ENV_NAME already exists. Use --update to update it or --name to create another."
    "$CONDA_BIN" env update --name "$ENV_NAME" --file "$INSTALL_YAML"
else
    "$CONDA_BIN" env create --name "$ENV_NAME" --file "$INSTALL_YAML" --yes
fi

printf '\nChecking dependencies and imports...\n'
"$CONDA_BIN" run --no-capture-output -n "$ENV_NAME" python -m pip check
"$CONDA_BIN" run --no-capture-output -n "$ENV_NAME" python - "$BACKEND" <<'PY'
import sys

import captum
import matplotlib
import nbconvert
import nbformat
import numpy
import pandas
import requests
import scipy
import sklearn
import torch
import transformers
from captum.attr import IntegratedGradients, LayerGradCam, Occlusion
from sklearn.ensemble import RandomForestClassifier
from transformers import SegformerConfig, SegformerForSemanticSegmentation

backend = sys.argv[1]
print("Python:", sys.version.split()[0])
for module in (torch, numpy, scipy, pandas, matplotlib, sklearn, transformers, captum, requests, nbformat, nbconvert):
    print(f"{module.__name__}: {module.__version__}")

if backend == "cpu":
    if torch.version.cuda is not None:
        raise RuntimeError("CPU was requested, but a CUDA build of PyTorch was installed.")
    print("Device for experiments in this environment: CPU")
else:
    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch was installed, but CUDA is not available. Check the GPU, driver and CUDA variant.")
    # One real GPU operation, without downloading models or starting training.
    matrix = torch.ones((32, 32), device="cuda")
    _ = matrix @ matrix
    torch.cuda.synchronize()
    properties = torch.cuda.get_device_properties(0)
    print("GPU:", properties.name)
    print(f"GPU memory: {properties.total_memory / 1024**3:.1f} GiB")
    print("PyTorch CUDA:", torch.version.cuda)
PY

"$CONDA_BIN" run --no-capture-output -n "$ENV_NAME" python -m ipykernel install \
    --user --name "$ENV_NAME" --display-name "Python (facies-xai: ${ENV_NAME})"

printf '\nEnvironment installed and checked.\n'
printf 'Activate: conda activate %s\n' "$ENV_NAME"
printf 'Jupyter kernel: Python (facies-xai: %s)\n' "$ENV_NAME"
