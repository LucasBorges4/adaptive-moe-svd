#!/usr/bin/env bash
# Retoma o pipeline a partir dos checkpoints salvos por camada/experimento.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [[ -d .venv ]]; then
  # shellcheck disable=SC1091
  source .venv/bin/activate
fi

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-6}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-6}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-6}"
export TOKENIZERS_PARALLELISM=false

CONFIG="${AMCL_CONFIG:-configs/default.yaml}"
exec python -m src.pipeline --config "$CONFIG" --resume "$@"
