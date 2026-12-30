#!/usr/bin/env bash
# Instalação do Adaptive MoE-SVD Lab em ambiente virtual isolado.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PY="${PYTHON_BIN:-}"
if [[ -z "$PY" ]]; then
  if command -v python3.11 >/dev/null 2>&1; then
    PY="python3.11"
  else
    PY="python3"
  fi
fi

echo "[amcl] usando $($PY --version)"
if [[ ! -d .venv ]]; then
  "$PY" -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt

echo "[amcl] instalação concluída. Ative com: source .venv/bin/activate"
echo "[amcl] variáveis recomendadas (CPU):"
echo "  export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 TOKENIZERS_PARALLELISM=false"
