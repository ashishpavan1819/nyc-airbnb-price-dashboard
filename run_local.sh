#!/usr/bin/env bash

# Launch the Streamlit dashboard from the project root on localhost.
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PORT="${PORT:-8501}"

if [[ -x "${PROJECT_ROOT}/abp/bin/python" ]]; then
  PYTHON_BIN="${PROJECT_ROOT}/abp/bin/python"
else
  PYTHON_BIN="${PYTHON_BIN:-python3}"
fi

cd "${PROJECT_ROOT}"
exec "${PYTHON_BIN}" -m streamlit run app.py \
  --server.address 127.0.0.1 \
  --server.port "${PORT}" \
  --server.headless true
