#!/usr/bin/env bash

# Launch the Streamlit dashboard from the project root on localhost.
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8501}"
DATA_FILE="${PROJECT_ROOT}/data/processed/clean_airbnb.csv"
MODEL_FILE="${PROJECT_ROOT}/models/airbnb_price_model.pkl"

if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
  echo "Python command not found: ${PYTHON_BIN}" >&2
  echo "Set PYTHON_BIN to your virtualenv Python, or install Python 3." >&2
  exit 1
fi

if ! "${PYTHON_BIN}" -c "import streamlit" >/dev/null 2>&1; then
  echo "Streamlit is not installed for ${PYTHON_BIN}." >&2
  echo "Run: ${PYTHON_BIN} -m pip install -r requirements.txt" >&2
  exit 1
fi

if [[ ! -f "${DATA_FILE}" ]]; then
  echo "Missing processed data: ${DATA_FILE}" >&2
  exit 1
fi

if [[ ! -f "${MODEL_FILE}" ]]; then
  echo "Missing model artifact: ${MODEL_FILE}" >&2
  exit 1
fi

cd "${PROJECT_ROOT}"
exec "${PYTHON_BIN}" -m streamlit run app.py \
  --server.address "${HOST}" \
  --server.port "${PORT}" \
  --server.headless true
