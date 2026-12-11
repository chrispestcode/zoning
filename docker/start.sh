#!/usr/bin/env bash
set -euo pipefail

uvicorn backend:app --host 127.0.0.1 --port "${API_PORT:-8003}" &
streamlit run frontend.py \
  --server.port "${PORT:-8501}" \
  --server.address 0.0.0.0 \
  --server.headless true \
  --browser.gatherUsageStats false &

wait -n
exit $?
