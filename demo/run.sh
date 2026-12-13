#!/bin/sh
# Launch the FitRec research demonstration on http://localhost:8501 (local only).
cd "$(dirname "$0")/.." || exit 1
exec .venv/bin/streamlit run demo/app.py \
  --server.address 127.0.0.1 --server.headless true --browser.gatherUsageStats false \
  --theme.base dark --theme.backgroundColor "#141416" --theme.secondaryBackgroundColor "#1f1f22" \
  --theme.textColor "#f2f2f7" --theme.primaryColor "#0a84ff" "$@"
