#!/bin/bash
# Rebuilds Docs/TSE_switching_module.pdf whenever a switch_tse v2 result or training-history file is newer than it.
#   tmux new -d -s switchtse_report 'bash src/switch_tse/report/watch_report.sh'
cd "$(dirname "$0")/../../.."
PDF=Docs/TSE_switching_module.pdf
while true; do
  if [ ! -f "$PDF" ] || [ -n "$(find results/switch_tse/v2 checkpoints/switch_tse/v2 \( -name '*.json' \) -newer "$PDF" 2>/dev/null | head -1)" ]; then
    echo "$(date '+%F %T') rebuilding the report"
    ~/.venvs/docs/bin/python src/switch_tse/report/make_report.py 2>&1 | tail -1
  fi
  sleep 600
done
