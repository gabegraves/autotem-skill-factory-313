#!/usr/bin/env bash
set -euo pipefail

/opt/autotem/.venv/bin/python -m autotem.harbor_grade \
  --task "raster_count" \
  --skill-path "/app/skills/raster_count.py" \
  --split "${AUTOTEM_VERIFIER_SPLIT:-val_seeds}" \
  --engine "${AUTOTEM_VERIFIER_ENGINE:-python}" \
  --workers "${AUTOTEM_VERIFIER_WORKERS:-3}" \
  --out-dir "/logs/verifier"
