#!/usr/bin/env bash
set -euo pipefail

/opt/autotem/.venv/bin/python -m autotem.harbor_grade \
  --task "center_c2_aperture" \
  --skill-path "/app/skills/center_c2_aperture.py" \
  --split "${AUTOTEM_VERIFIER_SPLIT:-val_seeds}" \
  --engine "${AUTOTEM_VERIFIER_ENGINE:-python}" \
  --workers "${AUTOTEM_VERIFIER_WORKERS:-3}" \
  --out-dir "/logs/verifier"
