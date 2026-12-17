#!/usr/bin/env bash
set -euo pipefail

/opt/autotem/.venv/bin/python -m autotem.harbor_grade \
  --task "find_particles" \
  --skill-path "/app/skills/find_particles.py" \
  --split "${AUTOTEM_VERIFIER_SPLIT:-val_seeds}" \
  --engine "${AUTOTEM_VERIFIER_ENGINE:-python}" \
  --workers "${AUTOTEM_VERIFIER_WORKERS:-3}" \
  --out-dir "/logs/verifier"
