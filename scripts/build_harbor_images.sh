#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [ ! -d vendor/EDMORE ] || [ ! -d vendor/MLM3_Challenges ]; then
  echo "vendor/EDMORE or vendor/MLM3_Challenges missing. Run ./scripts/setup_env.sh first." >&2
  exit 1
fi

echo "[1/4] Building autotem-harbor-agent:latest (non-root, zero simulator source)..."
docker build -f harbor/Dockerfile.agent -t autotem-harbor-agent:latest .

echo "[2/4] Building the development twin without verifier data..."
docker build -f harbor/Dockerfile.verifier --target twin -t autotem-harbor-twin:latest .

echo "[3/4] Building the validation-only verifier..."
docker build -f harbor/Dockerfile.verifier -t autotem-harbor-verifier:latest .

echo "[4/4] Exporting canonical Harbor 0.28.0 task bundles to harbor_tasks/..."
.venv/bin/python -m autotem.harbor_export --out harbor_tasks

echo "Harbor images and task bundles ready."
