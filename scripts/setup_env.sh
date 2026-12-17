#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

EDMORE_COMMIT="4d8f5d606af7915a44ecdff2b3c5c902c5bc9d9b"
MLM3_COMMIT="e87da644bd550933a3cc0ddb9ec11f6263c3587f"

mkdir -p vendor

if [ ! -d vendor/EDMORE/.git ]; then
  git clone https://github.com/ben-mengz/EDMORE.git vendor/EDMORE
fi
if ! git -C vendor/EDMORE cat-file -e "$EDMORE_COMMIT^{commit}" 2>/dev/null; then
  git -C vendor/EDMORE fetch origin "$EDMORE_COMMIT"
fi
git -C vendor/EDMORE checkout "$EDMORE_COMMIT"

if [ ! -d vendor/MLM3_Challenges/.git ]; then
  git clone https://github.com/christophys/MLM3_Challenges.git vendor/MLM3_Challenges
fi
if ! git -C vendor/MLM3_Challenges cat-file -e "$MLM3_COMMIT^{commit}" 2>/dev/null; then
  git -C vendor/MLM3_Challenges fetch origin "$MLM3_COMMIT"
fi
git -C vendor/MLM3_Challenges checkout "$MLM3_COMMIT"

if [ ! -d .venv ]; then
  uv venv --python 3.12 .venv
fi

uv pip install --python .venv/bin/python \
  -e ".[dev]" \
  vendor/EDMORE/vendor/talos-twin/wheels/*.whl

EDMORE="$ROOT/vendor/EDMORE" MLM3_CHALLENGES="$ROOT/vendor/MLM3_Challenges" \
  .venv/bin/python -c "\
from autotem.paths import ensure_vendor_paths; ensure_vendor_paths(); \
import mlm3.skills, autoscript_tem_microscope_client; \
print('Verified imports:', len(mlm3.skills.TASKS), 'official tasks')"

echo "Environment ready."
echo "Note: For official browser-backed TEM twin runs, on Linux Google Chrome at /usr/bin/google-chrome"
echo "is auto-detected; on macOS (or without system Chrome), run:"
echo "  .venv/bin/python -m playwright install chromium"
