#!/usr/bin/env bash
# CPU tests. They need no NPU, XRT, NPU programs or model weights.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1
python3 tools/check_source.py
make check-designs
for model in flux1_schnell flux2_klein_4B z_image_turbo; do
    plan=$(make -n -B -C "models/$model" host)
    grep -Fq 'src/main.cpp' <<< "$plan"
done
python3 tools/server/tests/test_paths.py
make test-weights
echo 'PASS all CPU tests'
