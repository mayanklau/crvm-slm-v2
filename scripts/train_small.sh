#!/usr/bin/env bash
# Train the small (~3M param) CRVM-SLM. CPU-friendly; finishes in a few minutes.
set -euo pipefail
python -m crvm_slm.cli train --config configs/small.yaml
