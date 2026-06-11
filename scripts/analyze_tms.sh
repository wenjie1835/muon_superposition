#!/usr/bin/env bash
set -euo pipefail

python -m muon_superposition.analyze_tms --runs "${1:-runs/tms}" --out "${2:-runs/tms/thresholds.csv}"

