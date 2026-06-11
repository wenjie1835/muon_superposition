#!/usr/bin/env bash
set -euo pipefail

python -m muon_superposition.plot_tms --runs "${1:-runs/tms}" --out "${2:-runs/tms/summary.png}"

