#!/usr/bin/env bash
set -euo pipefail

python -m muon_superposition.run_tms --config "${1:-configs/tms/muon.yaml}"

