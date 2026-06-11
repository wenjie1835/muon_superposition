#!/usr/bin/env bash
set -euo pipefail

python -m muon_superposition.sweep --sweep "${1:-configs/tms/sweep_core.yaml}"

