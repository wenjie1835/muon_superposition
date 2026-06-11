# Server Runbook

## Install

```bash
git clone https://github.com/wenjie1835/muon_superposition.git
cd muon_superposition
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

For CUDA servers, install the PyTorch build matching the machine before `pip install -e .` if needed.

## Smoke Test

```bash
python -m compileall src
python -m muon_superposition.run_tms --config configs/tms/muon.yaml
```

For a faster first check, reduce `train.steps` and `train.eval_every` in a copied config.

## LR Sweeps First

Do these before the full grid:

```bash
python -m muon_superposition.sweep --sweep configs/tms/sweep_muon_lr.yaml
python -m muon_superposition.sweep --sweep configs/tms/sweep_adamw_lr.yaml
```

Pick stable, competitive LRs before interpreting the core mechanism sweep.

## Core Sweep

```bash
python -m muon_superposition.sweep --sweep configs/tms/sweep_core.yaml
```

This sweep is intentionally large. On a shared server, copy the YAML and reduce the grid before a first pass.

## Plot

```bash
python -m muon_superposition.plot_tms --runs runs/tms --out runs/tms/summary.png
python -m muon_superposition.analyze_tms --runs runs/tms --out runs/tms/thresholds.csv
```

## Minimal Evidence Package

For each optimizer and seed, save:

- final `summary.json`
- full `metrics.csv`
- plot of loss, represented fraction, update effective rank, coherence
- table of time-to-threshold metrics
