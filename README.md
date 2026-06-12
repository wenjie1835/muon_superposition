# muon_superposition

Experiments for testing whether Muon's orthogonalized matrix updates accelerate sparse feature superposition by flattening update spectra and reducing directional collapse.

## Research Question

Working hypothesis:

> Muon's matrix-update orthogonalization amplifies low-singular-value / low-energy update directions, reduces update-direction collapse, and therefore accelerates the recruitment of sparse features into superposition. This may be one mechanism behind Muon's efficiency relative to AdamW.

The repository starts with controlled toy models of superposition, then scales the same diagnostics to small Transformer runs and eventually LLM-scale training traces.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Run A Single Toy Model

```bash
python -m muon_superposition.run_tms --config configs/tms/muon.yaml
python -m muon_superposition.run_tms --config configs/tms/adamw.yaml
```

Each run writes:

- `metrics.csv`: loss, represented feature fraction, coherence, weight/update SVD diagnostics
- `summary.json`: final metrics
- `checkpoint.pt`: model state and config

## Run Sweeps

```bash
python -m muon_superposition.sweep --sweep configs/tms/sweep_muon_lr.yaml
python -m muon_superposition.sweep --sweep configs/tms/sweep_adamw_lr.yaml
python -m muon_superposition.sweep --sweep configs/tms/sweep_core.yaml
```

Plot the aggregate diagnostics:

```bash
python -m muon_superposition.plot_tms --runs runs/tms --out runs/tms/summary.png
```

Compute time-to-threshold tables:

```bash
python -m muon_superposition.analyze_tms --runs runs/tms --out runs/tms/thresholds.csv
```

## Key Metrics

- `update_effective_rank`, `update_svd_entropy`: whether Muon actually produces less collapsed update matrices.
- `represented_fraction`: how quickly sparse ground-truth features become represented.
- `coherence_mean_abs`: how much learned feature directions interfere.
- `ablation_delta_mean`: causal contribution of learned feature directions to reconstruction.
- `loss`: reconstruction objective.

The central signature to look for is:

```text
Muon update spectral entropy > AdamW
Muon represented_fraction rises earlier
Muon advantage grows at high feature pressure n_features / hidden_dim
AdamW_spectral closes part of the gap
ExactPolarMuon resembles or improves on Muon
```

## Documentation

- [Experiment plan](docs/experiment_plan.md)
- [SNR-controlled experiment plan](docs/snr_experiment_plan.md)
- [Metrics guide](docs/metrics.md)
- [Server runbook](docs/server_runbook.md)
- [LLM scaling plan](docs/llm_scaling_plan.md)
