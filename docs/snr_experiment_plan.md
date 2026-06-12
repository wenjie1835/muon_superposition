# SNR-Controlled Superposition Experiments

## Paper Motivation

Ghorbani, Mei, Misiakiewicz, and Montanari study when neural networks outperform kernel methods through a spiked covariates model. The covariate has a low-dimensional signal subspace and a high-dimensional noise subspace:

```text
x = U z0 + U_perp z1
```

The paper's covariate SNR is the relative radius / standard-deviation scale of the signal coordinates. In their notation, larger `r` means stronger anisotropy and lower effective dimension:

```text
d_eff = max(d0, d / r^2)
```

So there are two equivalent axes to keep separate:

- larger paper-SNR `r`: more variance concentrated in the signal subspace, lower effective dimension, less isotropic
- lower paper-SNR `r`: closer to isotropic, higher effective dimension

This matters for our Muon hypothesis. If Muon's advantage comes from flattening matrix updates and activating low-energy directions, then the most natural prediction is:

```text
Muon should help more when effective dimension is high / data are closer to isotropic.
AdamW should help more when effective dimension is low / information is concentrated in top singular directions.
```

If one instead defines "SNR" as an isotropy or effective-dimension score, the threshold direction flips. The experiments therefore log both `data_covariate_snr` and `data_effective_dim_paper`.

## New Toy Generator

Use `tms.generator: spiked_sparse`.

The first `signal_dim` features are the signal subspace. The remaining coordinates are nuisance / noise coordinates. The generator scales signal coordinates by `covariate_snr`:

```yaml
tms:
  generator: spiked_sparse
  n_features: 128
  hidden_dim: 16
  signal_dim: 16
  covariate_snr: 1.0
  feature_probability: 0.03
  noise_feature_probability: 0.03
  importance: spiked
  noise_importance: 0.0
```

`importance: spiked` means reconstruction loss is primarily on the signal coordinates. `noise_importance` controls whether the model also has to reconstruct nuisance coordinates:

- `noise_importance: 0.0`: label / target depends only on the low-dimensional signal subspace
- `noise_importance: 0.05`: weak pressure to reconstruct nuisance features too

## Metrics Added

Each `metrics.csv` row now includes:

- `data_covariate_snr`: the paper-style SNR `r`
- `data_signal_dim`: signal subspace dimension `d0`
- `data_effective_dim_paper`: `max(d0, d / r^2)`
- `data_participation_dim`: empirical covariance participation-ratio proxy
- `data_isotropy_score`: `data_participation_dim / n_features`

Use `data_effective_dim_paper` or `data_isotropy_score` for threshold plots.

## Core Prediction

Primary phase diagram:

```text
x-axis: log data_covariate_snr or data_effective_dim_paper
y-axis: Muon efficiency advantage over AdamW
```

Efficiency can be measured as:

- final loss ratio: `loss_muon / loss_adamw`
- steps to matched loss
- area under loss curve
- useful feature fraction based on ablation contribution
- update effective rank mediation

Expected signatures:

- At low paper-SNR / high effective dimension, Muon's spectral flattening should be more useful.
- At high paper-SNR / low effective dimension, AdamW may be better because useful gradients are already concentrated in leading singular directions.
- `AdamW_spectral` should move toward Muon if update-spectrum flattening is the mediator.
- `ExactPolarMuon` should track Muon if Newton-Schulz is only approximating the polar update.

## Run Order

First tune learning rates across SNR:

```bash
python -m muon_superposition.sweep --sweep configs/tms/sweep_spiked_snr_lr.yaml
```

Then run the core SNR phase diagram:

```bash
python -m muon_superposition.sweep --sweep configs/tms/sweep_spiked_snr_core.yaml
```

Aggregate:

```bash
python -m muon_superposition.plot_tms --runs runs/tms/spiked_snr_core --out runs/tms/spiked_snr_core/summary.png
python -m muon_superposition.analyze_tms --runs runs/tms/spiked_snr_core --out runs/tms/spiked_snr_core/thresholds.csv
python -m muon_superposition.analyze_snr --runs runs/tms/spiked_snr_core --out runs/tms/spiked_snr_core/pairwise.csv
```

## LLM Translation

In real LLMs, do not assume "Gaussian" means "isotropic." Token activations and gradients can be approximately Gaussian while still having highly anisotropic covariance. Measure:

- activation covariance participation ratio
- gradient/update covariance participation ratio
- per-matrix update effective rank
- layerwise SNR-like spike ratio: top-k covariance mass / tail mass

Then test whether Muon's advantage is predicted by these measured effective-dimension quantities.
