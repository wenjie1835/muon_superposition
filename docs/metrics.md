# Metrics Guide

## Update Spectrum

`update_svd_entropy` and `update_effective_rank` summarize how many singular directions are active in the most recent update to the toy model's `W` matrix.

The Muon hypothesis predicts higher values than AdamW.

## Weight Spectrum

`weight_svd_entropy` and `weight_effective_rank` summarize the learned representation matrix. A flatter weight spectrum can indicate more distributed use of hidden dimensions.

Use this metric carefully: a flatter weight spectrum is not automatically better.

## Represented Feature Fraction

`represented_fraction` is the fraction of feature columns with squared norm above `represented_threshold`.

This is a direct toy-model proxy for whether sparse ground-truth features have entered the learned representation.

## Coherence

`coherence_mean_abs` is the mean absolute off-diagonal cosine similarity between normalized learned feature directions.

Higher coherence means more interference. In high feature-pressure regimes, some interference is expected if many features are represented in few hidden dimensions.

## Ablation Contribution

`ablation_delta_mean` measures how much reconstruction loss increases after zeroing learned feature directions.

This is the metric that distinguishes "more polysemantic/interfering" from "actually useful for reconstruction." A feature direction should not be counted as useful only because it participates in a dense representation.

## Time-To-Threshold

For each run, compute:

- first step where `represented_fraction` exceeds a target
- first step where loss reaches a target
- first step where update effective rank exceeds a target

Then compare optimizers across seeds. This is often more interpretable than final-step metrics.

## Data Effective Dimension

SNR-controlled runs add:

- `data_covariate_snr`: paper-style signal-to-noise scale `r`
- `data_effective_dim_paper`: `max(signal_dim, n_features / r^2)`
- `data_participation_dim`: covariance participation-ratio proxy
- `data_isotropy_score`: `data_participation_dim / n_features`

Interpretation: larger paper-SNR means more anisotropic, lower-effective-dimensional data. Larger `data_isotropy_score` means the covariance spectrum is flatter.
