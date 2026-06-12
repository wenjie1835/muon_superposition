# Experiment Plan

## Core Claim

The proposed mechanism is not merely "Muon has a better loss curve." It is a causal chain:

```text
orthogonalized matrix update
-> flatter update singular spectrum
-> less directional collapse
-> faster sparse feature recruitment
-> earlier or stronger superposition geometry
-> better reconstruction / training efficiency
```

The toy-model experiments are designed to test each arrow separately.

## Hypotheses

### H1: Muon Flattens Matrix Updates

Prediction: compared with AdamW at matched task and matched weight decay, Muon has higher update SVD entropy, higher update effective rank, and lower update condition number.

Strong support: this holds across seeds and especially in high feature-pressure regimes.

Failure mode: Muon is faster without flatter updates. Then the mechanism is probably not spectral balancing.

### H2: Flatter Updates Recruit Sparse Features Earlier

Prediction: represented feature fraction rises earlier under Muon than AdamW, especially when `n_features / hidden_dim` is large and features are sparse.

Strong support: the time-to-threshold for `represented_fraction >= 0.5` is lower for Muon, and the effect correlates with update effective rank.

Failure mode: loss improves but represented fraction does not. Then Muon may be improving optimization of already-represented features rather than feature recruitment.

### H3: The Effect Is Causal, Not Just Correlational

Prediction: `AdamW_spectral` should close part of the gap to Muon, and `ExactPolarMuon` should resemble or exceed approximate Muon.

Strong support: optimizer variants with orthogonalized updates cluster together on feature recruitment and update entropy.

Failure mode: AdamW_spectral does not move toward Muon. Then Muon's advantage may come from momentum structure, learning-rate scaling, or norm control.

### H4: Weight Decay Modulates Superposition Strength

Prediction: lower weight decay should allow stronger superposition, more represented features, and higher interference; higher weight decay should suppress weak/low-importance feature representation.

Strong support: Muon advantage is largest where the model is under feature pressure but not so regularized that feature recruitment is suppressed.

Failure mode: the weight decay sweep is flat. Then this toy setup may not be in a realistic superposition regime.

### H5: Polysemanticity Is Not Identical To Contribution

Prediction: feature interference or polysemanticity-like measures should be interpreted together with causal ablation contribution. High interference alone is not evidence that a direction is useful.

Strong support: learned directions with high ablation contribution emerge earlier under Muon.

Failure mode: Muon increases interference but not ablation contribution. Then it may be making representations denser without improving useful reconstruction.

## Stage 1: Toy Model Of Superposition

Use `ToySuperpositionModel`, an Anthropic-style tied encoder/decoder:

```text
x_hat = ReLU(x W^T W + b)
```

where sparse ground-truth features are generated directly. This gives known features, known sparsity, and direct access to learned feature directions.

Recommended experiments:

- optimizer comparison: AdamW, Muon, ExactPolarMuon, AdamW_spectral
- feature pressure: `n_features / hidden_dim` from low to high
- sparsity: `feature_probability` in `{0.01, 0.03, 0.1}`
- weight decay: `{0.0, 0.001, 0.01, 0.05}`
- five seeds for the core grid

Primary plots:

- loss vs step
- represented feature fraction vs step
- update effective rank vs step
- coherence vs step
- ablation contribution vs step

Decision criterion to move on:

Muon should show both higher update entropy and earlier feature recruitment in at least one robust regime. If only loss improves, add more ablations before scaling.

## Stage 1b: SNR-Controlled Spiked Covariates

Use [SNR-controlled experiment plan](snr_experiment_plan.md) after the baseline TMS runs. This introduces a paper-inspired spiked covariate generator with a signal subspace, a nuisance/noise subspace, and an explicit `covariate_snr` control.

The key test is whether Muon's relative efficiency is a threshold function of effective dimension:

```text
paper-SNR r high -> lower effective dimension -> useful gradients concentrated in top directions
paper-SNR r low -> higher effective dimension -> useful gradients spread across many directions
```

If Muon helps because it flattens update spectra, the cleaner prediction is that Muon should help more in the high-effective-dimension regime, while AdamW should be competitive or better when the useful signal is concentrated in a few leading singular directions.

## Stage 2: Synthetic Transformer

Construct or reuse a small Transformer task with planted sparse latent features. Examples:

- token classification where rare latent features determine labels
- sparse key-value retrieval
- modular arithmetic with rare feature combinations
- synthetic language data where hidden factors control next-token distribution

Add hooks for:

- per-layer update SVD entropy
- per-layer weight SVD entropy
- activation covariance effective rank
- probe recovery of planted features
- causal feature ablation on logits or loss

The main comparison should be equal-step and equal-loss checkpoints. Equal-loss comparison matters because Muon may simply arrive earlier; the mechanistic question is whether it reaches a different representation geometry.

## Stage 3: Small Language Model

Train a nanoGPT-style model on TinyStories, OpenWebText subsets, or a domain-specific corpus.

Measurements:

- update SVD entropy for attention and MLP matrices
- weight SVD entropy over training
- sparse autoencoder feature emergence time
- SAE explained variance and dead-feature rate
- feature ablation loss deltas
- token/category-level gains for rare patterns

Recommended protocol:

- tune AdamW and Muon separately for stable training
- checkpoint every fixed token count
- create matched checkpoints by validation loss
- train SAEs on matched activation samples
- compare feature emergence time and causal ablation contribution

## Stage 4: LLM-Scale Trace Study

At larger scale, avoid trying to prove everything from end loss. Instead collect lightweight telemetry:

- per-matrix update spectrum snapshots
- layerwise effective-rank curves
- validation loss and rare-feature benchmark slices
- periodic SAE snapshots on selected layers
- equal-loss checkpoint comparisons

The best large-scale evidence would be a mediation analysis:

```text
optimizer -> update spectral entropy -> feature emergence / SAE contribution -> loss
```

If update spectral entropy explains a meaningful fraction of Muon's efficiency advantage after controlling for learning rate, norm, and weight decay, the hypothesis becomes much stronger.

## Main Confounds

- Learning-rate tuning: Muon and AdamW need separate LR sweeps.
- Update norm: compare update entropy alongside update Frobenius norm.
- Weight decay: sweep it explicitly; do not use a single value.
- Wall-clock: Muon may cost more per step depending on implementation.
- Equal-step bias: compare equal-loss checkpoints too.
- Polysemanticity proxy risk: use causal ablations, not only interference.
