# LLM Scaling Plan

## Goal

Scale the toy-model result only after the causal story is visible in controlled settings. The LLM stage should test whether the same mediating variable appears in real Transformer training:

```text
Muon -> higher matrix-update spectral entropy -> earlier useful sparse-feature emergence
```

## Stage A: Tiny Transformer With Planted Features

Build a small causal Transformer where hidden sparse factors are known. This should come before natural-language data because it allows ground-truth feature recovery.

Measurements:

- per-matrix update SVD entropy
- planted-feature probe accuracy
- causal ablation delta on known feature directions
- layerwise activation effective rank

Decision to proceed:

Muon should improve feature recovery or time-to-feature at matched loss, not only matched step.

## Stage B: nanoGPT-Scale Natural Language

Train AdamW and Muon versions of the same small model.

Recommended data:

- TinyStories for fast iteration
- OpenWebText subset for broader feature diversity
- a domain corpus if the final target is scientific text

Measurements:

- update spectra for `attn.c_attn`, `attn.c_proj`, `mlp.c_fc`, `mlp.c_proj`
- activation covariance spectra
- SAE explained variance
- SAE L0 and dead-feature rate
- feature emergence time
- ablation loss deltas for top SAE features

Protocol:

- tune AdamW and Muon separately
- save dense checkpoints at fixed token intervals
- create matched checkpoints by validation loss
- fit SAEs on identical activation samples
- compare feature emergence at both equal tokens and equal validation loss

## Stage C: Larger LLM Training Trace

At larger scale, full SAE training at every checkpoint is expensive. Use sparse telemetry:

- update spectrum snapshots every N steps
- selected-layer activation snapshots
- periodic SAE training on a small layer subset
- rare-token or rare-pattern eval slices

The strongest claim would come from mediation:

```text
optimizer choice predicts update spectral entropy
update spectral entropy predicts feature emergence
feature emergence predicts loss or rare-feature eval performance
```

## What Would Refute The Mechanism?

- Muon is faster but does not increase update effective rank.
- Muon increases update effective rank but not feature emergence.
- AdamW_spectral does not move toward Muon in toy or synthetic settings.
- Effects vanish at equal-loss checkpoints.
- Feature interference increases but causal ablation contribution does not.

