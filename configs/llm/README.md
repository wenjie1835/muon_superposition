# LLM Config Notes

This directory is reserved for later Transformer and LLM-scale configs.

Do not start here. First use the TMS sweeps to identify:

- regimes where Muon has higher update spectral entropy
- regimes where represented sparse features emerge earlier
- weight decay values that move the toy model between weak and strong superposition

Then port the same telemetry to the LLM training stack:

- per-matrix update SVD entropy
- per-matrix weight SVD entropy
- activation effective rank
- SAE feature emergence
- causal ablation contribution

