# Privacy Scope and Known Limitations

## Empirical Privacy Risk vs Formal Privacy Guarantees
- SynthForge's `MemorizationAnalyzer` and `PrivacyRiskEvaluator` compute **empirical risk indicators**: exact training record match counts, Distance to Closest Record (DCR), Nearest-Neighbor Distance Ratio (NNDR), train-vs-holdout proximity ratios, an aggregate distance-based Membership Inference Attack (MIA) indicator, and rare-category reproduction rates.
- **SynthForge v1.0.0 does NOT implement formal $(\varepsilon, \delta)$-differential privacy** (such as DP-SGD or PATE-GAN).
- Consequently:
  1. Low real-vs-synthetic classifier AUC ($\approx 0.50$) does **not** prove privacy.
  2. Zero exact matches or high DCR does **not** constitute a formal anonymity certificate or GDPR/HIPAA de-identification guarantee.
  3. Serialized model files (`config.json`, `weights.safetensors`, `arrays.npz`) retain statistical parameters learned from training data.

## Known Technical Limitations in v1.0.0
- **Global Gaussian Copula Linearity:** A single global Gaussian Copula captures monotonic rank correlations but cannot represent non-linear multi-modal or U-shaped class-conditional dependencies without conditional grouping.
- **Small-Sample Neural Training:** Tabular VAEs and GANs require sufficient training rows; on tiny datasets ($N < 200$) or multi-class problems with nonlinear boundaries, Copula or validation-tuned VAE with low $\beta$ typically outperforms adversarial training.
- **Tabular GAN Mode Stability:** Adversarial training can exhibit mode collapse or variance shrinkage on narrow distributions; always inspect `diagnose_mode_collapse()` and downstream `UtilityEvaluator` rather than relying on generator/discriminator loss curves.
- **Next-Version Roadmap (v1.1+):** DP-SGD training for `VAEGenerator`/`GANGenerator`, CTGAN/TVAE-style mode-specific Gaussian Mixture normalization for multimodal continuous columns, and native multi-table relational foreign-key synthesis.
