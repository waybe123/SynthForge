# Changelog

All notable changes to SynthForge are documented in this file.

## [1.0.0] - 2026-12-14

### Added
- Dataset loading & safe export (`CSV`, `JSON`, `JSONL`, optional `Parquet`/`Excel`, `DataFrame`, `ndarray`).
- Automatic schema inference, identifier column detection, validation, and statistical profiling.
- Leak-free splitting (`random`, `stratified`, `group`, `chronological`) with overlap checks.
- Reversible mixed-type `DataTransformer` (`standard`, `minmax`, `quantile`, `onehot`, `ordinal`, missing indicators, datetime extraction).
- Statistical baselines (`independent`, `empirical`, `gaussian`, `categorical_frequency`, `bootstrap`).
- From-scratch `GaussianCopulaGenerator` with ECDF PIT, shrinkage, PSD projection, and Cholesky sampling.
- PyTorch `VAEGenerator` (mixed-type heads, beta-VAE, AdamW, checkpointing, CPU/CUDA, CVAE conditioning).
- PyTorch `GANGenerator` (WGAN-GP & BCE, gradient penalty, CGAN conditioning, mode collapse diagnostics).
- `ConditionalSampler` (native CVAE/CGAN conditioning + rejection sampling fallback + balanced sampling).
- `ConstraintValidator` with rule validation, rejection sampling, deterministic repair, and shift impact metrics.
- `QualityEvaluator`, `RealVsSyntheticEvaluator`, `UtilityEvaluator` (TRTR/TSTR/TRTS/Augmented), `ClassImbalanceExperiment`, `MemorizationAnalyzer`, `PrivacyRiskEvaluator`, and `ReportGenerator`.
- Safe serialization via `safetensors`, `.npz` (`allow_pickle=False`), `config.json`, and SHA-256 verification.
- `synthforge` CLI (`inspect`, `prepare`, `train`, `generate`, `conditional`, `validate`, `evaluate`, `utility`, `privacy`, `compare`, `benchmark`, `--version`).
