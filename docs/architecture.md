# SynthForge Architecture

SynthForge is structured as a modular, layered synthetic tabular data framework with strict train/validation/test separation:

1. **Dataset & Schema Layer (`synthforge.dataset`)**
   - Safe loading/export (`CSV`, `JSON`, `JSONL`, optional `Parquet`/`Excel`, `DataFrame`, `ndarray`) with file/row/column safety bounds and no silent overwrites.
   - Automatic schema inference (`Continuous`, `Discrete`, `Integer`, `Categorical`, `Boolean`, `Datetime`, `Identifier`) and descriptive profiling.
   - Leak-free splitting (`random`, `stratified`, `group`, `chronological`) with entity/index overlap checks.

2. **Reversible Transformation Layer (`synthforge.transforms`)**
   - `DataTransformer` fits strictly on training splits and maps mixed-type columns to a float32 model space (`standard`, `minmax`, `quantile`, `onehot`, `ordinal`, missing indicators, cyclic + normalized datetime features) with exact schema-preserving `inverse_transform`.
   - Identifier columns are isolated from learned distributions and synthesized via dedicated `sequential`, `uuid`, or `hash` generators.

3. **Generative Model Layer (`synthforge.generators`)**
   - Statistical baselines (`IndependentMarginalGenerator`, `EmpiricalGenerator`, `GaussianGenerator`, `CategoricalFrequencyGenerator`, `BootstrapGenerator`).
   - `GaussianCopulaGenerator`: empirical CDF PIT, Gaussian latent mapping, shrinkage + PSD correlation projection, Cholesky sampling, inverse marginal interpolation.
   - `VAEGenerator`: PyTorch MLP encoder/decoder with reparameterization trick, mixed-type loss heads, configurable $\beta$-KL weighting, AdamW + cosine annealing, CPU/CUDA + AMP, checkpointing, and native CVAE conditioning.
   - `GANGenerator`: PyTorch Generator/Critic supporting WGAN-GP (gradient penalty + configurable critic ratio) and BCE, native CGAN conditioning, training diagnostics, and mode-collapse detection.

4. **Conditional, Constraint & Safe Serialization Layer (`synthforge.constraints`, `synthforge.serialization`)**
   - Native neural conditioning vs explicit rejection-sampling fallback with impossible-condition guards.
   - Rule-based `ConstraintValidator` with rejection sampling, deterministic repair, and distribution shift impact reporting.
   - Safe persistence using `config.json`, `weights.safetensors`, `.npz` (`allow_pickle=False`), and SHA-256 verification.

5. **Evaluation & Reporting Layer (`synthforge.evaluation`)**
   - `QualityEvaluator` (univariate KS, Wasserstein, JSD, TVD; multivariate Pearson/Spearman MAE, CMD, MI diff, RBF MMD).
   - `RealVsSyntheticEvaluator` (Logistic Regression, Random Forest, Gradient Boosting discriminators).
   - `UtilityEvaluator` (`TRTR`, `TSTR`, `TRTS`, `Augmented`) and `ClassImbalanceExperiment`.
   - `MemorizationAnalyzer` & `PrivacyRiskEvaluator` (exact matches, Gower-normalized DCR, NNDR, train-vs-holdout proximity, MIA distance indicator, rare-category analysis).
