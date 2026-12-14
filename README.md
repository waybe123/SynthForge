<p align="center">
  <img src="assets/synthforge_logo.svg" alt="SynthForge Logo" width="640"/>
</p>

<p align="center">
  <strong>Probabilistic &amp; Neural Synthetic Tabular Data Framework</strong><br/>
  Gaussian Copula • Tabular VAE / CVAE • WGAN-GP / CGAN • Constraints • Quality, Utility &amp; Privacy Risk Evaluation
</p>

---

## Overview

**SynthForge** (`import synthforge`) is an independent, local-first Python framework and CLI for training generative tabular models, enforcing domain constraints, evaluating statistical fidelity and downstream machine learning utility (`TRTR`, `TSTR`, `TRTS`, `Augmented`), and diagnosing memorization / empirical privacy risks.

Core generative algorithms—including empirical Probability Integral Transform (PIT) **Gaussian Copula** with positive-definite projection, **mixed-type Tabular VAE**, **WGAN-GP / BCE Tabular GAN**, **statistical baselines**, **Gower-normalized memorization risk metrics**, and **deterministic constraint repair**—are implemented directly with NumPy, SciPy, Scikit-learn, and PyTorch without wrapping external synthetic-data suites.

---

## Architecture

```mermaid
flowchart LR
    A["Raw Tabular Data<br/>(CSV / JSON / JSONL / Parquet / DataFrame)"] --> B["Dataset & Schema Engine<br/>Type Inference • ID Isolation • Profiling"]
    B --> C["Leak-Free Splitter<br/>Random • Stratified • Group • Chronological"]
    C -->|Train Split Only| D["Reversible DataTransformer<br/>Standard / MinMax / Quantile • One-Hot • Missing • Datetime"]
    D --> E["Generative Models<br/>Baselines • Gaussian Copula • Tabular VAE • WGAN-GP"]
    E --> F["Conditional & Constraint Engine<br/>Native CVAE/CGAN • Rejection Sampling • Deterministic Repair"]
    F --> G["Safe Serialization<br/>Safetensors • NPZ • JSON • SHA-256"]
    F --> H["Evaluation & Static Reports<br/>Quality • Real-vs-Syn • TRTR/TSTR • DCR/NNDR/MIA • PNG/MD"]
    C -->|Held-out Val / Test| H
```

---

## Installation

> **Package Name Note:** A separate third-party package named `synthforge` (`0.1.0`) already exists on PyPI. SynthForge is distributed directly from GitHub (`waybe123/SynthForge`) and is **not** published to PyPI.

### Install from GitHub

```bash
# Core framework (CPU: Gaussian Copula, Baselines, Quality, Utility, Privacy, CLI)
pip install "git+https://github.com/waybe123/SynthForge.git"

# With PyTorch neural generators (VAE / CVAE / GAN / CGAN)
pip install "synthforge[neural] @ git+https://github.com/waybe123/SynthForge.git"

# All optional extras (PyTorch + Parquet + Excel)
pip install "synthforge[all] @ git+https://github.com/waybe123/SynthForge.git"
```

### Local Development Setup (Tested on Python 3.12.16, Windows 11 x64)

```bash
git clone https://github.com/waybe123/SynthForge.git
cd SynthForge
python -m venv .venv
.venv\Scripts\activate  # or source .venv/bin/activate on Linux/macOS
pip install -e ".[all,dev]"
```

Tested runtime environment:
- **OS:** Windows 11 x64 (`Python 3.12.16`, targeting Python `3.10–3.12`)
- **CPU:** Intel Core i7-12700H (14 cores / 20 threads), 16 GB RAM
- **GPU:** NVIDIA GeForce RTX 3060 Laptop GPU (6 GB VRAM, PyTorch `2.8.0+cu126`)

---

## Quick Start (Python SDK)

```python
from sklearn.datasets import load_wine
from synthforge import QualityEvaluator, SyntheticDataGenerator, UtilityEvaluator, split_dataset

df = load_wine(as_frame=True).frame
splits = split_dataset(df, strategy="stratified", stratify_column="target", seed=42)

generator = SyntheticDataGenerator(
    method="copula",  # or "vae", "gan", "independent", "empirical", "gaussian", "bootstrap"
    device="auto",
    seed=42,
)
generator.fit(splits.train, target_column="target", val_data=splits.val)

synthetic_data = generator.generate(num_samples=1000, seed=42)
generator.save("saved_copula_model")

report = QualityEvaluator().compare(real_data=splits.test, synthetic_data=synthetic_data)
print(report.summary)

utility = UtilityEvaluator().evaluate(
    train_real=splits.train,
    test_real=splits.test,
    synthetic_data=synthetic_data,
    target_column="target",
)
print(utility["summary"])
```

### Conditional Sampling & Constraints

```python
from synthforge import ConditionalSampler, ConstraintValidator, SyntheticDataGenerator

rules = (
    ConstraintValidator()
    .add_non_negative("base_spend")
    .add_integer_only("visits")
    .add_min("visits", 1)
    .add_cross_column("base_spend", "<=", "total_spend")
)

gen = SyntheticDataGenerator(
    method="vae",
    constraints=rules,
    conditional_columns=["segment"],
    epochs=40,
    device="auto",
)
gen.fit(train_df)

sampler = ConditionalSampler(gen.generator, train_df)
cond_result = sampler.sample(500, conditions={"segment": "enterprise"}, seed=42)
repaired_df, shift_impact = rules.repair(cond_result.data)
```

---

## CLI Usage

```bash
synthforge --version
synthforge inspect data.csv --target label
synthforge prepare data.csv --output-dir splits/ --strategy stratified --stratify-col label
synthforge train splits/train.csv --method vae --epochs 30 --output models/vae_model
synthforge generate models/vae_model --samples 10000 --output synthetic.csv
synthforge conditional models/vae_model --samples 500 --where label=1 --output class1.csv
synthforge validate synthetic.csv --rules rules.json --repair-output synthetic_clean.csv
synthforge evaluate splits/test.csv synthetic.csv --output eval_report.json
synthforge utility splits/train.csv splits/test.csv synthetic.csv --target label
synthforge privacy splits/train.csv synthetic.csv --holdout splits/test.csv
synthforge compare splits/test.csv syn_copula.csv syn_vae.csv syn_gan.csv
synthforge benchmark --dataset wine --samples 1000 --output-dir benchmark_out/
```

---

## Generative Models Implemented

| Method | Mechanism | Conditioning | Device | Notes |
|---|---|---|---|---|
| `independent` / `empirical` / `gaussian` / `categorical_frequency` | Column-wise marginal sampling | Rejection fallback | CPU | Fast statistical baselines; ignore feature correlations |
| `bootstrap` | Row resampling with replacement | Rejection fallback | CPU | Reproduces real training records; **not privacy-safe** |
| `copula` (`GaussianCopulaGenerator`) | Empirical PIT $\rightarrow$ Gaussian latent $\rightarrow$ PSD correlation $\rightarrow$ Cholesky $\rightarrow$ inverse marginal | Rejection fallback | CPU | Highest statistical & correlation fidelity on tabular benchmarks |
| `vae` (`VAEGenerator`) | Mixed-type MLP encoder ($\mu, \log\sigma^2$) + reparameterization + mixed heads + $\beta$-KL | Native CVAE | CPU / CUDA | Captures nonlinear mixed-type patterns; tunable via validation split |
| `gan` (`GANGenerator`) | WGAN-GP (gradient penalty + critic ratio) or BCE + Gumbel-Softmax categorical relaxation | Native CGAN | CPU / CUDA | Includes diversity & mode-collapse diagnostics |

---

## Real Benchmark Results

All benchmarks below were executed locally with strict `70% / 15% / 15%` train/validation/test splits (`seed=42`). Generators were trained **only** on `train` (with `val` used for VAE hyperparameter selection `latent_dim=16, beta=0.1` on Wine); final quality, utility, and memorization metrics were evaluated on the held-out `test` split.

### 1. Real Datasets (Scikit-learn Wine, Breast Cancer Wisconsin, Diabetes)

| Dataset (Task) | Model | Train (s) | 1k Rows/s | Mean KS $\downarrow$ | Corr MAE $\downarrow$ | Composite Sim $\uparrow$ | Real-vs-Syn AUC | TRTR | TSTR | DCR p05 | Exact Match |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Wine (3-class) | `independent_cpu` | 0.003 | 124,705.4 | 0.1491 | 0.3332 | 0.7983 | 0.5556 | 0.9889 | 0.3092 | 0.0960 | 0 |
| Wine (3-class) | `copula_cpu` | 0.007 | 102,297.6 | 0.1520 | **0.1410** | **0.8647** | 0.6343 | 0.9889 | **0.8455** | 0.0666 | 0 |
| Wine (3-class) | `vae_cpu` | 0.511 | 24,273.8 | 0.3334 | 0.3576 | 0.6237 | 0.8194 | 0.9889 | 0.6063 | 0.0578 | 0 |
| Wine (3-class) | `vae_cuda` | 0.804 | 41,578.7 | 0.3430 | 0.3494 | 0.6175 | 0.8148 | 0.9889 | 0.5989 | 0.0586 | 0 |
| Wine (3-class) | `gan_cpu` | 0.839 | 29,533.7 | 0.4039 | 0.3708 | 0.5891 | 0.9653 | 0.9889 | 0.3616 | 0.0788 | 0 |
| Wine (3-class) | `gan_cuda` | 0.782 | 43,116.1 | 0.4052 | 0.3717 | 0.5878 | 0.9560 | 0.9889 | 0.3509 | 0.0782 | 0 |
| Breast Cancer (Binary) | `independent_cpu` | 0.014 | 79,674.9 | **0.0903** | 0.4055 | 0.8369 | 0.8570 | 0.9542 | 0.4398 | 0.0751 | 0 |
| Breast Cancer (Binary) | `copula_cpu` | 0.020 | 66,994.9 | 0.0933 | **0.0898** | **0.9292** | 0.6948 | 0.9542 | 0.9123 | 0.0321 | 0 |
| Breast Cancer (Binary) | `vae_cpu` | 1.417 | 13,724.6 | 0.2840 | 0.3336 | 0.7511 | 0.8713 | 0.9542 | **0.9267** | 0.0223 | 0 |
| Breast Cancer (Binary) | `vae_cuda` | 1.248 | 35,032.0 | 0.3108 | 0.3869 | 0.7247 | 0.8661 | 0.9542 | 0.8852 | 0.0216 | 0 |
| Breast Cancer (Binary) | `gan_cpu` | 1.165 | 21,317.5 | 0.3426 | 0.4420 | 0.6881 | 0.9887 | 0.9542 | 0.1649 | 0.0540 | 0 |
| Breast Cancer (Binary) | `gan_cuda` | 0.859 | 19,109.0 | 0.3426 | 0.4417 | 0.6895 | 0.9882 | 0.9542 | 0.2053 | 0.0544 | 0 |
| Diabetes (Regression) | `independent_cpu` | 0.002 | 160,738.1 | **0.0991** | 0.3196 | 0.8288 | 0.5635 | 0.4246 | -0.1110 | 0.0617 | 0 |
| Diabetes (Regression) | `copula_cpu` | 0.006 | 127,521.7 | 0.1017 | **0.1030** | **0.9025** | 0.2913 | 0.4246 | **0.4574** | 0.0468 | 0 |
| Diabetes (Regression) | `vae_cpu` | 1.003 | 23,037.1 | 0.2921 | 0.4847 | 0.6368 | 0.7310 | 0.4246 | 0.4153 | 0.0619 | 0 |
| Diabetes (Regression) | `vae_cuda` | 0.716 | 65,823.7 | 0.2899 | 0.4683 | 0.6444 | 0.7175 | 0.4246 | 0.4392 | 0.0619 | 0 |
| Diabetes (Regression) | `gan_cpu` | 1.056 | 34,675.5 | 0.4016 | 0.2825 | 0.6316 | 0.8329 | 0.4246 | 0.1868 | 0.0709 | 0 |
| Diabetes (Regression) | `gan_cuda` | 0.681 | 38,142.2 | 0.4014 | 0.2806 | 0.6323 | 0.8313 | 0.4246 | 0.2198 | 0.0716 | 0 |

Multi-seed stability on Wine (seeds `42, 101, 202`): `copula` achieved Composite Similarity **0.8654 ± 0.0028**; `vae_cpu` achieved **0.6180 ± 0.0032**.

### 2. Generation Scaling (Wine, up to 100,000 Rows)

| Model | 1,000 rows (s / rows/s) | 10,000 rows (s / rows/s) | 100,000 rows (s / rows/s) | P50 / P95 Batch Latency @ 1k (ms) | Peak RAM / VRAM (MB) |
|---|---|---|---|---|---|
| `copula_cpu` | 0.0098s (102,297.6/s) | 0.0174s (576,172.9/s) | 0.1294s (**772,891.9/s**) | 0.956 / 1.095 | 768.9 / 0.0 |
| `vae_cuda` | 0.0241s (41,578.7/s) | 0.0252s (396,672.7/s) | 0.1628s (614,066.9/s) | 2.351 / 3.720 | 1,341.5 / 17.8 |
| `gan_cuda` | 0.0232s (43,116.1/s) | 0.0320s (312,932.2/s) | 0.1681s (594,825.6/s) | 2.162 / 3.055 | 1,487.3 / 18.1 |

### 3. Controlled Mixed-Type & Class Imbalance Benchmarks (Reported Separately)

On a separate 1,200-row mixed-type benchmark (categorical rare segment 4%, boolean, integer, 5% missingness, `base_spend <= total_spend` cross-column constraint):

| Method | Raw Violation Rate | Repaired Violation Rate | Composite Sim | TSTR Macro F1 | DCR p05 |
|---|---:|---:|---:|---:|---:|
| `independent` | 0.2050 | 0.0000 | 0.7389 | 0.5051 | 0.0026 |
| `copula` | 0.0030 | 0.0000 | **0.9259** | 0.7611 | 0.0011 |
| `vae` | **0.0000** | 0.0000 | 0.8307 | **0.8691** | 0.0005 |
| `gan` | 0.0120 | 0.0000 | 0.6114 | 0.8346 | 0.0079 |

Class Imbalance Mitigation (evaluated strictly on the untouched real test split):

| Strategy | Mean Minority Recall | Mean Macro F1 |
|---|---:|---:|
| `original_imbalanced` | 0.8077 | **0.8783** |
| `random_oversampling` | 0.9038 | 0.8632 |
| `class_weighting` | **0.9423** | 0.8544 |
| `smote` | 0.8846 | 0.8361 |
| `conditional_vae` | **0.9423** | 0.7726 |
| `conditional_gan` | 0.8654 | 0.6431 |

### Visual Comparison Reports

<p align="center">
  <img src="benchmarks/reports/wine_model_comparison.png" alt="Wine Model Comparison" width="48%"/>
  <img src="benchmarks/reports/wine_correlation_heatmaps_copula.png" alt="Wine Correlation Heatmaps" width="48%"/>
</p>
<p align="center">
  <img src="benchmarks/reports/wine_numeric_distributions_copula.png" alt="Wine Numeric Distributions" width="48%"/>
  <img src="benchmarks/reports/training_loss_curves.png" alt="Training Loss Curves" width="48%"/>
</p>

Full artifacts are available in [benchmarks/reports/BENCHMARK_REPORT.md](benchmarks/reports/BENCHMARK_REPORT.md) and [benchmarks/reports/benchmark_results.json](benchmarks/reports/benchmark_results.json).

---

## Known Limitations & Privacy Disclaimer

- **No Formal Differential Privacy:** SynthForge v1.0.0 provides empirical memorization and MIA distance risk indicators (`exact_train_matches`, `dcr_p05`, `nndr_mean`, `mia_auc`, rare-category reproduction), **not** $(\varepsilon, \delta)$-differential privacy. Synthetic datasets generated by SynthForge must **not** be claimed as formally anonymized or compliant with legal de-identification standards on the basis of these indicators alone.
- **Discriminator AUC Caveat:** A real-vs-synthetic classifier ROC-AUC near `0.50` does not guarantee privacy (memorized rows also yield `~0.50`).
- **Small-Sample Neural Models:** On tiny tabular datasets ($N < 200$ training rows), global `GaussianCopulaGenerator` substantially outperforms un-tuned GANs and small-batch VAEs in statistical fidelity.
- **Model Artifact Leakage:** Saved model weights and Copula marginals encode training data statistics; treat serialized model directories accordingly.

---

## License

MIT License — see [LICENSE](LICENSE).
