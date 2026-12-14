# SynthForge Benchmark Report

## Hardware Environment
- CPU logical/physical: 20 / 14
- RAM Total / Available (MB): 16088.05 / 6261.83
- GPU: NVIDIA GeForce RTX 3060 Laptop GPU (VRAM: 6143.5 MB)

## Real Datasets Results (Wine, Breast Cancer, Diabetes)

| Dataset | Model | Train (s) | 1k Rows/s | KS | Corr MAE | Composite | TRTR | TSTR | DCR p05 | Exact Match |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| wine_classification | independent_cpu | 0.003 | 124705.4 | 0.1491 | 0.3332 | 0.7983 | 0.9889 | 0.3092 | 0.0960 | 0 |
| wine_classification | copula_cpu | 0.007 | 102297.6 | 0.1520 | 0.1410 | 0.8647 | 0.9889 | 0.8455 | 0.0666 | 0 |
| wine_classification | vae_cpu | 0.511 | 24273.8 | 0.3334 | 0.3576 | 0.6237 | 0.9889 | 0.6063 | 0.0578 | 0 |
| wine_classification | gan_cpu | 0.839 | 29533.7 | 0.4039 | 0.3708 | 0.5891 | 0.9889 | 0.3616 | 0.0788 | 0 |
| wine_classification | vae_cuda | 0.804 | 41578.7 | 0.3430 | 0.3494 | 0.6175 | 0.9889 | 0.5989 | 0.0586 | 0 |
| wine_classification | gan_cuda | 0.782 | 43116.1 | 0.4052 | 0.3717 | 0.5878 | 0.9889 | 0.3509 | 0.0782 | 0 |
| breast_cancer_classification | independent_cpu | 0.014 | 79674.9 | 0.0903 | 0.4055 | 0.8369 | 0.9542 | 0.4398 | 0.0751 | 0 |
| breast_cancer_classification | copula_cpu | 0.020 | 66994.9 | 0.0933 | 0.0898 | 0.9292 | 0.9542 | 0.9123 | 0.0321 | 0 |
| breast_cancer_classification | vae_cpu | 1.417 | 13724.6 | 0.2840 | 0.3336 | 0.7511 | 0.9542 | 0.9267 | 0.0223 | 0 |
| breast_cancer_classification | gan_cpu | 1.165 | 21317.5 | 0.3426 | 0.4420 | 0.6881 | 0.9542 | 0.1649 | 0.0540 | 0 |
| breast_cancer_classification | vae_cuda | 1.248 | 35032.0 | 0.3108 | 0.3869 | 0.7247 | 0.9542 | 0.8852 | 0.0216 | 0 |
| breast_cancer_classification | gan_cuda | 0.859 | 19109.0 | 0.3426 | 0.4417 | 0.6895 | 0.9542 | 0.2053 | 0.0544 | 0 |
| diabetes_regression | independent_cpu | 0.002 | 160738.1 | 0.0991 | 0.3196 | 0.8288 | 0.4246 | -0.1110 | 0.0617 | 0 |
| diabetes_regression | copula_cpu | 0.006 | 127521.7 | 0.1017 | 0.1030 | 0.9025 | 0.4246 | 0.4574 | 0.0468 | 0 |
| diabetes_regression | vae_cpu | 1.003 | 23037.1 | 0.2921 | 0.4847 | 0.6368 | 0.4246 | 0.4153 | 0.0619 | 0 |
| diabetes_regression | gan_cpu | 1.056 | 34675.5 | 0.4016 | 0.2825 | 0.6316 | 0.4246 | 0.1868 | 0.0709 | 0 |
| diabetes_regression | vae_cuda | 0.716 | 65823.7 | 0.2899 | 0.4683 | 0.6444 | 0.4246 | 0.4392 | 0.0619 | 0 |
| diabetes_regression | gan_cuda | 0.681 | 38142.2 | 0.4014 | 0.2806 | 0.6323 | 0.4246 | 0.2198 | 0.0716 | 0 |

## Controlled Mixed-Type Benchmark (Reported Separately)

| Method | Raw Violation | Repaired Violation | Composite Sim | TSTR Macro F1 | DCR p05 |
|---|---:|---:|---:|---:|---:|
| independent | 0.2050 | 0.0000 | 0.7389 | 0.5051 | 0.0026 |
| copula | 0.0030 | 0.0000 | 0.9259 | 0.7611 | 0.0011 |
| vae | 0.0000 | 0.0000 | 0.8307 | 0.8691 | 0.0005 |
| gan | 0.0120 | 0.0000 | 0.6114 | 0.8346 | 0.0079 |

## Class Imbalance Mitigation Experiment (Untouched Real Test Split)

| Strategy | Minority Recall | Macro F1 |
|---|---:|---:|
| original_imbalanced | 0.8077 | 0.8783 |
| random_oversampling | 0.9038 | 0.8632 |
| class_weighting | 0.9423 | 0.8544 |
| smote | 0.8846 | 0.8361 |
| conditional_vae | 0.9423 | 0.7726 |
| conditional_gan | 0.8654 | 0.6431 |
