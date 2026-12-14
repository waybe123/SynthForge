"""Reproducible multi-dataset, multi-model, CPU & GPU benchmark suite for SynthForge."""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, load_diabetes, load_wine

from synthforge import (
    ClassImbalanceExperiment,
    ConstraintValidator,
    PrivacyRiskEvaluator,
    QualityEvaluator,
    RealVsSyntheticEvaluator,
    ReportGenerator,
    SyntheticDataGenerator,
    UtilityEvaluator,
    detect_hardware,
    split_dataset,
)


def _dir_size_kb(path: Path) -> float:
    total = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return round(total / 1024.0, 2)


def _measure_generation_scaling(
    gen: SyntheticDataGenerator,
    counts: tuple[int, ...] = (1000, 10_000, 100_000),
    seed: int = 42,
) -> dict[str, Any]:
    scaling: dict[str, Any] = {}
    for n in counts:
        # Measure chunk-level P50/P95 latency across 10 micro-batches for 1k/10k or chunked for 100k
        chunk_n = min(2000, max(100, n // 10))
        n_iters = max(1, n // chunk_n)
        latencies_ms: list[float] = []
        t0 = time.perf_counter()
        for i in range(n_iters):
            b0 = time.perf_counter()
            _ = gen.generator.generate(chunk_n, seed=seed + i, batch_size=chunk_n)
            latencies_ms.append((time.perf_counter() - b0) * 1000.0)
        rem = n - chunk_n * n_iters
        if rem > 0:
            b0 = time.perf_counter()
            _ = gen.generator.generate(rem, seed=seed + n_iters, batch_size=rem)
            latencies_ms.append((time.perf_counter() - b0) * 1000.0)
        total_s = max(1e-6, time.perf_counter() - t0)
        scaling[str(n)] = {
            "duration_s": round(total_s, 4),
            "rows_per_second": round(float(n / total_s), 2),
            "p50_batch_latency_ms": round(float(np.percentile(latencies_ms, 50)), 3),
            "p95_batch_latency_ms": round(float(np.percentile(latencies_ms, 95)), 3),
        }
    return scaling


def _build_controlled_mixed_dataset(seed: int = 42, n: int = 1200) -> pd.DataFrame:
    """Create a controlled mixed-type benchmark dataset separate from real datasets."""
    rng = np.random.default_rng(seed)
    segment = rng.choice(["retail", "pro", "enterprise", "platinum"], size=n, p=[0.50, 0.30, 0.16, 0.04])
    is_active = rng.choice([True, False], size=n, p=[0.78, 0.22])
    # Multimodal + correlated base_spend & total_spend
    mode_shift = np.where(segment == "enterprise", 40.0, np.where(segment == "platinum", 80.0, 0.0))
    base_spend = np.maximum(5.0, rng.normal(50.0, 12.0, size=n) + mode_shift)
    total_spend = base_spend + np.maximum(0.0, 0.35 * base_spend + rng.normal(5.0, 3.0, size=n))
    visits = np.maximum(1, np.rint(0.15 * base_spend + rng.poisson(3, size=n))).astype(int)
    # Imbalanced binary target (~14% positive)
    score = 0.04 * base_spend + 0.3 * visits + np.where(segment == "platinum", 2.0, 0.0) + rng.normal(0, 1, size=n)
    churn_risk = (score > np.percentile(score, 86)).astype(int)

    df = pd.DataFrame(
        {
            "segment": segment,
            "is_active": is_active,
            "base_spend": np.round(base_spend, 2),
            "total_spend": np.round(total_spend, 2),
            "visits": visits,
            "churn_risk": churn_risk,
        }
    )
    # Inject 5% missingness in base_spend
    miss_idx = rng.choice(n, size=int(0.05 * n), replace=False)
    df.loc[miss_idx, "base_spend"] = np.nan
    return df


def run_benchmark_suite(output_dir: str | Path = "benchmarks/reports") -> dict[str, Any]:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_models_dir = out_dir / "_tmp_models"
    tmp_models_dir.mkdir(parents=True, exist_ok=True)

    hw = detect_hardware()
    print(f"Hardware detected: {hw.to_dict()}")

    # 1. Validation-based hyperparameter check for VAE on Wine dataset
    wine_df = load_wine(as_frame=True).frame
    wine_splits = split_dataset(wine_df, strategy="stratified", stratify_column="target", seed=42)
    best_vae_cfg: dict[str, Any] = {"latent_dim": 16, "beta": 0.25}
    best_val_loss = float("inf")
    val_tuning_records: list[dict[str, Any]] = []
    for ldim in [8, 16, 32]:
        for beta in [0.1, 0.25, 0.5]:
            probe = SyntheticDataGenerator(
                method="vae",
                latent_dim=ldim,
                hidden_dims=(64, 32),
                beta=beta,
                epochs=25,
                device="cpu",
                seed=42,
            )
            probe.fit(wine_splits.train, target_column="target", val_data=wine_splits.val)
            v_loss = probe.training_history[-1].get("val_loss", probe.training_history[-1]["loss"])
            val_tuning_records.append({"latent_dim": ldim, "beta": beta, "val_loss": v_loss})
            if v_loss < best_val_loss:
                best_val_loss = v_loss
                best_vae_cfg = {"latent_dim": ldim, "beta": beta}

    # 2. Real Datasets Benchmarks
    datasets = {
        "wine_classification": {
            "df": wine_df,
            "target": "target",
            "split_strategy": "stratified",
            "task_type": "classification",
        },
        "breast_cancer_classification": {
            "df": load_breast_cancer(as_frame=True).frame,
            "target": "target",
            "split_strategy": "stratified",
            "task_type": "classification",
        },
        "diabetes_regression": {
            "df": load_diabetes(as_frame=True).frame,
            "target": "target",
            "split_strategy": "random",
            "task_type": "regression",
        },
    }

    summary_rows: list[dict[str, Any]] = []
    detailed_real: dict[str, Any] = {}
    histories_for_plot: dict[str, list[dict[str, float]]] = {}
    wine_syn_by_model: dict[str, pd.DataFrame] = {}
    wine_schema = None

    for ds_name, ds_info in datasets.items():
        df = ds_info["df"]
        target = ds_info["target"]
        splits = split_dataset(
            df,
            strategy=ds_info["split_strategy"],
            stratify_column=target if ds_info["split_strategy"] == "stratified" else None,
            seed=42,
        )
        detailed_real[ds_name] = {
            "rows": len(df),
            "columns": len(df.columns),
            "train_rows": len(splits.train),
            "val_rows": len(splits.val),
            "test_rows": len(splits.test),
            "models": {},
        }

        configs = [
            ("independent", "cpu", {}),
            ("copula", "cpu", {"shrinkage": 0.02}),
            (
                "vae",
                "cpu",
                {
                    "latent_dim": best_vae_cfg["latent_dim"],
                    "hidden_dims": (64, 32),
                    "beta": best_vae_cfg["beta"],
                    "epochs": 45,
                },
            ),
            (
                "gan",
                "cpu",
                {
                    "latent_dim": 32,
                    "generator_dims": (64, 64),
                    "discriminator_dims": (64, 64),
                    "epochs": 60,
                    "critic_steps": 3,
                },
            ),
        ]
        if hw.cuda_available:
            configs.append(
                (
                    "vae",
                    "cuda",
                    {
                        "latent_dim": best_vae_cfg["latent_dim"],
                        "hidden_dims": (64, 32),
                        "beta": best_vae_cfg["beta"],
                        "epochs": 45,
                    },
                )
            )
            configs.append(
                (
                    "gan",
                    "cuda",
                    {
                        "latent_dim": 32,
                        "generator_dims": (64, 64),
                        "discriminator_dims": (64, 64),
                        "epochs": 60,
                        "critic_steps": 3,
                    },
                )
            )

        for method, dev, kw in configs:
            label = f"{method}_{dev}"
            print(f"Running {ds_name} -> {label}...")
            gen = SyntheticDataGenerator(method=method, device=dev, seed=42, **kw)
            gen.fit(splits.train, target_column=target, val_data=splits.val)
            if ds_name == "wine_classification" and wine_schema is None:
                wine_schema = gen.schema

            save_dir = tmp_models_dir / f"{ds_name}_{label}"
            gen.save(save_dir)
            model_size_kb = _dir_size_kb(save_dir)

            # Generate matching size & 1,000 samples for standard quality/utility eval
            n_eval_gen = max(1000, len(splits.train))
            syn_df = gen.generate(n_eval_gen, seed=42)
            gen_meta = dict(gen.last_generation_metadata)

            # Scaling benchmark on Wine dataset (1k, 10k, 100k)
            scaling = (
                _measure_generation_scaling(gen, counts=(1000, 10_000, 100_000), seed=42)
                if ds_name == "wine_classification"
                else _measure_generation_scaling(gen, counts=(1000, 10_000), seed=42)
            )

            q_rep = QualityEvaluator().compare(splits.test, syn_df)
            c_rep = RealVsSyntheticEvaluator(seed=42).evaluate(splits.test, syn_df)
            u_rep = UtilityEvaluator(seed=42).evaluate(
                train_real=splits.train,
                test_real=splits.test,
                synthetic_data=syn_df,
                target_column=target,
                task_type=ds_info["task_type"],
            )
            p_rep = PrivacyRiskEvaluator(seed=42).evaluate(
                train_data=splits.train,
                synthetic_data=syn_df,
                holdout_data=splits.test,
            )

            if ds_name == "wine_classification":
                wine_syn_by_model[label] = syn_df
                if gen.training_history:
                    histories_for_plot[label] = gen.training_history

            primary_key = (
                "macro_f1" if ds_info["task_type"] == "classification" else "r2"
            )
            trtr_val = u_rep["summary"][f"TRTR_mean_{primary_key}"]
            tstr_val = u_rep["summary"][f"TSTR_mean_{primary_key}"]

            model_entry = {
                "method": method,
                "device": dev,
                "train_metadata": gen.training_metadata,
                "generation_metadata": gen_meta,
                "model_size_kb": model_size_kb,
                "parameter_count": gen.generator.parameter_count(),
                "scaling": scaling,
                "quality_summary": q_rep.summary,
                "multivariate_quality": q_rep.multivariate,
                "classifier_test": {
                    "mean_accuracy": c_rep["mean_accuracy"],
                    "mean_roc_auc": c_rep["mean_roc_auc"],
                },
                "utility_summary": u_rep["summary"],
                "memorization": p_rep["memorization"],
                "mia_indicator": p_rep["membership_inference_indicator"],
            }
            detailed_real[ds_name]["models"][label] = model_entry

            summary_rows.append(
                {
                    "dataset": ds_name,
                    "model": label,
                    "method": method,
                    "device": dev,
                    "train_duration_s": gen.training_metadata.get("training_duration_s", 0.0),
                    "gen_1k_rows_per_sec": scaling["1000"]["rows_per_second"],
                    "rows_per_second": gen_meta["rows_per_second"],
                    "p50_latency_ms": scaling["1000"]["p50_batch_latency_ms"],
                    "p95_latency_ms": scaling["1000"]["p95_batch_latency_ms"],
                    "parameter_count": gen.generator.parameter_count(),
                    "model_size_kb": model_size_kb,
                    "peak_ram_mb": gen.training_metadata.get(
                        "peak_ram_mb", gen_meta.get("peak_ram_mb", 0.0)
                    ),
                    "peak_vram_mb": gen.training_metadata.get(
                        "peak_vram_mb", gen_meta.get("peak_vram_mb", 0.0)
                    ),
                    "mean_ks_statistic": q_rep.summary["mean_ks_statistic"],
                    "pearson_corr_mae": q_rep.summary["pearson_correlation_mae"],
                    "mmd_rbf": q_rep.summary["mmd_rbf"],
                    "composite_similarity_score": q_rep.summary["composite_similarity_score"],
                    "real_vs_syn_auc": c_rep["mean_roc_auc"],
                    "trtr_score": trtr_val,
                    "tstr_score": tstr_val,
                    "exact_train_matches": p_rep["memorization"]["exact_train_matches"],
                    "dcr_p05": p_rep["memorization"]["dcr_p05"],
                    "nndr_mean": p_rep["memorization"]["nndr_mean"],
                    "mia_auc": p_rep["membership_inference_indicator"].get("mia_auc", 0.5),
                }
            )
            gen.generator.unload()

    # 3. Multi-seed stability check on Wine Copula & VAE
    multi_seed: dict[str, list[float]] = {"copula": [], "vae_cpu": []}
    for s in [42, 101, 202]:
        g_c = SyntheticDataGenerator(method="copula", seed=s).fit(wine_splits.train, target_column="target")
        syn_c = g_c.generate(1000, seed=s)
        multi_seed["copula"].append(QualityEvaluator().compare(wine_splits.test, syn_c).summary["composite_similarity_score"])

        g_v = SyntheticDataGenerator(
            method="vae",
            latent_dim=best_vae_cfg["latent_dim"],
            hidden_dims=(64, 32),
            beta=best_vae_cfg["beta"],
            epochs=35,
            device="cpu",
            seed=s,
        ).fit(wine_splits.train, target_column="target")
        syn_v = g_v.generate(1000, seed=s)
        multi_seed["vae_cpu"].append(QualityEvaluator().compare(wine_splits.test, syn_v).summary["composite_similarity_score"])

    # 4. Controlled Mixed-Type Benchmark & Class Imbalance Experiment (Reported Separately!)
    mixed_df = _build_controlled_mixed_dataset(seed=42, n=1200)
    mixed_splits = split_dataset(
        mixed_df, strategy="stratified", stratify_column="churn_risk", seed=42
    )
    mixed_constraints = (
        ConstraintValidator()
        .add_non_negative("base_spend")
        .add_integer_only("visits")
        .add_min("visits", 1)
        .add_allowed_values("segment", ["retail", "pro", "enterprise", "platinum"])
        .add_cross_column("base_spend", "<=", "total_spend")
    )
    mixed_results: dict[str, Any] = {}
    mixed_syn_copula: pd.DataFrame | None = None

    for method in ["independent", "copula", "vae", "gan"]:
        kw = {"epochs": 40, "device": "cpu"} if method in {"vae", "gan"} else {}
        g_m = SyntheticDataGenerator(
            method=method, constraints=mixed_constraints, seed=42, **kw
        )
        g_m.fit(mixed_splits.train, target_column="churn_risk", val_data=mixed_splits.val)
        syn_raw = g_m.generate(1000, seed=42, constraint_strategy="none")
        raw_viol = mixed_constraints.validate(syn_raw).violation_rate
        syn_rep = g_m.generate(1000, seed=42, constraint_strategy="repair")
        rep_viol = mixed_constraints.validate(syn_rep).violation_rate

        q_m = QualityEvaluator().compare(mixed_splits.test, syn_rep)
        u_m = UtilityEvaluator(seed=42).evaluate(
            train_real=mixed_splits.train,
            test_real=mixed_splits.test,
            synthetic_data=syn_rep,
            target_column="churn_risk",
        )
        p_m = PrivacyRiskEvaluator(seed=42).evaluate(
            train_data=mixed_splits.train, synthetic_data=syn_rep, holdout_data=mixed_splits.test
        )
        if method == "copula":
            mixed_syn_copula = syn_rep

        mixed_results[method] = {
            "raw_constraint_violation_rate": raw_viol,
            "repaired_constraint_violation_rate": rep_viol,
            "quality_summary": q_m.summary,
            "utility_summary": u_m["summary"],
            "rare_category_memorization": p_m["rare_category_memorization"],
            "memorization": p_m["memorization"],
        }

    # Class Imbalance experiment on controlled dataset
    imbalance_df = mixed_df.drop(columns=["segment", "is_active"]).fillna(
        {"base_spend": mixed_df["base_spend"].median()}
    )
    imb_splits = split_dataset(
        imbalance_df, strategy="stratified", stratify_column="churn_risk", seed=42
    )
    imb_res = ClassImbalanceExperiment(seed=42, epochs=25, device="cpu").run(
        train_df=imb_splits.train, test_df=imb_splits.test, target_column="churn_risk"
    )

    # 5. Generate Visual Charts & Static Reports
    rg = ReportGenerator(out_dir)
    if "copula_cpu" in wine_syn_by_model and wine_schema is not None:
        num_cols_plot = ["alcohol", "malic_acid", "flavanoids", "color_intensity", "proline", "od280/od315_of_diluted_wines"]
        rg.plot_numeric_distributions(
            wine_splits.test,
            wine_syn_by_model["copula_cpu"],
            num_cols_plot,
            filename="wine_numeric_distributions_copula.png",
            title_prefix="Wine (Copula)",
        )
        rg.plot_correlation_heatmaps(
            wine_splits.test,
            wine_syn_by_model["copula_cpu"],
            list(wine_df.columns[:8]),
            filename="wine_correlation_heatmaps_copula.png",
        )
        rg.plot_pca_comparison(
            wine_splits.test,
            wine_syn_by_model["copula_cpu"],
            wine_schema,
            filename="wine_pca_copula.png",
        )

    if mixed_syn_copula is not None:
        rg.plot_categorical_comparisons(
            mixed_splits.test,
            mixed_syn_copula,
            ["segment", "is_active", "churn_risk"],
            filename="mixed_categorical_frequencies.png",
        )

    if histories_for_plot:
        rg.plot_training_curves(histories_for_plot, filename="training_loss_curves.png")

    wine_rows = [r for r in summary_rows if r["dataset"] == "wine_classification"]
    if wine_rows:
        rg.plot_model_comparison_bars(wine_rows, filename="wine_model_comparison.png")
        rg.plot_memory_consumption(wine_rows, filename="wine_memory_consumption.png")

    rg.plot_minority_class_comparison(imb_res, filename="minority_class_performance.png")

    full_payload = {
        "hardware": hw.to_dict(),
        "validation_tuning_wine_vae": {
            "best_config": best_vae_cfg,
            "best_val_loss": round(float(best_val_loss), 6),
            "trials": val_tuning_records,
        },
        "multi_seed_stability_wine": {
            k: {
                "scores": [round(v, 4) for v in vals],
                "mean": round(float(np.mean(vals)), 4),
                "std": round(float(np.std(vals)), 4),
            }
            for k, vals in multi_seed.items()
        },
        "real_datasets": detailed_real,
        "controlled_mixed_benchmark_separate": mixed_results,
        "class_imbalance_experiment_separate": imb_res,
    }
    rg.save_json(full_payload, "benchmark_results.json")
    rg.save_csv(summary_rows, "benchmark_summary.csv")

    md = _render_markdown_report(full_payload, summary_rows)
    rg.save_markdown(md, "BENCHMARK_REPORT.md")

    shutil.rmtree(tmp_models_dir, ignore_errors=True)
    print(f"Benchmark suite complete. Artifacts written to {out_dir}")
    return full_payload


def _render_markdown_report(payload: dict[str, Any], summary_rows: list[dict[str, Any]]) -> str:
    df = pd.DataFrame(summary_rows)
    lines = [
        "# SynthForge Benchmark Report",
        "",
        "## Hardware Environment",
        f"- CPU logical/physical: {payload['hardware']['cpu_count_logical']} / {payload['hardware']['cpu_count_physical']}",
        f"- RAM Total / Available (MB): {payload['hardware']['ram_total_mb']} / {payload['hardware']['ram_available_mb']}",
        f"- GPU: {payload['hardware']['gpu_name']} (VRAM: {payload['hardware']['vram_total_mb']} MB)",
        "",
        "## Real Datasets Results (Wine, Breast Cancer, Diabetes)",
        "",
        "| Dataset | Model | Train (s) | 1k Rows/s | KS | Corr MAE | Composite | TRTR | TSTR | DCR p05 | Exact Match |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in df.iterrows():
        lines.append(
            f"| {r['dataset']} | {r['model']} | {r['train_duration_s']:.3f} | {r['gen_1k_rows_per_sec']:.1f} | "
            f"{r['mean_ks_statistic']:.4f} | {r['pearson_corr_mae']:.4f} | {r['composite_similarity_score']:.4f} | "
            f"{r['trtr_score']:.4f} | {r['tstr_score']:.4f} | {r['dcr_p05']:.4f} | {int(r['exact_train_matches'])} |"
        )

    lines.extend(
        [
            "",
            "## Controlled Mixed-Type Benchmark (Reported Separately)",
            "",
            "| Method | Raw Violation | Repaired Violation | Composite Sim | TSTR Macro F1 | DCR p05 |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for m, res in payload["controlled_mixed_benchmark_separate"].items():
        lines.append(
            f"| {m} | {res['raw_constraint_violation_rate']:.4f} | {res['repaired_constraint_violation_rate']:.4f} | "
            f"{res['quality_summary']['composite_similarity_score']:.4f} | "
            f"{res['utility_summary']['TSTR_mean_macro_f1']:.4f} | {res['memorization']['dcr_p05']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## Class Imbalance Mitigation Experiment (Untouched Real Test Split)",
            "",
            "| Strategy | Minority Recall | Macro F1 |",
            "|---|---:|---:|",
        ]
    )
    for strat, vals in payload["class_imbalance_experiment_separate"]["strategies"].items():
        lines.append(
            f"| {strat} | {vals['mean_minority_recall']:.4f} | {vals['mean_macro_f1']:.4f} |"
        )
    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    run_benchmark_suite()
