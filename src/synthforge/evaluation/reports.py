"""Static report and Matplotlib chart generator (JSON, CSV, PNG, Markdown)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from synthforge.dataset.schema import DatasetSchema
from synthforge.transforms.transformer import DataTransformer


class ReportGenerator:
    """Create static JSON, CSV, PNG plots, and Markdown summaries from real experiments."""

    def __init__(self, output_dir: str | Path) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def plot_numeric_distributions(
        self,
        real_df: pd.DataFrame,
        syn_df: pd.DataFrame,
        columns: list[str],
        *,
        filename: str = "numeric_distributions.png",
        title_prefix: str = "Real vs Synthetic",
    ) -> Path:
        cols = [c for c in columns if c in real_df.columns and c in syn_df.columns][:6]
        if not cols:
            raise ValueError("No numeric columns available for distribution plot.")
        n_cols = min(3, len(cols))
        n_rows = int(np.ceil(len(cols) / n_cols))
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 3.8 * n_rows), squeeze=False)
        for idx, col in enumerate(cols):
            ax = axes[idx // n_cols][idx % n_cols]
            r = pd.to_numeric(real_df[col], errors="coerce").dropna().to_numpy(dtype=float)
            s = pd.to_numeric(syn_df[col], errors="coerce").dropna().to_numpy(dtype=float)
            ax.hist(r, bins=25, density=True, alpha=0.55, label="Real", color="#2563eb")
            ax.hist(s, bins=25, density=True, alpha=0.55, label="Synthetic", color="#f97316")
            ax.set_title(f"{title_prefix}: {col}", fontsize=10)
            ax.legend(fontsize=8)
            ax.grid(alpha=0.2)
        for idx in range(len(cols), n_rows * n_cols):
            axes[idx // n_cols][idx % n_cols].axis("off")
        fig.tight_layout()
        out_path = self.output_dir / filename
        fig.savefig(out_path, dpi=140)
        plt.close(fig)
        return out_path

    def plot_categorical_comparisons(
        self,
        real_df: pd.DataFrame,
        syn_df: pd.DataFrame,
        columns: list[str],
        *,
        filename: str = "categorical_frequencies.png",
    ) -> Path:
        cols = [c for c in columns if c in real_df.columns and c in syn_df.columns][:4]
        if not cols:
            raise ValueError("No categorical columns available for comparison plot.")
        fig, axes = plt.subplots(1, len(cols), figsize=(5 * len(cols), 4.0), squeeze=False)
        for idx, col in enumerate(cols):
            ax = axes[0][idx]
            r_vc = real_df[col].dropna().astype(str).value_counts(normalize=True)
            s_vc = syn_df[col].dropna().astype(str).value_counts(normalize=True)
            cats = sorted(set(r_vc.index) | set(s_vc.index))[:10]
            x = np.arange(len(cats))
            w = 0.36
            ax.bar(x - w / 2, [r_vc.get(c, 0.0) for c in cats], width=w, label="Real", color="#2563eb")
            ax.bar(x + w / 2, [s_vc.get(c, 0.0) for c in cats], width=w, label="Synthetic", color="#f97316")
            ax.set_xticks(x)
            ax.set_xticklabels(cats, rotation=30, ha="right", fontsize=8)
            ax.set_title(f"Category Freq: {col}", fontsize=10)
            ax.legend(fontsize=8)
            ax.grid(axis="y", alpha=0.2)
        fig.tight_layout()
        out_path = self.output_dir / filename
        fig.savefig(out_path, dpi=140)
        plt.close(fig)
        return out_path

    def plot_correlation_heatmaps(
        self,
        real_df: pd.DataFrame,
        syn_df: pd.DataFrame,
        numeric_columns: list[str],
        *,
        filename: str = "correlation_heatmaps.png",
    ) -> Path:
        cols = [c for c in numeric_columns if c in real_df.columns and c in syn_df.columns][:12]
        r_corr = real_df[cols].apply(pd.to_numeric, errors="coerce").corr().fillna(0.0).to_numpy()
        s_corr = syn_df[cols].apply(pd.to_numeric, errors="coerce").corr().fillna(0.0).to_numpy()
        diff = np.abs(r_corr - s_corr)

        fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
        titles = ["Real Correlation", "Synthetic Correlation", "|Real - Synthetic|"]
        mats = [r_corr, s_corr, diff]
        cmaps = ["coolwarm", "coolwarm", "magma"]
        ranges = [(-1, 1), (-1, 1), (0, 1)]

        for ax, title, mat, cmap, (vmin, vmax) in zip(axes, titles, mats, cmaps, ranges, strict=True):
            im = ax.imshow(mat, cmap=cmap, vmin=vmin, vmax=vmax)
            ax.set_title(title, fontsize=10)
            ax.set_xticks(range(len(cols)))
            ax.set_yticks(range(len(cols)))
            ax.set_xticklabels(cols, rotation=45, ha="right", fontsize=7)
            ax.set_yticklabels(cols, fontsize=7)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        fig.tight_layout()
        out_path = self.output_dir / filename
        fig.savefig(out_path, dpi=140)
        plt.close(fig)
        return out_path

    def plot_pca_comparison(
        self,
        real_df: pd.DataFrame,
        syn_df: pd.DataFrame,
        schema: DatasetSchema,
        *,
        filename: str = "pca_projection.png",
    ) -> Path:
        tf = DataTransformer(numeric_scaler="standard", categorical_encoding="onehot", add_missing_indicators=False)
        x_r = tf.fit_transform(real_df, schema=schema)
        x_s = tf.transform(syn_df)
        n = min(1500, len(x_r), len(x_s))
        pca = PCA(n_components=min(2, x_r.shape[1]), random_state=42)
        z_r = pca.fit_transform(x_r[:n])
        z_s = pca.transform(x_s[:n])

        fig, ax = plt.subplots(figsize=(6.5, 5.0))
        if z_r.shape[1] >= 2:
            ax.scatter(z_r[:, 0], z_r[:, 1], s=14, alpha=0.45, label="Real", color="#2563eb")
            ax.scatter(z_s[:, 0], z_s[:, 1], s=14, alpha=0.45, label="Synthetic", color="#f97316")
            ax.set_xlabel("PC1")
            ax.set_ylabel("PC2")
        else:
            ax.hist(z_r[:, 0], bins=25, alpha=0.5, label="Real")
            ax.hist(z_s[:, 0], bins=25, alpha=0.5, label="Synthetic")
        ax.set_title("PCA Projection: Real vs Synthetic")
        ax.legend()
        ax.grid(alpha=0.2)
        fig.tight_layout()
        out_path = self.output_dir / filename
        fig.savefig(out_path, dpi=140)
        plt.close(fig)
        return out_path

    def plot_training_curves(
        self,
        histories: dict[str, list[dict[str, float]]],
        *,
        filename: str = "training_loss_curves.png",
    ) -> Path:
        active = {k: v for k, v in histories.items() if v}
        fig, axes = plt.subplots(1, max(1, len(active)), figsize=(6 * max(1, len(active)), 4.0), squeeze=False)
        for idx, (name, hist) in enumerate(active.items()):
            ax = axes[0][idx]
            epochs = [h["epoch"] for h in hist]
            if "loss" in hist[0]:
                ax.plot(epochs, [h["loss"] for h in hist], label="Train Loss", color="#2563eb")
                if "val_loss" in hist[0]:
                    ax.plot(epochs, [h["val_loss"] for h in hist], label="Val Loss", color="#10b981")
            elif "g_loss" in hist[0]:
                ax.plot(epochs, [h["g_loss"] for h in hist], label="Generator Loss", color="#f97316")
                ax.plot(epochs, [h["d_loss"] for h in hist], label="Discriminator Loss", color="#6366f1")
            ax.set_title(f"{name} Training Curve")
            ax.set_xlabel("Epoch")
            ax.set_ylabel("Loss")
            ax.legend(fontsize=8)
            ax.grid(alpha=0.25)
        fig.tight_layout()
        out_path = self.output_dir / filename
        fig.savefig(out_path, dpi=140)
        plt.close(fig)
        return out_path

    def plot_model_comparison_bars(
        self,
        rows: list[dict[str, Any]],
        *,
        filename: str = "model_comparison.png",
    ) -> Path:
        df = pd.DataFrame(rows)
        fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))

        # 1. Statistical quality (KS & Composite)
        x = np.arange(len(df))
        axes[0, 0].bar(x, df["composite_similarity_score"], color="#2563eb")
        axes[0, 0].set_xticks(x)
        axes[0, 0].set_xticklabels(df["model"], rotation=25, ha="right", fontsize=8)
        axes[0, 0].set_ylim(0, 1.05)
        axes[0, 0].set_title("Composite Similarity Score (Higher = Better)")
        axes[0, 0].grid(axis="y", alpha=0.2)

        # 2. TSTR vs TRTR
        if "tstr_score" in df.columns and "trtr_score" in df.columns:
            w = 0.35
            axes[0, 1].bar(x - w / 2, df["trtr_score"], width=w, label="TRTR", color="#10b981")
            axes[0, 1].bar(x + w / 2, df["tstr_score"], width=w, label="TSTR", color="#f97316")
            axes[0, 1].set_xticks(x)
            axes[0, 1].set_xticklabels(df["model"], rotation=25, ha="right", fontsize=8)
            axes[0, 1].set_title("Downstream Utility: TRTR vs TSTR")
            axes[0, 1].legend(fontsize=8)
            axes[0, 1].grid(axis="y", alpha=0.2)

        # 3. Memorization risk (DCR p05)
        if "dcr_p05" in df.columns:
            axes[1, 0].bar(x, df["dcr_p05"], color="#8b5cf6")
            axes[1, 0].set_xticks(x)
            axes[1, 0].set_xticklabels(df["model"], rotation=25, ha="right", fontsize=8)
            axes[1, 0].set_title("5th-Percentile DCR (Lower = Closer to Train)")
            axes[1, 0].grid(axis="y", alpha=0.2)

        # 4. Throughput & Peak RAM
        if "rows_per_second" in df.columns:
            axes[1, 1].bar(x, df["rows_per_second"], color="#0ea5e9")
            axes[1, 1].set_yscale("log")
            axes[1, 1].set_xticks(x)
            axes[1, 1].set_xticklabels(df["model"], rotation=25, ha="right", fontsize=8)
            axes[1, 1].set_title("Generation Throughput (rows/sec, log scale)")
            axes[1, 1].grid(axis="y", alpha=0.2)

        fig.tight_layout()
        out_path = self.output_dir / filename
        fig.savefig(out_path, dpi=140)
        plt.close(fig)
        return out_path

    def plot_minority_class_comparison(
        self,
        imbalance_result: dict[str, Any],
        *,
        filename: str = "minority_class_performance.png",
    ) -> Path:
        strategies = imbalance_result["strategies"]
        names = list(strategies.keys())
        recalls = [strategies[k]["mean_minority_recall"] for k in names]
        f1s = [strategies[k]["mean_macro_f1"] for k in names]

        x = np.arange(len(names))
        w = 0.36
        fig, ax = plt.subplots(figsize=(9, 4.5))
        ax.bar(x - w / 2, recalls, width=w, label="Minority Class Recall", color="#2563eb")
        ax.bar(x + w / 2, f1s, width=w, label="Macro F1", color="#f97316")
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=25, ha="right", fontsize=8)
        ax.set_ylim(0, 1.05)
        ax.set_title("Class Imbalance Mitigation Comparison (Held-out Test)")
        ax.legend()
        ax.grid(axis="y", alpha=0.2)
        fig.tight_layout()
        out_path = self.output_dir / filename
        fig.savefig(out_path, dpi=140)
        plt.close(fig)
        return out_path

    def plot_memory_consumption(
        self,
        rows: list[dict[str, Any]],
        *,
        filename: str = "memory_consumption.png",
    ) -> Path:
        df = pd.DataFrame(rows)
        x = np.arange(len(df))
        fig, ax = plt.subplots(figsize=(8.5, 4.2))
        ax.bar(x - 0.18, df["peak_ram_mb"], width=0.35, label="Peak RAM (MB)", color="#0284c7")
        ax.bar(x + 0.18, df["peak_vram_mb"], width=0.35, label="Peak VRAM (MB)", color="#9333ea")
        ax.set_xticks(x)
        ax.set_xticklabels(df["model"], rotation=25, ha="right", fontsize=8)
        ax.set_title("Peak RAM and VRAM Consumption per Model")
        ax.legend()
        ax.grid(axis="y", alpha=0.2)
        fig.tight_layout()
        out_path = self.output_dir / filename
        fig.savefig(out_path, dpi=140)
        plt.close(fig)
        return out_path

    def save_json(self, payload: dict[str, Any], filename: str = "report.json") -> Path:
        out_path = self.output_dir / filename
        out_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        return out_path

    def save_csv(self, rows: list[dict[str, Any]], filename: str = "benchmark_summary.csv") -> Path:
        out_path = self.output_dir / filename
        pd.DataFrame(rows).to_csv(out_path, index=False)
        return out_path

    def save_markdown(self, content: str, filename: str = "benchmark_report.md") -> Path:
        out_path = self.output_dir / filename
        out_path.write_text(content, encoding="utf-8")
        return out_path
