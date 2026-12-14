"""Memorization risk analysis and empirical privacy risk indicators."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors

from synthforge.dataset.io import load_dataset
from synthforge.dataset.schema import ColumnType, DatasetSchema


def _encode_normalized_mixed_matrix(
    df: pd.DataFrame,
    *,
    schema: DatasetSchema,
    numeric_ranges: dict[str, tuple[float, float]],
    categorical_maps: dict[str, dict[str, int]],
) -> tuple[np.ndarray, list[str]]:
    """Convert mixed-type DataFrame into scale-normalized features for Gower/L1 distance."""
    cols_used: list[str] = []
    parts: list[np.ndarray] = []

    for col in schema.column_order:
        if col not in df.columns:
            continue
        spec = schema.columns[col]
        if spec.dtype == ColumnType.IDENTIFIER:
            continue
        cols_used.append(col)

        if spec.dtype in {ColumnType.CONTINUOUS, ColumnType.DISCRETE, ColumnType.INTEGER}:
            lo, span = numeric_ranges[col]
            vals = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64)
            scaled = np.where(np.isnan(vals), -1.0, (vals - lo) / span)
            parts.append(scaled.reshape(-1, 1))
        elif spec.dtype == ColumnType.DATETIME:
            lo, span = numeric_ranges[col]
            parsed = pd.to_datetime(df[col], errors="coerce")
            ts = np.where(parsed.notna(), parsed.astype("int64") / 1e9, np.nan)
            scaled = np.where(np.isnan(ts), -1.0, (ts - lo) / span)
            parts.append(scaled.reshape(-1, 1))
        else:
            cmap = categorical_maps[col]
            encoded = np.array(
                [cmap.get(str(v), -1) if pd.notna(v) else -2 for v in df[col].tolist()],
                dtype=np.float64,
            )
            parts.append(encoded.reshape(-1, 1))

    if not parts:
        return np.zeros((len(df), 0), dtype=np.float64), []
    return np.hstack(parts), cols_used


def _pairwise_min_distances(
    query_mat: np.ndarray,
    ref_mat: np.ndarray,
    *,
    col_types: list[str],  # "num" | "cat"
    k: int = 2,
    chunk_size: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute top-k normalized mixed-type distances in bounded memory chunks."""
    n_q = len(query_mat)
    n_r = len(ref_mat)
    k_eff = min(k, n_r)
    if n_q == 0 or n_r == 0 or len(col_types) == 0:
        return np.zeros((n_q, k_eff)), np.zeros((n_q, k_eff), dtype=int)

    num_idx = [i for i, t in enumerate(col_types) if t == "num"]
    cat_idx = [i for i, t in enumerate(col_types) if t == "cat"]
    n_dims = float(len(col_types))

    d_top = np.empty((n_q, k_eff), dtype=np.float64)
    i_top = np.empty((n_q, k_eff), dtype=int)

    # Pure numeric fast path with sklearn NearestNeighbors (Manhattan / L1 normalized)
    if not cat_idx:
        nn = NearestNeighbors(n_neighbors=k_eff, metric="manhattan", n_jobs=-1)
        nn.fit(ref_mat)
        dists, inds = nn.kneighbors(query_mat, return_distance=True)
        return np.clip(dists / n_dims, 0.0, 1.0), inds

    q_num = query_mat[:, num_idx] if num_idx else None
    r_num = ref_mat[:, num_idx] if num_idx else None
    q_cat = query_mat[:, cat_idx] if cat_idx else None
    r_cat = ref_mat[:, cat_idx] if cat_idx else None

    for start in range(0, n_q, chunk_size):
        end = min(n_q, start + chunk_size)
        dist_block = np.zeros((end - start, n_r), dtype=np.float64)
        if q_num is not None and r_num is not None:
            # Broadcast |q - r| clipped to [0, 1] per numeric feature
            diff = np.abs(q_num[start:end, None, :] - r_num[None, :, :])
            dist_block += np.sum(np.clip(diff, 0.0, 1.0), axis=2)
        if q_cat is not None and r_cat is not None:
            mismatch = q_cat[start:end, None, :] != r_cat[None, :, :]
            dist_block += np.sum(mismatch, axis=2)
        dist_block /= n_dims

        part_idx = np.argpartition(dist_block, kth=k_eff - 1, axis=1)[:, :k_eff]
        part_d = np.take_along_axis(dist_block, part_idx, axis=1)
        order = np.argsort(part_d, axis=1)
        d_top[start:end] = np.take_along_axis(part_d, order, axis=1)
        i_top[start:end] = np.take_along_axis(part_idx, order, axis=1)

    return d_top, i_top


class MemorizationAnalyzer:
    """Measure exact matches, duplicates, DCR, NNDR, and train-vs-holdout proximity."""

    def __init__(
        self,
        *,
        close_dcr_threshold: float = 0.02,
        max_eval_rows: int = 3000,
        seed: int = 42,
    ) -> None:
        self.close_dcr_threshold = close_dcr_threshold
        self.max_eval_rows = max_eval_rows
        self.seed = seed

    def analyze(
        self,
        *,
        train_data: str | pd.DataFrame | Any,
        synthetic_data: str | pd.DataFrame | Any,
        holdout_data: str | pd.DataFrame | Any | None = None,
        schema: DatasetSchema | None = None,
    ) -> dict[str, Any]:
        tr_df = load_dataset(train_data)
        syn_df = load_dataset(synthetic_data)
        ho_df = load_dataset(holdout_data) if holdout_data is not None else None
        active_schema = schema or DatasetSchema.infer(tr_df)

        non_id_cols = [
            c
            for c in active_schema.column_order
            if c in tr_df.columns
            and c in syn_df.columns
            and active_schema.columns[c].dtype != ColumnType.IDENTIFIER
        ]

        # Exact record matching (ignoring generated identifier columns)
        tr_hashes = set(pd.util.hash_pandas_object(tr_df[non_id_cols], index=False).tolist())
        syn_hashes = pd.util.hash_pandas_object(syn_df[non_id_cols], index=False).tolist()
        exact_train_matches = sum(1 for h in syn_hashes if h in tr_hashes)
        exact_train_rate = float(exact_train_matches / max(1, len(syn_df)))
        syn_dup_rate = float(syn_df[non_id_cols].duplicated().mean()) if non_id_cols else 0.0

        exact_holdout_matches = 0
        if ho_df is not None and not ho_df.empty:
            ho_hashes = set(pd.util.hash_pandas_object(ho_df[non_id_cols], index=False).tolist())
            exact_holdout_matches = sum(1 for h in syn_hashes if h in ho_hashes)

        # Fit normalization ranges strictly on training data
        numeric_ranges: dict[str, tuple[float, float]] = {}
        categorical_maps: dict[str, dict[str, int]] = {}
        col_types: list[str] = []

        for col in non_id_cols:
            spec = active_schema.columns[col]
            if spec.dtype in {ColumnType.CONTINUOUS, ColumnType.DISCRETE, ColumnType.INTEGER}:
                vals = pd.to_numeric(tr_df[col], errors="coerce").dropna().to_numpy(dtype=float)
                lo = float(np.min(vals)) if vals.size else 0.0
                hi = float(np.max(vals)) if vals.size else 1.0
                span = max(hi - lo, 1e-8)
                numeric_ranges[col] = (lo, span)
                col_types.append("num")
            elif spec.dtype == ColumnType.DATETIME:
                parsed = pd.to_datetime(tr_df[col], errors="coerce").dropna()
                ts = (parsed.astype("int64") / 1e9).to_numpy(dtype=float)
                lo = float(np.min(ts)) if ts.size else 0.0
                hi = float(np.max(ts)) if ts.size else 1.0
                span = max(hi - lo, 1.0)
                numeric_ranges[col] = (lo, span)
                col_types.append("num")
            else:
                cats = sorted(tr_df[col].dropna().astype(str).unique().tolist())
                categorical_maps[col] = {c: idx for idx, c in enumerate(cats)}
                col_types.append("cat")

        # Subsample symmetrically if datasets are huge to keep memory bounded
        tr_sub = (
            tr_df.sample(n=self.max_eval_rows, random_state=self.seed)
            if len(tr_df) > self.max_eval_rows
            else tr_df
        )
        syn_sub = (
            syn_df.sample(n=self.max_eval_rows, random_state=self.seed + 1)
            if len(syn_df) > self.max_eval_rows
            else syn_df
        )

        tr_mat, _ = _encode_normalized_mixed_matrix(
            tr_sub,
            schema=active_schema,
            numeric_ranges=numeric_ranges,
            categorical_maps=categorical_maps,
        )
        syn_mat, _ = _encode_normalized_mixed_matrix(
            syn_sub,
            schema=active_schema,
            numeric_ranges=numeric_ranges,
            categorical_maps=categorical_maps,
        )

        d_train, _ = _pairwise_min_distances(syn_mat, tr_mat, col_types=col_types, k=2)
        dcr = d_train[:, 0]
        if d_train.shape[1] >= 2:
            nndr = d_train[:, 0] / np.maximum(d_train[:, 1], 1e-12)
        else:
            nndr = np.ones_like(dcr)

        metrics: dict[str, Any] = {
            "exact_train_matches": int(exact_train_matches),
            "exact_train_match_rate": round(exact_train_rate, 6),
            "exact_holdout_matches": int(exact_holdout_matches),
            "synthetic_duplicate_rate": round(syn_dup_rate, 6),
            "dcr_mean": round(float(np.mean(dcr)), 6),
            "dcr_median": round(float(np.median(dcr)), 6),
            "dcr_p05": round(float(np.percentile(dcr, 5)), 6),
            "dcr_min": round(float(np.min(dcr)), 6),
            "nndr_mean": round(float(np.mean(nndr)), 6),
            "nndr_p05": round(float(np.percentile(nndr, 5)), 6),
            "close_record_fraction": round(
                float(np.mean(dcr < self.close_dcr_threshold)), 6
            ),
        }

        if ho_df is not None and not ho_df.empty:
            ho_sub = (
                ho_df.sample(n=min(len(ho_df), len(tr_sub)), random_state=self.seed + 2)
                if len(ho_df) > len(tr_sub)
                else ho_df
            )
            # Balance train reference size to match holdout size for fair proximity comparison
            tr_bal = (
                tr_sub.sample(n=len(ho_sub), random_state=self.seed + 3)
                if len(tr_sub) > len(ho_sub)
                else tr_sub
            )
            ho_mat, _ = _encode_normalized_mixed_matrix(
                ho_sub,
                schema=active_schema,
                numeric_ranges=numeric_ranges,
                categorical_maps=categorical_maps,
            )
            tr_bal_mat, _ = _encode_normalized_mixed_matrix(
                tr_bal,
                schema=active_schema,
                numeric_ranges=numeric_ranges,
                categorical_maps=categorical_maps,
            )
            d_tr_bal, _ = _pairwise_min_distances(syn_mat, tr_bal_mat, col_types=col_types, k=1)
            d_ho, _ = _pairwise_min_distances(syn_mat, ho_mat, col_types=col_types, k=1)
            d_tr_1 = d_tr_bal[:, 0]
            d_ho_1 = d_ho[:, 0]
            metrics["dcr_train_balanced_mean"] = round(float(np.mean(d_tr_1)), 6)
            metrics["dcr_holdout_mean"] = round(float(np.mean(d_ho_1)), 6)
            metrics["train_closer_fraction"] = round(float(np.mean(d_tr_1 < d_ho_1)), 6)
            metrics["dcr_train_to_holdout_ratio"] = round(
                float(np.mean(d_tr_1) / max(float(np.mean(d_ho_1)), 1e-8)), 6
            )

        warnings: list[str] = []
        if exact_train_matches > 0:
            warnings.append(
                f"Detected {exact_train_matches} exact training record matches in synthetic output."
            )
        if metrics["dcr_p05"] < self.close_dcr_threshold:
            warnings.append(
                f"5th-percentile DCR ({metrics['dcr_p05']:.4f}) is below threshold "
                f"{self.close_dcr_threshold:.4f}; potential near-memorization risk."
            )
        if metrics.get("train_closer_fraction", 0.5) > 0.65:
            warnings.append(
                "Synthetic records are substantially closer to training records than held-out "
                f"records (train_closer_fraction={metrics['train_closer_fraction']:.3f})."
            )

        metrics["warnings"] = warnings
        metrics["privacy_disclaimer"] = (
            "Nearest-neighbor and exact-match diagnostics are empirical risk indicators only; "
            "they do NOT provide formal differential privacy or an anonymity guarantee."
        )
        return metrics


class PrivacyRiskEvaluator:
    """Empirical privacy risk assessment combining memorization, MIA, and rare-category analysis."""

    def __init__(
        self,
        *,
        rare_category_threshold: float = 0.05,
        close_dcr_threshold: float = 0.02,
        max_eval_rows: int = 3000,
        seed: int = 42,
    ) -> None:
        self.rare_category_threshold = rare_category_threshold
        self.close_dcr_threshold = close_dcr_threshold
        self.max_eval_rows = max_eval_rows
        self.seed = seed

    def evaluate(
        self,
        *,
        train_data: str | pd.DataFrame | Any,
        synthetic_data: str | pd.DataFrame | Any,
        holdout_data: str | pd.DataFrame | Any | None = None,
        schema: DatasetSchema | None = None,
    ) -> dict[str, Any]:
        tr_df = load_dataset(train_data)
        syn_df = load_dataset(synthetic_data)
        ho_df = load_dataset(holdout_data) if holdout_data is not None else None
        active_schema = schema or DatasetSchema.infer(tr_df)

        mem_analyzer = MemorizationAnalyzer(
            close_dcr_threshold=self.close_dcr_threshold,
            max_eval_rows=self.max_eval_rows,
            seed=self.seed,
        )
        mem = mem_analyzer.analyze(
            train_data=tr_df,
            synthetic_data=syn_df,
            holdout_data=ho_df,
            schema=active_schema,
        )

        # Aggregate Membership Inference Risk indicator (distance from train vs holdout to synthetic)
        mia_metrics: dict[str, float] = {}
        if ho_df is not None and not ho_df.empty:
            mia_metrics = self._membership_inference_indicator(
                tr_df=tr_df, ho_df=ho_df, syn_df=syn_df, schema=active_schema
            )

        # Rare-category memorization analysis
        rare_metrics = self._rare_category_analysis(
            tr_df=tr_df, syn_df=syn_df, schema=active_schema
        )

        warnings = list(mem.get("warnings", []))
        if mia_metrics.get("mia_auc", 0.5) > 0.62:
            warnings.append(
                f"Aggregate MIA distance indicator AUC={mia_metrics['mia_auc']:.3f} suggests "
                "elevated membership distinguishability."
            )

        return {
            "memorization": mem,
            "membership_inference_indicator": mia_metrics,
            "rare_category_memorization": rare_metrics,
            "warnings": warnings,
            "limitations": (
                "SynthForge does NOT implement formal (epsilon, delta)-differential privacy in v1.0.0. "
                "These metrics must NOT be interpreted as a privacy certificate or proof of anonymization."
            ),
        }

    def _membership_inference_indicator(
        self,
        *,
        tr_df: pd.DataFrame,
        ho_df: pd.DataFrame,
        syn_df: pd.DataFrame,
        schema: DatasetSchema,
    ) -> dict[str, float]:
        non_id_cols = [
            c
            for c in schema.column_order
            if c in tr_df.columns
            and c in syn_df.columns
            and schema.columns[c].dtype != ColumnType.IDENTIFIER
        ]
        n = min(len(tr_df), len(ho_df), self.max_eval_rows)
        tr_s = tr_df.sample(n=n, random_state=self.seed)
        ho_s = ho_df.sample(n=n, random_state=self.seed + 1)
        syn_s = (
            syn_df.sample(n=self.max_eval_rows, random_state=self.seed + 2)
            if len(syn_df) > self.max_eval_rows
            else syn_df
        )

        numeric_ranges: dict[str, tuple[float, float]] = {}
        categorical_maps: dict[str, dict[str, int]] = {}
        col_types: list[str] = []
        for col in non_id_cols:
            spec = schema.columns[col]
            if spec.dtype in {ColumnType.CONTINUOUS, ColumnType.DISCRETE, ColumnType.INTEGER}:
                vals = pd.to_numeric(tr_df[col], errors="coerce").dropna().to_numpy(dtype=float)
                lo = float(np.min(vals)) if vals.size else 0.0
                hi = float(np.max(vals)) if vals.size else 1.0
                numeric_ranges[col] = (lo, max(hi - lo, 1e-8))
                col_types.append("num")
            elif spec.dtype == ColumnType.DATETIME:
                parsed = pd.to_datetime(tr_df[col], errors="coerce").dropna()
                ts = (parsed.astype("int64") / 1e9).to_numpy(dtype=float)
                lo = float(np.min(ts)) if ts.size else 0.0
                hi = float(np.max(ts)) if ts.size else 1.0
                numeric_ranges[col] = (lo, max(hi - lo, 1.0))
                col_types.append("num")
            else:
                cats = sorted(tr_df[col].dropna().astype(str).unique().tolist())
                categorical_maps[col] = {c: idx for idx, c in enumerate(cats)}
                col_types.append("cat")

        tr_m, _ = _encode_normalized_mixed_matrix(
            tr_s, schema=schema, numeric_ranges=numeric_ranges, categorical_maps=categorical_maps
        )
        ho_m, _ = _encode_normalized_mixed_matrix(
            ho_s, schema=schema, numeric_ranges=numeric_ranges, categorical_maps=categorical_maps
        )
        syn_m, _ = _encode_normalized_mixed_matrix(
            syn_s, schema=schema, numeric_ranges=numeric_ranges, categorical_maps=categorical_maps
        )

        d_tr, _ = _pairwise_min_distances(tr_m, syn_m, col_types=col_types, k=1)
        d_ho, _ = _pairwise_min_distances(ho_m, syn_m, col_types=col_types, k=1)

        y_true = np.concatenate([np.ones(len(d_tr), dtype=int), np.zeros(len(d_ho), dtype=int)])
        # Smaller distance to synthetic indicates higher membership suspicion
        scores = -np.concatenate([d_tr[:, 0], d_ho[:, 0]])
        auc = float(roc_auc_score(y_true, scores))
        return {
            "mia_auc": round(auc, 6),
            "mia_advantage": round(float(2.0 * abs(auc - 0.5)), 6),
            "train_to_synthetic_mean_dist": round(float(np.mean(d_tr)), 6),
            "holdout_to_synthetic_mean_dist": round(float(np.mean(d_ho)), 6),
        }

    def _rare_category_analysis(
        self,
        *,
        tr_df: pd.DataFrame,
        syn_df: pd.DataFrame,
        schema: DatasetSchema,
    ) -> dict[str, Any]:
        non_id_cols = [
            c
            for c in schema.column_order
            if c in tr_df.columns
            and c in syn_df.columns
            and schema.columns[c].dtype != ColumnType.IDENTIFIER
        ]
        rare_summary: dict[str, Any] = {}
        syn_hashes = set(pd.util.hash_pandas_object(syn_df[non_id_cols], index=False).tolist())

        for col in schema.categorical_columns:
            if col not in tr_df.columns or col not in syn_df.columns:
                continue
            freqs = tr_df[col].dropna().astype(str).value_counts(normalize=True)
            rare_cats = freqs[freqs <= self.rare_category_threshold].index.tolist()
            if not rare_cats:
                continue
            rare_rows = tr_df[tr_df[col].astype(str).isin(rare_cats)]
            rare_hashes = pd.util.hash_pandas_object(rare_rows[non_id_cols], index=False).tolist()
            reproduced = sum(1 for h in rare_hashes if h in syn_hashes)
            syn_rare_count = int(syn_df[col].astype(str).isin(rare_cats).sum())
            rare_summary[col] = {
                "rare_categories": rare_cats[:10],
                "train_rare_row_count": int(len(rare_rows)),
                "synthetic_rare_row_count": syn_rare_count,
                "rare_exact_reproduction_count": int(reproduced),
                "rare_exact_reproduction_rate": round(
                    float(reproduced / max(1, len(rare_rows))), 6
                ),
            }
        return rare_summary
