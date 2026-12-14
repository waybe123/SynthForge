"""Statistical quality evaluation engine comparing real and synthetic datasets."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import cdist, jensenshannon
from sklearn.metrics import mutual_info_score

from synthforge.constraints.validator import ConstraintValidator
from synthforge.dataset.io import load_dataset
from synthforge.dataset.schema import ColumnType, DatasetSchema
from synthforge.transforms.transformer import DataTransformer


@dataclass
class QualityReport:
    """Structured statistical comparison report between real and synthetic data."""

    univariate: dict[str, dict[str, float]]
    multivariate: dict[str, float]
    structure: dict[str, Any]
    summary: dict[str, float]
    composite_methodology: str
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "summary": self.summary,
            "multivariate": self.multivariate,
            "structure": self.structure,
            "univariate": self.univariate,
            "composite_methodology": self.composite_methodology,
        }


def _histogram_jsd(real_vals: np.ndarray, syn_vals: np.ndarray, bins: int = 30) -> float:
    combined = np.concatenate([real_vals, syn_vals])
    lo, hi = float(np.min(combined)), float(np.max(combined))
    if np.isclose(lo, hi):
        return 0.0
    edges = np.linspace(lo, hi, bins + 1)
    p, _ = np.histogram(real_vals, bins=edges)
    q, _ = np.histogram(syn_vals, bins=edges)
    p = p.astype(np.float64) + 1e-12
    q = q.astype(np.float64) + 1e-12
    p /= p.sum()
    q /= q.sum()
    return float(jensenshannon(p, q, base=2.0))


def _correlation_matrix_distance(c1: np.ndarray, c2: np.ndarray) -> float:
    """Correlation Matrix Distance (Herdin et al.): 0 = identical, 1 = orthogonal."""
    num = float(np.trace(c1 @ c2))
    den = float(np.linalg.norm(c1, ord="fro") * np.linalg.norm(c2, ord="fro"))
    if den <= 1e-12:
        return 0.0
    return float(np.clip(1.0 - num / den, 0.0, 1.0))


def _compute_mmd_rbf(x_real: np.ndarray, x_syn: np.ndarray, max_points: int = 1000) -> float:
    """Compute unbiased-estimate RBF Maximum Mean Discrepancy on standardized features."""
    rng = np.random.default_rng(42)
    if len(x_real) > max_points:
        x_real = x_real[rng.choice(len(x_real), size=max_points, replace=False)]
    if len(x_syn) > max_points:
        x_syn = x_syn[rng.choice(len(x_syn), size=max_points, replace=False)]

    # Median heuristic bandwidth on pooled sample
    pooled = np.vstack([x_real, x_syn])
    dists = cdist(pooled[: min(300, len(pooled))], pooled[: min(300, len(pooled))], metric="sqeuclidean")
    med = float(np.median(dists[dists > 0])) if np.any(dists > 0) else 1.0
    gamma = 1.0 / max(2.0 * med, 1e-6)

    k_xx = np.exp(-gamma * cdist(x_real, x_real, metric="sqeuclidean"))
    k_yy = np.exp(-gamma * cdist(x_syn, x_syn, metric="sqeuclidean"))
    k_xy = np.exp(-gamma * cdist(x_real, x_syn, metric="sqeuclidean"))
    mmd2 = float(np.mean(k_xx) + np.mean(k_yy) - 2.0 * np.mean(k_xy))
    return float(np.sqrt(max(0.0, mmd2)))


class QualityEvaluator:
    """Evaluate univariate, multivariate, and structural fidelity of synthetic data."""

    def __init__(
        self,
        *,
        schema: DatasetSchema | None = None,
        constraints: ConstraintValidator | None = None,
    ) -> None:
        self.schema = schema
        self.constraints = constraints

    def compare(
        self,
        real_data: str | pd.DataFrame | Any,
        synthetic_data: str | pd.DataFrame | Any,
        *,
        schema: DatasetSchema | None = None,
    ) -> QualityReport:
        real_df = load_dataset(real_data)
        syn_df = load_dataset(synthetic_data)
        active_schema = schema or self.schema or DatasetSchema.infer(real_df)

        schema_issues = active_schema.validate(syn_df, strict=False)
        univariate: dict[str, dict[str, float]] = {}

        ks_values: list[float] = []
        norm_w_values: list[float] = []
        jsd_values: list[float] = []
        tvd_values: list[float] = []

        for col in active_schema.column_order:
            if col not in syn_df.columns or col not in real_df.columns:
                continue
            spec = active_schema.columns[col]
            if spec.dtype == ColumnType.IDENTIFIER:
                continue

            if spec.dtype in {ColumnType.CONTINUOUS, ColumnType.DISCRETE, ColumnType.INTEGER}:
                r = pd.to_numeric(real_df[col], errors="coerce").dropna().to_numpy(dtype=np.float64)
                s = pd.to_numeric(syn_df[col], errors="coerce").dropna().to_numpy(dtype=np.float64)
                if r.size == 0 or s.size == 0:
                    continue
                ks_stat, ks_p = stats.ks_2samp(r, s)
                w_dist = float(stats.wasserstein_distance(r, s))
                r_std = max(float(np.std(r, ddof=0)), 1e-8)
                norm_w = float(w_dist / r_std)
                jsd = _histogram_jsd(r, s)
                r_q = np.percentile(r, [10, 25, 50, 75, 90])
                s_q = np.percentile(s, [10, 25, 50, 75, 90])
                q_mae = float(np.mean(np.abs(r_q - s_q)))

                univariate[col] = {
                    "type": spec.dtype.value,  # type: ignore[dict-item]
                    "mean_real": round(float(np.mean(r)), 6),
                    "mean_synthetic": round(float(np.mean(s)), 6),
                    "mean_diff": round(float(abs(np.mean(r) - np.mean(s))), 6),
                    "std_real": round(float(np.std(r, ddof=0)), 6),
                    "std_synthetic": round(float(np.std(s, ddof=0)), 6),
                    "std_diff": round(float(abs(np.std(r, ddof=0) - np.std(s, ddof=0))), 6),
                    "quantile_mae": round(q_mae, 6),
                    "ks_statistic": round(float(ks_stat), 6),
                    "ks_pvalue": round(float(ks_p), 6),
                    "wasserstein_distance": round(w_dist, 6),
                    "normalized_wasserstein": round(norm_w, 6),
                    "jensen_shannon_divergence": round(jsd, 6),
                }
                ks_values.append(float(ks_stat))
                norm_w_values.append(norm_w)
                jsd_values.append(jsd)

            elif spec.dtype in {ColumnType.CATEGORICAL, ColumnType.BOOLEAN}:
                r_vc = real_df[col].dropna().astype(str).value_counts(normalize=True)
                s_vc = syn_df[col].dropna().astype(str).value_counts(normalize=True)
                all_cats = sorted(set(r_vc.index) | set(s_vc.index))
                p = np.array([float(r_vc.get(c, 0.0)) for c in all_cats], dtype=np.float64)
                q = np.array([float(s_vc.get(c, 0.0)) for c in all_cats], dtype=np.float64)
                tvd = float(0.5 * np.sum(np.abs(p - q)))
                max_diff = float(np.max(np.abs(p - q))) if p.size else 0.0
                jsd = float(jensenshannon(p + 1e-12, q + 1e-12, base=2.0))
                coverage = float(len(set(r_vc.index) & set(s_vc.index)) / max(1, len(r_vc.index)))
                univariate[col] = {
                    "type": spec.dtype.value,  # type: ignore[dict-item]
                    "total_variation_distance": round(tvd, 6),
                    "max_frequency_diff": round(max_diff, 6),
                    "jensen_shannon_divergence": round(jsd, 6),
                    "category_coverage": round(coverage, 6),
                }
                tvd_values.append(tvd)
                jsd_values.append(jsd)

        # Multivariate metrics
        num_cols = [c for c in active_schema.numeric_columns if c in real_df.columns and c in syn_df.columns]
        pearson_mae = 0.0
        pearson_frob = 0.0
        spearman_mae = 0.0
        corr_cmd = 0.0
        mi_diff = 0.0

        if len(num_cols) >= 2:
            r_num = real_df[num_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
            s_num = syn_df[num_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
            rp = r_num.corr(method="pearson").fillna(0.0).to_numpy(dtype=np.float64)
            sp = s_num.corr(method="pearson").fillna(0.0).to_numpy(dtype=np.float64)
            rs = r_num.corr(method="spearman").fillna(0.0).to_numpy(dtype=np.float64)
            ss = s_num.corr(method="spearman").fillna(0.0).to_numpy(dtype=np.float64)

            tri = np.triu_indices(len(num_cols), k=1)
            pearson_mae = float(np.mean(np.abs(rp[tri] - sp[tri])))
            pearson_frob = float(np.linalg.norm(rp - sp, ord="fro"))
            spearman_mae = float(np.mean(np.abs(rs[tri] - ss[tri])))
            corr_cmd = _correlation_matrix_distance(rp, sp)
            mi_diff = self._mutual_info_diff(r_num, s_num)

        # Standardized MMD across all non-identifier features
        mmd_rbf = 0.0
        try:
            tf = DataTransformer(
                numeric_scaler="standard",
                categorical_encoding="onehot",
                add_missing_indicators=False,
            )
            r_mat = tf.fit_transform(real_df, schema=active_schema)
            s_mat = tf.transform(syn_df)
            if r_mat.shape[1] > 0:
                mmd_rbf = _compute_mmd_rbf(r_mat, s_mat)
        except Exception:
            mmd_rbf = 0.0

        multivariate = {
            "pearson_correlation_mae": round(pearson_mae, 6),
            "pearson_correlation_frobenius": round(pearson_frob, 6),
            "spearman_correlation_mae": round(spearman_mae, 6),
            "correlation_matrix_distance": round(corr_cmd, 6),
            "mutual_information_diff": round(mi_diff, 6),
            "mmd_rbf": round(mmd_rbf, 6),
        }

        # Structural metrics
        non_id_cols = [c for c in active_schema.column_order if active_schema.columns[c].dtype != ColumnType.IDENTIFIER]
        miss_diffs = [
            abs(float(real_df[c].isna().mean()) - float(syn_df[c].isna().mean()))
            for c in non_id_cols
            if c in real_df.columns and c in syn_df.columns
        ]
        dup_real = float(real_df[non_id_cols].duplicated().mean()) if non_id_cols else 0.0
        dup_syn = float(syn_df[non_id_cols].duplicated().mean()) if non_id_cols else 0.0
        uniq_ratios = [
            float(syn_df[c].nunique(dropna=True)) / max(1.0, float(real_df[c].nunique(dropna=True)))
            for c in non_id_cols
            if c in real_df.columns and c in syn_df.columns
        ]
        c_rate = (
            self.constraints.validate(syn_df).violation_rate
            if self.constraints and self.constraints.rules
            else 0.0
        )

        structure = {
            "real_rows": int(len(real_df)),
            "synthetic_rows": int(len(syn_df)),
            "mean_missing_rate_diff": round(float(np.mean(miss_diffs)) if miss_diffs else 0.0, 6),
            "duplicate_rate_real": round(dup_real, 6),
            "duplicate_rate_synthetic": round(dup_syn, 6),
            "mean_unique_count_ratio": round(float(np.mean(uniq_ratios)) if uniq_ratios else 1.0, 6),
            "constraint_violation_rate": round(float(c_rate), 6),
            "schema_consistent": len(schema_issues) == 0,
            "schema_issues": schema_issues,
        }

        mean_ks = float(np.mean(ks_values)) if ks_values else 0.0
        mean_tvd = float(np.mean(tvd_values)) if tvd_values else 0.0
        mean_jsd = float(np.mean(jsd_values)) if jsd_values else 0.0
        mean_norm_w = float(np.mean(norm_w_values)) if norm_w_values else 0.0

        # Explicit, documented composite score in [0, 1] (higher = closer statistical match)
        # Weights: 0.35 univariate KS (or TVD if no numeric), 0.20 categorical TVD,
        #          0.25 Pearson corr MAE, 0.20 scaled MMD (1 - exp(-mmd))
        comp_ks = float(np.clip(mean_ks, 0.0, 1.0))
        comp_tvd = float(np.clip(mean_tvd, 0.0, 1.0))
        comp_corr = float(np.clip(pearson_mae, 0.0, 1.0))
        comp_mmd = float(1.0 - np.exp(-mmd_rbf))
        w_ks = 0.35 if ks_values else 0.0
        w_tvd = 0.20 if tvd_values else 0.0
        w_corr = 0.25 if len(num_cols) >= 2 else 0.0
        w_mmd = 0.20
        total_w = max(1e-8, w_ks + w_tvd + w_corr + w_mmd)
        penalty = (w_ks * comp_ks + w_tvd * comp_tvd + w_corr * comp_corr + w_mmd * comp_mmd) / total_w
        composite = float(np.clip(1.0 - penalty, 0.0, 1.0))

        summary = {
            "mean_ks_statistic": round(mean_ks, 6),
            "mean_normalized_wasserstein": round(mean_norm_w, 6),
            "mean_categorical_tvd": round(mean_tvd, 6),
            "mean_jensen_shannon_divergence": round(mean_jsd, 6),
            "pearson_correlation_mae": round(pearson_mae, 6),
            "spearman_correlation_mae": round(spearman_mae, 6),
            "correlation_matrix_distance": round(corr_cmd, 6),
            "mmd_rbf": round(mmd_rbf, 6),
            "composite_similarity_score": round(composite, 6),
        }

        methodology = (
            "composite_similarity_score = 1 - weighted_mean(KS_stat [0.35], Cat_TVD [0.20], "
            "Pearson_MAE [0.25], 1-exp(-MMD_RBF) [0.20]), normalized over active terms. "
            "Individual unscaled metrics are always reported separately in `univariate`, "
            "`multivariate`, and `structure`."
        )

        metrics = {
            "summary": summary,
            "univariate": univariate,
            "multivariate": multivariate,
            "structure": structure,
            "composite_methodology": methodology,
        }
        return QualityReport(
            univariate=univariate,
            multivariate=multivariate,
            structure=structure,
            summary=summary,
            composite_methodology=methodology,
            metrics=metrics,
        )

    @staticmethod
    def _mutual_info_diff(r_num: pd.DataFrame, s_num: pd.DataFrame, bins: int = 10) -> float:
        cols = list(r_num.columns)
        if len(cols) < 2:
            return 0.0
        diffs: list[float] = []
        r_disc = {}
        s_disc = {}
        for col in cols:
            rv = r_num[col].to_numpy(dtype=float)
            sv = s_num[col].to_numpy(dtype=float)
            lo, hi = float(min(rv.min(), sv.min())), float(max(rv.max(), sv.max()))
            if np.isclose(lo, hi):
                r_disc[col] = np.zeros(len(rv), dtype=int)
                s_disc[col] = np.zeros(len(sv), dtype=int)
            else:
                edges = np.linspace(lo, hi, bins + 1)[1:-1]
                r_disc[col] = np.digitize(rv, edges)
                s_disc[col] = np.digitize(sv, edges)
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                mi_r = mutual_info_score(r_disc[cols[i]], r_disc[cols[j]])
                mi_s = mutual_info_score(s_disc[cols[i]], s_disc[cols[j]])
                diffs.append(abs(float(mi_r) - float(mi_s)))
        return float(np.mean(diffs)) if diffs else 0.0
