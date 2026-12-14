"""Tests for statistical quality, real-vs-synthetic classifier, ML utility, and privacy risk."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from synthforge import (
    MemorizationAnalyzer,
    PrivacyRiskEvaluator,
    QualityEvaluator,
    RealVsSyntheticEvaluator,
    UtilityEvaluator,
    split_dataset,
)


def test_quality_metrics_exact_and_shifted() -> None:
    rng = np.random.default_rng(42)
    df_real = pd.DataFrame(
        {
            "x1": rng.normal(0.0, 1.0, size=300),
            "x2": rng.normal(10.0, 2.0, size=300),
            "cat": rng.choice(["a", "b", "c"], size=300, p=[0.6, 0.3, 0.1]),
        }
    )
    ev = QualityEvaluator()
    identical = ev.compare(df_real, df_real.copy())
    assert identical.summary["mean_ks_statistic"] == 0.0
    assert identical.summary["mean_categorical_tvd"] == 0.0
    assert identical.summary["pearson_correlation_mae"] == 0.0
    assert identical.summary["composite_similarity_score"] > 0.99

    shifted = df_real.copy()
    shifted["x1"] = shifted["x1"] + 5.0
    shifted["cat"] = "c"
    bad = ev.compare(df_real, shifted)
    assert bad.summary["mean_ks_statistic"] > 0.4
    assert bad.summary["mean_categorical_tvd"] > 0.5
    assert bad.summary["composite_similarity_score"] < identical.summary["composite_similarity_score"]


def test_real_vs_synthetic_classifier_and_utility_classification_regression() -> None:
    rng = np.random.default_rng(0)
    n = 300
    x1 = rng.normal(0.0, 1.0, size=n)
    x2 = 2.0 * x1 + rng.normal(0.0, 0.5, size=n)
    cls_target = (x1 + x2 > 0.0).astype(int)
    reg_target = 3.0 * x1 + 1.5 * x2 + rng.normal(0.0, 0.2, size=n)

    df_cls = pd.DataFrame({"x1": x1, "x2": x2, "target": cls_target})
    splits = split_dataset(df_cls, strategy="stratified", stratify_column="target", seed=42)
    c_res = RealVsSyntheticEvaluator(seed=42).evaluate(splits.test, splits.train)
    assert 0.3 <= c_res["mean_roc_auc"] <= 0.75

    u_cls = UtilityEvaluator(seed=42).evaluate(
        train_real=splits.train,
        test_real=splits.test,
        synthetic_data=splits.train.sample(frac=1.0, random_state=1),
        target_column="target",
        task_type="classification",
    )
    assert u_cls["task_type"] == "classification"
    assert u_cls["summary"]["TRTR_mean_macro_f1"] > 0.85
    assert u_cls["summary"]["TSTR_mean_macro_f1"] > 0.85

    df_reg = pd.DataFrame({"x1": x1, "x2": x2, "y": reg_target})
    s_reg = split_dataset(df_reg, strategy="random", seed=42)
    u_reg = UtilityEvaluator(seed=42).evaluate(
        train_real=s_reg.train,
        test_real=s_reg.test,
        synthetic_data=s_reg.train.copy(),
        target_column="y",
        task_type="regression",
    )
    assert u_reg["task_type"] == "regression"
    assert u_reg["summary"]["TRTR_mean_r2"] > 0.9


def test_hand_calculated_memorization_and_privacy_metrics() -> None:
    # Hand-verifiable 2-feature dataset: train rows [0,0], [10,10]; synthetic [0,0] (exact), [2,2] (d1=0.2, d2=0.8 -> NNDR=0.25)
    train_df = pd.DataFrame({"a": [0.0, 10.0], "b": [0.0, 10.0], "cat": ["rare", "common"]})
    # Make rare category <= 5% in larger frame for rare-category test too
    syn_df = pd.DataFrame({"a": [0.0, 2.0], "b": [0.0, 2.0], "cat": ["rare", "common"]})
    holdout_df = pd.DataFrame({"a": [5.0, 8.0], "b": [5.0, 8.0], "cat": ["common", "common"]})

    mem = MemorizationAnalyzer(close_dcr_threshold=0.05).analyze(
        train_data=train_df, synthetic_data=syn_df, holdout_data=holdout_df
    )
    assert mem["exact_train_matches"] == 1
    assert mem["exact_train_match_rate"] == pytest.approx(0.5)
    assert mem["dcr_min"] == pytest.approx(0.0)
    # Row 1 [2,2,"common"] vs [0,0,"rare"]: (0.2 + 0.2 + 1.0)/3 = 0.466667
    # Mean DCR = 0.5 * (0.0 + 0.466667) = 0.233333
    assert mem["dcr_mean"] == pytest.approx(0.5 * (0.0 + (0.2 + 0.2 + 1.0) / 3.0), abs=1e-4)
    assert len(mem["warnings"]) >= 1

    priv = PrivacyRiskEvaluator(rare_category_threshold=0.5).evaluate(
        train_data=train_df, synthetic_data=syn_df, holdout_data=holdout_df
    )
    assert "membership_inference_indicator" in priv
    assert priv["rare_category_memorization"]["cat"]["rare_exact_reproduction_count"] >= 1
