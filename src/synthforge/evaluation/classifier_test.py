"""Real-vs-Synthetic classifier discriminability evaluation."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split

from synthforge.dataset.io import load_dataset
from synthforge.dataset.schema import DatasetSchema
from synthforge.transforms.transformer import DataTransformer


class RealVsSyntheticEvaluator:
    """Train classifiers to distinguish real (1) vs synthetic (0) records."""

    def __init__(self, *, seed: int = 42, test_size: float = 0.3) -> None:
        self.seed = seed
        self.test_size = test_size

    def evaluate(
        self,
        real_data: str | pd.DataFrame | Any,
        synthetic_data: str | pd.DataFrame | Any,
        *,
        schema: DatasetSchema | None = None,
    ) -> dict[str, Any]:
        real_df = load_dataset(real_data)
        syn_df = load_dataset(synthetic_data)
        active_schema = schema or DatasetSchema.infer(real_df)

        # Balance sample counts cleanly
        n = min(len(real_df), len(syn_df))
        r_bal = real_df.sample(n=n, random_state=self.seed).reset_index(drop=True)
        s_bal = syn_df.sample(n=n, random_state=self.seed + 1).reset_index(drop=True)

        combined = pd.concat([r_bal, s_bal], ignore_index=True)
        labels = np.concatenate([np.ones(n, dtype=int), np.zeros(n, dtype=int)])

        idx_tr, idx_te = train_test_split(
            np.arange(len(combined)),
            test_size=self.test_size,
            random_state=self.seed,
            stratify=labels,
        )

        # Fit transformer only on combined training split to prevent evaluation leakage
        tf = DataTransformer(
            numeric_scaler="standard",
            categorical_encoding="onehot",
            add_missing_indicators=True,
            seed=self.seed,
        )
        x_tr = tf.fit_transform(combined.iloc[idx_tr], schema=active_schema)
        x_te = tf.transform(combined.iloc[idx_te])
        y_tr, y_te = labels[idx_tr], labels[idx_te]

        models = {
            "logistic_regression": LogisticRegression(max_iter=1000, random_state=self.seed),
            "random_forest": RandomForestClassifier(
                n_estimators=100, max_depth=8, random_state=self.seed, n_jobs=-1
            ),
            "gradient_boosting": GradientBoostingClassifier(
                n_estimators=100, random_state=self.seed
            ),
        }

        results: dict[str, dict[str, float]] = {}
        for name, clf in models.items():
            clf.fit(x_tr, y_tr)
            preds = clf.predict(x_te)
            probs = clf.predict_proba(x_te)[:, 1]
            results[name] = {
                "accuracy": round(float(accuracy_score(y_te, preds)), 6),
                "roc_auc": round(float(roc_auc_score(y_te, probs)), 6),
                "precision": round(float(precision_score(y_te, preds, zero_division=0)), 6),
                "recall": round(float(recall_score(y_te, preds, zero_division=0)), 6),
                "f1": round(float(f1_score(y_te, preds, zero_division=0)), 6),
            }

        mean_auc = float(np.mean([v["roc_auc"] for v in results.values()]))
        mean_acc = float(np.mean([v["accuracy"] for v in results.values()]))

        return {
            "balanced_samples_per_class": int(n),
            "classifiers": results,
            "mean_accuracy": round(mean_acc, 6),
            "mean_roc_auc": round(mean_auc, 6),
            "caveat": (
                "Low real-vs-synthetic classifier accuracy or ROC-AUC (~0.50) indicates "
                "distributional similarity under these discriminators, but does NOT prove "
                "that synthetic records are fully realistic or privacy-preserving (for example, "
                "memorized training records also achieve ~0.50 discriminability)."
            ),
        }
