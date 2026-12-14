"""Downstream Machine Learning utility evaluation (TRTR, TSTR, TRTS, Augmented) & imbalance experiments."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.neighbors import NearestNeighbors
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder

from synthforge.dataset.io import load_dataset
from synthforge.dataset.schema import ColumnType, DatasetSchema
from synthforge.generators.conditional import ConditionalSampler
from synthforge.generators.gan import GANGenerator
from synthforge.generators.vae import VAEGenerator
from synthforge.transforms.transformer import DataTransformer


class UtilityEvaluator:
    """Evaluate downstream ML utility across TRTR, TSTR, TRTS, and Augmented protocols."""

    def __init__(self, *, seed: int = 42, include_mlp: bool = False) -> None:
        self.seed = seed
        self.include_mlp = include_mlp

    def evaluate(
        self,
        *,
        train_real: str | pd.DataFrame | Any,
        test_real: str | pd.DataFrame | Any,
        synthetic_data: str | pd.DataFrame | Any,
        target_column: str,
        task_type: str = "auto",  # "auto" | "classification" | "regression"
        schema: DatasetSchema | None = None,
    ) -> dict[str, Any]:
        tr_real = load_dataset(train_real)
        te_real = load_dataset(test_real)
        syn = load_dataset(synthetic_data)

        if target_column not in tr_real.columns:
            raise ValueError(f"target_column {target_column!r} not found in training dataset.")

        resolved_task = self._infer_task_type(tr_real[target_column], task_type)
        feat_cols = [c for c in tr_real.columns if c != target_column]
        feat_schema = schema or DatasetSchema.infer(tr_real[feat_cols])
        # Exclude identifiers from ML feature matrix
        usable_feat_cols = [
            c
            for c in feat_cols
            if feat_schema.columns.get(c) is None
            or feat_schema.columns[c].dtype != ColumnType.IDENTIFIER
        ]
        feat_schema = DatasetSchema.infer(tr_real[usable_feat_cols])

        augmented = pd.concat([tr_real, syn], ignore_index=True)

        protocols = {
            "TRTR": (tr_real, te_real),
            "TSTR": (syn, te_real),
            "TRTS": (tr_real, syn),
            "Augmented": (augmented, te_real),
        }

        protocol_results: dict[str, Any] = {}
        for proto_name, (fit_df, eval_df) in protocols.items():
            # Always fit feature transformer strictly on the training set of each protocol
            tf = DataTransformer(
                numeric_scaler="standard",
                categorical_encoding="onehot",
                add_missing_indicators=True,
                seed=self.seed,
            )
            x_fit = tf.fit_transform(fit_df[usable_feat_cols], schema=feat_schema)
            x_eval = tf.transform(eval_df[usable_feat_cols])

            if resolved_task == "classification":
                protocol_results[proto_name] = self._eval_classification(
                    x_fit=x_fit,
                    y_fit_raw=fit_df[target_column],
                    x_eval=x_eval,
                    y_eval_raw=eval_df[target_column],
                )
            else:
                y_fit = pd.to_numeric(fit_df[target_column], errors="coerce").fillna(0.0).to_numpy(float)
                y_eval = pd.to_numeric(eval_df[target_column], errors="coerce").fillna(0.0).to_numpy(float)
                protocol_results[proto_name] = self._eval_regression(
                    x_fit=x_fit, y_fit=y_fit, x_eval=x_eval, y_eval=y_eval
                )

        summary = self._summarize_protocols(protocol_results, resolved_task)
        return {
            "task_type": resolved_task,
            "target_column": target_column,
            "train_real_rows": int(len(tr_real)),
            "test_real_rows": int(len(te_real)),
            "synthetic_rows": int(len(syn)),
            "protocols": protocol_results,
            "summary": summary,
            "note": (
                "All protocols share the identical held-out real test set (except TRTS) and "
                "comparable model budgets. Adding synthetic rows in Augmented training does not "
                "automatically guarantee improved generalization."
            ),
        }

    def _infer_task_type(self, target: pd.Series, requested: str) -> str:
        req = requested.lower().strip()
        if req in {"classification", "regression"}:
            return req
        if pd.api.types.is_bool_dtype(target) or pd.api.types.is_object_dtype(target) or pd.api.types.is_string_dtype(target):
            return "classification"
        if target.nunique(dropna=True) <= 20:
            return "classification"
        return "regression"

    def _eval_classification(
        self,
        *,
        x_fit: np.ndarray,
        y_fit_raw: pd.Series,
        x_eval: np.ndarray,
        y_eval_raw: pd.Series,
    ) -> dict[str, dict[str, float]]:
        le = LabelEncoder()
        combined_classes = sorted(
            set(y_fit_raw.astype(str).unique()) | set(y_eval_raw.astype(str).unique())
        )
        le.fit(combined_classes)
        y_fit = le.transform(y_fit_raw.astype(str))
        y_eval = le.transform(y_eval_raw.astype(str))
        n_classes = len(le.classes_)

        models: dict[str, Any] = {
            "logistic_regression": LogisticRegression(max_iter=1000, random_state=self.seed),
            "random_forest": RandomForestClassifier(
                n_estimators=100, max_depth=10, random_state=self.seed, n_jobs=-1
            ),
            "gradient_boosting": GradientBoostingClassifier(
                n_estimators=100, random_state=self.seed
            ),
        }
        if self.include_mlp:
            models["mlp"] = MLPClassifier(
                hidden_layer_sizes=(64, 32), max_iter=200, random_state=self.seed
            )

        out: dict[str, dict[str, float]] = {}
        unique_fit_classes = np.unique(y_fit)
        for name, clf in models.items():
            if len(unique_fit_classes) < 2:
                out[name] = {
                    "accuracy": 0.0,
                    "macro_f1": 0.0,
                    "precision_macro": 0.0,
                    "recall_macro": 0.0,
                    "roc_auc": 0.5,
                }
                continue
            clf.fit(x_fit, y_fit)
            preds = clf.predict(x_eval)
            metrics: dict[str, float] = {
                "accuracy": round(float(accuracy_score(y_eval, preds)), 6),
                "macro_f1": round(float(f1_score(y_eval, preds, average="macro", zero_division=0)), 6),
                "precision_macro": round(
                    float(precision_score(y_eval, preds, average="macro", zero_division=0)), 6
                ),
                "recall_macro": round(
                    float(recall_score(y_eval, preds, average="macro", zero_division=0)), 6
                ),
            }
            roc = None
            if hasattr(clf, "predict_proba") and len(np.unique(y_eval)) >= 2:
                try:
                    probs = clf.predict_proba(x_eval)
                    if n_classes == 2 and probs.shape[1] == 2:
                        roc = float(roc_auc_score(y_eval, probs[:, 1]))
                    elif probs.shape[1] == n_classes and set(np.unique(y_eval)) == set(
                        range(n_classes)
                    ):
                        roc = float(
                            roc_auc_score(y_eval, probs, multi_class="ovr", average="macro")
                        )
                except ValueError:
                    roc = None
            if roc is not None:
                metrics["roc_auc"] = round(roc, 6)
            out[name] = metrics
        return out

    def _eval_regression(
        self,
        *,
        x_fit: np.ndarray,
        y_fit: np.ndarray,
        x_eval: np.ndarray,
        y_eval: np.ndarray,
    ) -> dict[str, dict[str, float]]:
        models = {
            "linear_regression": LinearRegression(),
            "random_forest_regressor": RandomForestRegressor(
                n_estimators=100, max_depth=10, random_state=self.seed, n_jobs=-1
            ),
            "gradient_boosting_regressor": GradientBoostingRegressor(
                n_estimators=100, random_state=self.seed
            ),
        }
        out: dict[str, dict[str, float]] = {}
        for name, reg in models.items():
            reg.fit(x_fit, y_fit)
            preds = reg.predict(x_eval)
            out[name] = {
                "mae": round(float(mean_absolute_error(y_eval, preds)), 6),
                "rmse": round(float(root_mean_squared_error(y_eval, preds)), 6),
                "r2": round(float(r2_score(y_eval, preds)), 6),
            }
        return out

    @staticmethod
    def _summarize_protocols(protocols: dict[str, Any], task_type: str) -> dict[str, Any]:
        primary_key = "macro_f1" if task_type == "classification" else "r2"
        summary: dict[str, Any] = {}
        for proto_name, model_dict in protocols.items():
            vals = [m[primary_key] for m in model_dict.values() if primary_key in m]
            summary[f"{proto_name}_mean_{primary_key}"] = (
                round(float(np.mean(vals)), 6) if vals else 0.0
            )
            if task_type == "classification":
                accs = [m["accuracy"] for m in model_dict.values() if "accuracy" in m]
                summary[f"{proto_name}_mean_accuracy"] = (
                    round(float(np.mean(accs)), 6) if accs else 0.0
                )
            else:
                rmses = [m["rmse"] for m in model_dict.values() if "rmse" in m]
                summary[f"{proto_name}_mean_rmse"] = (
                    round(float(np.mean(rmses)), 6) if rmses else 0.0
                )
        if f"TRTR_mean_{primary_key}" in summary and f"TSTR_mean_{primary_key}" in summary:
            summary["tstr_to_trtr_gap"] = round(
                summary[f"TSTR_mean_{primary_key}"] - summary[f"TRTR_mean_{primary_key}"], 6
            )
        return summary


class ClassImbalanceExperiment:
    """Compare imbalance mitigation strategies strictly on the training split and evaluate on untouched test split."""

    def __init__(self, *, seed: int = 42, epochs: int = 30, device: str = "auto") -> None:
        self.seed = seed
        self.epochs = epochs
        self.device = device

    def run(
        self,
        *,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        target_column: str,
    ) -> dict[str, Any]:
        """Compare original, random oversampling, class weighting, SMOTE, CVAE, and CGAN."""
        counts = train_df[target_column].value_counts()
        minority_label = counts.idxmin()
        majority_count = int(counts.max())
        minority_count = int(counts.min())
        needed_minority = max(0, majority_count - minority_count)

        feat_cols = [c for c in train_df.columns if c != target_column]
        feat_schema = DatasetSchema.infer(train_df[feat_cols])
        usable_cols = [
            c
            for c in feat_cols
            if feat_schema.columns[c].dtype != ColumnType.IDENTIFIER
        ]
        feat_schema = DatasetSchema.infer(train_df[usable_cols])

        strategies: dict[str, tuple[pd.DataFrame, bool]] = {
            "original_imbalanced": (train_df, False),
            "random_oversampling": (
                self._random_oversample(train_df, target_column, minority_label, needed_minority),
                False,
            ),
            "class_weighting": (train_df, True),
        }

        # Numeric SMOTE if usable features are numeric
        all_numeric = all(
            feat_schema.columns[c].dtype
            in {ColumnType.CONTINUOUS, ColumnType.DISCRETE, ColumnType.INTEGER}
            for c in usable_cols
        )
        if all_numeric and minority_count >= 2 and needed_minority > 0:
            smote_df = self._numeric_smote(
                train_df, usable_cols, target_column, minority_label, needed_minority
            )
            strategies["smote"] = (smote_df, False)

        # Conditional VAE augmentation
        if needed_minority > 0:
            cvae = VAEGenerator(
                latent_dim=16,
                hidden_dims=(64, 32),
                epochs=self.epochs,
                conditional_columns=[target_column],
                device=self.device,
                seed=self.seed,
            )
            cvae.fit(train_df, schema=DatasetSchema.infer(train_df, target_column=target_column, overrides={target_column: ColumnType.CATEGORICAL}))
            sampler_vae = ConditionalSampler(cvae, train_df)
            syn_vae = sampler_vae.sample(
                needed_minority, conditions={target_column: minority_label}, seed=self.seed
            ).data
            strategies["conditional_vae"] = (
                pd.concat([train_df, syn_vae], ignore_index=True),
                False,
            )

            cgan = GANGenerator(
                latent_dim=32,
                generator_dims=(64, 64),
                discriminator_dims=(64, 64),
                epochs=self.epochs,
                critic_steps=2,
                conditional_columns=[target_column],
                device=self.device,
                seed=self.seed,
            )
            cgan.fit(train_df, schema=DatasetSchema.infer(train_df, target_column=target_column, overrides={target_column: ColumnType.CATEGORICAL}))
            sampler_gan = ConditionalSampler(cgan, train_df)
            syn_gan = sampler_gan.sample(
                needed_minority, conditions={target_column: minority_label}, seed=self.seed
            ).data
            strategies["conditional_gan"] = (
                pd.concat([train_df, syn_gan], ignore_index=True),
                False,
            )

        le = LabelEncoder()
        le.fit(
            sorted(
                set(train_df[target_column].astype(str).unique())
                | set(test_df[target_column].astype(str).unique())
            )
        )
        y_test = le.transform(test_df[target_column].astype(str))
        min_idx = int(le.transform([str(minority_label)])[0])

        results: dict[str, dict[str, float]] = {}
        for name, (fit_df, balanced_weight) in strategies.items():
            tf = DataTransformer(numeric_scaler="standard", categorical_encoding="onehot", seed=self.seed)
            x_tr = tf.fit_transform(fit_df[usable_cols], schema=feat_schema)
            x_te = tf.transform(test_df[usable_cols])
            y_tr = le.transform(fit_df[target_column].astype(str))

            cw = "balanced" if balanced_weight else None
            rf = RandomForestClassifier(
                n_estimators=100, max_depth=10, class_weight=cw, random_state=self.seed, n_jobs=-1
            )
            lr = LogisticRegression(max_iter=1000, class_weight=cw, random_state=self.seed)

            rf.fit(x_tr, y_tr)
            lr.fit(x_tr, y_tr)
            rf_pred = rf.predict(x_te)
            lr_pred = lr.predict(x_te)

            rf_rec = recall_score(y_test, rf_pred, labels=[min_idx], average=None, zero_division=0)[0]
            lr_rec = recall_score(y_test, lr_pred, labels=[min_idx], average=None, zero_division=0)[0]
            rf_f1 = f1_score(y_test, rf_pred, average="macro", zero_division=0)
            lr_f1 = f1_score(y_test, lr_pred, average="macro", zero_division=0)

            results[name] = {
                "train_rows": int(len(fit_df)),
                "rf_minority_recall": round(float(rf_rec), 6),
                "rf_macro_f1": round(float(rf_f1), 6),
                "lr_minority_recall": round(float(lr_rec), 6),
                "lr_macro_f1": round(float(lr_f1), 6),
                "mean_minority_recall": round(float(0.5 * (rf_rec + lr_rec)), 6),
                "mean_macro_f1": round(float(0.5 * (rf_f1 + lr_f1)), 6),
            }

        return {
            "target_column": target_column,
            "minority_class": str(minority_label),
            "train_minority_count": minority_count,
            "train_majority_count": majority_count,
            "test_rows": int(len(test_df)),
            "strategies": results,
        }

    def _random_oversample(
        self, df: pd.DataFrame, target_col: str, minority_label: Any, n_add: int
    ) -> pd.DataFrame:
        if n_add <= 0:
            return df.copy()
        min_df = df[df[target_col] == minority_label]
        extra = min_df.sample(n=n_add, replace=True, random_state=self.seed)
        return pd.concat([df, extra], ignore_index=True)

    def _numeric_smote(
        self,
        df: pd.DataFrame,
        feature_cols: list[str],
        target_col: str,
        minority_label: Any,
        n_add: int,
    ) -> pd.DataFrame:
        rng = np.random.default_rng(self.seed)
        min_df = df[df[target_col] == minority_label]
        x_min = min_df[feature_cols].to_numpy(dtype=np.float64)
        k = min(5, len(x_min) - 1)
        nn = NearestNeighbors(n_neighbors=k + 1).fit(x_min)
        _, neighbors = nn.kneighbors(x_min)
        syn_rows = np.empty((n_add, len(feature_cols)), dtype=np.float64)
        for i in range(n_add):
            base_idx = int(rng.integers(0, len(x_min)))
            nbr_idx = int(neighbors[base_idx, rng.integers(1, k + 1)])
            alpha = rng.random()
            syn_rows[i] = x_min[base_idx] + alpha * (x_min[nbr_idx] - x_min[base_idx])
        syn_df = pd.DataFrame(syn_rows, columns=feature_cols)
        syn_df[target_col] = minority_label
        # Preserve column order
        syn_df = syn_df[df.columns]
        return pd.concat([df, syn_df], ignore_index=True)
