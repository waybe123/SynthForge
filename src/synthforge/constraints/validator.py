"""Configurable constraint validation, rejection sampling, and deterministic repair."""

from __future__ import annotations

import uuid
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from synthforge.exceptions import ConstraintViolationError


@dataclass
class ConstraintRule:
    """Declarative constraint rule for tabular synthetic data."""

    name: str
    rule_type: str  # min, max, non_negative, integer_only, allowed_values, unique, date_order, cross_column, dependency
    column: str
    params: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ConstraintRule:
        return cls(**data)


@dataclass
class ConstraintReport:
    """Summary of constraint violations across a dataset."""

    total_rows: int
    valid_rows: int
    invalid_rows: int
    violation_rate: float
    rule_violations: dict[str, int]
    invalid_indices: list[int]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ConstraintValidator:
    """Evaluate, filter (rejection sample), or deterministically repair tabular constraints."""

    def __init__(self, rules: list[ConstraintRule] | None = None) -> None:
        self.rules: list[ConstraintRule] = list(rules or [])

    def add_rule(self, rule: ConstraintRule) -> ConstraintValidator:
        self.rules.append(rule)
        return self

    def add_min(self, column: str, min_value: float) -> ConstraintValidator:
        return self.add_rule(
            ConstraintRule(name=f"{column}>={min_value}", rule_type="min", column=column, params={"min_value": min_value})
        )

    def add_max(self, column: str, max_value: float) -> ConstraintValidator:
        return self.add_rule(
            ConstraintRule(name=f"{column}<={max_value}", rule_type="max", column=column, params={"max_value": max_value})
        )

    def add_non_negative(self, column: str) -> ConstraintValidator:
        return self.add_rule(
            ConstraintRule(name=f"{column}>=0", rule_type="non_negative", column=column)
        )

    def add_integer_only(self, column: str) -> ConstraintValidator:
        return self.add_rule(
            ConstraintRule(name=f"{column}_int", rule_type="integer_only", column=column)
        )

    def add_allowed_values(self, column: str, allowed_values: list[Any]) -> ConstraintValidator:
        return self.add_rule(
            ConstraintRule(
                name=f"{column}_allowed",
                rule_type="allowed_values",
                column=column,
                params={"allowed_values": list(allowed_values)},
            )
        )

    def add_unique(self, column: str) -> ConstraintValidator:
        return self.add_rule(
            ConstraintRule(name=f"{column}_unique", rule_type="unique", column=column)
        )

    def add_date_order(
        self, start_column: str, end_column: str, *, allow_equal: bool = True
    ) -> ConstraintValidator:
        return self.add_rule(
            ConstraintRule(
                name=f"{end_column}>={start_column}",
                rule_type="date_order",
                column=end_column,
                params={"start_column": start_column, "allow_equal": allow_equal},
            )
        )

    def add_cross_column(
        self, left_column: str, operator: str, right_column: str
    ) -> ConstraintValidator:
        if operator not in {"<=", "<", ">=", ">", "=="}:
            raise ValueError(f"Unsupported cross-column operator: {operator!r}")
        return self.add_rule(
            ConstraintRule(
                name=f"{left_column}{operator}{right_column}",
                rule_type="cross_column",
                column=left_column,
                params={"operator": operator, "right_column": right_column},
            )
        )

    def add_dependency(
        self,
        if_column: str,
        if_value: Any,
        then_column: str,
        allowed_values: list[Any] | None = None,
        min_value: float | None = None,
        max_value: float | None = None,
    ) -> ConstraintValidator:
        return self.add_rule(
            ConstraintRule(
                name=f"if_{if_column}=={if_value}_then_{then_column}",
                rule_type="dependency",
                column=then_column,
                params={
                    "if_column": if_column,
                    "if_value": if_value,
                    "allowed_values": allowed_values,
                    "min_value": min_value,
                    "max_value": max_value,
                },
            )
        )

    def _rule_mask(self, df: pd.DataFrame, rule: ConstraintRule) -> np.ndarray:
        """Return boolean mask of rows SATISFYING the rule (True = valid)."""
        n = len(df)
        if rule.column not in df.columns:
            return np.zeros(n, dtype=bool)
        s = df[rule.column]

        if rule.rule_type == "min":
            num = pd.to_numeric(s, errors="coerce")
            return (num.isna() | (num >= float(rule.params["min_value"]))).to_numpy(dtype=bool)

        if rule.rule_type == "max":
            num = pd.to_numeric(s, errors="coerce")
            return (num.isna() | (num <= float(rule.params["max_value"]))).to_numpy(dtype=bool)

        if rule.rule_type == "non_negative":
            num = pd.to_numeric(s, errors="coerce")
            return (num.isna() | (num >= 0.0)).to_numpy(dtype=bool)

        if rule.rule_type == "integer_only":
            num = pd.to_numeric(s, errors="coerce")
            vals = num.to_numpy(dtype=float)
            valid = np.isnan(vals) | np.isclose(vals % 1.0, 0.0, atol=1e-9)
            return valid

        if rule.rule_type == "allowed_values":
            allowed = {str(v) for v in rule.params["allowed_values"]}
            return (s.isna() | s.astype(str).isin(allowed)).to_numpy(dtype=bool)

        if rule.rule_type == "unique":
            # First occurrence is valid, duplicates (including repeat nulls) are invalid
            return (~s.duplicated(keep="first")).to_numpy(dtype=bool)

        if rule.rule_type == "date_order":
            start_col = rule.params["start_column"]
            if start_col not in df.columns:
                return np.zeros(n, dtype=bool)
            allow_eq = bool(rule.params.get("allow_equal", True))
            start_dt = pd.to_datetime(df[start_col], errors="coerce")
            end_dt = pd.to_datetime(s, errors="coerce")
            missing_either = start_dt.isna() | end_dt.isna()
            cmp = (end_dt >= start_dt) if allow_eq else (end_dt > start_dt)
            return (missing_either | cmp).to_numpy(dtype=bool)

        if rule.rule_type == "cross_column":
            right_col = rule.params["right_column"]
            if right_col not in df.columns:
                return np.zeros(n, dtype=bool)
            op = rule.params["operator"]
            left = pd.to_numeric(s, errors="coerce")
            right = pd.to_numeric(df[right_col], errors="coerce")
            missing_either = left.isna() | right.isna()
            if op == "<=":
                cmp = left <= right
            elif op == "<":
                cmp = left < right
            elif op == ">=":
                cmp = left >= right
            elif op == ">":
                cmp = left > right
            else:
                cmp = np.isclose(left, right, equal_nan=True)
            return (missing_either | cmp).to_numpy(dtype=bool)

        if rule.rule_type == "dependency":
            if_col = rule.params["if_column"]
            if if_col not in df.columns:
                return np.zeros(n, dtype=bool)
            trigger = df[if_col].astype(str) == str(rule.params["if_value"])
            valid = np.ones(n, dtype=bool)
            if rule.params.get("allowed_values") is not None:
                allowed = {str(v) for v in rule.params["allowed_values"]}
                valid &= (~trigger | s.isna() | s.astype(str).isin(allowed)).to_numpy(dtype=bool)
            if rule.params.get("min_value") is not None:
                num = pd.to_numeric(s, errors="coerce")
                valid &= (~trigger | num.isna() | (num >= float(rule.params["min_value"]))).to_numpy(
                    dtype=bool
                )
            if rule.params.get("max_value") is not None:
                num = pd.to_numeric(s, errors="coerce")
                valid &= (~trigger | num.isna() | (num <= float(rule.params["max_value"]))).to_numpy(
                    dtype=bool
                )
            return valid

        raise ValueError(f"Unsupported constraint rule_type: {rule.rule_type!r}")

    def validate(self, df: pd.DataFrame, *, raise_on_violation: bool = False) -> ConstraintReport:
        """Evaluate all constraints on df and return detailed violation report."""
        n = len(df)
        if not self.rules:
            return ConstraintReport(
                total_rows=n,
                valid_rows=n,
                invalid_rows=0,
                violation_rate=0.0,
                rule_violations={},
                invalid_indices=[],
            )

        all_valid = np.ones(n, dtype=bool)
        rule_violations: dict[str, int] = {}
        for rule in self.rules:
            mask = self._rule_mask(df, rule)
            rule_violations[rule.name] = int(np.sum(~mask))
            all_valid &= mask

        invalid_idx = np.where(~all_valid)[0].tolist()
        invalid_count = len(invalid_idx)
        report = ConstraintReport(
            total_rows=n,
            valid_rows=n - invalid_count,
            invalid_rows=invalid_count,
            violation_rate=round(float(invalid_count / max(1, n)), 6),
            rule_violations=rule_violations,
            invalid_indices=invalid_idx,
        )
        if raise_on_violation and invalid_count > 0:
            raise ConstraintViolationError(
                f"{invalid_count}/{n} rows violated constraints: {rule_violations}"
            )
        return report

    def filter_valid(self, df: pd.DataFrame) -> pd.DataFrame:
        """Keep only rows satisfying all constraints (for rejection sampling)."""
        if not self.rules:
            return df.copy()
        valid = np.ones(len(df), dtype=bool)
        for rule in self.rules:
            valid &= self._rule_mask(df, rule)
        return df.loc[valid].reset_index(drop=True)

    def rejection_sample(
        self,
        sampler_fn: Callable[[int], pd.DataFrame],
        num_samples: int,
        *,
        max_rounds: int = 20,
        oversample_factor: int = 2,
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        """Repeatedly sample and reject constraint-violating rows until num_samples are collected."""
        collected: list[pd.DataFrame] = []
        total_drawn = 0
        total_kept = 0
        rounds = 0

        while total_kept < num_samples and rounds < max_rounds:
            rounds += 1
            needed = num_samples - total_kept
            batch_draw = max(needed, needed * oversample_factor)
            candidate = sampler_fn(batch_draw)
            total_drawn += len(candidate)
            valid = self.filter_valid(candidate)
            if not valid.empty:
                collected.append(valid)
                total_kept += len(valid)

        if total_kept == 0:
            raise ConstraintViolationError(
                f"Rejection sampling produced 0 valid rows after {rounds} rounds ({total_drawn} draws)."
            )

        out = pd.concat(collected, ignore_index=True).iloc[:num_samples].reset_index(drop=True)
        # Re-apply unique constraint check across concatenated batches if needed
        stats_info = {
            "strategy": "rejection_sampling",
            "rounds": rounds,
            "total_drawn": total_drawn,
            "total_valid_kept": len(out),
            "acceptance_rate": round(float(total_kept / max(1, total_drawn)), 6),
            "complete": len(out) >= num_samples,
        }
        return out, stats_info

    def repair(
        self, df: pd.DataFrame, *, seed: int = 42
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        """Deterministically repair constraint violations and measure distribution shift."""
        before = df.copy()
        repaired = df.copy()
        rng = np.random.default_rng(seed)

        for rule in self.rules:
            if rule.column not in repaired.columns:
                continue
            col = rule.column

            if rule.rule_type == "min":
                num = pd.to_numeric(repaired[col], errors="coerce")
                repaired[col] = num.clip(lower=float(rule.params["min_value"]))

            elif rule.rule_type == "max":
                num = pd.to_numeric(repaired[col], errors="coerce")
                repaired[col] = num.clip(upper=float(rule.params["max_value"]))

            elif rule.rule_type == "non_negative":
                num = pd.to_numeric(repaired[col], errors="coerce")
                repaired[col] = num.clip(lower=0.0)

            elif rule.rule_type == "integer_only":
                num = pd.to_numeric(repaired[col], errors="coerce")
                rounded = np.rint(num)
                if num.isna().any():
                    repaired[col] = rounded
                else:
                    repaired[col] = rounded.astype(np.int64)

            elif rule.rule_type == "allowed_values":
                allowed = list(rule.params["allowed_values"])
                allowed_set = {str(v) for v in allowed}
                mask = (~repaired[col].isna()) & (~repaired[col].astype(str).isin(allowed_set))
                if mask.any() and allowed:
                    valid_vals = repaired.loc[~mask, col].dropna().tolist()
                    replacement = valid_vals[0] if valid_vals else allowed[0]
                    repaired.loc[mask, col] = replacement

            elif rule.rule_type == "unique":
                dup_mask = repaired[col].duplicated(keep="first")
                if dup_mask.any():
                    if pd.api.types.is_integer_dtype(repaired[col]):
                        max_id = int(repaired[col].max() or 0)
                        repaired.loc[dup_mask, col] = np.arange(
                            max_id + 1, max_id + 1 + int(dup_mask.sum()), dtype=np.int64
                        )
                    else:
                        new_ids = [
                            str(uuid.UUID(bytes=rng.bytes(16)))
                            for _ in range(int(dup_mask.sum()))
                        ]
                        repaired.loc[dup_mask, col] = new_ids

            elif rule.rule_type == "date_order":
                start_col = rule.params["start_column"]
                if start_col in repaired.columns:
                    allow_eq = bool(rule.params.get("allow_equal", True))
                    s_dt = pd.to_datetime(repaired[start_col], errors="coerce")
                    e_dt = pd.to_datetime(repaired[col], errors="coerce")
                    bad = (s_dt.notna() & e_dt.notna()) & (
                        (e_dt < s_dt) if allow_eq else (e_dt <= s_dt)
                    )
                    if bad.any():
                        delta = pd.Timedelta(seconds=0 if allow_eq else 1)
                        repaired.loc[bad, col] = s_dt.loc[bad] + delta

            elif rule.rule_type == "cross_column":
                right_col = rule.params["right_column"]
                if right_col in repaired.columns:
                    op = rule.params["operator"]
                    left = pd.to_numeric(repaired[col], errors="coerce")
                    right = pd.to_numeric(repaired[right_col], errors="coerce")
                    if op in {"<=", "<"}:
                        bad = left > right if op == "<=" else left >= right
                        eps = 0.0 if op == "<=" else 1e-3
                        repaired.loc[bad, col] = right.loc[bad] - eps
                    elif op in {">=", ">"}:
                        bad = left < right if op == ">=" else left <= right
                        eps = 0.0 if op == ">=" else 1e-3
                        repaired.loc[bad, col] = right.loc[bad] + eps
                    elif op == "==":
                        repaired[col] = right

            elif rule.rule_type == "dependency":
                if_col = rule.params["if_column"]
                if if_col in repaired.columns:
                    trigger = repaired[if_col].astype(str) == str(rule.params["if_value"])
                    if rule.params.get("allowed_values") is not None:
                        allowed = list(rule.params["allowed_values"])
                        allowed_set = {str(v) for v in allowed}
                        bad = trigger & (~repaired[col].isna()) & (
                            ~repaired[col].astype(str).isin(allowed_set)
                        )
                        if bad.any() and allowed:
                            repaired.loc[bad, col] = allowed[0]
                    if rule.params.get("min_value") is not None:
                        num = pd.to_numeric(repaired[col], errors="coerce")
                        min_v = float(rule.params["min_value"])
                        bad = trigger & (num < min_v)
                        repaired.loc[bad, col] = min_v
                    if rule.params.get("max_value") is not None:
                        num = pd.to_numeric(repaired[col], errors="coerce")
                        max_v = float(rule.params["max_value"])
                        bad = trigger & (num > max_v)
                        repaired.loc[bad, col] = max_v

        impact = self.measure_repair_impact(before, repaired)
        return repaired, impact

    @staticmethod
    def measure_repair_impact(before: pd.DataFrame, after: pd.DataFrame) -> dict[str, Any]:
        """Measure distribution shifts introduced by deterministic constraint repair."""
        changed_mask = np.zeros(len(before), dtype=bool)
        for col in before.columns:
            if col not in after.columns:
                continue
            if pd.api.types.is_numeric_dtype(before[col]) and pd.api.types.is_numeric_dtype(
                after[col]
            ):
                b_arr = pd.to_numeric(before[col], errors="coerce").to_numpy(dtype=float)
                a_arr = pd.to_numeric(after[col], errors="coerce").to_numpy(dtype=float)
                changed_mask |= ~np.isclose(b_arr, a_arr, equal_nan=True)
            else:
                changed_mask |= (before[col].astype(str) != after[col].astype(str)).to_numpy(
                    dtype=bool
                )
        changed_rows = int(np.sum(changed_mask))
        numeric_shifts: dict[str, dict[str, float]] = {}
        for col in before.columns:
            if pd.api.types.is_numeric_dtype(before[col]) and pd.api.types.is_numeric_dtype(
                after[col]
            ):
                b = pd.to_numeric(before[col], errors="coerce").dropna().to_numpy(dtype=float)
                a = pd.to_numeric(after[col], errors="coerce").dropna().to_numpy(dtype=float)
                if b.size > 0 and a.size > 0:
                    ks_stat, _ = stats.ks_2samp(b, a)
                    numeric_shifts[col] = {
                        "mean_shift": round(float(np.mean(a) - np.mean(b)), 6),
                        "std_shift": round(float(np.std(a) - np.std(b)), 6),
                        "ks_shift": round(float(ks_stat), 6),
                    }
        return {
            "strategy": "deterministic_repair",
            "rows_modified": changed_rows,
            "row_modification_rate": round(float(changed_rows / max(1, len(before))), 6),
            "numeric_distribution_shifts": numeric_shifts,
        }

    def to_list(self) -> list[dict[str, Any]]:
        return [r.to_dict() for r in self.rules]

    @classmethod
    def from_list(cls, items: list[dict[str, Any]]) -> ConstraintValidator:
        return cls([ConstraintRule.from_dict(item) for item in items])
