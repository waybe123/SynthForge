"""Command-line interface for SynthForge."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from synthforge.__about__ import __version__
from synthforge.constraints.validator import ConstraintValidator
from synthforge.dataset.io import load_dataset, save_dataset
from synthforge.dataset.schema import DatasetSchema, profile_dataset
from synthforge.dataset.split import split_dataset
from synthforge.evaluation.classifier_test import RealVsSyntheticEvaluator
from synthforge.evaluation.privacy import PrivacyRiskEvaluator
from synthforge.evaluation.quality import QualityEvaluator
from synthforge.evaluation.utility import UtilityEvaluator
from synthforge.generators.conditional import ConditionalSampler
from synthforge.generators.pipeline import SyntheticDataGenerator
from synthforge.hardware import detect_hardware


def _parse_conditions(items: list[str]) -> dict[str, Any]:
    conds: dict[str, Any] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"Condition must be formatted as col=value, got {item!r}.")
        k, v = item.split("=", 1)
        # Try numeric coercion cleanly when appropriate
        try:
            if "." in v:
                conds[k.strip()] = float(v)
            else:
                conds[k.strip()] = int(v)
        except ValueError:
            if v.lower() in {"true", "false"}:
                conds[k.strip()] = v.lower() == "true"
            else:
                conds[k.strip()] = v
    return conds


def _write_or_print(payload: dict[str, Any], output: str | None) -> None:
    text = json.dumps(payload, indent=2, default=str)
    if output:
        out_path = Path(output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text, encoding="utf-8")
        print(f"Wrote report to {out_path}")
    else:
        print(text)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="synthforge",
        description="SynthForge: Synthetic Tabular Data Generation & Evaluation CLI",
    )
    parser.add_argument("--version", action="version", version=f"synthforge {__version__}")

    sub = parser.add_subparsers(dest="command", required=True)

    # inspect
    p_ins = sub.add_parser("inspect", help="Infer schema and profile dataset statistics.")
    p_ins.add_argument("data", help="Input dataset path (.csv, .json, .jsonl, .parquet, .xlsx)")
    p_ins.add_argument("--target", default=None, help="Optional target column name")
    p_ins.add_argument("--output", default=None, help="Optional JSON output path")

    # prepare
    p_prep = sub.add_parser("prepare", help="Split dataset into leak-free train/val/test files.")
    p_prep.add_argument("data", help="Input dataset path")
    p_prep.add_argument("--output-dir", required=True, help="Directory for prepared splits")
    p_prep.add_argument(
        "--strategy",
        default="random",
        choices=["random", "stratified", "group", "chronological"],
    )
    p_prep.add_argument("--stratify-col", default=None)
    p_prep.add_argument("--group-col", default=None)
    p_prep.add_argument("--time-col", default=None)
    p_prep.add_argument("--seed", type=int, default=42)
    p_prep.add_argument("--overwrite", action="store_true")

    # train
    p_tr = sub.add_parser("train", help="Train a synthetic tabular data generator.")
    p_tr.add_argument("data", help="Training dataset path")
    p_tr.add_argument(
        "--method",
        default="copula",
        choices=[
            "independent",
            "empirical",
            "gaussian",
            "categorical_frequency",
            "bootstrap",
            "copula",
            "vae",
            "gan",
        ],
    )
    p_tr.add_argument("--output", default="synthforge_model", help="Output model directory")
    p_tr.add_argument("--epochs", type=int, default=30)
    p_tr.add_argument("--latent-dim", type=int, default=32)
    p_tr.add_argument("--batch-size", type=int, default=None)
    p_tr.add_argument("--device", default="auto")
    p_tr.add_argument("--seed", type=int, default=42)
    p_tr.add_argument("--target", default=None)
    p_tr.add_argument("--conditional-cols", nargs="*", default=None)

    # generate
    p_gen = sub.add_parser("generate", help="Generate synthetic data from a saved model.")
    p_gen.add_argument("model_dir", help="Saved model directory")
    p_gen.add_argument("--samples", type=int, default=1000)
    p_gen.add_argument("--batch-size", type=int, default=10000)
    p_gen.add_argument("--seed", type=int, default=42)
    p_gen.add_argument("--output", required=True, help="Output dataset file")
    p_gen.add_argument(
        "--constraint-strategy", default="none", choices=["none", "repair", "rejection"]
    )
    p_gen.add_argument("--overwrite", action="store_true")

    # conditional
    p_cond = sub.add_parser("conditional", help="Generate conditional synthetic data.")
    p_cond.add_argument("model_dir", help="Saved model directory")
    p_cond.add_argument("--samples", type=int, default=500)
    p_cond.add_argument("--where", nargs="+", required=True, help="Conditions as col=val")
    p_cond.add_argument("--seed", type=int, default=42)
    p_cond.add_argument("--output", required=True)
    p_cond.add_argument("--overwrite", action="store_true")

    # validate
    p_val = sub.add_parser("validate", help="Validate dataset against JSON constraint rules.")
    p_val.add_argument("data", help="Dataset to validate")
    p_val.add_argument("--rules", required=True, help="Path to JSON rules list")
    p_val.add_argument("--repair-output", default=None, help="Optional repaired CSV output")
    p_val.add_argument("--overwrite", action="store_true")

    # evaluate
    p_ev = sub.add_parser("evaluate", help="Evaluate statistical and classifier quality.")
    p_ev.add_argument("real", help="Real reference dataset")
    p_ev.add_argument("synthetic", help="Synthetic dataset")
    p_ev.add_argument("--output", default=None)

    # utility
    p_ut = sub.add_parser("utility", help="Evaluate TRTR/TSTR/TRTS/Augmented ML utility.")
    p_ut.add_argument("train_real", help="Real training dataset")
    p_ut.add_argument("test_real", help="Real held-out test dataset")
    p_ut.add_argument("synthetic", help="Synthetic dataset")
    p_ut.add_argument("--target", required=True, help="Target column name")
    p_ut.add_argument("--task", default="auto", choices=["auto", "classification", "regression"])
    p_ut.add_argument("--output", default=None)

    # privacy
    p_pr = sub.add_parser("privacy", help="Evaluate memorization and privacy risk indicators.")
    p_pr.add_argument("train_real", help="Real training dataset")
    p_pr.add_argument("synthetic", help="Synthetic dataset")
    p_pr.add_argument("--holdout", default=None, help="Optional real holdout dataset")
    p_pr.add_argument("--output", default=None)

    # compare
    p_cmp = sub.add_parser("compare", help="Compare multiple synthetic datasets against real data.")
    p_cmp.add_argument("real", help="Real dataset")
    p_cmp.add_argument("synthetics", nargs="+", help="One or more synthetic datasets")
    p_cmp.add_argument("--output", default=None)

    # benchmark
    p_bm = sub.add_parser("benchmark", help="Run built-in multi-model benchmark suite.")
    p_bm.add_argument("--dataset", default="wine", choices=["wine", "diabetes", "mixed"])
    p_bm.add_argument("--samples", type=int, default=1000)
    p_bm.add_argument("--epochs", type=int, default=20)
    p_bm.add_argument("--device", default="auto")
    p_bm.add_argument("--output-dir", default="benchmark_output")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "inspect":
        df = load_dataset(args.data)
        schema = DatasetSchema.infer(df, target_column=args.target)
        profile = profile_dataset(df, schema=schema)
        profile["hardware"] = detect_hardware().to_dict()
        _write_or_print(profile, args.output)
        return 0

    if args.command == "prepare":
        df = load_dataset(args.data)
        splits = split_dataset(
            df,
            strategy=args.strategy,
            stratify_column=args.stratify_col,
            group_column=args.group_col,
            time_column=args.time_col,
            seed=args.seed,
        )
        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        save_dataset(splits.train, out_dir / "train.csv", overwrite=args.overwrite)
        save_dataset(splits.val, out_dir / "val.csv", overwrite=args.overwrite)
        save_dataset(splits.test, out_dir / "test.csv", overwrite=args.overwrite)
        schema = DatasetSchema.infer(splits.train)
        (out_dir / "schema.json").write_text(
            json.dumps(schema.to_dict(), indent=2), encoding="utf-8"
        )
        print(
            f"Prepared splits in {out_dir}: train={len(splits.train)}, "
            f"val={len(splits.val)}, test={len(splits.test)}"
        )
        return 0

    if args.command == "train":
        kwargs: dict[str, Any] = {}
        if args.method in {"vae", "gan"}:
            kwargs["epochs"] = args.epochs
            kwargs["latent_dim"] = args.latent_dim
            if args.batch_size is not None:
                kwargs["batch_size"] = args.batch_size
            if args.conditional_cols:
                kwargs["conditional_columns"] = args.conditional_cols
        gen = SyntheticDataGenerator(
            method=args.method,
            device=args.device,
            seed=args.seed,
            **kwargs,
        )
        gen.fit(args.data, target_column=args.target)
        saved = gen.save(args.output)
        print(f"Model saved to {saved} | metadata={json.dumps(gen.training_metadata)}")
        return 0

    if args.command == "generate":
        gen = SyntheticDataGenerator.load(args.model_dir)
        df = gen.generate(
            num_samples=args.samples,
            batch_size=args.batch_size,
            seed=args.seed,
            constraint_strategy=args.constraint_strategy,
            output_path=args.output,
            overwrite=args.overwrite,
        )
        print(f"Generated {len(df)} rows -> {args.output} | meta={gen.last_generation_metadata}")
        return 0

    if args.command == "conditional":
        gen = SyntheticDataGenerator.load(args.model_dir)
        conds = _parse_conditions(args.where)
        sampler = ConditionalSampler(gen.generator)
        res = sampler.sample(args.samples, conditions=conds, seed=args.seed)
        save_dataset(res.data, args.output, overwrite=args.overwrite)
        print(
            f"Generated {res.returned_samples} conditional rows ({res.mechanism}) -> {args.output}"
        )
        return 0

    if args.command == "validate":
        df = load_dataset(args.data)
        rules_data = json.loads(Path(args.rules).read_text(encoding="utf-8"))
        validator = ConstraintValidator.from_list(rules_data)
        report = validator.validate(df).to_dict()
        if args.repair_output:
            repaired, impact = validator.repair(df)
            save_dataset(repaired, args.repair_output, overwrite=args.overwrite)
            report["repair_impact"] = impact
        _write_or_print(report, None)
        return 0

    if args.command == "evaluate":
        q_report = QualityEvaluator().compare(args.real, args.synthetic)
        c_report = RealVsSyntheticEvaluator().evaluate(args.real, args.synthetic)
        payload = {"quality": q_report.to_dict(), "classifier_test": c_report}
        _write_or_print(payload, args.output)
        return 0

    if args.command == "utility":
        res = UtilityEvaluator().evaluate(
            train_real=args.train_real,
            test_real=args.test_real,
            synthetic_data=args.synthetic,
            target_column=args.target,
            task_type=args.task,
        )
        _write_or_print(res, args.output)
        return 0

    if args.command == "privacy":
        res = PrivacyRiskEvaluator().evaluate(
            train_data=args.train_real,
            synthetic_data=args.synthetic,
            holdout_data=args.holdout,
        )
        _write_or_print(res, args.output)
        return 0

    if args.command == "compare":
        ev = QualityEvaluator()
        comparisons = {}
        for syn_path in args.synthetics:
            comparisons[syn_path] = ev.compare(args.real, syn_path).summary
        _write_or_print({"comparisons": comparisons}, args.output)
        return 0

    if args.command == "benchmark":
        return _run_cli_benchmark(args)

    return 1


def _run_cli_benchmark(args: argparse.Namespace) -> int:
    import numpy as np
    import pandas as pd
    from sklearn.datasets import load_diabetes, load_wine

    if args.dataset == "wine":
        ds = load_wine(as_frame=True)
        df = ds.frame
        target_col = "target"
        split_mode = "stratified"
    elif args.dataset == "diabetes":
        ds = load_diabetes(as_frame=True)
        df = ds.frame
        target_col = "target"
        split_mode = "random"
    else:
        rng = np.random.default_rng(42)
        n = 600
        seg = rng.choice(["A", "B", "C"], size=n, p=[0.5, 0.3, 0.2])
        x1 = rng.normal(50.0, 10.0, size=n) + np.where(seg == "A", 10.0, 0.0)
        x2 = 0.7 * x1 + rng.normal(0.0, 3.0, size=n)
        df = pd.DataFrame({"segment": seg, "x1": x1, "x2": x2, "target": (x1 + x2 > 110).astype(int)})
        target_col = "target"
        split_mode = "stratified"

    splits = split_dataset(
        df,
        strategy=split_mode,
        stratify_column=target_col if split_mode == "stratified" else None,
        seed=42,
    )
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {}

    for method in ["independent", "copula", "vae", "gan"]:
        kw: dict[str, Any] = {}
        if method in {"vae", "gan"}:
            kw["epochs"] = args.epochs
        gen = SyntheticDataGenerator(method=method, device=args.device, seed=42, **kw)
        gen.fit(splits.train, target_column=target_col, val_data=splits.val)
        syn = gen.generate(args.samples, seed=42)
        q = QualityEvaluator().compare(splits.test, syn).summary
        u = UtilityEvaluator().evaluate(
            train_real=splits.train,
            test_real=splits.test,
            synthetic_data=syn,
            target_column=target_col,
        )["summary"]
        p = PrivacyRiskEvaluator().evaluate(
            train_data=splits.train, synthetic_data=syn, holdout_data=splits.test
        )["memorization"]
        results[method] = {
            "train_meta": gen.training_metadata,
            "gen_meta": gen.last_generation_metadata,
            "quality": q,
            "utility": u,
            "memorization": {k: v for k, v in p.items() if k != "privacy_disclaimer"},
        }

    _write_or_print(results, str(out_dir / "benchmark_results.json"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
