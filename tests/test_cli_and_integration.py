"""End-to-end integration and CLI tests on real Scikit-learn datasets."""

from __future__ import annotations

import json
import subprocess
import sys

from sklearn.datasets import load_wine

from synthforge import (
    QualityEvaluator,
    ReportGenerator,
    SyntheticDataGenerator,
    UtilityEvaluator,
    split_dataset,
)
from synthforge.cli import main as cli_main


def test_real_wine_end_to_end_pipeline_and_reports(tmp_path) -> None:
    df = load_wine(as_frame=True).frame
    splits = split_dataset(df, strategy="stratified", stratify_column="target", seed=42)

    gen = SyntheticDataGenerator(method="copula", seed=42)
    gen.fit(splits.train, target_column="target")
    syn = gen.generate(300, seed=42)

    q = QualityEvaluator().compare(splits.test, syn)
    assert q.summary["composite_similarity_score"] > 0.7

    u = UtilityEvaluator(seed=42).evaluate(
        train_real=splits.train,
        test_real=splits.test,
        synthetic_data=syn,
        target_column="target",
    )
    assert u["summary"]["TSTR_mean_macro_f1"] > 0.65

    rg = ReportGenerator(tmp_path / "reports")
    rg.plot_numeric_distributions(splits.test, syn, ["alcohol", "malic_acid", "color_intensity"])
    rg.plot_correlation_heatmaps(splits.test, syn, list(df.columns[:6]))
    rg.plot_pca_comparison(splits.test, syn, gen.schema)  # type: ignore[arg-type]
    assert (tmp_path / "reports" / "numeric_distributions.png").exists()
    assert (tmp_path / "reports" / "correlation_heatmaps.png").exists()
    assert (tmp_path / "reports" / "pca_projection.png").exists()


def test_cli_subcommands_end_to_end(tmp_path) -> None:
    df = load_wine(as_frame=True).frame
    raw_csv = tmp_path / "wine.csv"
    df.to_csv(raw_csv, index=False)

    assert cli_main(["inspect", str(raw_csv), "--target", "target", "--output", str(tmp_path / "inspect.json")]) == 0
    assert (tmp_path / "inspect.json").exists()

    prep_dir = tmp_path / "splits"
    assert cli_main(["prepare", str(raw_csv), "--output-dir", str(prep_dir), "--strategy", "stratified", "--stratify-col", "target"]) == 0
    assert (prep_dir / "train.csv").exists()

    model_dir = tmp_path / "model"
    assert cli_main(["train", str(prep_dir / "train.csv"), "--method", "copula", "--output", str(model_dir), "--target", "target"]) == 0
    assert (model_dir / "checksums.sha256").exists()

    syn_csv = tmp_path / "syn.csv"
    assert cli_main(["generate", str(model_dir), "--samples", "120", "--output", str(syn_csv)]) == 0
    assert syn_csv.exists()

    cond_csv = tmp_path / "cond.csv"
    assert cli_main(["conditional", str(model_dir), "--samples", "20", "--where", "target=0", "--output", str(cond_csv)]) == 0
    assert cond_csv.exists()

    rules_json = tmp_path / "rules.json"
    rules_json.write_text(
        json.dumps([{"name": "alc_pos", "rule_type": "non_negative", "column": "alcohol", "params": {}}]),
        encoding="utf-8",
    )
    assert cli_main(["validate", str(syn_csv), "--rules", str(rules_json)]) == 0
    assert cli_main(["evaluate", str(prep_dir / "test.csv"), str(syn_csv), "--output", str(tmp_path / "eval.json")]) == 0
    assert cli_main(["utility", str(prep_dir / "train.csv"), str(prep_dir / "test.csv"), str(syn_csv), "--target", "target", "--output", str(tmp_path / "util.json")]) == 0
    assert cli_main(["privacy", str(prep_dir / "train.csv"), str(syn_csv), "--holdout", str(prep_dir / "test.csv"), "--output", str(tmp_path / "priv.json")]) == 0
    assert cli_main(["compare", str(prep_dir / "test.csv"), str(syn_csv), "--output", str(tmp_path / "cmp.json")]) == 0

    # Verify --version via subprocess CLI entrypoint
    proc = subprocess.run(
        [sys.executable, "-m", "synthforge.cli", "--version"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "synthforge 1.0.0" in proc.stdout
