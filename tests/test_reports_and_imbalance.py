"""Additional tests for reporting plots, class imbalance experiment, and logging."""

from __future__ import annotations

import numpy as np
import pandas as pd

from synthforge import ClassImbalanceExperiment, ReportGenerator, split_dataset
from synthforge.logging_config import configure_logging, get_logger


def test_logging_configuration() -> None:
    configure_logging("DEBUG")
    logger = get_logger("synthforge.test")
    assert logger.name == "synthforge.test"
    configure_logging("INFO")


def test_class_imbalance_experiment_and_reports(tmp_path) -> None:
    rng = np.random.default_rng(7)
    n = 160
    y = np.array([0] * 135 + [1] * 25)
    x1 = rng.normal(0.0, 1.0, size=n) + y * 1.8
    x2 = rng.normal(0.0, 1.0, size=n) - y * 1.2
    df = pd.DataFrame({"x1": x1, "x2": x2, "cat": rng.choice(["p", "q"], size=n), "target": y})
    num_df = df.drop(columns=["cat"])

    splits = split_dataset(num_df, strategy="stratified", stratify_column="target", seed=42)
    exp = ClassImbalanceExperiment(seed=42, epochs=6, device="cpu")
    res = exp.run(train_df=splits.train, test_df=splits.test, target_column="target")
    assert "original_imbalanced" in res["strategies"]
    assert "conditional_vae" in res["strategies"]
    assert "conditional_gan" in res["strategies"]
    assert "smote" in res["strategies"]

    rg = ReportGenerator(tmp_path / "charts")
    rg.plot_categorical_comparisons(df, df.sample(frac=1.0, random_state=1), ["cat", "target"])
    rg.plot_minority_class_comparison(res)
    rg.plot_training_curves({"vae": [{"epoch": 1.0, "loss": 1.5}, {"epoch": 2.0, "loss": 1.1}]})
    rows = [
        {
            "model": "copula",
            "composite_similarity_score": 0.9,
            "trtr_score": 0.95,
            "tstr_score": 0.85,
            "dcr_p05": 0.1,
            "rows_per_second": 5000.0,
            "peak_ram_mb": 120.0,
            "peak_vram_mb": 0.0,
        }
    ]
    rg.plot_model_comparison_bars(rows)
    rg.plot_memory_consumption(rows)
    rg.save_json({"ok": True})
    rg.save_csv(rows)
    rg.save_markdown("# Test Report")
    assert (tmp_path / "charts" / "model_comparison.png").exists()
    assert (tmp_path / "charts" / "memory_consumption.png").exists()
    assert (tmp_path / "charts" / "minority_class_performance.png").exists()
