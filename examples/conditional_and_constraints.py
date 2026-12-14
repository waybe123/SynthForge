"""Example demonstrating conditional sampling and constraint repair."""

import numpy as np
import pandas as pd

from synthforge import ConditionalSampler, ConstraintValidator, SyntheticDataGenerator


def main() -> None:
    rng = np.random.default_rng(42)
    n = 400
    segment = rng.choice(["A", "B", "C"], size=n, p=[0.6, 0.3, 0.1])
    base_spend = np.maximum(5.0, rng.normal(40.0, 10.0, size=n))
    total_spend = base_spend + np.maximum(0.0, rng.normal(15.0, 4.0, size=n))
    qty = rng.integers(1, 20, size=n)
    df = pd.DataFrame(
        {
            "segment": segment,
            "base_spend": base_spend,
            "total_spend": total_spend,
            "qty": qty,
        }
    )

    rules = (
        ConstraintValidator()
        .add_non_negative("base_spend")
        .add_integer_only("qty")
        .add_min("qty", 1)
        .add_cross_column("base_spend", "<=", "total_spend")
    )

    gen = SyntheticDataGenerator(
        method="vae",
        constraints=rules,
        conditional_columns=["segment"],
        epochs=25,
        device="cpu",
        seed=42,
    )
    gen.fit(df)

    # Generate 200 records specifically from class/segment "C"
    sampler = ConditionalSampler(gen.generator, df)
    cond_res = sampler.sample(200, conditions={"segment": "C"}, seed=42)
    repaired_df, shift_report = rules.repair(cond_res.data)
    print("Mechanism:", cond_res.mechanism)
    print("Violations after repair:", rules.validate(repaired_df).violation_rate)
    print("Distribution shift report:", shift_report)


if __name__ == "__main__":
    main()
