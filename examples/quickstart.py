"""Quickstart example using SynthForge Python SDK."""

from sklearn.datasets import load_wine

from synthforge import QualityEvaluator, SyntheticDataGenerator, UtilityEvaluator, split_dataset


def main() -> None:
    df = load_wine(as_frame=True).frame
    splits = split_dataset(df, strategy="stratified", stratify_column="target", seed=42)

    generator = SyntheticDataGenerator(
        method="vae",
        latent_dim=16,
        hidden_dims=(64, 32),
        epochs=40,
        device="auto",
        seed=42,
    )
    generator.fit(splits.train, target_column="target", val_data=splits.val)
    synthetic = generator.generate(num_samples=1000, seed=42)

    quality = QualityEvaluator().compare(splits.test, synthetic)
    print("Quality Summary:", quality.summary)

    utility = UtilityEvaluator().evaluate(
        train_real=splits.train,
        test_real=splits.test,
        synthetic_data=synthetic,
        target_column="target",
    )
    print("Utility Summary:", utility["summary"])


if __name__ == "__main__":
    main()
