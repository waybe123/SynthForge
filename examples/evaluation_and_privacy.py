"""Example demonstrating quality, classifier, and privacy risk evaluation."""

from sklearn.datasets import load_breast_cancer

from synthforge import (
    PrivacyRiskEvaluator,
    QualityEvaluator,
    RealVsSyntheticEvaluator,
    SyntheticDataGenerator,
    split_dataset,
)


def main() -> None:
    df = load_breast_cancer(as_frame=True).frame
    splits = split_dataset(df, strategy="stratified", stratify_column="target", seed=42)

    copula = SyntheticDataGenerator(method="copula", seed=42)
    copula.fit(splits.train, target_column="target")
    syn = copula.generate(1000, seed=42)

    q = QualityEvaluator().compare(splits.test, syn)
    c = RealVsSyntheticEvaluator().evaluate(splits.test, syn)
    p = PrivacyRiskEvaluator().evaluate(
        train_data=splits.train, synthetic_data=syn, holdout_data=splits.test
    )
    print("Composite Similarity:", q.summary["composite_similarity_score"])
    print("Real-vs-Synthetic ROC-AUC:", c["mean_roc_auc"])
    print("Memorization Indicators:", p["memorization"])


if __name__ == "__main__":
    main()
