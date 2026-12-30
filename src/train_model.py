"""Train a model using Feast historical features."""

from pathlib import Path

import pandas as pd
from feast import FeatureStore
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
import joblib

from feature_config import FEATURE_COLUMNS

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"


def main() -> None:
    labels_path = ROOT / "data" / "customer_labels.parquet"
    if not labels_path.exists():
        raise SystemExit(
            "Generate and engineer data first; missing "
            f"{labels_path}. See the README quick start."
        )

    labels = pd.read_parquet(labels_path)
    if labels["target"].nunique() < 2:
        raise ValueError("Training labels must contain both target classes.")

    store = FeatureStore(repo_path=str(ROOT / "feature_repo"))
    training = store.get_historical_features(
        entity_df=labels,
        features=[f"customer_stats:{name}" for name in FEATURE_COLUMNS],
    ).to_df()

    x_train, x_test, y_train, y_test = train_test_split(
        training[FEATURE_COLUMNS].fillna(0),
        training["target"],
        test_size=0.25,
        random_state=42,
        stratify=training["target"],
    )
    model = LogisticRegression(max_iter=500)
    model.fit(x_train, y_train)

    predictions = model.predict_proba(x_test)[:, 1]
    print(f"Validation ROC-AUC: {roc_auc_score(y_test, predictions):.3f}")
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_DIR / "high_value_customer.joblib")
    print(f"Saved model to {MODEL_DIR / 'high_value_customer.joblib'}")


if __name__ == "__main__":
    main()
