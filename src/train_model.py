"""Train a model using Feast historical features."""

import random
from pathlib import Path

import pandas as pd
from feast import FeatureStore
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_split
import joblib

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)

FEATURE_COLUMNS = [
    "transaction_count",
    "average_amount",
    "maximum_amount",
    "amount_stddev",
    "total_amount",
    "active_days",
]


def main() -> None:
    random.seed(42)
    store = FeatureStore(repo_path=str(ROOT / "feature_repo"))

    customer_ids = pd.DataFrame({"customer_id": range(1, 101)})
    customer_ids["event_timestamp"] = pd.Timestamp.now(tz="UTC")

    training = store.get_historical_features(
        entity_df=customer_ids,
        features=[f"customer_stats:{name}" for name in FEATURE_COLUMNS],
    ).to_df()

    training["target"] = (
        (training["average_amount"] > training["average_amount"].median()).astype(int)
    )

    x_train, x_test, y_train, y_test = train_split(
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
    joblib.dump(model, MODEL_DIR / "high_value_customer.joblib")
    print(f"Saved model to {MODEL_DIR / 'high_value_customer.joblib'}")


if __name__ == "__main__":
    main()
