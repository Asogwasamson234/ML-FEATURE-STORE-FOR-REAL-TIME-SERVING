"""Serve a prediction using Feast online features from Redis."""

import argparse
from pathlib import Path

import joblib
from feast import FeatureStore

ROOT = Path(__file__).resolve().parents[1]
FEATURE_COLUMNS = [
    "transaction_count",
    "average_amount",
    "maximum_amount",
    "amount_stddev",
    "total_amount",
    "active_days",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--customer-id", type=int, required=True)
    args = parser.parse_args()

    store = FeatureStore(repo_path=str(ROOT / "feature_repo"))
    online = store.get_online_features(
        features=[f"customer_stats:{name}" for name in FEATURE_COLUMNS],
        entity_rows=[{"customer_id": args.customer_id}],
    ).to_dict()

    model_path = ROOT / "models" / "high_value_customer.joblib"
    if not model_path.exists():
        raise SystemExit("Train the model first with: python src/train_model.py")

    model = joblib.load(model_path)
    values = [[online[name][0] for name in FEATURE_COLUMNS]]
    probability = model.predict_proba(values)[0][1]
    print(f"Customer {args.customer_id}: high-value probability = {probability:.3f}")
    print(online)


if __name__ == "__main__":
    main()
