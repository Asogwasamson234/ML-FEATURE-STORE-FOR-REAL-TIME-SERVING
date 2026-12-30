"""Serve a prediction using Feast online features from Redis."""

import argparse
from pathlib import Path

import joblib
from feast import FeatureStore

from feature_config import FEATURE_COLUMNS

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--customer-id", type=int, required=True)
    args = parser.parse_args()

    model_path = ROOT / "models" / "high_value_customer.joblib"
    if not model_path.exists():
        raise SystemExit("Train the model first with: python src/train_model.py")

    store = FeatureStore(repo_path=str(ROOT / "feature_repo"))
    online = store.get_online_features(
        features=[f"customer_stats:{name}" for name in FEATURE_COLUMNS],
        entity_rows=[{"customer_id": args.customer_id}],
    ).to_dict()
    values = [online[name][0] for name in FEATURE_COLUMNS]
    missing = [name for name, value in zip(FEATURE_COLUMNS, values) if value is None]
    if missing:
        raise ValueError(
            f"No online values for customer {args.customer_id}: "
            f"{', '.join(missing)}. Materialize features first."
        )

    model = joblib.load(model_path)
    probability = model.predict_proba([values])[0][1]
    print(f"Customer {args.customer_id}: high-value probability = {probability:.3f}")
    print(online)


if __name__ == "__main__":
    main()
