from pathlib import Path
import sys

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from feature_config import FEATURE_CUTOFF
from generate_transactions import generate_transactions


def test_feature_definitions_exist():
    assert (ROOT / "feature_repo" / "feature_store.yaml").is_file()
    assert (ROOT / "feature_repo" / "entities.py").is_file()
    assert (ROOT / "feature_repo" / "features.py").is_file()


def test_pipeline_scripts_exist():
    for path in (
        "src/generate_transactions.py",
        "src/engineer_features_spark.py",
        "src/train_model.py",
        "src/serve_prediction.py",
        "src/feature_config.py",
    ):
        assert (ROOT / path).is_file()


def test_generated_transactions_have_separate_history_and_outcome_windows():
    transactions = generate_transactions()
    cutoff = pd.Timestamp(FEATURE_CUTOFF)

    history = transactions[transactions["transaction_timestamp"] < cutoff]
    outcome = transactions[transactions["transaction_timestamp"] >= cutoff]

    assert transactions["customer_id"].nunique() == 100
    assert set(history["customer_id"]) == set(outcome["customer_id"])
    labels = outcome.groupby("customer_id")["amount"].apply(
        lambda amounts: (amounts > 100).any()
    )
    assert labels.nunique() == 2
