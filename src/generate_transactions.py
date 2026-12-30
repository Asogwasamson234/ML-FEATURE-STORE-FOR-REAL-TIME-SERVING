"""Generate reproducible transaction history and future outcomes."""

import random
from datetime import timedelta
from pathlib import Path

import pandas as pd

from feature_config import FEATURE_CUTOFF

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"


def generate_transactions() -> pd.DataFrame:
    rng = random.Random(42)
    base_time = FEATURE_CUTOFF - timedelta(days=10)
    rows = []

    for customer_id in range(1, 101):
        spending_profile = rng.uniform(0.65, 1.8)
        transaction_windows = (
            (rng.randint(5, 24), 0, 9),
            (rng.randint(2, 8), 10, 14),
        )
        for count, first_day, last_day in transaction_windows:
            for _ in range(count):
                transaction_time = base_time + timedelta(
                    days=rng.randint(first_day, last_day),
                    hours=rng.randint(0, 23),
                    minutes=rng.randint(0, 59),
                )
                amount = max(
                    5,
                    rng.lognormvariate(3.6, 0.65) * spending_profile,
                )
                rows.append(
                    {
                        "customer_id": customer_id,
                        "transaction_id": f"tx-{len(rows):06d}",
                        "amount": round(amount, 2),
                        "transaction_timestamp": transaction_time,
                    }
                )

    return pd.DataFrame(rows)


def main() -> None:
    DATA_DIR.mkdir(exist_ok=True)
    transactions = generate_transactions()
    transactions.to_parquet(DATA_DIR / "transactions.parquet", index=False)
    print(
        f"Generated {len(transactions)} transactions for "
        f"{transactions.customer_id.nunique()} customers"
    )


if __name__ == "__main__":
    main()
