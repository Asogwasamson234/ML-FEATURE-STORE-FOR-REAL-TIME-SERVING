"""Generate a reproducible transaction dataset for feature engineering."""

import random
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)

random.seed(42)
base_time = datetime(2026, 12, 1)
rows = []

for customer_id in range(1, 101):
    transaction_count = random.randint(3, 30)
    for _ in range(transaction_count):
        transaction_time = base_time + timedelta(
            days=random.randint(0, 14),
            hours=random.randint(0, 23),
            minutes=random.randint(0, 59),
        )
        rows.append(
            {
                "customer_id": customer_id,
                "transaction_id": f"tx-{len(rows):06d}",
                "amount": round(max(5, random.lognormvariate(3.8, 0.9)), 2),
                "transaction_timestamp": transaction_time,
            }
        )

transactions = pd.DataFrame(rows)
transactions.to_parquet(DATA_DIR / "transactions.parquet", index=False)
print(f"Generated {len(transactions)} transactions for {transactions.customer_id.nunique()} customers")
