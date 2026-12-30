"""Shared feature-store settings used by the local pipeline."""

from datetime import datetime, timezone

FEATURE_CUTOFF = datetime(2026, 12, 11, tzinfo=timezone.utc)

FEATURE_COLUMNS = [
    "transaction_count",
    "average_amount",
    "maximum_amount",
    "amount_stddev",
    "total_amount",
    "active_days",
]
