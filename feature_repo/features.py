from pathlib import Path

from feast import FeatureView, Field
from feast.types import Float32, Int64
from feast.infra.offline_stores.file_source import FileSource
from entities import customer

ROOT = Path(__file__).resolve().parents[1]

customer_stats_source = FileSource(
    path=str(ROOT / "data" / "customer_features.parquet"),
    timestamp_field="feature_timestamp",
)

customer_stats = FeatureView(
    name="customer_stats",
    entities=[customer],
    ttl=None,
    schema=[
        Field(name="transaction_count", dtype=Int64),
        Field(name="average_amount", dtype=Float32),
        Field(name="maximum_amount", dtype=Float32),
        Field(name="amount_stddev", dtype=Float32),
        Field(name="total_amount", dtype=Float32),
        Field(name="active_days", dtype=Int64),
    ],
    source=customer_stats_source,
)
