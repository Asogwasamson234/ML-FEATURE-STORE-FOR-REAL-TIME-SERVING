"""Engineer customer features and write them to the Feast offline source."""

from datetime import timedelta
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from feature_config import FEATURE_CUTOFF

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data" / "transactions.parquet"
FEATURES_OUTPUT = ROOT / "data" / "customer_features.parquet"
LABELS_OUTPUT = ROOT / "data" / "customer_labels.parquet"


def main() -> None:
    spark = (
        SparkSession.builder.appName("customer-feature-engineering")
        .master("local[*]")
        .config("spark.sql.session.timeZone", "UTC")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")

    try:
        transactions = spark.read.parquet(str(INPUT))
        cutoff = FEATURE_CUTOFF.replace(tzinfo=None)
        historical = transactions.filter(
            F.col("transaction_timestamp") < F.lit(cutoff)
        )
        features = (
            historical.groupBy("customer_id")
            .agg(
                F.count("*").cast("long").alias("transaction_count"),
                F.avg("amount").cast("float").alias("average_amount"),
                F.max("amount").cast("float").alias("maximum_amount"),
                F.stddev_samp("amount").cast("float").alias("amount_stddev"),
                F.sum("amount").cast("float").alias("total_amount"),
                F.datediff(
                    F.max("transaction_timestamp"),
                    F.min("transaction_timestamp"),
                )
                .cast("long")
                .alias("active_days"),
            )
            .withColumn("feature_timestamp", F.lit(cutoff).cast("timestamp"))
            .withColumn("amount_stddev", F.coalesce("amount_stddev", F.lit(0.0)))
        )

        future = transactions.filter(
            F.col("transaction_timestamp") >= F.lit(cutoff)
        )
        labels = (
            future.groupBy("customer_id")
            .agg(
                F.max(F.when(F.col("amount") > 100, 1).otherwise(0))
                .cast("int")
                .alias("target")
            )
            .withColumn(
                "event_timestamp",
                F.lit(cutoff + timedelta(microseconds=1)).cast("timestamp"),
            )
        )

        features.write.mode("overwrite").parquet(str(FEATURES_OUTPUT))
        labels.write.mode("overwrite").parquet(str(LABELS_OUTPUT))
        print(f"Wrote Feast features to {FEATURES_OUTPUT}")
        print(f"Wrote future outcome labels to {LABELS_OUTPUT}")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
