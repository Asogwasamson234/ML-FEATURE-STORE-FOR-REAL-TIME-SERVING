"""Engineer customer features and write them to the Feast offline source."""

from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data" / "transactions.parquet"
OUTPUT = ROOT / "data" / "customer_features.parquet"


def main() -> None:
    spark = (
        SparkSession.builder.appName("customer-feature-engineering")
        .config("spark.sql.session.timeZone", "UTC")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")

    transactions = spark.read.parquet(str(INPUT))
    features = (
        transactions.groupBy("customer_id")
        .agg(
            F.count("*").cast("long").alias("transaction_count"),
            F.avg("amount").cast("float").alias("average_amount"),
            F.max("amount").cast("float").alias("maximum_amount"),
            F.stddev_samp("amount").cast("float").alias("amount_stddev"),
            F.sum("amount").cast("float").alias("total_amount"),
            F.datediff(F.max("transaction_timestamp"), F.min("transaction_timestamp"))
            .cast("long")
            .alias("active_days"),
        )
        .withColumn("feature_timestamp", F.current_timestamp())
        .withColumn("amount_stddev", F.coalesce("amount_stddev", F.lit(0.0)))
    )

    features.write.mode("overwrite").parquet(str(OUTPUT))
    spark.stop()
    print(f"Wrote features to {OUTPUT}")


if __name__ == "__main__":
    main()
