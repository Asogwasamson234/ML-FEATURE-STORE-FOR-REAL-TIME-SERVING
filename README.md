# Machine Learning Feature Store

A local feature store that uses Feast to define reusable ML features, Spark to engineer and batch-ingest training features, and Redis to serve low-latency features consistently for training and production.

## Tools

- Feast
- Apache Spark
- Redis
- Python
- Docker Compose
- scikit-learn

## Problem

Training and production systems often calculate features differently. This project defines features once and retrieves them consistently through:

- **Offline data** for model training
- **Online data** in Redis for real-time inference

## Architecture

```text
Raw customer transactions
        |
        v
Spark feature engineering
        |
        +--> Parquet offline store
        |
        +--> Redis online store
                 |
                 v
Feast get_online_features() or get_historical_features()
                 |
                 v
Training dataset or production model
```

## Project Structure

```text
docker-compose.yml
feature_repo/
  feature_store.yaml
  entities.py
  features.py
src/
  generate_transactions.py
  engineer_features_spark.py
  train_model.py
  serve_prediction.py
tests/
  test_features.py
requirements.txt
.env.example
```

## Feature View

The example predicts whether a customer will make a transaction above $100.

Features include:

- Transaction count
- Average transaction amount
- Maximum transaction amount
- Transaction amount standard deviation
- Total transaction amount
- Active transaction span in days

The entity key is `customer_id`.

## Prerequisites

- Docker Desktop
- Python 3.10+
- Java 17
- Spark installed or available through `spark-submit`

## Quick Start

1. Start Redis:

   ```powershell
   cd C:\Users\hp\Documents\Projects\de\ml-feature-store
   docker compose up -d
   ```

2. Create and activate a virtual environment:

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install -r requirements.txt
   ```

3. Generate raw transactions:

   ```powershell
   python src/generate_transactions.py
   ```

4. Engineer features with Spark:

   ```powershell
   spark-submit src/engineer_features_spark.py
   ```

5. Apply the Feast registry:

   ```powershell
   cd feature_repo
   feast apply
   cd ..
   ```

6. Materialize features to Redis:

   ```powershell
   feast -c feature_repo materialize-incremental 2026-12-15T17:00:00
   ```

7. Train the model using offline features:

   ```powershell
   python src/train_model.py
   ```

8. Serve a prediction using online Redis features:

   ```powershell
   python src/serve_prediction.py --customer-id 42
   ```

## Feast Definitions

`feature_repo/entities.py` defines the customer entity.

`feature_repo/features.py` defines:

- The offline source
- The Redis online store
- Feature schemas
- The feature view

The source for historical queries is Spark-generated Parquet. The online source is Redis populated by `feast materialize`.

## Consistency

Both training and inference use Feast:

- Training calls `get_historical_features()` for point-in-time feature retrieval.
- Inference calls `get_online_features()` for Redis lookups.
- Feature names and schemas come from the same feature view.

## Tests

```powershell
pytest -q
```

## Stop Services

```powershell
docker compose down
```

Remove Redis data:

```powershell
docker compose down -v
```
