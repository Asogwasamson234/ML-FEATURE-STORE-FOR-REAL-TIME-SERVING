from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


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
    ):
        assert (ROOT / path).is_file()
