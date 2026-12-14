"""Tests unitaires et de validation pour src/train.py."""
from __future__ import annotations

import json
from pathlib import Path

import mlflow
import pytest

import prepare
import train


def _creer_donnees_preparees(root: Path, tmp_path: Path) -> Path:
    demo = root / "data" / "demo_reviews.csv"
    if not demo.is_file():
        pytest.skip("data/demo_reviews.csv absent")
    out_dir = tmp_path / "prepared"
    prepare.prepare_data(demo, out_dir, test_size=0.2, seed=42)
    return out_dir


@pytest.mark.parametrize("ngram_max", [0, -1, -5])
def test_train_valide_ngram_max_inferieur_a_1(tmp_path: Path, ngram_max: int) -> None:
    with pytest.raises(ValueError, match="ngram_max doit être >= 1"):
        train.construire_pipeline(ngram_max=ngram_max)

    with pytest.raises(ValueError, match="ngram_max doit être >= 1"):
        train.train_model(
            ngram_max=ngram_max,
            model_path=tmp_path / "model.joblib",
            metrics_path=tmp_path / "metrics.json",
            tracking_uri=f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}",
        )


def test_train_valide_autres_hyperparametres() -> None:
    with pytest.raises(ValueError, match="min_df"):
        train.construire_pipeline(min_df=0)
    with pytest.raises(ValueError, match="max_iter"):
        train.construire_pipeline(max_iter=0)
    with pytest.raises(ValueError, match="C doit être > 0"):
        train.construire_pipeline(c_reg=0.0)


def test_construire_pipeline_ngram_range() -> None:
    pipe = train.construire_pipeline(ngram_max=3)
    assert pipe.named_steps["tfidf"].ngram_range == (1, 3)


def test_train_avec_donnees_preparees(root: Path, tmp_path: Path) -> None:
    prepared_dir = _creer_donnees_preparees(root, tmp_path)
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    exp_name = "test-train-prepared"
    mlflow.set_tracking_uri(uri)
    mlflow.create_experiment(exp_name, artifact_location=(tmp_path / "mlruns").as_uri())

    model_path = tmp_path / "sentiment.joblib"
    metrics_path = tmp_path / "metrics.json"
    metrics = train.train_model(
        prepared_dir=prepared_dir,
        model_path=model_path,
        metrics_path=metrics_path,
        ngram_max=2,
        experiment_name=exp_name,
        tracking_uri=uri,
    )

    assert model_path.is_file()
    assert metrics_path.is_file()
    saved = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert saved["source"] == "demo-prepared"
    assert saved["f1_macro"] >= 0.85
    assert metrics["run_id"] == saved["run_id"]


def test_train_depuis_csv_brut_sans_prepared_dir(root: Path, tmp_path: Path) -> None:
    if not (root / "data" / "demo_reviews.csv").is_file():
        pytest.skip("data/demo_reviews.csv absent")
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    exp_name = "test-train-raw"
    mlflow.set_tracking_uri(uri)
    mlflow.create_experiment(exp_name, artifact_location=(tmp_path / "mlruns").as_uri())

    metrics = train.train_model(
        prepared_dir=None,
        model_path=tmp_path / "sentiment.joblib",
        metrics_path=tmp_path / "metrics.json",
        ngram_max=2,
        experiment_name=exp_name,
        tracking_uri=uri,
    )
    assert metrics["source"] == "demo"
    assert metrics["n_train"] == 232
    assert metrics["n_test"] == 58
