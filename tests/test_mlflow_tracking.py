"""Tests du suivi MLflow (paramètres, métriques, artefacts et modèle)."""
from __future__ import annotations

from pathlib import Path

import mlflow
import pytest
from mlflow.tracking import MlflowClient

import prepare
import train


def _setup_mlflow(root: Path, tmp_path: Path, exp_name: str) -> tuple[str, Path]:
    demo = root / "data" / "demo_reviews.csv"
    if not demo.is_file():
        pytest.skip("data/demo_reviews.csv absent")
    prepared = tmp_path / "prepared"
    prepare.prepare_data(demo, prepared, test_size=0.2, seed=42)
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    mlflow.set_tracking_uri(uri)
    mlflow.create_experiment(exp_name, artifact_location=(tmp_path / "mlruns").as_uri())
    return uri, prepared


def test_mlflow_enregistre_parametres(root: Path, tmp_path: Path) -> None:
    uri, prepared = _setup_mlflow(root, tmp_path, "test-params")
    res = train.train_model(
        prepared_dir=prepared,
        model_path=tmp_path / "m.joblib",
        metrics_path=tmp_path / "metrics.json",
        ngram_max=2,
        experiment_name="test-params",
        tracking_uri=uri,
    )
    run = MlflowClient(tracking_uri=uri).get_run(res["run_id"])
    assert run.data.params["ngram_max"] == "2"
    assert run.data.params["source"] == "demo-prepared"
    assert run.data.params["n_train"] == "232"


def test_mlflow_enregistre_metriques(root: Path, tmp_path: Path) -> None:
    uri, prepared = _setup_mlflow(root, tmp_path, "test-metrics")
    res = train.train_model(
        prepared_dir=prepared,
        model_path=tmp_path / "m.joblib",
        metrics_path=tmp_path / "metrics.json",
        ngram_max=2,
        experiment_name="test-metrics",
        tracking_uri=uri,
    )
    run = MlflowClient(tracking_uri=uri).get_run(res["run_id"])
    assert run.data.metrics["f1_macro"] == pytest.approx(res["f1_macro"])
    assert run.data.metrics["accuracy"] == pytest.approx(res["accuracy"])
    assert run.data.metrics["recall_negative"] == pytest.approx(res["recall_negative"])
    assert run.data.metrics["vocab_size"] > 0


def test_mlflow_enregistre_artefact_metrics(root: Path, tmp_path: Path) -> None:
    uri, prepared = _setup_mlflow(root, tmp_path, "test-artifacts")
    res = train.train_model(
        prepared_dir=prepared,
        model_path=tmp_path / "m.joblib",
        metrics_path=tmp_path / "metrics.json",
        experiment_name="test-artifacts",
        tracking_uri=uri,
    )
    artifacts = [a.path for a in MlflowClient(tracking_uri=uri).list_artifacts(res["run_id"])]
    assert "metrics.json" in artifacts


def test_mlflow_enregistre_et_recharge_modele(root: Path, tmp_path: Path) -> None:
    uri, prepared = _setup_mlflow(root, tmp_path, "test-load")
    res = train.train_model(
        prepared_dir=prepared,
        model_path=tmp_path / "m.joblib",
        metrics_path=tmp_path / "metrics.json",
        experiment_name="test-load",
        tracking_uri=uri,
    )
    mlflow.set_tracking_uri(uri)
    loaded = mlflow.sklearn.load_model(f"runs:/{res['run_id']}/model")
    preds = loaded.predict(["Livraison rapide et produit conforme", "Produit cassé, à fuir"])
    assert list(preds) == ["positive", "negative"]


def test_mlflow_compare_plusieurs_essais(root: Path, tmp_path: Path) -> None:
    uri, prepared = _setup_mlflow(root, tmp_path, "test-compare")
    r1 = train.train_model(
        prepared_dir=prepared,
        model_path=tmp_path / "m1.joblib",
        metrics_path=tmp_path / "m1.json",
        ngram_max=1,
        experiment_name="test-compare",
        tracking_uri=uri,
    )
    r2 = train.train_model(
        prepared_dir=prepared,
        model_path=tmp_path / "m2.joblib",
        metrics_path=tmp_path / "m2.json",
        ngram_max=2,
        experiment_name="test-compare",
        tracking_uri=uri,
    )
    assert r2["f1_macro"] > r1["f1_macro"]
