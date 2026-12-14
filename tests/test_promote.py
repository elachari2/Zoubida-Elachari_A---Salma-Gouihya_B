"""Tests de promotion et registre MLflow pour src/promote.py."""
from __future__ import annotations

from pathlib import Path

import mlflow
import pytest

import prepare
import promote
import train


def _setup_run(root: Path, tmp_path: Path, exp_name: str, ngram_max: int) -> tuple[str, dict]:
    demo = root / "data" / "demo_reviews.csv"
    if not demo.is_file():
        pytest.skip("data/demo_reviews.csv absent")
    prepared = tmp_path / "prepared"
    if not (prepared / "train.csv").is_file():
        prepare.prepare_data(demo, prepared, test_size=0.2, seed=42)
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    mlflow.set_tracking_uri(uri)
    if mlflow.get_experiment_by_name(exp_name) is None:
        mlflow.create_experiment(exp_name, artifact_location=(tmp_path / "mlruns").as_uri())
    metrics = train.train_model(
        prepared_dir=prepared,
        model_path=tmp_path / f"m_{ngram_max}.joblib",
        metrics_path=tmp_path / f"metrics_{ngram_max}.json",
        ngram_max=ngram_max,
        experiment_name=exp_name,
        tracking_uri=uri,
    )
    return uri, metrics


def test_promote_accepte_modele_au_dessus_du_seuil(root: Path, tmp_path: Path) -> None:
    uri, metrics = _setup_run(root, tmp_path, "test-promote-ok", ngram_max=2)
    res = promote.promote_model(
        run_id=metrics["run_id"],
        model_name="sentiment-test",
        alias="champion",
        min_f1=0.85,
        experiment_name="test-promote-ok",
        tracking_uri=uri,
    )
    assert res["version"] == "1"
    assert res["alias"] == "champion"
    mlflow.set_tracking_uri(uri)
    champion = mlflow.sklearn.load_model("models:/sentiment-test@champion")
    assert champion.predict(["Service impeccable"])[0] == "positive"


def test_promote_refuse_sous_min_f1(root: Path, tmp_path: Path) -> None:
    uri, metrics = _setup_run(root, tmp_path, "test-promote-ko", ngram_max=1)
    assert metrics["f1_macro"] < 0.85
    with pytest.raises(ValueError, match="Promotion refusée"):
        promote.promote_model(
            run_id=metrics["run_id"],
            model_name="sentiment-refus",
            alias="champion",
            min_f1=0.85,
            experiment_name="test-promote-ko",
            tracking_uri=uri,
        )


def test_promote_refuse_experience_absente(tmp_path: Path) -> None:
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    with pytest.raises(ValueError, match="Expérience MLflow introuvable"):
        promote.promote_model(experiment_name="inexistante", tracking_uri=uri)


@pytest.mark.parametrize("min_f1", [-0.1, 1.2])
def test_promote_refuse_min_f1_hors_bornes(tmp_path: Path, min_f1: float) -> None:
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    with pytest.raises(ValueError, match="min_f1"):
        promote.promote_model(min_f1=min_f1, tracking_uri=uri)


def test_promote_cli_codes_de_sortie(monkeypatch, root: Path, tmp_path: Path) -> None:
    uri, metrics = _setup_run(root, tmp_path, "test-promote-cli", ngram_max=2)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)

    code_ok = promote.main(
        [
            "--run-id",
            metrics["run_id"],
            "--model-name",
            "sentiment-cli",
            "--min-f1",
            "0.85",
            "--experiment",
            "test-promote-cli",
        ]
    )
    code_ko = promote.main(
        [
            "--run-id",
            metrics["run_id"],
            "--model-name",
            "sentiment-cli",
            "--min-f1",
            "0.99",
            "--experiment",
            "test-promote-cli",
        ]
    )
    assert code_ok == 0
    assert code_ko == 1
