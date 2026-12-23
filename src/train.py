#!/usr/bin/env python
"""Entraîne, suit avec MLflow et sauvegarde le modèle de sentiment.

Usage :
  python src/train.py                     # jeu de démonstration (data/demo_reviews.csv)
  python src/train.py --prepared-dir data/prepared
  python src/train.py --ngram-max 3       # essai avec trigrammes
  python src/train.py --allocine          # vrai jeu public : 20 000 avis Allociné

Produit : models/sentiment.joblib et models/metrics.json
"""
from __future__ import annotations

import argparse
import json
import os
from datetime import date
from pathlib import Path
from typing import Any

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

RACINE = Path(__file__).resolve().parents[1]
PARAMS_PATH = RACINE / "params.yaml"
DEMO = RACINE / "data" / "demo_reviews.csv"
DEFAULT_PREPARED_DIR = RACINE / "data" / "prepared"
URL_ALLOCINE = (
    "https://huggingface.co/datasets/tblard/allocine/resolve/main/"
    "allocine/validation-00000-of-00001.parquet"
)
MODELE = RACINE / "models" / "sentiment.joblib"
METRIQUES = RACINE / "models" / "metrics.json"
SEUIL_F1 = 0.85
GRAINE = 42
DEFAULT_EXPERIMENT = "sentiment-tfidf"


def default_tracking_uri() -> str:
    """Retourne l'URI de suivi MLflow configurée ou la base SQLite locale."""
    return os.getenv("MLFLOW_TRACKING_URI") or f"sqlite:///{(RACINE / 'mlflow.db').as_posix()}"


def load_train_params(params_path: Path = PARAMS_PATH) -> dict[str, Any]:
    """Charge les hyperparamètres de la section `train` depuis params.yaml."""
    defaults: dict[str, Any] = {
        "ngram_max": 2,
        "min_df": 2,
        "sublinear_tf": True,
        "max_iter": 1000,
        "C": 1.0,
        "seed": GRAINE,
        "seuil_f1": SEUIL_F1,
    }
    if not params_path.is_file():
        return defaults
    data = yaml.safe_load(params_path.read_text(encoding="utf-8")) or {}
    section = data.get("train", {})
    if not isinstance(section, dict):
        return defaults
    return {**defaults, **section}


def charger(allocine: bool) -> tuple[pd.DataFrame, str]:
    """Charge le jeu de données brut (démo locale ou Allociné)."""
    if allocine:
        df = pd.read_parquet(URL_ALLOCINE)
        df["label"] = df["label"].map({0: "negative", 1: "positive"})
        return df[["review", "label"]].dropna(), "allocine"
    if not DEMO.exists():
        raise SystemExit("data/demo_reviews.csv absent : lancez d'abord python src/make_demo.py")
    return pd.read_csv(DEMO), "demo"


def load_prepared_split(
    prepared_dir: Path,
) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    """Charge les fichiers train.csv et test.csv préparés par src/prepare.py."""
    train_df = pd.read_csv(prepared_dir / "train.csv")
    test_df = pd.read_csv(prepared_dir / "test.csv")
    return train_df["review"], test_df["review"], train_df["label"], test_df["label"]


def validate_hyperparams(ngram_max: int, min_df: int, max_iter: int, c_reg: float) -> None:
    """Valide les hyperparamètres avant l'entraînement."""
    if ngram_max < 1:
        raise ValueError(f"ngram_max doit être >= 1, reçu : {ngram_max}")
    if min_df < 1:
        raise ValueError(f"min_df doit être >= 1, reçu : {min_df}")
    if max_iter < 1:
        raise ValueError(f"max_iter doit être >= 1, reçu : {max_iter}")
    if c_reg <= 0:
        raise ValueError(f"C doit être > 0, reçu : {c_reg}")


def construire_pipeline(
    ngram_max: int = 2,
    min_df: int = 2,
    sublinear_tf: bool = True,
    max_iter: int = 1000,
    c_reg: float = 1.0,
    seed: int = GRAINE,
) -> Pipeline:
    """Vectoriseur et modèle dans un seul objet : la même transformation
    s'applique forcément à l'entraînement et en production."""
    validate_hyperparams(ngram_max=ngram_max, min_df=min_df, max_iter=max_iter, c_reg=c_reg)
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, ngram_max),
                    min_df=min_df,
                    sublinear_tf=sublinear_tf,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    C=c_reg,
                    max_iter=max_iter,
                    class_weight="balanced",
                    random_state=seed,
                ),
            ),
        ]
    )


def train_model(
    *,
    allocine: bool = False,
    prepared_dir: Path | None = None,
    model_path: Path = MODELE,
    metrics_path: Path = METRIQUES,
    ngram_max: int = 2,
    min_df: int = 2,
    sublinear_tf: bool = True,
    max_iter: int = 1000,
    c_reg: float = 1.0,
    seed: int = GRAINE,
    seuil_f1: float = SEUIL_F1,
    experiment_name: str = DEFAULT_EXPERIMENT,
    tracking_uri: str | None = None,
) -> dict[str, Any]:
    """Exécute l'entraînement, exporte le modèle/métriques et journalise dans MLflow."""
    validate_hyperparams(ngram_max=ngram_max, min_df=min_df, max_iter=max_iter, c_reg=c_reg)

    if (
        not allocine
        and prepared_dir is not None
        and (prepared_dir / "train.csv").is_file()
        and (prepared_dir / "test.csv").is_file()
    ):
        X_train, X_test, y_train, y_test = load_prepared_split(prepared_dir)
        source = "demo-prepared"
    else:
        df, source = charger(allocine)
        # Découper AVANT toute transformation : sinon le jeu de test fuite dans l'entraînement
        X_train, X_test, y_train, y_test = train_test_split(
            df["review"], df["label"], test_size=0.2, random_state=seed, stratify=df["label"]
        )

    uri = tracking_uri or default_tracking_uri()
    mlflow.set_tracking_uri(uri)
    if not os.getenv("MLFLOW_RUN_ID"):
        mlflow.set_experiment(experiment_name)

    with mlflow.start_run() as run:
        pipeline = construire_pipeline(
            ngram_max=ngram_max,
            min_df=min_df,
            sublinear_tf=sublinear_tf,
            max_iter=max_iter,
            c_reg=c_reg,
            seed=seed,
        )
        pipeline.fit(X_train, y_train)
        vocab_size = len(pipeline.named_steps["tfidf"].vocabulary_)

        rapport = classification_report(
            y_test, pipeline.predict(X_test), output_dict=True, zero_division=0
        )
        f1 = float(rapport["macro avg"]["f1-score"])
        accuracy = float(rapport["accuracy"])
        recall_neg = float(rapport["negative"]["recall"])

        mlflow.log_params(
            {
                "source": source,
                "ngram_max": ngram_max,
                "min_df": min_df,
                "sublinear_tf": sublinear_tf,
                "max_iter": max_iter,
                "C": c_reg,
                "seed": seed,
                "n_train": len(X_train),
                "n_test": len(X_test),
            }
        )
        mlflow.log_metrics(
            {
                "f1_macro": round(f1, 4),
                "accuracy": round(accuracy, 4),
                "recall_negative": round(recall_neg, 4),
                "vocab_size": float(vocab_size),
            }
        )

        metrics_payload: dict[str, Any] = {
            "source": source,
            "date": date.today().isoformat(),
            "n_train": len(X_train),
            "n_test": len(X_test),
            "f1_macro": round(f1, 4),
            "accuracy": round(accuracy, 4),
            "recall_negative": round(recall_neg, 4),
            "seuil_f1": seuil_f1,
            "ngram_max": ngram_max,
            "C": c_reg,
            "run_id": run.info.run_id,
        }

        model_path.parent.mkdir(parents=True, exist_ok=True)
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(pipeline, model_path)
        metrics_path.write_text(
            json.dumps(metrics_payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        mlflow.log_artifact(str(metrics_path))
        mlflow.sklearn.log_model(pipeline, name="model")

    print(f"Source : {source}, {len(X_train)} train / {len(X_test)} test, vocabulaire : {vocab_size}")
    print(f"F1 macro sur le jeu de test : {f1:.3f} (seuil {seuil_f1})")
    print(f"Run MLflow : {metrics_payload['run_id']}")
    return metrics_payload


def main(argv: list[str] | None = None) -> int:
    params = load_train_params()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allocine", action="store_true", help="utiliser le jeu public Allociné")
    parser.add_argument(
        "--prepared-dir",
        default=str(DEFAULT_PREPARED_DIR),
        help="Dossier contenant train.csv et test.csv",
    )
    parser.add_argument("--ngram-max", type=int, default=int(params["ngram_max"]))
    parser.add_argument("--min-df", type=int, default=int(params["min_df"]))
    parser.add_argument("--max-iter", type=int, default=int(params["max_iter"]))
    parser.add_argument("--C", dest="c_reg", type=float, default=float(params["C"]))
    parser.add_argument("--seed", type=int, default=int(params["seed"]))
    parser.add_argument("--experiment", default=DEFAULT_EXPERIMENT)
    args = parser.parse_args(argv)

    train_model(
        allocine=args.allocine,
        prepared_dir=Path(args.prepared_dir) if args.prepared_dir else None,
        ngram_max=args.ngram_max,
        min_df=args.min_df,
        sublinear_tf=bool(params["sublinear_tf"]),
        max_iter=args.max_iter,
        c_reg=args.c_reg,
        seed=args.seed,
        seuil_f1=float(params["seuil_f1"]),
        experiment_name=args.experiment,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
