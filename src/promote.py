#!/usr/bin/env python
"""Enregistre et promeut un modèle MLflow vers l'alias @champion si F1 >= min_f1.

Usage :
  python src/promote.py
  python src/promote.py --min-f1 0.85
  python src/promote.py --run-id <RUN_ID>
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any

import mlflow
import yaml
from mlflow.tracking import MlflowClient

RACINE = Path(__file__).resolve().parents[1]
PARAMS_PATH = RACINE / "params.yaml"
DEFAULT_EXPERIMENT = "sentiment-tfidf"


def default_tracking_uri() -> str:
    """Retourne l'URI de suivi MLflow configurée ou la base SQLite locale."""
    return os.getenv("MLFLOW_TRACKING_URI") or f"sqlite:///{(RACINE / 'mlflow.db').as_posix()}"


def load_promote_params(params_path: Path = PARAMS_PATH) -> dict[str, Any]:
    """Charge les paramètres de la section `promote` depuis params.yaml."""
    defaults: dict[str, Any] = {
        "model_name": "sentiment",
        "alias": "champion",
        "min_f1": 0.85,
    }
    if not params_path.is_file():
        return defaults
    data = yaml.safe_load(params_path.read_text(encoding="utf-8")) or {}
    section = data.get("promote", {})
    if not isinstance(section, dict):
        return defaults
    return {**defaults, **section}


def promote_model(
    *,
    run_id: str | None = None,
    model_name: str = "sentiment",
    alias: str = "champion",
    min_f1: float = 0.85,
    experiment_name: str = DEFAULT_EXPERIMENT,
    tracking_uri: str | None = None,
) -> dict[str, Any]:
    """Promeut le run MLflow dans le registre sous `alias` s'il atteint `min_f1`."""
    if not 0.0 <= min_f1 <= 1.0:
        raise ValueError(f"min_f1 doit être dans [0, 1], reçu : {min_f1}")

    uri = tracking_uri or default_tracking_uri()
    mlflow.set_tracking_uri(uri)
    client = MlflowClient(tracking_uri=uri)

    if run_id is None:
        exp = client.get_experiment_by_name(experiment_name)
        if exp is None:
            raise ValueError(f"Expérience MLflow introuvable : {experiment_name}")
        runs = client.search_runs(
            experiment_ids=[exp.experiment_id],
            filter_string="attributes.status = 'FINISHED'",
            order_by=["attributes.start_time DESC"],
            max_results=1,
        )
        if not runs:
            raise ValueError(f"Aucun run terminé trouvé dans l'expérience '{experiment_name}'.")
        run = runs[0]
    else:
        run = client.get_run(run_id)

    f1_macro = run.data.metrics.get("f1_macro")
    if f1_macro is None:
        raise ValueError(f"Métrique 'f1_macro' absente du run {run.info.run_id}.")

    if float(f1_macro) < min_f1:
        raise ValueError(
            f"Promotion refusée pour {run.info.run_id} : "
            f"f1_macro={float(f1_macro):.4f} < min_f1={min_f1:.4f}"
        )

    model_uri = f"runs:/{run.info.run_id}/model"
    mv = mlflow.register_model(model_uri=model_uri, name=model_name)
    client.set_registered_model_alias(name=model_name, alias=alias, version=mv.version)

    return {
        "run_id": run.info.run_id,
        "model_name": model_name,
        "version": str(mv.version),
        "alias": alias,
        "f1_macro": float(f1_macro),
    }


def main(argv: list[str] | None = None) -> int:
    params = load_promote_params()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default=None, help="Identifiant du run MLflow à promouvoir")
    parser.add_argument("--model-name", default=str(params["model_name"]))
    parser.add_argument("--alias", default=str(params["alias"]))
    parser.add_argument("--min-f1", type=float, default=float(params["min_f1"]))
    parser.add_argument("--experiment", default=DEFAULT_EXPERIMENT)
    args = parser.parse_args(argv)

    try:
        res = promote_model(
            run_id=args.run_id,
            model_name=args.model_name,
            alias=args.alias,
            min_f1=args.min_f1,
            experiment_name=args.experiment,
        )
    except Exception as exc:
        print(f"ERREUR : {exc}", file=sys.stderr)
        return 1

    print(
        f"Modèle '{res['model_name']}' v{res['version']} promu avec l'alias "
        f"@{res['alias']} (run={res['run_id']}, f1_macro={res['f1_macro']:.4f})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
