#!/usr/bin/env python
"""Prépare et découpe le jeu d'avis en ensembles d'entraînement et de test.

Usage :
  python src/prepare.py data/demo_reviews.csv
  python src/prepare.py data/demo_reviews.csv --out-dir data/prepared

Produit : data/prepared/train.csv et data/prepared/test.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

RACINE = Path(__file__).resolve().parents[1]
PARAMS_PATH = RACINE / "params.yaml"
DEFAULT_INPUT = RACINE / "data" / "demo_reviews.csv"
DEFAULT_OUT_DIR = RACINE / "data" / "prepared"
VALID_LABELS = {"positive", "negative"}


def load_prepare_params(params_path: Path = PARAMS_PATH) -> dict[str, Any]:
    """Charge les paramètres de la section `prepare` depuis params.yaml."""
    defaults: dict[str, Any] = {"test_size": 0.2, "seed": 42}
    if not params_path.is_file():
        return defaults
    data = yaml.safe_load(params_path.read_text(encoding="utf-8")) or {}
    section = data.get("prepare", {})
    if not isinstance(section, dict):
        return defaults
    return {**defaults, **section}


def prepare_data(
    input_path: Path,
    out_dir: Path,
    test_size: float = 0.2,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Valide, nettoie et découpe le jeu d'avis de façon stratifiée."""
    if not input_path.is_file():
        raise FileNotFoundError(f"Fichier d'entrée introuvable : {input_path}")
    if not 0.0 < test_size < 1.0:
        raise ValueError(f"test_size doit être dans ]0, 1[, reçu : {test_size}")

    df = pd.read_csv(input_path)
    required = {"review", "label"}
    if not required.issubset(df.columns):
        missing = sorted(required - set(df.columns))
        raise ValueError(f"Colonnes manquantes dans {input_path.name} : {missing}")

    cleaned = df[["review", "label"]].dropna().copy()
    cleaned["review"] = cleaned["review"].astype(str).str.strip()
    cleaned["label"] = cleaned["label"].astype(str).str.strip()
    cleaned = cleaned[cleaned["review"] != ""].reset_index(drop=True)

    if cleaned.empty:
        raise ValueError("Aucune ligne valide après nettoyage.")

    unknown_labels = set(cleaned["label"].unique()) - VALID_LABELS
    if unknown_labels:
        raise ValueError(f"Étiquettes inattendues : {sorted(unknown_labels)}")

    train_df, test_df = train_test_split(
        cleaned,
        test_size=test_size,
        random_state=seed,
        stratify=cleaned["label"],
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(out_dir / "train.csv", index=False, encoding="utf-8")
    test_df.to_csv(out_dir / "test.csv", index=False, encoding="utf-8")
    return train_df, test_df


def main(argv: list[str] | None = None) -> int:
    params = load_prepare_params()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "input_csv",
        nargs="?",
        default=str(DEFAULT_INPUT),
        help="Chemin du CSV brut (par défaut : data/demo_reviews.csv)",
    )
    parser.add_argument(
        "--out-dir",
        default=str(DEFAULT_OUT_DIR),
        help="Dossier de sortie pour train.csv et test.csv",
    )
    parser.add_argument("--test-size", type=float, default=float(params["test_size"]))
    parser.add_argument("--seed", type=int, default=int(params["seed"]))
    args = parser.parse_args(argv)

    train_df, test_df = prepare_data(
        input_path=Path(args.input_csv),
        out_dir=Path(args.out_dir),
        test_size=args.test_size,
        seed=args.seed,
    )
    print(
        f"Préparation terminée : {len(train_df)} train, {len(test_df)} test "
        f"(test_size={args.test_size}, seed={args.seed})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
