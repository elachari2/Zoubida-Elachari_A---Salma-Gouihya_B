#!/usr/bin/env python
"""Prédiction unitaire : la fonction que l'API et la commande sentiment appellent.

Usage :
  python src/predict.py "Livraison rapide, très satisfait"
  >>> from sentiment_app.predict import predict ; predict("texte")
"""

import os
import sys
from functools import lru_cache
from pathlib import Path
from typing import TypedDict

import joblib

RACINE = Path(__file__).resolve().parents[1]


def chemin_modele() -> Path:
    """SENTIMENT_MODELE si elle est définie, sinon le modèle entraîné dans le dépôt."""
    return Path(os.environ.get("SENTIMENT_MODELE") or RACINE / "models" / "sentiment.joblib")


MODELE = chemin_modele()


class Resultat(TypedDict):
    label: str
    score: float


@lru_cache(maxsize=1)
def charger_modele():
    """Chargé une seule fois par processus, pas à chaque appel."""
    chemin = Path(os.environ["SENTIMENT_MODELE"]) if os.environ.get("SENTIMENT_MODELE") else MODELE
    if not chemin.exists():
        raise FileNotFoundError(
            f"modèle introuvable : {chemin}. "
            "Lancez python src/train.py, ou indiquez son chemin dans la variable SENTIMENT_MODELE"
        )
    return joblib.load(chemin)


def predict(texte: str) -> Resultat:
    """Renvoie {'label': 'positive'|'negative', 'score': float}."""
    if not isinstance(texte, str) or not texte.strip():
        raise ValueError("texte vide")
    pipeline = charger_modele()
    etiquette = pipeline.predict([texte])[0]
    score = float(pipeline.predict_proba([texte]).max())
    return {"label": str(etiquette), "score": round(score, 4)}


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    resultat = predict(" ".join(sys.argv[1:]))
    print(f"{resultat['label']} (confiance {resultat['score']:.0%})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
