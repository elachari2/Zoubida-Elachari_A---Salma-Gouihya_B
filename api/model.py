"""Raccord entre le paquet sentiment_app et le contrat de l'API."""

import json
from pathlib import Path
from typing import Any, TypedDict

from api.schemas import Label
from sentiment_app.predict import charger_modele as _charger_modele
from sentiment_app.predict import predict as _predict

RACINE = Path(__file__).resolve().parents[1]
METRIQUES = RACINE / "models" / "metrics.json"
MODEL_NAME = "tfidf-logreg (TP2, models/sentiment.joblib)"
SEUIL_ABSTENTION = 0.60
ETIQUETTES_API: dict[str, Label] = {
    "positive": "POSITIVE",
    "negative": "NEGATIVE",
}


class Prediction(TypedDict):
    label: Label
    score: float
    text: str


def charger_modele() -> Any:
    """Charge le modèle via sentiment_app.predict et vérifie ses classes."""
    pipeline = _charger_modele()
    classes = {str(etiquette) for etiquette in pipeline.classes_}
    if classes != set(ETIQUETTES_API):
        raise ValueError(f"Classes du modèle non prises en charge : {sorted(classes)}")
    return pipeline


def lire_metriques() -> dict[str, object]:
    """Lit models/metrics.json s'il existe, sinon renvoie un dictionnaire vide."""
    if not METRIQUES.exists():
        return {}
    data: dict[str, object] = json.loads(METRIQUES.read_text(encoding="utf-8"))
    return data


def predict(texte: str) -> Prediction:
    """Renvoie la prédiction au format attendu par l'API (ou INDETERMINE sous le seuil)."""
    resultat = _predict(texte)
    label = ETIQUETTES_API.get(resultat["label"])
    if label is None:
        raise ValueError(f"Étiquette prédite non prise en charge : {resultat['label']!r}")
    if resultat["score"] < SEUIL_ABSTENTION:
        label = "INDETERMINE"
    return {"label": label, "score": resultat["score"], "text": texte[:100]}
