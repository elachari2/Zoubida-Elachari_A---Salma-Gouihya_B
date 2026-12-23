"""Raccord entre le paquet sentiment_app et le contrat de l'API."""

import json
import logging
import os
from pathlib import Path
from typing import Any, TypedDict

from api.schemas import Label
from sentiment_app.predict import Resultat
from sentiment_app.predict import charger_modele as _charger_modele
from sentiment_app.predict import predict as _predict_fn

logger = logging.getLogger("uvicorn.error")

RACINE = Path(__file__).resolve().parents[1]
METRIQUES = RACINE / "models" / "metrics.json"
MODEL_PATH = Path(os.getenv("MODEL_PATH", str(RACINE / "models" / "sentiment.joblib")))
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


def _chemin_actif(path: Path | None = None) -> Path | None:
    """Résout le chemin explicite (argument ou variable d'environnement MODEL_PATH)."""
    if path is not None:
        return Path(path)
    env_path = os.getenv("MODEL_PATH")
    if env_path:
        return Path(env_path)
    return None


def charger_modele(path: Path | None = None) -> Any:
    """Charge le modèle via sentiment_app.predict et vérifie ses classes."""
    cible = _chemin_actif(path)
    if cible is not None:
        ancien = os.environ.get("SENTIMENT_MODELE")
        os.environ["SENTIMENT_MODELE"] = str(cible)
        _charger_modele.cache_clear()
        try:
            pipeline = _charger_modele()
        finally:
            if ancien is None:
                os.environ.pop("SENTIMENT_MODELE", None)
            else:
                os.environ["SENTIMENT_MODELE"] = ancien
        chemin_log = cible
    else:
        pipeline = _charger_modele()
        chemin_log = Path(os.getenv("SENTIMENT_MODELE") or MODEL_PATH)

    classes = {str(etiquette) for etiquette in pipeline.classes_}
    if classes != set(ETIQUETTES_API):
        raise ValueError(f"Classes du modèle non prises en charge : {sorted(classes)}")
    logger.info("Modèle chargé depuis %s", chemin_log)
    return pipeline


def load_model(path: Path | None = None) -> Any:
    """Alias TP6 : charge le modèle depuis path ou MODEL_PATH."""
    return charger_modele(path)


def lire_metriques() -> dict[str, object]:
    """Lit models/metrics.json s'il existe, sinon renvoie un dictionnaire vide."""
    if not METRIQUES.exists():
        return {}
    data: dict[str, object] = json.loads(METRIQUES.read_text(encoding="utf-8"))
    return data


def _predict(texte: str) -> Resultat:
    return _predict_fn(texte)


def predict(texte: str) -> Prediction:
    """Renvoie la prédiction au format attendu par l'API (ou INDETERMINE sous le seuil)."""
    resultat = _predict(texte)
    label = ETIQUETTES_API.get(resultat["label"])
    if label is None:
        raise ValueError(f"Étiquette prédite non prise en charge : {resultat['label']!r}")
    if resultat["score"] < SEUIL_ABSTENTION:
        label = "INDETERMINE"
    return {"label": label, "score": resultat["score"], "text": texte[:100]}
