"""Routes versionnées /v1 protégées par clé d'API et rôles."""

import logging
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Request

from api import model
from api.model import Prediction
from api.schemas import (
    ErreurV1,
    HealthResponse,
    ModeleInfoResponse,
    PredictRequest,
    PredictResponse,
)
from api.securite import exiger

logger = logging.getLogger("uvicorn.error")

ERREURS: dict[int | str, dict[str, Any]] = {
    code: {"model": ErreurV1} for code in (401, 403, 422, 500, 503)
}

router = APIRouter(prefix="/v1", tags=["v1"], responses=ERREURS)


def classifier(request: Request) -> Any:
    clf = getattr(request.app.state, "classifier", None)
    if clf is None:
        raise HTTPException(503, "Modèle non chargé")
    return clf


Classifier = Annotated[Any, Depends(classifier)]


@router.get("/health", response_model=HealthResponse, summary="Santé (public)")
def sante(_clf: Classifier) -> dict[str, str]:
    return {"status": "OK", "model": model.MODEL_NAME}


@router.post(
    "/predict",
    response_model=PredictResponse,
    summary="Classer un avis (client, admin)",
    dependencies=[Depends(exiger("client", "admin"))],
)
def predire(corps: PredictRequest, _clf: Classifier) -> Prediction:
    try:
        resultat = model.predict(corps.text)
    except Exception:
        logger.exception("Erreur lors de la prédiction")
        raise HTTPException(500, "Erreur interne du serveur") from None
    # On journalise le verdict, pas le texte : un avis peut contenir des données personnelles
    logger.info("v1 predict -> %s (%.2f)", resultat["label"], resultat["score"])
    return resultat


@router.get(
    "/modele",
    response_model=ModeleInfoResponse,
    summary="Métadonnées du modèle (admin)",
    dependencies=[Depends(exiger("admin"))],
)
def info_modele(_clf: Classifier) -> dict[str, object]:
    return {
        "model": model.MODEL_NAME,
        "seuil_abstention": model.SEUIL_ABSTENTION,
        "metrics": model.lire_metriques(),
    }
