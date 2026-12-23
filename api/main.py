"""API FastAPI : routes /v1 protégées, routes historiques /health et /predict, CORS."""

import importlib
import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.exception_handlers import (
    http_exception_handler,
    request_validation_exception_handler,
)
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from api import model
from api.schemas import HealthResponse, PredictRequest, PredictResponse
from api.securite import charger_cles
from api.v1 import router as v1_router

try:
    from api.rag_router import router as rag_router
    from rag.generate import RagPipeline
except ImportError:  # pragma: no cover
    rag_router = None  # type: ignore[assignment]
    RagPipeline = None

try:
    importlib.import_module("dotenv").load_dotenv()
except ImportError:  # pragma: no cover
    pass

logger = logging.getLogger("uvicorn.error")

CODES: dict[int, str] = {
    400: "REQUETE_INVALIDE",
    401: "NON_AUTHENTIFIE",
    403: "ACCES_REFUSE",
    404: "INTROUVABLE",
    405: "METHODE_NON_AUTORISEE",
    422: "ENTREE_INVALIDE",
    500: "ERREUR_INTERNE",
    503: "MODELE_INDISPONIBLE",
}


def _erreur_v1(
    statut: int,
    message: str,
    champs: list[dict[str, str]] | None = None,
    en_tetes: dict[str, str] | None = None,
) -> JSONResponse:
    corps = {
        "erreur": {
            "code": CODES.get(statut, f"HTTP_{statut}"),
            "message": message,
            "champs": champs or [],
        }
    }
    return JSONResponse(corps, status_code=statut, headers=en_tetes)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Charge les clés et le modèle une seule fois, avant la première requête."""
    logger.info("Démarrage de l'API...")
    nb_cles = len(charger_cles())
    if nb_cles == 0:
        logger.warning(
            "Aucune clé dans API_KEYS : les routes /v1 protégées répondront 401"
        )
    app.state.classifier = model.charger_modele()
    logger.info("Modèle chargé : %s ; %d clé(s) d'API", model.MODEL_NAME, nb_cles)
    if RagPipeline is not None:
        app.state.rag = RagPipeline()
        logger.info("Pipeline RAG initialisé")
    yield
    logger.info("Arrêt de l'API")


app = FastAPI(
    title="Sentiment Analysis API",
    description="Classifie le sentiment d'un avis en français. Utilisez les routes /v1, avec une clé d'API.",
    version="1.2.0",
    lifespan=lifespan,
)

_cors_brut = os.environ.get(
    "CORS_ORIGINS", "http://localhost:5500,http://127.0.0.1:5500"
)
CORS_ORIGINS = [origine.strip() for origine in _cors_brut.split(",") if origine.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "X-API-Key"],
)


@app.exception_handler(StarletteHTTPException)
async def erreur_http(request: Request, exc: StarletteHTTPException) -> Response:
    """Sous /v1, le format unique ; ailleurs, le format d'origine de FastAPI, inchangé."""
    if request.url.path.startswith("/v1"):
        headers = dict(exc.headers) if exc.headers else None
        return _erreur_v1(exc.status_code, str(exc.detail), en_tetes=headers)
    return await http_exception_handler(request, exc)


@app.exception_handler(RequestValidationError)
async def erreur_validation(request: Request, exc: RequestValidationError) -> Response:
    if request.url.path.startswith("/v1"):
        champs = [
            {"champ": ".".join(str(x) for x in e["loc"]), "message": e["msg"]}
            for e in exc.errors()
        ]
        return _erreur_v1(422, "Entrée refusée par le contrat de l'API", champs)
    return await request_validation_exception_handler(request, exc)


app.include_router(v1_router)
if rag_router is not None:
    app.include_router(rag_router)


@app.get("/", summary="Accueil")
def racine() -> dict[str, str]:
    return {
        "message": "Sentiment Analysis API",
        "docs": "/docs",
        "health": "/health",
        "v1": "/v1/health",
    }


@app.get("/health", response_model=HealthResponse, summary="Santé de l'API")
def health(request: Request) -> HealthResponse:
    classifier = getattr(request.app.state, "classifier", None)
    if classifier is None:
        raise HTTPException(status_code=503, detail="Modèle non chargé")
    return HealthResponse(status="OK", model=model.MODEL_NAME)


@app.post(
    "/predict",
    response_model=PredictResponse,
    summary="Classifier un texte (dépréciée)",
    deprecated=True,
)
def predict_route(req: PredictRequest, request: Request) -> JSONResponse:
    """Dépréciée : utilisez POST /v1/predict. Conservée pour ne pas casser les clients existants."""
    try:
        classifier = getattr(request.app.state, "classifier", None)
        if classifier is None:
            raise HTTPException(status_code=503, detail="Modèle non chargé")
        resultat = PredictResponse(**model.predict(req.text)).model_dump()
        return JSONResponse(
            content=resultat,
            headers={
                "Deprecation": "true",
                "Link": '</v1/predict>; rel="successor-version"',
            },
        )
    except HTTPException:
        raise
    except Exception:
        logger.exception("Erreur lors de la prédiction")
        raise HTTPException(status_code=500, detail="Erreur interne de l'API") from None


if __name__ == "__main__":  # pragma: no cover
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
