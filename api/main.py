"""API FastAPI : /health, /predict."""

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request

from api import model
from api.schemas import HealthResponse, PredictRequest, PredictResponse


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Charge le modèle au démarrage. Refuse de démarrer s'il manque."""
    app.state.classifier = model.charger_modele()
    yield


app = FastAPI(
    title="Sentiment Analysis API",
    description="Classifie le sentiment d'un avis client en français.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/", summary="Accueil")
def racine() -> dict[str, str]:
    return {
        "message": "Sentiment Analysis API",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health", response_model=HealthResponse, summary="Santé de l'API")
def health(request: Request) -> HealthResponse:
    classifier = getattr(request.app.state, "classifier", None)
    if classifier is None:
        raise HTTPException(status_code=503, detail="Modèle non chargé")
    return HealthResponse(status="OK", model="tfidf-logreg (TP2, models/sentiment.joblib)")


@app.post("/predict", response_model=PredictResponse, summary="Classifier un texte")
def predict_route(req: PredictRequest, request: Request):
    try:
        classifier = getattr(request.app.state, "classifier", None)
        if classifier is None:
            raise HTTPException(status_code=503, detail="Modèle non chargé")
        return model.predict(req.text, classifier)
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(status_code=500, detail="Erreur interne de l'API") from None



if __name__ == "__main__":  # pragma: no cover
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)