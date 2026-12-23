"""Contrat d'entrée, de sortie et d'erreur de l'API."""

from typing import Literal

from pydantic import BaseModel, Field, field_validator

Label = Literal["POSITIVE", "NEGATIVE", "INDETERMINE"]

MAX_LEN = 2000


class PredictRequest(BaseModel):
    """Requête de prédiction."""

    text: str = Field(
        ...,
        min_length=1,
        max_length=MAX_LEN,
        description="Avis client à analyser",
        examples=["Livraison rapide, produit conforme, très satisfait"],
    )

    @field_validator("text")
    @classmethod
    def text_non_vide(cls, v: str) -> str:
        """Même règle que predict() : un texte vide une fois ses blancs retirés est refusé."""
        if not v.strip():
            raise ValueError("texte vide une fois les blancs retirés")
        return v


class PredictResponse(BaseModel):
    label: Label
    score: float
    text: str


class HealthResponse(BaseModel):
    status: str
    model: str


class ChampInvalide(BaseModel):
    champ: str
    message: str


class DetailErreur(BaseModel):
    code: str = Field(
        ...,
        description="Code stable, à tester côté client : ENTREE_INVALIDE, NON_AUTHENTIFIE...",
    )
    message: str = Field(..., description="Message lisible, susceptible de changer")
    champs: list[ChampInvalide] = Field(default_factory=list)


class ErreurV1(BaseModel):
    """Format unique de toutes les erreurs de /v1."""

    erreur: DetailErreur


class ModeleInfoResponse(BaseModel):
    """Métadonnées du modèle (route réservée au rôle admin)."""

    model: str
    seuil_abstention: float
    metrics: dict[str, object]
