# Semaine 3 — API FastAPI

## 1. Pourquoi refuser de démarrer plutôt que répondre 503 ?
Lors de l’essai T20 (sans `models/sentiment.joblib`), `lifespan` lève `FileNotFoundError` et `uvicorn` s’arrête immédiatement (`Application startup failed`). C’est préférable à un démarrage qui répondrait `503` à chaque requête, car une API sans modèle ne pourra jamais rendre de service : échouer dès le démarrage rend le problème visible tout de suite au déploiement (au lieu de laisser tourner un service inutilisable). Le code `503` reste réservé aux indisponibilités passagères ou à un modèle retiré après le démarrage.

## 2. Le double refus du texte vide (Pydantic, puis `predict()`) est-il redondant ?
Non, les deux contrôles ne protègent pas le même point d’entrée :
- Côté API (`PredictRequest` dans `api/schemas.py`), Pydantic rejette immédiatement les entrées invalides (`{"text": ""}`, `{"text": "   "}`, champ absent ou non-chaîne observés en T18) avec un statut HTTP `422` uniforme avant même d’appeler la route.
- Côté modèle (`predict()` dans `src/predict.py`), la vérification `if not isinstance(texte, str) or not texte.strip()` protège aussi tous les appels directs hors HTTP (ligne de commande `python src/predict.py`, scripts Python ou tests unitaires) qui ne passent pas par FastAPI.
