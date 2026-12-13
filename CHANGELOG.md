# Changelog

## [0.6.0] - TP6 : Paquet installable
- Création du paquet `sentiment_app` (`__init__.py`, `__main__.py`, `cli.py`, `predict.py`) et fichier de compatibilité `src/predict.py`.
- Suppression de `sys.path` dans `api/model.py` (import direct depuis `sentiment_app.predict`).
- Modèle configurable via la variable d'environnement `SENTIMENT_MODELE`.
- Commande `sentiment` (`--version`, `predict`, `serve`, `ui`), construction de la roue `.whl` et vérification hors du dépôt en CI.

## [0.5.0] - TP5 : Interface Streamlit
- Ajout de l'interface `ui/app.py` et du client HTTP `ui/client.py` (avis unitaire, lot CSV, résumé et téléchargement).
- Ajout de `data/avis_exemple.csv`, `tests/test_client.py` et `tests/test_interface.py`.

## [0.4.0] - TP4 : Tests approfondis et qualité
- Validation stricte des textes blancs (`field_validator`), seuil d'abstention `0.60` (`INDETERMINE`) et jeu d'or (`data/jeu_or.csv`).
- Ajout de `tests/test_limites.py`, `tests/test_integration.py`, `tests/test_jeu_or.py`, `ruff`, `mypy`, `pre-commit` et couverture `api/` ≥ 95 %.

## [0.3.0] - TP3 : API FastAPI
- Création de `api/main.py`, `api/model.py`, `api/schemas.py` (`/`, `/health`, `/predict`) et `tests/test_api.py`.

## [0.2.0] - TP2 : Modèle de sentiment
- Génération du jeu de démonstration, entraînement TF-IDF + régression logistique (`src/train.py`), évaluation (`src/evaluate.py`) et `models/metrics.json`.

## [0.1.0] - TP1 : Cadrage et environnement
- Structure du dépôt, environnement virtuel, `.gitignore`, fiches de cadrage et CI initiale.
