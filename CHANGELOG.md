# Changelog

## [0.7.0] - TP7 : RAG local et tableau de bord
- **Pipeline RAG local (`llm/`, `rag/`)** : client Ollama compatible OpenAI (`llm/client.py`), découpage Markdown par titres/fenêtres (`rag/chunking.py`), embeddings hors ligne `granite-embedding-107m-multilingual` et index ChromaDB (`rag/index.py`, `rag/ingest.py`, `rag/retrieve.py`), sortie JSON validée Pydantic (`rag/schemas.py`, `rag/structured.py`), vérification des citations et trois barrières d'abstention (`rag/generate.py`).
- **API & tests** : branchement du routeur `/v1/rag/*` (`/stats`, `/ask`, `/ingest`) dans `api/main.py`, application autonome `api/rag_main.py`, `tests/test_rag.py` (15 tests), `tests/test_api_rag.py` (2 tests), CI GitHub Actions mise à jour avec cache Hugging Face.
- **Évaluation, sécurité et outils** : 17 questions d'évaluation (`data/eval/questions.jsonl`), scripts T0–T5 (`verif_tp7.py`, `scripts/t1..t5`), expérience d'injections (`pieges/TP0_notes_piegees.md`), rapport `docs/RAPPORT_TP7.md` et réponses théoriques `docs/tp7-reponses-q1-q5.md`.
- **Tableau de bord Streamlit** : interface unifiée `dashboard/` (`accueil`, `sentiment`, `rag`) et script de lancement `lancer_tableau.ps1`.

## [Unreleased] - Fusion TP 2 à TP 6 (API v1, Web, Paquet autonome, MLflow/DVC, Docker)
- **TP 2 (API `/v1` et client web)** : authentification par clé `X-API-Key` avec rôles (`utilisateur` / `admin`), format d'erreur homogène `ErreurV1`, configuration CORS, et client web HTML/JS (`web/`) validé par 12 tests Node.js (`web/client.test.mjs`).
- **TP 3 (Streamlit sur `/v1`)** : interface `ui/app.py` et client `ui/client.py` branchés sur `/v1/predict` avec deux graphiques de répartition et distribution des scores.
- **TP 4 (Paquet autonome)** : module `src/sentiment_app/` avec modèle embarqué (`importlib.resources`), `README-PAQUET.md`, `tests/test_paquet.py` et vérificateur `scripts/verifier_livrable.py`.
- **TP 5 (MLflow et DVC)** : suivi des données (`data/demo_reviews.csv.dvc`), pipeline reproductible (`dvc.yaml`, `dvc.lock`, `params.yaml`, `src/prepare.py`, `src/train.py`, `src/promote.py`), `MLproject`, tests TP 5 et `docs/RAPPORT_TP5.md`.
- **TP 6 (Docker et Compose)** : `Dockerfile` multi-étapes (v1/v2/v3), `ui/Dockerfile`, `docker-compose.yml`, `.dockerignore`, `scripts/smoke_test.py`, `tests/test_tp6_conformite.py` et `docs/RAPPORT_TP6.md`.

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
