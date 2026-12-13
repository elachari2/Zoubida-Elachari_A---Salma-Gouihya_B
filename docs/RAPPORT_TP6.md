# Rapport TP 6 — Conteneurisation de l'API et déploiement avec Docker Compose

## 1. Mesures réalisées

| Mesure | Valeur observée |
|---|---|
| Contexte Docker **sans** `.dockerignore` (v1) | **> 255 Mo** (> 273 s avant arrêt, incluait `.venv/`, `venv/`, `.env`, `.git/`) |
| Contexte Docker **avec** `.dockerignore` (v2 / v3) | **1,33 ko** (v2) / **6,72 ko** (v3) en **0,1 s** |
| Build v1 à froid | 275,96 s |
| Build v2 à froid | 298,81 s |
| Rebuild v2 après modification d'un commentaire dans `api/main.py` | **3,42 s** (< 5 s, couche `pip install` en `CACHED`) |
| Build v3 (multi-étapes) à froid | 216,49 s |
| Taille `sentiment-api:v1` | **508 Mo** |
| Taille `sentiment-api:v2` (`PIP_NO_CACHE_DIR=1`) | **421 Mo** (-87 Mo) |
| Taille `sentiment-api:v3` (multi-étapes `/opt/venv`) | **432 Mo** (+11 Mo par rapport à v2) |
| Profil MLflow (`--profile tracking`) | Conteneur démarré uniquement avec le profil ; volume nommé `sentiment-app_mlflow-data` conservé après `down` |

## 2. Sortie du test de réception (`python scripts/smoke_test.py`)

```text
[OK] 1. docker compose up --wait (Container sentiment-app-api-1 Healthy, Container sentiment-app-ui-1 Healthy)
[OK] 2. GET /health répond 200 OK
[OK] 3. Modèle chargé dans /health (tfidf-logreg (TP2, models/sentiment.joblib))
[OK] 4. POST /v1/predict positif ({'label': 'POSITIVE', 'score': 0.777, 'text': 'Livraison rapide, produit conforme, très satisfait'})
[OK] 5. POST /v1/predict négatif ({'label': 'NEGATIVE', 'score': 0.7465, 'text': 'Produit cassé et service injoignable, à fuir'})
[OK] 6. POST /v1/predict texte vide -> 422
[OK] 7. Interface Streamlit répond 200
[OK] 8. Utilisateur non root dans api (uid=10001)
[OK] 9. Absence de .env et .venv dans /app

Résultat : 9/9 vérifications réussies
```

- Conformité et API (`pytest -q tests/test_tp6_conformite.py tests/test_v1.py ... --cov=api`) : **61 passed**, couverture `api/` **100 %**, `ruff` et `mypy` sans erreur.

## 3. Réponses aux questions de compréhension

**Q1. Cache.** Dans la v1, `COPY . .` précède `RUN pip install` : modifier un simple commentaire dans `api/main.py` invalide la couche `COPY` et donc toutes les couches suivantes (réinstallation complète). Dans la v2, on copie d'abord `requirements-api.txt` puis on installe les dépendances avant `COPY api ./api` : modifier `api/main.py` réutilise la couche `pip install` en `CACHED` (**3,42 s**). En revanche, modifier `requirements-api.txt` dans la v2 invalide cette couche et relance `pip install`.

**Q2. Réseau.**
- *(a)* Dans un conteneur, `127.0.0.1` désigne l'interface locale du conteneur lui-même : un port publié avec `-p 8000:8000` ne peut pas l'atteindre. Écouter sur `0.0.0.0` accepte les connexions venant de l'extérieur du conteneur.
- *(b)* Sur le réseau Compose `backend`, chaque conteneur a son propre `localhost`. Pour joindre l'API depuis `ui`, il faut utiliser le nom DNS du service Compose : `http://api:8000`.

**Q3. Multi-étapes.** Non : `sentiment-api:v3` (**432 Mo**) est légèrement plus grande que `v2` (**421 Mo**). L'essentiel de l'image vient de `python:3.12-slim` et des bibliothèques scientifiques précompilées (`scipy`, `numpy`, `scikit-learn`), et l'environnement `/opt/venv` ajoute un léger surcoût. Une construction en deux étapes réduit fortement la taille quand l'étape `builder` installe des outils de compilation lourds (`gcc`, `build-essential`, SDK Go/Rust/Node) qu'on ne recopie pas dans l'image `runtime`.

**Q4. Modèle en volume.**
- *Avantages :* on peut mettre à jour le modèle (ex. réentraînement DVC/MLflow) sans reconstruire l'image ; l'image reste plus légère et réutilisable pour plusieurs modèles.
- *Inconvénients :* le conteneur dépend d'un fichier externe présent sur l'hôte (risque de panne au démarrage s'il manque) ; la version du modèle n'est pas figée dans le tag de l'image.
- *Quand l'embarquer dans l'image :* en production distribuée / orchestrée (Kubernetes, Cloud Run, déploiement immuable) où chaque version d'image doit être 100 % autonome et déployable sur n'importe quel nœud sans stockage partagé.

**Q5. Hygiène et secrets.** Sans `.dockerignore` (T3), deux risques concrets apparaissent : (1) le contexte explose (**> 255 Mo** transférés à cause de `.venv/`, `venv/`, `.git/`), ce qui ralentit et alourdit fortement le build ; (2) le fichier `.env` (clés d'API) entre dans l'image et devient lisible par toute personne ayant accès à l'image. Une clé secrète doit être fournie uniquement à l'exécution via `env_file` (`.env` hors Git et hors `.dockerignore`) ou via Docker Secrets / le gestionnaire de secrets de l'hébergeur.

## 4. Difficultés rencontrées et solutions
- **Contexte Docker > 255 Mo en T3 :** causé par l'absence de `.dockerignore` (transfert de `.venv/` et `venv/`). Corrigé avec `.dockerignore` → contexte ramené à **1,33 ko**.
- **Dépendances lourdes dans `requirements.txt` :** le fichier global du semestre incluait `sentence-transformers` (PyTorch). Séparation en `requirements-api.txt` et `requirements-ui.txt` pour ne garder que le nécessaire à l'exécution.
- **Proxy HTTP local sous Windows :** renvoyait un statut `400` sur les appels locaux `127.0.0.1` dans `httpx`. Corrigé en passant `trust_env=False` dans `scripts/smoke_test.py` et les tests clients.

## 5. Répartition du travail du binôme
- **Salma Gouihya (Membre B — branche `feat/salma-api-ui-docker`) :** enrichissement API `/v1` (sécurité, rôles, CORS), migration Streamlit `/v1` + graphiques, conteneurisation complète TP 6 (Dockerfiles v1/v2/v3, `ui/Dockerfile`, `docker-compose.yml`, `smoke_test.py`, tests de conformité, rapport TP 6).
- **Zoubaida Elachari (Membre A — branche `feat/zoubaida-mlflow-dvc-web`) :** TP 5 MLflow & DVC, client web HTML/JS et paquet autonome `1.0.0`.
