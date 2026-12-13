# Semaine 6 — Packager l'application

## 1. Ce qui entre dans la roue (et ce qui n'y entre pas)
La roue `sentiment_app-0.6.0-py3-none-any.whl` contient uniquement le code exécutable (`sentiment_app`, `api`, `ui`) et ses métadonnées. Elle n'embarque ni `tests/`, ni `data/`, ni `src/`, ni le modèle `.joblib` : le modèle reste externe et configurable via `SENTIMENT_MODELE`.

## 2. Pourquoi garder `src/predict.py` après le `git mv` ?
Le déplacement via `git mv src/predict.py sentiment_app/predict.py` conserve l'historique Git depuis le TP2 (`git log --follow`). Le fichier de compatibilité `src/predict.py` redirige vers `sentiment_app.predict` afin que `python src/predict.py "..."` et les anciens tests faisant `import predict` continuent de fonctionner sans modification.

## 3. Pourquoi épingler `scikit-learn` (`scikit-learn>=1.5,<1.6` et `scikit-learn==1.5.*`) ?
Un modèle sérialisé avec `joblib` dépend directement de la version interne de `scikit-learn` qui l'a produit. Entraîner le modèle avec une version plus récente (ex. 1.9.1) puis le relire dans la roue avec `scikit-learn 1.5.2` provoque l'erreur :
`AttributeError: 'LogisticRegression' object has no attribute 'multi_class'`.
Épingler `scikit-learn==1.5.*` dans la CI et `>=1.5,<1.6` dans `pyproject.toml` garantit que le modèle est entraîné et relu avec la même version.

## 4. Essais hors du dépôt (T38 à T41)
- `sentiment --version` → `sentiment-app 0.6.0`.
- Hors du dépôt sans `SENTIMENT_MODELE` → message `modèle introuvable ... SENTIMENT_MODELE`, code de sortie `1`.
- Avec `SENTIMENT_MODELE` → `POSITIVE` (`0.777`) sur l'avis positif et `INDETERMINE` (`0.5162`) sur les mots inventés.
- Roue testée hors du dépôt dans la CI (`.github/workflows/ci.yml`) et étiquette Git `v0.6.0` posée.
