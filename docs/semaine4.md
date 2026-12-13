# Semaine 4 — Tests approfondis et qualité

## 1. Mesures de départ (T21)
- **pytest** : 71 passed, 4 xfailed, 0 failed.
- **Couverture `api/`** : 89 % (`api/main.py` 78 %, `api/model.py` 95 %, `api/schemas.py` 100 %).
- **ruff** : 11 remarques (F841, F401, B905, E741, I001).
- **mypy** : `Success: no issues found in 3 source files.`

## 2. Contrat d'entrée (T22, T23)
- Ajout d'un `field_validator` dans `api/schemas.py` pour refuser les textes composés uniquement d'espaces avec un `422` en liste (même règle que `predict()`).
- `tests/test_limites.py` (8 cas limites + 2 propriétés Hypothesis) : `10 passed`.

## 3. Abstention (T24)
- Seuil fixé à `SEUIL_ABSTENTION = 0.60` dans `api/model.py` d'après `src/courbe_seuil.py`.
- Sur un texte inconnu (`"xqzvb wlkptr grombu"`), l'API renvoie `INDETERMINE` avec le score `0.5162`.

## 4. Jeu d'or (T25)
- 20 avis rédigés par le binôme (dont 5 difficiles : négation, ironie).
- `python src/bilan_jeu_or.py` : `Bilan sur 20 avis : abstention 3, erreur franche déclarée 4, juste 13`.
- 4 erreurs connues déclarées en `xfail(strict=True)` (lignes 4, 10, 12, 19) → `17 passed, 4 xfailed`.

## 5. Intégration, qualité et CI (T26, T27)
- `tests/test_integration.py` (6 tests) : démarrage réel, modèle absent, `503` si modèle retiré, pannes en `500` sans fuite d'erreur interne, refus d'étiquettes inconnues.
- Contrat typé (`Literal`, `TypedDict`), `ruff check .` et `mypy api` sans erreur, couverture `api/` à **97 %** (≥ 95 %).
- Crochet `pre-commit` activé et contrôles exécutés en CI (`.github/workflows/ci.yml`).
