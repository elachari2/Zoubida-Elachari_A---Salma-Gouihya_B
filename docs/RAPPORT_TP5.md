# Rapport TP 5 — Suivi des données (DVC) et suivi des expériences (MLflow)

**Membre :** Zoubida Elachari (`feat/zoubaida-mlflow-dvc-web`)

---

## 1. Suivi des données et pipeline reproductible (DVC)

- **Initialisation et stockage distant :** `dvc init`, suivi de `data/demo_reviews.csv` (`290` avis : `145` positifs, `145` négatifs) via `data/demo_reviews.csv.dvc` (MD5 `02c2fbc7fef4364deeac586f9ce2a814`, `24 721` octets), remote local `../dvc-storage` configuré dans `.dvc/config` et poussé avec `dvc push`.
- **Pipeline `dvc.yaml` (2 étapes) :**
  1. `prepare` (`src/prepare.py`) : validation des colonnes (`review`, `label`), nettoyage des chaînes vides, découpage stratifié (`test_size=0.2`, `seed=42`) → `232` avis d'entraînement et `58` avis de test dans `data/prepared/`.
  2. `train` (`src/train.py`) : entraînement du pipeline `TfidfVectorizer` + `LogisticRegression`, suivi MLflow et export de `models/sentiment.joblib` et `models/metrics.json`.

```text
+---------------------------+
| data\demo_reviews.csv.dvc |
+---------------------------+
              *
              *
              *
         +---------+
         | prepare |
         +---------+
              *
              *
              *
          +-------+
          | train |
          +-------+
```

---

## 2. Comparaison des essais MLflow (`ngram_max = 1, 2, 3`)

Suivi exécuté avec `MLFLOW_TRACKING_URI=sqlite:///mlflow.db` dans l'expérience `sentiment-tfidf` :

| Essai | `ngram_max` | Vocabulaire | `f1_macro` | `accuracy` | `recall_negative` | `run_id` | Promotion (`min_f1=0.85`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- | :--- |
| 1 | `1` (unigrammes) | `112` | `0.8098` | `0.8103` | `0.8621` | `2ece5295307c4576abc6e7b5253f3dd0` | Refusée (`0.8098 < 0.8500`, code `1`) |
| 2 | `2` (unigrammes + bigrammes) | `316` | `0.8790` | `0.8793` | `0.9310` | `61b7b0925237414dbe212eee37e50dd4` | Acceptée (`sentiment` v1 `@champion`) |
| 3 | `3` (jusqu'aux trigrammes) | `577` | `0.8790` | `0.8793` | `0.9310` | `37862993091347d1ad54dbb2638baa8d` | Équivalent à `n=2`, plus lourd |

### Choix du modèle et justification de `min_f1 = 0.85`

- **Pourquoi `ngram_max = 2` ?** Les bigrammes font passer le `f1_macro` de `0.8098` (`n=1`) à `0.8790` (`n=2`), car ils capturent des tournures locales et négations essentielles sur les avis mitigés (ex. « pas satisfait », « mais finalement »). Passer à `ngram_max = 3` presque double la taille du vocabulaire (`316` → `577`) sans aucun gain de score (`0.8790`).
- **Pourquoi `min_f1 = 0.85` ?** Ce seuil est aligné sur le contrat qualité du modèle (`SEUIL_F1 = 0.85` dans `src/train.py` et `tests/test_model.py`). Il bloque efficacement un modèle trop simple (`ngram_max=1` à `0.8098`) tout en validant les modèles robustes (`0.8790`).

---

## 3. Registre MLflow, exécution `MLproject` et validation

- **Promotion et blocage (`src/promote.py`) :**
  - `python src/promote.py --min-f1 0.85` sur le run `ngram_max=2` → **accepté** (`sentiment` v1, alias `@champion`), rechargé avec succès via `mlflow.sklearn.load_model("models:/sentiment@champion")`.
  - `python src/promote.py --run-id 2ece5295307c4576abc6e7b5253f3dd0 --min-f1 0.85` sur le run `ngram_max=1` → **refusé** (`ERREUR : Promotion refusée ... f1_macro=0.8098 < min_f1=0.8500`, code `1`).
- **Exécution `MLproject` :** `mlflow run . -e train --env-manager=local -P ngram_max=2` exécuté avec succès (run `975d71fb23dd471c892bae56e58fc161`).
- **Validation des hyperparamètres (`ngram_max < 1`) :** `construire_pipeline` et `train_model` lèvent explicitement `ValueError("ngram_max doit être >= 1, reçu : ...")`, vérifié par test unitaire.

---

## 4. Questions de synthèse (dont bonus `dvc.yaml` vs `MLproject`)

1. **Pourquoi séparer le suivi des données (DVC) du suivi des expériences (MLflow) ?**
   DVC versionne les jeux de données et artefacts lourds (`data/demo_reviews.csv`, `models/sentiment.joblib`) via des pointeurs légers (`.dvc`, `dvc.lock`) et un stockage distant sans alourdir l'historique Git. MLflow enregistre les essais (hyperparamètres, métriques, artefacts de run) et gère le cycle de vie des modèles (registre + alias `@champion`).
2. **Quel est le rôle du fichier `dvc.lock` ?**
   Il fige l'état exact (empreintes MD5 des dépendances, valeurs des paramètres de `params.yaml` et empreintes des sorties) de la dernière exécution réussie de `dvc repro`, permettant de sauter les étapes inchangées et de reproduire exactement un pipeline passé.
3. **Bonus — Quelle est la différence et la complémentarité entre `dvc.yaml` et `MLproject` ?**
   - `dvc.yaml` décrit un **graphe complet d'étapes (DAG)** avec leurs dépendances de fichiers/paramètres et met en cache les sorties (`prepare` → `train`). Il vise la **reproductibilité incrémentale** du pipeline de données jusqu'au modèle.
   - `MLproject` décrit une **interface standard d'exécution** (points d'entrée `prepare`, `train`, `promote`, types/valeurs par défaut des paramètres et environnement `python_env.yaml`) afin qu'un collaborateur ou un orchestrateur puisse lancer n'importe quel point d'entrée via `mlflow run` avec suivi automatique du run dans MLflow.

---

## 5. Résultats des tests (`pytest`)

- **Suite dédiée TP 5** (`pytest tests/test_make_demo.py tests/test_prepare.py tests/test_train.py tests/test_mlflow_tracking.py tests/test_promote.py tests/test_pipeline_files.py -q`) :

```text
36 passed, 24 warnings in 182.29s (0:03:02)
```

- **Suite complète du dépôt** (`pytest -q`) :

```text
XFAIL tests/test_jeu_or.py::test_pas_d_erreur_franche[ligne-4] - ironie non détectée
XFAIL tests/test_jeu_or.py::test_pas_d_erreur_franche[ligne-10] - vocabulaire négatif mal pondéré
XFAIL tests/test_jeu_or.py::test_pas_d_erreur_franche[ligne-12] - double négation mal gérée
XFAIL tests/test_jeu_or.py::test_pas_d_erreur_franche[ligne-19] - adjectif décevant mal pondéré
142 passed, 4 xfailed, 25 warnings in 182.47s (0:03:02)
```

- **Qualité (`ruff check .`)** : `All checks passed!`
