# sentiment-app (paquet autonome)

Classifieur de sentiment d'avis clients rédigés en français (`positive` / `negative`), distribué sous forme de roue Python (`.whl`) embarquant le pipeline TF-IDF + régression logistique.

## Installation

```bash
pip install dist/sentiment_app-1.0.0-py3-none-any.whl
```

## Utilisation

### En ligne de commande

```bash
sentiment "Livraison rapide, produit conforme, très satisfait"
sentiment --json "Produit cassé et service injoignable, à fuir"
sentiment --version
```

### Depuis Python

```python
from sentiment_app import __version__, predict

print(__version__)
print(predict("Livraison rapide, produit conforme, très satisfait"))
# {'label': 'positive', 'score': 0.777}
```

## Limites connues
- Modèle entraîné sur un jeu de démonstration en français (290 avis, vocabulaire restreint) : les avis mitigés, l'ironie ou les formulations hors domaine peuvent être mal classés.
- Le score retourné est la probabilité maximale du classifieur, sans calibration ni seuil d'abstention (l'abstention `INDETERMINE` est gérée par l'API `/v1`).
- Le modèle sérialisé avec `joblib` nécessite `scikit-learn==1.5.*`.
