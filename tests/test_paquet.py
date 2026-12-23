"""Tests du paquet installé (TP 4) : s'exécutent uniquement sur la roue dans site-packages."""

import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

# Ces tests visent le paquet INSTALLÉ. Dans le dépôt, sentiment_app serait trouvé dans les
# sources, ce qui ne prouve rien. On les ignore donc, sauf quand scripts/verifier_livrable.py
# les lance (VERIFICATION_LIVRABLE=1) : là, ils doivent passer.
_spec = importlib.util.find_spec("sentiment_app")
if not (_spec and "site-packages" in (_spec.origin or "")) and not os.environ.get(
    "VERIFICATION_LIVRABLE"
):
    pytest.skip(
        "paquet non installé : python scripts/verifier_livrable.py",
        allow_module_level=True,
    )

import sentiment_app  # noqa: E402

COMMANDE = shutil.which("sentiment", path=str(Path(sys.executable).parent))


def test_importe_depuis_le_paquet_installe():
    assert sentiment_app.__file__ is not None
    assert "site-packages" in sentiment_app.__file__, (
        "le test lit les sources, pas la roue installée"
    )


def test_version_exposee():
    assert sentiment_app.__version__


def test_predict_positif():
    r = sentiment_app.predict("Livraison rapide, produit conforme, très satisfait")
    assert r["label"] == "positive"
    assert 0.5 <= r["score"] <= 1.0


def test_predict_negatif():
    r = sentiment_app.predict("Produit cassé et service injoignable, à fuir")
    assert r["label"] == "negative"
    assert 0.5 <= r["score"] <= 1.0


def test_predict_refuse_texte_vide():
    with pytest.raises(ValueError):
        sentiment_app.predict("   ")


def test_commande_sentiment_json():
    assert COMMANDE is not None, "commande sentiment absente de l'environnement"
    r = subprocess.run(
        [COMMANDE, "--json", "Produit cassé et service injoignable, à fuir"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert r.returncode == 0, r.stderr
    corps = json.loads(r.stdout)
    assert corps["label"] == "negative"
    assert 0.5 <= corps["score"] <= 1.0
