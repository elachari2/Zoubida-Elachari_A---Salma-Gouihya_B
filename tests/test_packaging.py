"""Tests du packaging Python (TP6) : paquet sentiment_app, modèle configurable, CLI."""

import json
from pathlib import Path

import pytest

import sentiment_app
from sentiment_app import cli
from sentiment_app import predict as predict_module

RACINE = Path(__file__).resolve().parents[1]
MODELE = RACINE / "models" / "sentiment.joblib"


def test_version_unique():
    assert sentiment_app.__version__ == "0.6.0"
    pyproject = (RACINE / "pyproject.toml").read_text(encoding="utf-8")
    assert 'attr = "sentiment_app.__version__"' in pyproject


def test_le_modele_se_place_ou_l_on_veut(monkeypatch, tmp_path):
    cible = tmp_path / "mon_modele.joblib"
    monkeypatch.setenv("SENTIMENT_MODELE", str(cible))
    assert predict_module.chemin_modele() == cible
    predict_module.charger_modele.cache_clear()
    with pytest.raises(FileNotFoundError, match="SENTIMENT_MODELE"):
        predict_module.charger_modele()
    predict_module.charger_modele.cache_clear()


def test_l_api_ne_bricole_plus_le_chemin_de_python():
    for fichier in (RACINE / "api").glob("*.py"):
        contenu = fichier.read_text(encoding="utf-8")
        assert "sys.path" not in contenu, f"sys.path présent dans {fichier.name}"


def test_compatibilite_src_predict():
    import predict

    assert predict is predict_module


def test_cli_version(capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(["--version"])
    assert exc.value.code == 0
    assert "sentiment-app 0.6.0" in capsys.readouterr().out


@pytest.mark.skipif(not MODELE.exists(), reason="modèle non produit : python src/train.py")
def test_cli_predict(capsys, monkeypatch, tmp_path):
    code = cli.main(["predict", "Livraison rapide, produit conforme, très satisfait"])
    assert code == 0
    sortie = json.loads(capsys.readouterr().out)
    assert sortie["label"] == "POSITIVE"
    assert sortie["score"] >= 0.60

    monkeypatch.setenv("SENTIMENT_MODELE", str(tmp_path / "absent.joblib"))
    predict_module.charger_modele.cache_clear()
    code_erreur = cli.main(["predict", "Très bien"])
    assert code_erreur == 1
    assert "SENTIMENT_MODELE" in capsys.readouterr().err
    predict_module.charger_modele.cache_clear()
