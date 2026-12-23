"""Tests du client HTTP /v1 : l'API tourne en mémoire, aucun serveur à lancer."""

from pathlib import Path

import httpx
import pytest

from ui import client

MODELE = Path(__file__).resolve().parents[1] / "models" / "sentiment.joblib"
pytestmark = pytest.mark.skipif(
    not MODELE.exists(), reason="modèle non produit : python src/train.py"
)

CLE_TEST = "cle-client-ui-test-0123456789abcdef"


@pytest.fixture(scope="module")
def session():
    import os

    from fastapi.testclient import TestClient

    from api.main import app

    ancien = os.environ.get("API_KEYS")
    os.environ["API_KEYS"] = f"{CLE_TEST}:client"
    try:
        with TestClient(app, headers={"X-API-Key": CLE_TEST}) as c:
            yield c
    finally:
        if ancien is None:
            os.environ.pop("API_KEYS", None)
        else:
            os.environ["API_KEYS"] = ancien


def test_sante_api_prete(session):
    etat = client.sante(session)
    assert etat.ok and "sentiment.joblib" in etat.message


def test_avis_positif(session):
    r = client.predire(session, "Livraison rapide, produit conforme, très satisfait")
    assert r.ok and r.label == "POSITIVE" and r.score is not None


def test_texte_inconnu_donne_indetermine(session):
    r = client.predire(session, "xqzvb wlkptr grombu")
    assert r.ok and r.label == "INDETERMINE"


def test_espaces_refuses(session):
    r = client.predire(session, "   ")
    assert not r.ok and r.message == client.REFUS


def test_modele_non_charge(session, monkeypatch):
    from api.main import app

    monkeypatch.setattr(app.state, "classifier", None)
    assert client.predire(session, "Très bien").message == client.SANS_MODELE


def test_session_sans_cle_recoit_message_cle(monkeypatch):
    from fastapi.testclient import TestClient

    from api.main import app

    monkeypatch.setenv("API_KEYS", f"{CLE_TEST}:client")
    with TestClient(app) as sans_cle:
        r = client.predire(sans_cle, "Très bien")
    assert not r.ok and r.message == client.CLE


def test_api_injoignable():
    with httpx.Client(base_url="http://127.0.0.1:9", timeout=1, trust_env=False) as sans_serveur:
        assert client.predire(sans_serveur, "Très bien").message == client.INJOIGNABLE


def test_lot_et_resume(session):
    reponses = client.predire_lot(
        session,
        [
            "Livraison rapide, produit conforme, très satisfait",
            "Produit cassé et service injoignable, à fuir",
            "   ",
        ],
    )
    assert client.resumer(reponses) == {"NEGATIVE": 1, "POSITIVE": 1, "REFUS OU ERREUR": 1}
