"""Tests de l'API versionnée /v1 : clés, rôles, format d'erreur unique, dépréciation, CORS."""

from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from api.securite import charger_cles

MODELE = Path(__file__).resolve().parents[1] / "models" / "sentiment.joblib"
pytestmark = pytest.mark.skipif(
    not MODELE.exists(), reason="modèle non produit : python src/train.py"
)

CLE_CLIENT = "cle-client-de-test-0123456789abcdef"
CLE_ADMIN = "cle-admin-de-test-fedcba9876543210"
ENV_CLES = f"{CLE_CLIENT}:client,{CLE_ADMIN}:admin"


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("API_KEYS", ENV_CLES)
    from api.main import app

    with TestClient(app) as c:
        yield c


# --- Tests de charger_cles (sécurité et configuration) --------------------


def test_charger_cles_valide():
    cles = charger_cles(ENV_CLES)
    assert cles == {CLE_CLIENT: "client", CLE_ADMIN: "admin"}


def test_charger_cles_vide():
    assert charger_cles("") == {}


def test_charger_cles_role_inconnu():
    with pytest.raises(ValueError, match="rôle inconnu"):
        charger_cles(f"{CLE_CLIENT}:superadmin")


def test_charger_cles_sans_deux_points():
    with pytest.raises(ValueError, match="rôle inconnu"):
        charger_cles(CLE_CLIENT)


def test_charger_cles_trop_courte_sans_fuite():
    secret = "trop-court"
    with pytest.raises(ValueError, match="clé trop courte") as exc:
        charger_cles(f"{secret}:client")
    assert secret not in str(exc.value)


def test_demarrage_refuse_api_keys_invalide(monkeypatch):
    monkeypatch.setenv("API_KEYS", "court:client")
    from api.main import app

    with pytest.raises(ValueError, match="clé trop courte"):
        with TestClient(app):
            pass


# --- Routes publiques et santé /v1 ----------------------------------------


def test_v1_health_public(client):
    r = client.get("/v1/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "OK"
    assert "sentiment.joblib" in body["model"]


def test_v1_health_sans_modele_503(client, monkeypatch):
    from api.main import app

    monkeypatch.setattr(app.state, "classifier", None)
    r = client.get("/v1/health")
    assert r.status_code == 503
    assert r.json()["erreur"]["code"] == "MODELE_INDISPONIBLE"


# --- Authentification (401) et autorisation (403) -------------------------


def test_v1_predict_sans_cle_401(client):
    r = client.post("/v1/predict", json={"text": "Très bon produit"})
    assert r.status_code == 401
    assert "WWW-Authenticate" in r.headers
    body = r.json()
    assert body["erreur"]["code"] == "NON_AUTHENTIFIE"
    assert body["erreur"]["champs"] == []


def test_v1_predict_cle_invalide_401(client):
    r = client.post(
        "/v1/predict",
        json={"text": "Très bon produit"},
        headers={"X-API-Key": "mauvaise-cle-quelconque-0123456789"},
    )
    assert r.status_code == 401
    assert r.json()["erreur"]["code"] == "NON_AUTHENTIFIE"


def test_v1_predict_sans_aucune_cle_configuree_401(monkeypatch):
    monkeypatch.setenv("API_KEYS", "")
    from api.main import app

    with TestClient(app) as c:
        r = c.post(
            "/v1/predict",
            json={"text": "Très bon produit"},
            headers={"X-API-Key": CLE_CLIENT},
        )
    assert r.status_code == 401
    assert r.json()["erreur"]["code"] == "NON_AUTHENTIFIE"


def test_v1_modele_refuse_client_403(client):
    r = client.get("/v1/modele", headers={"X-API-Key": CLE_CLIENT})
    assert r.status_code == 403
    body = r.json()
    assert body["erreur"]["code"] == "ACCES_REFUSE"
    assert "client" in body["erreur"]["message"]


def test_v1_modele_autorise_admin_200(client):
    r = client.get("/v1/modele", headers={"X-API-Key": CLE_ADMIN})
    assert r.status_code == 200
    body = r.json()
    assert body["seuil_abstention"] == 0.60
    assert "sentiment.joblib" in body["model"]
    assert "f1_macro" in body["metrics"]


def test_v1_modele_sans_fichier_metriques(client, monkeypatch, tmp_path):
    import api.model

    monkeypatch.setattr(api.model, "METRIQUES", tmp_path / "absent.json")
    r = client.get("/v1/modele", headers={"X-API-Key": CLE_ADMIN})
    assert r.status_code == 200
    assert r.json()["metrics"] == {}


# --- Prédictions /v1/predict ----------------------------------------------


def test_v1_predict_client_positif(client):
    r = client.post(
        "/v1/predict",
        json={"text": "Livraison rapide, produit conforme, très satisfait"},
        headers={"X-API-Key": CLE_CLIENT},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["label"] == "POSITIVE"
    assert body["score"] >= 0.60


def test_v1_predict_admin_negatif(client):
    r = client.post(
        "/v1/predict",
        json={"text": "Produit cassé et service injoignable, à fuir"},
        headers={"X-API-Key": CLE_ADMIN},
    )
    assert r.status_code == 200
    assert r.json()["label"] == "NEGATIVE"


def test_v1_predict_indetermine(client):
    r = client.post(
        "/v1/predict",
        json={"text": "xqzvb wlkptr grombu"},
        headers={"X-API-Key": CLE_CLIENT},
    )
    assert r.status_code == 200
    assert r.json()["label"] == "INDETERMINE"


# --- Format d'erreur unique /v1 (422, 404, 500, 503) ----------------------


def test_v1_predict_espaces_422_format_unique(client):
    r = client.post(
        "/v1/predict",
        json={"text": "   "},
        headers={"X-API-Key": CLE_CLIENT},
    )
    assert r.status_code == 422
    body = r.json()["erreur"]
    assert body["code"] == "ENTREE_INVALIDE"
    assert body["champs"][0]["champ"] == "body.text"


def test_v1_predict_vide_422_format_unique(client):
    r = client.post(
        "/v1/predict",
        json={"text": ""},
        headers={"X-API-Key": CLE_CLIENT},
    )
    assert r.status_code == 422
    assert r.json()["erreur"]["code"] == "ENTREE_INVALIDE"


def test_v1_route_inconnue_404_format_unique(client):
    r = client.get("/v1/inconnue")
    assert r.status_code == 404
    assert r.json()["erreur"]["code"] == "INTROUVABLE"


def test_v1_predict_panne_interne_500(client):
    with patch("api.model.predict", side_effect=RuntimeError("secret interne")):
        r = client.post(
            "/v1/predict",
            json={"text": "Un avis"},
            headers={"X-API-Key": CLE_CLIENT},
        )
    assert r.status_code == 500
    assert r.json()["erreur"]["code"] == "ERREUR_INTERNE"
    assert "secret interne" not in r.text


def test_v1_predict_sans_modele_503(client, monkeypatch):
    from api.main import app

    monkeypatch.setattr(app.state, "classifier", None)
    r = client.post(
        "/v1/predict",
        json={"text": "Un avis"},
        headers={"X-API-Key": CLE_CLIENT},
    )
    assert r.status_code == 503
    assert r.json()["erreur"]["code"] == "MODELE_INDISPONIBLE"


# --- Dépréciation de /predict et CORS -------------------------------------


def test_ancienne_route_predict_depreciee(client):
    r = client.post(
        "/predict",
        json={"text": "Livraison rapide, produit conforme, très satisfait"},
    )
    assert r.status_code == 200
    assert r.headers.get("deprecation") == "true"
    assert "/v1/predict" in r.headers.get("link", "")


def test_cors_autorise_port_5500(client):
    r = client.options(
        "/v1/predict",
        headers={
            "Origin": "http://localhost:5500",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "Content-Type, X-API-Key",
        },
    )
    assert r.status_code == 200
    assert r.headers.get("access-control-allow-origin") == "http://localhost:5500"


def test_cors_refuse_port_5600(client):
    r = client.options(
        "/v1/predict",
        headers={
            "Origin": "http://localhost:5600",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert r.headers.get("access-control-allow-origin") is None
