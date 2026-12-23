"""Tests de conformité TP 6 : Dockerfile, .dockerignore, docker-compose.yml, MODEL_PATH."""

import re
from pathlib import Path

import pytest

RACINE = Path(__file__).resolve().parents[1]
DOCKERFILE = RACINE / "Dockerfile"
DOCKERIGNORE = RACINE / ".dockerignore"
COMPOSE = RACINE / "docker-compose.yml"
UI_DOCKERFILE = RACINE / "ui" / "Dockerfile"
MODELE = RACINE / "models" / "sentiment.joblib"


def test_gitignore_exclut_env():
    contenu = (RACINE / ".gitignore").read_text(encoding="utf-8")
    assert ".env" in contenu


@pytest.mark.skipif(not MODELE.exists(), reason="modèle non produit : python src/train.py")
def test_model_path_configurable(monkeypatch, tmp_path):
    from api import model

    copie = tmp_path / "custom.joblib"
    copie.write_bytes(MODELE.read_bytes())

    monkeypatch.setenv("MODEL_PATH", str(copie))
    pipeline_env = model.load_model()
    assert hasattr(pipeline_env, "predict")

    monkeypatch.delenv("MODEL_PATH", raising=False)
    pipeline_arg = model.load_model(copie)
    assert hasattr(pipeline_arg, "predict")

    monkeypatch.setenv("SENTIMENT_MODELE", str(MODELE))
    pipeline_restore = model.load_model(copie)
    assert hasattr(pipeline_restore, "predict")


@pytest.mark.parametrize("motif", [".git", ".venv", ".env", "models/", "tests/"])
def test_dockerignore_exclut(motif):
    assert DOCKERIGNORE.is_file(), ".dockerignore manquant"
    contenu = DOCKERIGNORE.read_text(encoding="utf-8")
    assert motif in contenu, f".dockerignore doit exclure {motif}"


def test_etapes_intermediaires_presentes():
    assert (RACINE / "etapes" / "Dockerfile.v1").is_file()
    assert (RACINE / "etapes" / "Dockerfile.v2").is_file()


def test_cache_dependances_avant_code():
    texte = DOCKERFILE.read_text(encoding="utf-8")
    pos_req = texte.find("COPY requirements")
    pos_api = texte.find("COPY api")
    assert 0 <= pos_req < pos_api, "COPY requirements doit précéder COPY api"


def test_pip_sans_cache():
    texte = DOCKERFILE.read_text(encoding="utf-8")
    assert "PIP_NO_CACHE_DIR=1" in texte or "--no-cache-dir" in texte


def test_utilisateur_non_root():
    texte = DOCKERFILE.read_text(encoding="utf-8")
    assert "useradd" in texte
    assert re.search(r"^USER\s+(?!root\b)\S+", texte, re.MULTILINE)


def test_healthcheck_present():
    texte = DOCKERFILE.read_text(encoding="utf-8")
    assert "HEALTHCHECK" in texte
    assert "/health" in texte


def test_commande_forme_exec():
    texte = DOCKERFILE.read_text(encoding="utf-8")
    assert re.search(r'^CMD\s+\["uvicorn".*"0\.0\.0\.0"', texte, re.MULTILINE)


def test_construction_en_deux_etapes():
    texte = DOCKERFILE.read_text(encoding="utf-8")
    froms = re.findall(r"^FROM\s+", texte, re.MULTILINE)
    assert len(froms) >= 2
    assert "COPY --from=" in texte


def test_ui_dockerfile_present_et_non_root():
    assert UI_DOCKERFILE.is_file()
    texte = UI_DOCKERFILE.read_text(encoding="utf-8")
    assert "USER appuser" in texte
    assert "HEALTHCHECK" in texte


def test_compose_services_api_ui_mlflow():
    texte = COMPOSE.read_text(encoding="utf-8")
    for cle in ("api:", "ui:", "mlflow:"):
        assert cle in texte


def test_compose_api_volume_et_env():
    texte = COMPOSE.read_text(encoding="utf-8")
    assert "./models:/models:ro" in texte
    assert "env_file:" in texte
    assert "MODEL_PATH:" in texte


def test_compose_ui_url_et_depends_on_healthy():
    texte = COMPOSE.read_text(encoding="utf-8")
    assert "API_URL: http://api:8000" in texte
    assert "condition: service_healthy" in texte


def test_compose_mlflow_profil_et_volume():
    texte = COMPOSE.read_text(encoding="utf-8")
    assert 'profiles: ["tracking"]' in texte
    assert "mlflow-data:" in texte


def test_smoke_test_present():
    assert (RACINE / "scripts" / "smoke_test.py").is_file()
