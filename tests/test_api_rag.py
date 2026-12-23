"""Tests d'intégration du routeur RAG dans api/main.py et api/rag_main.py."""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

from fastapi.testclient import TestClient  # noqa: E402

from api import rag_main  # noqa: E402
from api.main import app  # noqa: E402
from llm.client import LLMConfig, Reponse  # noqa: E402
from rag.generate import RagPipeline  # noqa: E402
from rag.index import collection  # noqa: E402
from rag.ingest import ingerer  # noqa: E402
from rag.retrieve import Retriever  # noqa: E402


class _FauxClient:
    def __init__(self, payload: dict) -> None:
        self._texte = json.dumps(payload, ensure_ascii=False)
        self.config = LLMConfig(base_url="http://localhost:11434/v1", model="faux-modele")

    def chat(self, system: str, user: str, json_mode: bool = False, suite=None) -> Reponse:
        return Reponse(self._texte, 0.0, {})


def test_rag_branche_dans_api_main(tmp_path: Path, monkeypatch) -> None:
    """Vérifie /v1/rag/stats, /v1/rag/ask et /v1/rag/ingest sur api.main:app."""
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "TP7_demo.md").write_text(
        "# TP7\n\n## Ollama\n\nOllama écoute sur le port 11434.\n", encoding="utf-8"
    )
    col = collection(chemin=tmp_path / "chroma", nom="test_main_rag")
    ingerer(corpus, col=col, nettoyage=True, verbeux=False)

    faux = _FauxClient(
        {
            "reponse": "Hors sujet.",
            "citations": [],
            "confiance": 0.0,
            "hors_corpus": True,
        }
    )

    monkeypatch.setattr("rag.ingest.CORPUS", corpus)

    with TestClient(app) as http:
        assert hasattr(app.state, "rag")
        app.state.rag = RagPipeline(retriever=Retriever(col=col), client=faux, seuil=0.0)

        r_stats = http.get("/v1/rag/stats")
        assert r_stats.status_code == 200
        assert r_stats.json()["chunks"] > 0

        r_ask = http.post("/v1/rag/ask", json={"question": "Quelle heure est-il ?"})
        assert r_ask.status_code == 200
        assert r_ask.json()["answer"]["hors_corpus"] is True

        r_ingest = http.post("/v1/rag/ingest")
        assert r_ingest.status_code == 200
        assert r_ingest.json()["chunks"] > 0


def test_api_rag_main_lifespan() -> None:
    """Vérifie le démarrage de l'application autonome api/rag_main.py."""
    with TestClient(rag_main.app) as http:
        r = http.get("/v1/rag/stats")
        assert r.status_code == 200
        assert "modele_llm" in r.json()
