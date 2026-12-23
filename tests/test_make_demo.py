"""Tests unitaires pour src/make_demo.py."""
from __future__ import annotations

import csv
import random
from pathlib import Path

import make_demo


def test_make_demo_cree_290_avis_equilibres(monkeypatch, tmp_path: Path) -> None:
    sortie = tmp_path / "demo_reviews.csv"
    monkeypatch.setattr(make_demo, "RACINE", tmp_path)
    monkeypatch.setattr(make_demo, "SORTIE", sortie)

    code = make_demo.main()

    assert code == 0
    assert sortie.is_file()
    with sortie.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 290
    positives = sum(1 for r in rows if r["label"] == "positive")
    negatives = sum(1 for r in rows if r["label"] == "negative")
    assert positives == 145
    assert negatives == 145


def test_make_demo_deterministe(monkeypatch, tmp_path: Path) -> None:
    s1 = tmp_path / "demo1.csv"
    s2 = tmp_path / "demo2.csv"
    monkeypatch.setattr(make_demo, "RACINE", tmp_path)
    monkeypatch.setattr(make_demo, "SORTIE", s1)
    make_demo.main()
    monkeypatch.setattr(make_demo, "SORTIE", s2)
    make_demo.main()

    assert s1.read_text(encoding="utf-8") == s2.read_text(encoding="utf-8")


def test_make_demo_aucun_avis_vide(monkeypatch, tmp_path: Path) -> None:
    sortie = tmp_path / "demo.csv"
    monkeypatch.setattr(make_demo, "RACINE", tmp_path)
    monkeypatch.setattr(make_demo, "SORTIE", sortie)
    make_demo.main()

    with sortie.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert all(row["review"].strip() != "" for row in rows)
    assert all(row["label"] in {"positive", "negative"} for row in rows)


def test_phrases_mitigees_nombre_et_etiquettes() -> None:
    lignes = make_demo.phrases_mitigees(20, random.Random(42))
    assert len(lignes) == 20
    assert sum(1 for _, lbl in lignes if lbl == "positive") == 10
    assert sum(1 for _, lbl in lignes if lbl == "negative") == 10


def test_phrases_neutres_nombre_et_etiquettes() -> None:
    lignes = make_demo.phrases_neutres(10, random.Random(42))
    assert len(lignes) == 10
    assert all(txt.strip() and lbl in {"positive", "negative"} for txt, lbl in lignes)
