"""Tests unitaires pour src/prepare.py."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

import prepare


def test_prepare_decoupage_stratifie(root: Path, tmp_path: Path) -> None:
    demo = root / "data" / "demo_reviews.csv"
    if not demo.is_file():
        pytest.skip("data/demo_reviews.csv absent (dvc pull requis)")

    out_dir = tmp_path / "prepared"
    train_df, test_df = prepare.prepare_data(demo, out_dir, test_size=0.2, seed=42)

    assert len(train_df) == 232
    assert len(test_df) == 58
    assert (out_dir / "train.csv").is_file()
    assert (out_dir / "test.csv").is_file()
    assert list(train_df.columns) == ["review", "label"]
    assert train_df["label"].value_counts().to_dict() == {"positive": 116, "negative": 116}


def test_prepare_nettoie_espaces_et_lignes_vides(tmp_path: Path) -> None:
    src_csv = tmp_path / "raw.csv"
    pd.DataFrame(
        {
            "review": ["  Très bon produit  ", "   ", None, "Mauvais service", "Bon achat", "À fuir"],
            "label": ["positive", "negative", "positive", "negative", "positive", "negative"],
        }
    ).to_csv(src_csv, index=False)

    train_df, test_df = prepare.prepare_data(src_csv, tmp_path / "out", test_size=0.5, seed=42)
    assert len(train_df) + len(test_df) == 4
    assert all(r == r.strip() and r != "" for r in train_df["review"])


def test_prepare_refuse_fichier_absent(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="introuvable"):
        prepare.prepare_data(tmp_path / "absent.csv", tmp_path / "out")


def test_prepare_refuse_colonnes_manquantes(tmp_path: Path) -> None:
    bad_csv = tmp_path / "bad.csv"
    pd.DataFrame({"texte": ["ok"], "classe": ["positive"]}).to_csv(bad_csv, index=False)

    with pytest.raises(ValueError, match="Colonnes manquantes"):
        prepare.prepare_data(bad_csv, tmp_path / "out")


@pytest.mark.parametrize("test_size", [0.0, 1.0, 1.5, -0.2])
def test_prepare_refuse_test_size_invalide(tmp_path: Path, test_size: float) -> None:
    src_csv = tmp_path / "raw.csv"
    pd.DataFrame({"review": ["a", "b"], "label": ["positive", "negative"]}).to_csv(
        src_csv, index=False
    )

    with pytest.raises(ValueError, match="test_size"):
        prepare.prepare_data(src_csv, tmp_path / "out", test_size=test_size)
