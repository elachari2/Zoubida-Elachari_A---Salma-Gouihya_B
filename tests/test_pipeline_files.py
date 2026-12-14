"""Tests de conformité des fichiers de pipeline DVC, MLproject et rapport TP 5."""
from __future__ import annotations

from pathlib import Path

import yaml


def test_params_yaml_structure(root: Path) -> None:
    params = yaml.safe_load((root / "params.yaml").read_text(encoding="utf-8"))
    assert {"prepare", "train", "promote"}.issubset(params)
    assert 0.0 < params["prepare"]["test_size"] < 1.0
    assert params["train"]["ngram_max"] >= 1
    assert 0.0 <= params["promote"]["min_f1"] <= 1.0


def test_dvc_yaml_et_lock_valides(root: Path) -> None:
    dvc_yaml = yaml.safe_load((root / "dvc.yaml").read_text(encoding="utf-8"))
    dvc_lock = yaml.safe_load((root / "dvc.lock").read_text(encoding="utf-8"))
    assert set(dvc_yaml["stages"]) == {"prepare", "train"}
    assert set(dvc_lock["stages"]) == {"prepare", "train"}


def test_dvc_config_et_data_dvc_presents(root: Path) -> None:
    assert (root / ".dvc" / "config").is_file()
    assert (root / ".dvcignore").is_file()
    dvc_file = root / "data" / "demo_reviews.csv.dvc"
    assert dvc_file.is_file()
    contenu = yaml.safe_load(dvc_file.read_text(encoding="utf-8"))
    assert contenu["outs"][0]["path"] == "demo_reviews.csv"
    assert "md5" in contenu["outs"][0]


def test_mlproject_et_python_env_valides(root: Path) -> None:
    mlproject = yaml.safe_load((root / "MLproject").read_text(encoding="utf-8"))
    assert mlproject["python_env"] == "python_env.yaml"
    assert (root / "python_env.yaml").is_file()
    assert {"prepare", "train", "promote"}.issubset(mlproject["entry_points"])


def test_rapport_tp5_present_et_complet(root: Path) -> None:
    rapport = root / "docs" / "RAPPORT_TP5.md"
    assert rapport.is_file()
    texte = rapport.read_text(encoding="utf-8")
    for mot_cle in ["ngram_max", "min_f1", "dvc.yaml", "MLproject", "pytest"]:
        assert mot_cle in texte, f"Section manquante dans docs/RAPPORT_TP5.md : {mot_cle}"
