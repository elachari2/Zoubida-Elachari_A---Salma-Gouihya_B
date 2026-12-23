#!/usr/bin/env python
"""Vérificateur du livrable TP 4 : contrôle dist/, la roue, CHANGELOG, le tag et l'installation."""

import os
import re
import subprocess
import sys
import tempfile
import venv
import zipfile
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
DIST = RACINE / "dist"
RAPPORT = RACINE / "docs" / "livrable-tp4.txt"
AVIS = "Produit cassé et service injoignable, à fuir"

lignes_rapport: list[str] = []
tous_ok = True


def noter(ok: bool, libelle: str, detail: str = "") -> bool:
    global tous_ok
    if not ok:
        tous_ok = False
    prefixe = "[OK]" if ok else "[ÉCHEC]"
    ligne = f"{prefixe} {libelle}" + (f" : {detail}" if detail else "")
    print(ligne)
    lignes_rapport.append(ligne)
    return ok


def terminer() -> int:
    bilan = "Bilan : CONFORME" if tous_ok else "Bilan : NON CONFORME"
    print(bilan)
    lignes_rapport.append(bilan)
    RAPPORT.parent.mkdir(parents=True, exist_ok=True)
    RAPPORT.write_text("\n".join(lignes_rapport) + "\n", encoding="utf-8")
    print(f"Rapport : {RAPPORT.relative_to(RACINE)}")
    return 0 if tous_ok else 1


def lancer(cmd: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    # VERIFICATION_LIVRABLE rend les tests du paquet obligatoires : un test ignoré ne prouve rien
    env = {**os.environ, "VERIFICATION_LIVRABLE": "1"}
    return subprocess.run(
        cmd,
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )


def main() -> int:
    # 1. Fichiers dans dist/
    fichiers = sorted(p for p in DIST.iterdir() if p.is_file()) if DIST.exists() else []
    roues = [p for p in fichiers if p.suffix == ".whl"]
    sources = [p for p in fichiers if p.name.endswith(".tar.gz")]
    autres = [p for p in fichiers if p not in roues and p not in sources]

    if not noter(len(roues) == 1, "roue présente", roues[0].name if roues else "aucune"):
        return terminer()
    roue = roues[0]
    noter(len(sources) == 1, "distribution source présente", sources[0].name if sources else "aucune")
    noter(len(autres) == 0, "aucun autre fichier dans dist/", ", ".join(p.name for p in autres))

    # 2. Contenu de la roue
    with zipfile.ZipFile(roue) as zf:
        noms = zf.namelist()
        ep_files = [n for n in noms if n.endswith("entry_points.txt")]
        entry_points = zf.read(ep_files[0]).decode("utf-8", errors="replace") if ep_files else ""

    noter(any(n.endswith("modele/sentiment.joblib") for n in noms), "modèle embarqué dans la roue")
    noter("sentiment =" in entry_points or "sentiment=" in entry_points, "commande « sentiment » déclarée")
    noter(not any(n.startswith("tests/") or "/test_" in n for n in noms), "pas de tests dans la roue")

    # 3. CHANGELOG.md et étiquette Git
    m = re.search(r"-(\d+\.\d+\.\d+)-", roue.name)
    version_paquet = m.group(1) if m else "1.0.0"
    changelog = (RACINE / "CHANGELOG.md").read_text(encoding="utf-8") if (RACINE / "CHANGELOG.md").exists() else ""
    noter(f"[{version_paquet}]" in changelog, "CHANGELOG.md décrit cette version", f"[{version_paquet}]")

    tag_attendu = f"v{version_paquet}"
    r_tag = lancer(["git", "tag", "--points-at", "HEAD"], RACINE)
    tags_head = r_tag.stdout.strip().splitlines()
    noter(tag_attendu in tags_head, "étiquette Git sur le dernier commit", tag_attendu if tag_attendu in tags_head else ", ".join(tags_head) or "aucune")

    # 4. Installation dans un environnement neuf, hors des sources
    with tempfile.TemporaryDirectory() as tmp:
        dossier = Path(tmp)
        venv.create(dossier / "env", with_pip=True)
        binaires = dossier / "env" / ("Scripts" if sys.platform == "win32" else "bin")
        python = binaires / ("python.exe" if sys.platform == "win32" else "python")
        r = lancer([str(python), "-m", "pip", "install", "-q", str(roue), "pytest"], dossier)
        if not noter(
            r.returncode == 0,
            "installation de la roue dans un environnement neuf",
            r.stderr.strip().splitlines()[-1] if r.returncode and r.stderr.strip() else "",
        ):
            return terminer()
        r = lancer(
            [str(python), "-m", "pytest", "-q", "-p", "no:cacheprovider", str(RACINE / "tests" / "test_paquet.py")],
            dossier,
        )
        bilan = (r.stdout.strip().splitlines() or ["(aucune sortie)"])[-1]
        noter(r.returncode == 0 and "skipped" not in bilan, "tests lancés sur le paquet installé", bilan)

        commande = binaires / ("sentiment.exe" if sys.platform == "win32" else "sentiment")
        r = lancer([str(commande), "--json", AVIS], dossier)
        erreur = (r.stderr.strip().splitlines() or [""])[-1]
        noter(r.returncode == 0 and '"label"' in r.stdout, "commande installée", r.stdout.strip() or erreur)

    return terminer()


if __name__ == "__main__":
    raise SystemExit(main())
