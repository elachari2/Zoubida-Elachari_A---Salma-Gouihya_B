#!/usr/bin/env python
"""Test de réception Docker Compose (TP 6, contrôle T12 : 9 vérifications)."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

import httpx

RACINE = Path(__file__).resolve().parents[1]


def lire_env(chemin: Path) -> dict[str, str]:
    valeurs: dict[str, str] = {}
    if not chemin.exists():
        return valeurs
    for ligne in chemin.read_text(encoding="utf-8").splitlines():
        ligne = ligne.strip()
        if not ligne or ligne.startswith("#") or "=" not in ligne:
            continue
        cle, valeur = ligne.split("=", 1)
        valeurs[cle.strip()] = valeur.strip()
    return valeurs


def run_cmd(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        cwd=RACINE,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-build", action="store_true", help="ne pas reconstruire les images")
    parser.add_argument("--keep", action="store_true", help="laisser la pile démarrée à la fin")
    args = parser.parse_args()

    env = lire_env(RACINE / ".env")
    api_port = env.get("API_PORT") or os.environ.get("API_PORT", "8000")
    ui_port = env.get("UI_PORT") or os.environ.get("UI_PORT", "8501")
    api_key = env.get("API_KEY") or os.environ.get("API_KEY", "")
    headers = {"X-API-Key": api_key} if api_key else {}

    ok = 0
    total = 9

    def verifier(nom: str, condition: bool, detail: str = "") -> None:
        nonlocal ok
        statut = "OK" if condition else "ÉCHEC"
        if condition:
            ok += 1
        suffixe = f" ({detail})" if detail else ""
        print(f"[{statut}] {nom}{suffixe}")

    up_cmd = ["docker", "compose", "up", "-d", "--wait"]
    if not args.no_build:
        up_cmd.insert(3, "--build")

    try:
        r_up = run_cmd(up_cmd)
        verifier("1. docker compose up --wait", r_up.returncode == 0, r_up.stderr.strip()[-120:])
        if r_up.returncode != 0:
            print(f"\nRésultat : {ok}/{total} vérifications réussies")
            return 1

        with httpx.Client(timeout=10, trust_env=False) as client:
            r_health = client.get(f"http://127.0.0.1:{api_port}/health")
            body_h = r_health.json() if r_health.status_code == 200 else {}
            verifier("2. GET /health répond 200 OK", r_health.status_code == 200 and body_h.get("status") == "OK")
            verifier("3. Modèle chargé dans /health", "sentiment.joblib" in str(body_h.get("model", "")), str(body_h.get("model", "")))

            r_pos = client.post(
                f"http://127.0.0.1:{api_port}/v1/predict",
                json={"text": "Livraison rapide, produit conforme, très satisfait"},
                headers=headers,
            )
            verifier(
                "4. POST /v1/predict positif",
                r_pos.status_code == 200 and r_pos.json().get("label") == "POSITIVE",
                str(r_pos.json()) if r_pos.status_code == 200 else f"HTTP {r_pos.status_code}",
            )

            r_neg = client.post(
                f"http://127.0.0.1:{api_port}/v1/predict",
                json={"text": "Produit cassé et service injoignable, à fuir"},
                headers=headers,
            )
            verifier(
                "5. POST /v1/predict négatif",
                r_neg.status_code == 200 and r_neg.json().get("label") == "NEGATIVE",
                str(r_neg.json()) if r_neg.status_code == 200 else f"HTTP {r_neg.status_code}",
            )

            r_vide = client.post(
                f"http://127.0.0.1:{api_port}/v1/predict",
                json={"text": "   "},
                headers=headers,
            )
            verifier("6. POST /v1/predict texte vide -> 422", r_vide.status_code == 422)

            r_ui = client.get(f"http://127.0.0.1:{ui_port}/_stcore/health")
            verifier("7. Interface Streamlit répond 200", r_ui.status_code == 200)

        r_uid = run_cmd(["docker", "compose", "exec", "-T", "api", "id", "-u"])
        uid = r_uid.stdout.strip()
        verifier("8. Utilisateur non root dans api", r_uid.returncode == 0 and uid != "0" and uid != "", f"uid={uid}")

        r_ls = run_cmd(["docker", "compose", "exec", "-T", "api", "ls", "-a", "/app"])
        entrees = set(r_ls.stdout.split())
        verifier(
            "9. Absence de .env et .venv dans /app",
            r_ls.returncode == 0 and ".env" not in entrees and ".venv" not in entrees,
        )
    finally:
        if not args.keep:
            run_cmd(["docker", "compose", "down"])

    print(f"\nRésultat : {ok}/{total} vérifications réussies")
    return 0 if ok == total else 1


if __name__ == "__main__":
    sys.exit(main())
