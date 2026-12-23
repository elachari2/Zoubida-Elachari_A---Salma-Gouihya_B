"""T5 : script indépendant de test de la recherche documentaire (Retriever).

Exemples d'utilisation :
    python scripts/t5_recherche.py "Comment fonctionne le RAG ?"
    python scripts/t5_recherche.py "Comment fonctionne le RAG ?" TP7
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag.retrieve import Hit, Retriever  # noqa: E402

K_DEFAUT = 4
LONGUEUR_EXTRAIT = 240


def analyser_arguments(argv: list[str] | None = None) -> tuple[str, str | None]:
    """Analyse les arguments CLI : une question obligatoire et un filtre TP optionnel."""
    parser = argparse.ArgumentParser(
        description="Teste la recherche documentaire du RAG (k=4, filtre TP optionnel).",
        epilog='Exemple : python scripts/t5_recherche.py "Comment fonctionne le RAG ?" TP7',
    )
    parser.add_argument("question", nargs="?", help="Question à rechercher dans le corpus.")
    parser.add_argument("tp", nargs="?", default=None, help="Filtre TP optionnel (ex. TP7).")
    args = parser.parse_args(argv)

    if not args.question or not args.question.strip():
        parser.print_usage(sys.stderr)
        print("Erreur : veuillez fournir une question en argument.", file=sys.stderr)
        raise SystemExit(2)

    tp = args.tp.strip() if args.tp and args.tp.strip() else None
    return args.question.strip(), tp


def formater_extrait(texte: str, limite: int = LONGUEUR_EXTRAIT) -> str:
    """Produit un extrait lisible sur une ligne, tronqué à `limite` caractères."""
    propre = " ".join(texte.split())
    if len(propre) <= limite:
        return propre
    return propre[: limite - 3].rstrip() + "..."


def afficher_resultats(hits: list[Hit], question: str, tp: str | None) -> None:
    """Affiche les passages retrouvés avec score, source, section et extrait."""
    filtre = f" | filtre TP : {tp.upper()}" if tp else ""
    print(f"Question : {question}{filtre}")
    print(f"Passages retrouvés : {len(hits)}\n")

    for i, hit in enumerate(hits, start=1):
        print(f"[{i}] score : {hit.score:.4f} | source : {hit.source} | section : {hit.section} | tp : {hit.tp}")
        print(f"    extrait : {formater_extrait(hit.texte)}\n")


def main(argv: list[str] | None = None) -> int:
    """Point d'entrée du script de recherche documentaire."""
    question, tp = analyser_arguments(argv)

    try:
        retriever = Retriever()
    except Exception as exc:
        print(
            f"Erreur : impossible d'initialiser le Retriever ou la base vectorielle ({type(exc).__name__} : {exc}).",
            file=sys.stderr,
        )
        return 1

    try:
        total_chunks = retriever.col.count()
    except Exception as exc:
        print(
            f"Erreur : base vectorielle indisponible ({type(exc).__name__} : {exc}).",
            file=sys.stderr,
        )
        return 1

    if total_chunks == 0:
        print(
            "Erreur : la base vectorielle est vide ou non initialisée (0 chunk). "
            "Lancez 'python -m rag.ingest' pour indexer le corpus.",
            file=sys.stderr,
        )
        return 1

    try:
        hits = retriever.search(question, k=K_DEFAUT, tp=tp)
    except Exception as exc:
        print(
            f"Erreur lors de la recherche ({type(exc).__name__} : {exc}).",
            file=sys.stderr,
        )
        return 1

    if not hits:
        detail = f" avec le filtre '{tp.upper()}'" if tp else ""
        print(f"Aucun passage retrouvé pour cette question{detail}.")
        return 0

    afficher_resultats(hits, question, tp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
