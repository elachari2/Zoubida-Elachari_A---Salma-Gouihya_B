"""Interface Streamlit cliente de l'API /v1 de sentiment."""

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

RACINE = Path(__file__).resolve().parents[1]
if str(RACINE) not in sys.path:
    sys.path.insert(0, str(RACINE))

from ui import client  # noqa: E402

st.set_page_config(page_title="Analyse de sentiment")
st.title("Analyse de sentiment des avis")

session = client.creer_session()
etat = client.sante(session)
if etat.ok:
    st.caption(f"API prête : {etat.message}")
else:
    st.error(etat.message)

onglet_avis, onglet_lot = st.tabs(["Un avis", "Un fichier d'avis"])

with onglet_avis:
    texte = st.text_area("Avis client")
    if st.button("Analyser"):
        reponse = client.predire(session, texte)
        if reponse.ok and reponse.label is not None and reponse.score is not None:
            st.metric(client.VERDICTS[reponse.label], f"{reponse.score:.0%}")
            if reponse.label == "INDETERMINE":
                st.info("La confiance est sous le seuil d'abstention : un humain doit trancher.")
        elif reponse.message == client.REFUS:
            st.warning(reponse.message)
        else:
            st.error(reponse.message)

with onglet_lot:
    fichier = st.file_uploader("Fichier CSV avec une colonne text", type="csv")
    if fichier is not None:
        try:
            avis = pd.read_csv(fichier)
            colonne = "text" if "text" in avis.columns else "review"
            if colonne not in avis.columns:
                st.error("Colonne text absente du fichier.")
                avis = None
        except (pd.errors.ParserError, UnicodeDecodeError) as erreur:
            st.error(str(erreur))
            avis = None

        if avis is not None:
            reponses = client.predire_lot(session, avis[colonne].fillna("").astype(str).tolist())
            avis["verdict"] = [
                client.VERDICTS[r.label] if r.ok and r.label else r.message for r in reponses
            ]
            avis["confiance"] = [r.score for r in reponses]
            st.dataframe(avis, use_container_width=True)
            st.write(client.resumer(reponses))

            st.subheader("Répartition des verdicts")
            st.bar_chart(avis["verdict"].value_counts())

            st.subheader("Distribution de la confiance")
            tranches = pd.cut(
                avis["confiance"],
                bins=[0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
                labels=["0,5 à 0,6", "0,6 à 0,7", "0,7 à 0,8", "0,8 à 0,9", "0,9 à 1"],
                include_lowest=True,
            )
            st.bar_chart(tranches.value_counts().sort_index())
            st.caption("Sous 0,6 : avis renvoyés à un humain.")

            st.download_button(
                "Télécharger les résultats",
                avis.to_csv(index=False).encode("utf-8"),
                file_name="resultats.csv",
                mime="text/csv",
            )
