# Semaine 2 — Analyse des erreurs du modèle

## Quelles erreurs ?
Sur les 58 avis du jeu de test de démonstration (matrice de confusion : `27 2 / 5 24`, soit 2 négatifs classés positifs et 5 positifs classés négatifs), les 7 erreurs concernent toutes des avis mitigés où le modèle tranche selon le camp le plus fourni.
Par exemple : *« Taille trop petite et retour payant au déballage, sauf que ensuite produit conforme à la description, très satisfait. »* (vérité : `positive`, prédit : `negative`).

## Pourquoi ?
Un modèle en sac de mots (TF-IDF + régression logistique) additionne les poids des mots sans tenir compte de l’ordre global de la phrase : « bon au début, mauvais ensuite » et l’inverse donnent un vecteur très proche, donc le retournement introduit par un connecteur comme « sauf que » ou « avant que » reste invisible.

## Que faudrait-il pour corriger ?
Il faudrait une représentation qui tienne compte de l’ordre des mots et du contexte de la phrase (comme des embeddings de phrase ou un modèle séquentiel), afin de capturer le retournement de sentiment.
