/**
 * Client web de l'API /v1 de classification d'avis clients (TP 2).
 * Aucune dépendance externe : utilisable dans le navigateur et testé avec node --test.
 */

export const VERDICTS = {
  POSITIVE: "Avis positif",
  NEGATIVE: "Avis négatif",
  INDETERMINE: "Je ne sais pas : à faire vérifier par un humain",
};

export const MESSAGES = {
  CLE: "Clé d'API absente ou invalide.",
  REFUS: "Texte refusé : vide, fait d'espaces ou trop long (max 2000 caractères).",
  SANS_MODELE: "Modèle indisponible côté API.",
  INJOIGNABLE: "API injoignable (vérifiez que l'API tourne et autorise cette origine CORS).",
};

export function normaliserUrl(url) {
  return String(url ?? "").trim().replace(/\/+$/, "");
}

export function formaterConfiance(score) {
  return `${Math.round(Number(score) * 100)} %`;
}

export function extraireCodeErreur(corps) {
  if (corps && typeof corps === "object" && corps.erreur && typeof corps.erreur.code === "string") {
    return corps.erreur.code;
  }
  return "";
}

export async function analyserAvis(apiUrl, apiKey, texte, fetchImpl = globalThis.fetch) {
  const base = normaliserUrl(apiUrl);
  const headers = { "Content-Type": "application/json" };
  if (apiKey) {
    headers["X-API-Key"] = apiKey;
  }

  let reponse;
  try {
    reponse = await fetchImpl(`${base}/v1/predict`, {
      method: "POST",
      headers,
      body: JSON.stringify({ text: texte }),
    });
  } catch {
    return { ok: false, code: "INJOIGNABLE", message: MESSAGES.INJOIGNABLE };
  }

  let corps = null;
  try {
    corps = await reponse.json();
  } catch {
    corps = null;
  }

  if (reponse.ok && corps && typeof corps.label === "string") {
    return {
      ok: true,
      label: corps.label,
      verdict: VERDICTS[corps.label] ?? corps.label,
      score: corps.score,
      confiance: formaterConfiance(corps.score),
    };
  }

  const code = extraireCodeErreur(corps);
  if (code === "NON_AUTHENTIFIE" || code === "ACCES_REFUSE" || reponse.status === 401 || reponse.status === 403) {
    return { ok: false, code: code || `HTTP_${reponse.status}`, message: MESSAGES.CLE };
  }
  if (code === "ENTREE_INVALIDE" || reponse.status === 422) {
    return { ok: false, code: code || "ENTREE_INVALIDE", message: MESSAGES.REFUS };
  }
  if (code === "MODELE_INDISPONIBLE" || reponse.status === 503) {
    return { ok: false, code: code || "MODELE_INDISPONIBLE", message: MESSAGES.SANS_MODELE };
  }
  return {
    ok: false,
    code: code || `HTTP_${reponse.status}`,
    message: `Erreur interne de l'API (HTTP ${reponse.status}).`,
  };
}

export function classeCss(resultat) {
  if (!resultat.ok) return "erreur";
  if (resultat.label === "POSITIVE") return "positif";
  if (resultat.label === "NEGATIVE") return "negatif";
  return "indetermine";
}

function initialiserPage() {
  if (typeof document === "undefined") return;
  const formulaire = document.getElementById("formulaire");
  const zone = document.getElementById("resultat");
  if (!formulaire || !zone) return;

  formulaire.addEventListener("submit", async (evenement) => {
    evenement.preventDefault();
    const apiUrl = document.getElementById("api-url").value;
    const apiKey = document.getElementById("api-key").value;
    const texte = document.getElementById("avis").value;

    const resultat = await analyserAvis(apiUrl, apiKey, texte);
    zone.className = `visible ${classeCss(resultat)}`;
    zone.textContent = "";

    const ligneVerdict = document.createElement("p");
    ligneVerdict.className = "verdict";
    ligneVerdict.textContent = resultat.ok ? resultat.verdict : resultat.message;
    zone.appendChild(ligneVerdict);

    if (resultat.ok) {
      const ligneConfiance = document.createElement("p");
      ligneConfiance.className = "confiance";
      ligneConfiance.textContent = `Confiance : ${resultat.confiance}`;
      zone.appendChild(ligneConfiance);
    }
  });
}

initialiserPage();
