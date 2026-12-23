import assert from "node:assert/strict";
import test from "node:test";

import {
  MESSAGES,
  VERDICTS,
  analyserAvis,
  classeCss,
  formaterConfiance,
  normaliserUrl,
} from "./client.js";

function fausseReponse(status, corps) {
  return async () => ({
    ok: status >= 200 && status < 300,
    status,
    json: async () => corps,
  });
}

test("1. normaliserUrl retire les espaces et les slashs finaux", () => {
  assert.equal(normaliserUrl("  http://127.0.0.1:8000///  "), "http://127.0.0.1:8000");
});

test("2. formaterConfiance arrondit le score en pourcentage", () => {
  assert.equal(formaterConfiance(0.777), "78 %");
  assert.equal(formaterConfiance(0.5162), "52 %");
});

test("3. analyserAvis envoie POST /v1/predict avec X-API-Key et corps JSON", async () => {
  let appel = null;
  const fakeFetch = async (url, options) => {
    appel = { url, options };
    return {
      ok: true,
      status: 200,
      json: async () => ({ label: "POSITIVE", score: 0.777, text: "Très bien" }),
    };
  };

  await analyserAvis("http://127.0.0.1:8000/", "ma-cle-client-1234567890", "Très bien", fakeFetch);

  assert.equal(appel.url, "http://127.0.0.1:8000/v1/predict");
  assert.equal(appel.options.method, "POST");
  assert.equal(appel.options.headers["Content-Type"], "application/json");
  assert.equal(appel.options.headers["X-API-Key"], "ma-cle-client-1234567890");
  assert.deepEqual(JSON.parse(appel.options.body), { text: "Très bien" });
});

test("4. analyserAvis renvoie Avis positif pour POSITIVE", async () => {
  const r = await analyserAvis(
    "http://127.0.0.1:8000",
    "cle",
    "Livraison rapide",
    fausseReponse(200, { label: "POSITIVE", score: 0.777, text: "Livraison rapide" }),
  );
  assert.equal(r.ok, true);
  assert.equal(r.verdict, VERDICTS.POSITIVE);
  assert.equal(r.confiance, "78 %");
  assert.equal(classeCss(r), "positif");
});

test("5. analyserAvis renvoie Avis négatif pour NEGATIVE", async () => {
  const r = await analyserAvis(
    "http://127.0.0.1:8000",
    "cle",
    "Produit cassé",
    fausseReponse(200, { label: "NEGATIVE", score: 0.7465, text: "Produit cassé" }),
  );
  assert.equal(r.ok, true);
  assert.equal(r.verdict, VERDICTS.NEGATIVE);
  assert.equal(r.confiance, "75 %");
  assert.equal(classeCss(r), "negatif");
});

test("6. analyserAvis renvoie l'abstention pour INDETERMINE", async () => {
  const r = await analyserAvis(
    "http://127.0.0.1:8000",
    "cle",
    "Livraison rapide mais produit décevant",
    fausseReponse(200, { label: "INDETERMINE", score: 0.559, text: "Livraison rapide" }),
  );
  assert.equal(r.ok, true);
  assert.equal(r.verdict, VERDICTS.INDETERMINE);
  assert.equal(r.confiance, "56 %");
  assert.equal(classeCss(r), "indetermine");
});

test("7. analyserAvis traduit 401 NON_AUTHENTIFIE", async () => {
  const r = await analyserAvis(
    "http://127.0.0.1:8000",
    "",
    "Très bien",
    fausseReponse(401, { erreur: { code: "NON_AUTHENTIFIE", message: "Clé manquante", champs: [] } }),
  );
  assert.equal(r.ok, false);
  assert.equal(r.code, "NON_AUTHENTIFIE");
  assert.equal(r.message, MESSAGES.CLE);
  assert.equal(classeCss(r), "erreur");
});

test("8. analyserAvis traduit 403 ACCES_REFUSE", async () => {
  const r = await analyserAvis(
    "http://127.0.0.1:8000",
    "cle",
    "Très bien",
    fausseReponse(403, { erreur: { code: "ACCES_REFUSE", message: "Refusé", champs: [] } }),
  );
  assert.equal(r.ok, false);
  assert.equal(r.code, "ACCES_REFUSE");
  assert.equal(r.message, MESSAGES.CLE);
});

test("9. analyserAvis traduit 422 ENTREE_INVALIDE", async () => {
  const r = await analyserAvis(
    "http://127.0.0.1:8000",
    "cle",
    "   ",
    fausseReponse(422, { erreur: { code: "ENTREE_INVALIDE", message: "Refus", champs: [] } }),
  );
  assert.equal(r.ok, false);
  assert.equal(r.code, "ENTREE_INVALIDE");
  assert.equal(r.message, MESSAGES.REFUS);
});

test("10. analyserAvis traduit 503 MODELE_INDISPONIBLE", async () => {
  const r = await analyserAvis(
    "http://127.0.0.1:8000",
    "cle",
    "Très bien",
    fausseReponse(503, { erreur: { code: "MODELE_INDISPONIBLE", message: "Absent", champs: [] } }),
  );
  assert.equal(r.ok, false);
  assert.equal(r.code, "MODELE_INDISPONIBLE");
  assert.equal(r.message, MESSAGES.SANS_MODELE);
});

test("11. analyserAvis traduit une erreur serveur 500", async () => {
  const r = await analyserAvis(
    "http://127.0.0.1:8000",
    "cle",
    "Très bien",
    fausseReponse(500, { erreur: { code: "ERREUR_INTERNE", message: "Erreur", champs: [] } }),
  );
  assert.equal(r.ok, false);
  assert.equal(r.code, "ERREUR_INTERNE");
  assert.match(r.message, /HTTP 500/);
});

test("12. analyserAvis traduit un échec réseau ou CORS en API injoignable", async () => {
  const fetchEnPanne = async () => {
    throw new TypeError("Failed to fetch");
  };
  const r = await analyserAvis("http://127.0.0.1:8000", "cle", "Très bien", fetchEnPanne);
  assert.equal(r.ok, false);
  assert.equal(r.code, "INJOIGNABLE");
  assert.equal(r.message, MESSAGES.INJOIGNABLE);
});
