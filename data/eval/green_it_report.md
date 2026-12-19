# Analyse Green IT de PaperLens

Générée par `python -m app.application.green_it_report` à partir des traces mesurées de `qa_results.json` (pipeline complet, hybride RRF + routage, `qwen3:8b` en local via Ollama) et de `evaluation_scores.json`. Les impacts API viennent d'EcoLogits ; l'impact local est la puissance de la machine × la durée mesurée.

## 1. Profil mesuré d'une réponse (LLM local)

| Mesure | Valeur |
|---|---|
| Appels LLM analysés | 31 (28 réponses, 3 refus « hors contexte ») |
| Tokens d'entrée moyens (prompt + contexte) | 2844 |
| Tokens générés moyens | 115 |
| Durée moyenne d'un appel | 20,9 s (médiane 19,7 s) |
| Lecture du contexte (prefill) | 776 tokens/s |
| Génération (decode) | 6,8 tokens/s |
| Part du temps passé à générer | 81 % |

Lire un token de contexte coûte environ 115 fois moins que générer un token : la génération domine la facture, mais un contexte plus long ralentit aussi la génération (voir § 3).

## 2. Impact par réponse : LLM par API vs LLM local

Même requête pour tous : 2844 tokens en entrée, 115 tokens générés. Valeur centrale (min–max).

| Modèle | Énergie (Wh) | CO2 (g CO2e) | Eau (mL) | CO2 pour 1 000 questions (g) |
|---|---|---|---|---|
| Local qwen3:8b (PC 65 W, mix FRA) | 0,38 (0,23–0,58) | 0,016 (0,0096–0,024) | 1,4 (0,85–2,1) | 15,6 |
| Local qwen3:8b (PC 65 W, mix TUN) | 0,38 (0,23–0,58) | 0,21 (0,13–0,32) | 1,5 (0,91–2,3) | 211 |
| API gemini-2.5-flash | 0,21 (0,16–0,26) | 0,09 (0,07–0,11) | 0,87 (0,66–1,1) | 89,5 |
| API gpt-4o-mini | 0,0087 (0,0079–0,0095) | 0,0037 (0,0034–0,004) | 0,031 (0,029–0,034) | 3,7 |
| API mistral-small-latest | 0,04 | 0,0048 | 0,24 | 4,8 |
| Modèle open source 8B en datacenter (mix FRA) | 0,0095 | 0,0012 | 0,04 (0,035–0,044) | 1,2 |
| Modèle open source 8B en datacenter (mix TUN) | 0,0095 | 0,0062 | 0,042 (0,038–0,047) | 6,2 |

- Local : puissance moyenne du PC pendant la génération 65 W (fourchette 40–100 W, laptop avec GPU partiellement utilisé ; en exécution réelle elle est mesurée par NVML si un GPU NVIDIA est présent). La fabrication du PC n'est pas comptée.
- API : EcoLogits inclut la fabrication des GPU (embodied), le PUE et le WUE du datacenter. Les modèles fermés ont une taille estimée, d'où les fourchettes larges.
- « Modèle open source 8B en datacenter » : modèle de la même taille que qwen3:8b servi sur GPU de datacenter (référence EcoLogits Llama 3.1 8B).

## 3. Effet de la taille du contexte et du top-k

### 3.1 Mesuré (LLM local)

| Chunks envoyés | Appels | Tokens d'entrée | Tokens générés | Vitesse de génération | Durée | Énergie (Wh) |
|---|---|---|---|---|---|---|
| 5 | 24 | 2 490 | 115 | 7,1 tok/s | 19,5 s | 0,35 |
| 10 | 4 | 4 968 | 113 | 5,2 tok/s | 28,9 s | 0,52 |

Doubler le contexte ne double pas seulement la lecture : la vitesse de génération baisse d'environ 0,83 token/s par 1 000 tokens de contexte (le cache KV grossit). Chaque chunk ajoute en moyenne 496 tokens. La simulation ci-dessous recompose la durée avec ces vitesses mesurées.

### 3.2 Simulation du top-k (réponse de longueur constante)

Recall@k : retrieval hybride + reranker avec routage, 20 questions annotées (`evaluation_scores.json`).

| top-k | Tokens d'entrée | Recall@k | Durée locale | Énergie locale (Wh) | CO2 local, mix FRA (g) | Énergie API gemini-2.5-flash (Wh)* |
|---|---|---|---|---|---|---|
| 3 | 1499 | 80 % | 16,4 s | 0,3 | 0,012 | 0,24 |
| 4 | 1994 | 85 % | 17,7 s | 0,32 | 0,013 | 0,25 |
| 5 | 2490 | 85 % | 19,2 s | 0,35 | 0,014 | 0,25 |
| 6 | 2986 | 85 % | 20,8 s | 0,38 | 0,016 | 0,26 |
| 8 | 3977 | 85 % | 24,4 s | 0,44 | 0,018 | 0,28 |
| 10 | 4968 | 85 % | 28,6 s | 0,52 | 0,021 | 0,29 |

\* EcoLogits 0.12 ne modélise pas encore les tokens d'entrée : la part du contexte côté API est estimée avec le rapport de coût prefill/decode mesuré en local. C'est une approximation, pas une mesure.

## 4. Recommandation

1. **Envoyer 5 chunks au LLM plutôt que 10, avec le reranker.** Recall@5 = 85 % contre 85 % au top-10 : aucune perte de qualité de retrieval, pour 50 % de tokens de contexte en moins et 33 % d'énergie en moins par réponse en local (0,52 → 0,35 Wh, 28,6 → 19,2 s), environ 14 % côté API.
   Descendre à top-3 ne ferait gagner que 15 % d'énergie de plus, pour un Recall qui tombe à 80 % : pas rentable.
2. **API ou local : tout dépend de l'électricité.** Le PC consomme 0,38 Wh par réponse, plus que toutes les API (0,0087 à 0,21 Wh), car il génère beaucoup plus lentement qu'un GPU de datacenter. Avec le mix FRA (très bas carbone), il émet pourtant 0,016 g CO2e, moins que API gemini-2.5-flash (0,09 g).
   Avec le mix TUN, la même réponse locale émet 0,21 g CO2e, 57 fois plus que API gpt-4o-mini : dans ce cas l'API légère est le meilleur choix.
   Le local reste pertinent pour la confidentialité des documents et la démo hors ligne ; pour un usage quotidien, une API légère hébergée dans un datacenter bas carbone est la plus sobre.
3. **Choisir le plus petit modèle qui tient la qualité.** Entre les API, l'énergie par réponse varie d'un facteur 25 (API gpt-4o-mini vs API gemini-2.5-flash), bien plus que ce que le réglage du top-k apporte. Valider la qualité avec `eval_qa_runner` avant de changer de modèle.
4. **Plafonner la longueur des réponses** (`PAPERLENS_LLM_MAX_TOKENS=512` au lieu de 2 048) : la génération représente 81 % du temps d'un appel ; les réponses mesurées font 115 tokens en moyenne, le plafond ne coupe donc rien et évite qu'une réponse qui s'emballe multiplie la facture.
