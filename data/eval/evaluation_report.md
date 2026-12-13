# Résultats d'évaluation

Calculés par `python -m app.application.eval_score_runner` à partir des fichiers `data/eval/results_20_simple_<mode>.json`, `qa_results.json` et `gold.json`.

## 1. Retrieval (20 questions simples, top-10)

Une réponse est pertinente si le chunk appartient à une section attendue (ou une de ses sous-sections) définie dans `gold.json`.

| Configuration | Routage | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR |
|---|---|---|---|---|---|---|
| BM25 seul | sans | 30 % | 45 % | 50 % | 75 % | 0.407 |
| BM25 seul | avec | 30 % | 45 % | 55 % | 75 % | 0.420 |
| Dense seul | sans | 70 % | 85 % | 85 % | 90 % | 0.763 |
| Dense seul | avec | 70 % | 85 % | 85 % | 90 % | 0.763 |
| Hybride (BM25 + dense, RRF) | sans | 50 % | 70 % | 85 % | 90 % | 0.628 |
| Hybride (BM25 + dense, RRF) | avec | 60 % | 70 % | 85 % | 90 % | 0.678 |
| Hybride + reranker | sans | 65 % | 80 % | 85 % | 85 % | 0.729 |
| Hybride + reranker | avec | 70 % | 80 % | 85 % | 85 % | 0.762 |

« Avec routage » : les chunks des autres spécifications sont retirés du classement, comme le fait `AnswerQuestionUseCase`. Ce filtrage est appliqué aux top-10 déjà enregistrés (approximation sans nouvelle exécution).

## 2. Génération (pipeline complet : hybride RRF + routage, LLM `qwen3:8b`)

| Catégorie | n | Contexte contient la section attendue | Précision des citations | Citation correcte (≥1) | Citations valides | Fidélité (aucun terme non sourcé) | Routage correct | Refus correct | Exactitude (note manuelle) |
|---|---|---|---|---|---|---|---|---|---|
| Simples | 20 | 90 % | 72 % | 90 % | 100 % | 95 % | 100 % | 100 % | 78 % |
| Transversales | 7 | 100 % | 74 % | 86 % | 100 % | 100 % | 33 % | 100 % | 71 % |
| Hors corpus | 3 | – | – | – | – | – | – | 100 % | 100 % |
| **Total** | 30 | 93 % | 73 % | 89 % | 100 % | 96 % | 85 % | 100 % | 78 % |

- *Routage correct* : question simple → spécification attendue utilisée ; question transversale → les deux spécifications sont citées.
- *Fidélité* : proxy automatique, aucun sigle technique de la réponse n'est absent des chunks cités.
- *Exactitude* : note manuelle (1 / 0,5 / 0) dans `gold.json`.

## 3. Détail par question (génération)

| id | Catégorie | Contexte | Citations OK | Specs citées | Fidèle | Note | Termes non sourcés |
|---|---|---|---|---|---|---|---|
| s01 | simple | 0 % | 0 % | 23.501 | oui | 0.5 | – |
| s02 | simple | 100 % | 33 % | 23.501 | non | 1 | DNS, EASDF |
| s03 | simple | 0 % | 0 % | 23.501 | oui | 0 | – |
| s04 | simple | 100 % | 100 % | 23.501 | oui | 1 | – |
| s05 | simple | 100 % | 50 % | 23.501 | oui | 1 | – |
| s06 | simple | 100 % | 100 % | 23.501 | oui | 1 | – |
| s07 | simple | 100 % | 100 % | 23.501 | oui | 1 | – |
| s08 | simple | 100 % | 67 % | 23.501 | oui | 0.5 | – |
| s09 | simple | 100 % | 100 % | 23.501 | oui | 0.5 | – |
| s10 | simple | 100 % | 100 % | 23.501 | oui | 1 | – |
| n01 | simple | 100 % | 100 % | 24.501 | oui | 1 | – |
| n02 | simple | 100 % | 100 % | 24.501 | oui | 0.5 | – |
| n03 | simple | 100 % | 75 % | 24.501 | oui | 1 | – |
| n04 | simple | 100 % | 40 % | 24.501 | oui | 0.5 | – |
| n05 | simple | 100 % | 100 % | 24.501 | oui | 1 | – |
| n06 | simple | 100 % | 33 % | 24.501 | oui | 0.5 | – |
| n07 | simple | 100 % | 100 % | 24.501 | oui | 1 | – |
| n08 | simple | 100 % | 100 % | 24.501 | oui | 0.5 | – |
| n09 | simple | 100 % | 100 % | 24.501 | oui | 1 | – |
| n10 | simple | 100 % | 50 % | 24.501 | oui | 1 | – |
| t01 | transversal | 100 % | 0 % | 23.501 | oui | 0.5 | – |
| t02 | transversal | 100 % | 67 % | 23.501, 24.501 | oui | 1 | – |
| t03 | transversal | 100 % | 50 % | 23.501 | oui | 0.5 | – |
| t04 | transversal | 100 % | 100 % | 23.501 | oui | 1 | – |
| t05 | transversal | 100 % | 100 % | 23.501 | oui | 0.5 | – |
| t06 | transversal | 100 % | 100 % | 23.501, 24.501 | oui | 1 | – |
| t07 | transversal | 100 % | 100 % | 23.501 | oui | 0.5 | – |
| o01 | hors corpus | – | – | – | – | 1 | refus : oui |
| o02 | hors corpus | – | – | – | – | 1 | refus : oui |
| o03 | hors corpus | – | – | – | – | 1 | refus : oui |
