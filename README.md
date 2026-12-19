# 📘 PaperLens — Pipeline RAG pour spécifications 3GPP

> Chatbot RAG (Retrieval-Augmented Generation) capable de répondre à des questions techniques sur les spécifications 3GPP (TS 23.501, TS 24.501, …), avec citations vérifiées, routage par spécification et évaluation du retrieval et du QA.

---

## 📋 Table des matières

- [Vue d'ensemble](#-vue-densemble)
- [Architecture du pipeline](#-architecture-du-pipeline)
- [Arborescence du projet](#-arborescence-du-projet)
- [Prérequis](#-prérequis)
- [Installation](#-installation)
- [Configuration](#-configuration)
- [Pipeline pas à pas](#-pipeline-pas-à-pas)
  - [1. Extraction](#1-extraction)
  - [2. Chunking](#2-chunking)
  - [3. Embedding + Indexation (storing)](#3-embedding--indexation-storing)
  - [4. Retrieval](#4-retrieval)
  - [5. Génération](#5-génération)
- [Utilisation rapide (CLI)](#-utilisation-rapide-cli)
- [Évaluation](#-évaluation)
- [Green IT : impact environnemental](#-green-it--impact-environnemental)
- [Format des données](#-format-des-données)
- [Modules principaux](#-modules-principaux)
- [Dépannage](#-dépannage)
- [Licence](#-licence)

---

## 🔍 Vue d'ensemble

**PaperLens** transforme des PDF de spécifications 3GPP en un assistant conversationnel qui :

1. **Extrait** le contenu structuré (texte, tableaux, images) via **MinerU** + **Gemini** pour les tableaux complexes.
2. **Découpe** le document en chunks **hiérarchiques**, **page-aware** et **section-aware**.
3. **Indexe** les chunks dans une base vectorielle (**Qdrant**) et un index lexical (**BM25**).
4. **Retrouve** les passages pertinents par **recherche hybride** (BM25 + dense, fusion RRF, reranking Cross-Encoder optionnel).
5. **Génère** une réponse fondée **uniquement** sur le contexte retrouvé, avec **citations vérifiées** `[S#]` → `(Source : TS 23.501, p. 42, § 5.21.2.3)`.
6. **Évalue** la qualité du retrieval (Hit@K, Precision@K, MRR) et du QA (traces JSON complètes).
7. **Mesure l'impact environnemental** de chaque appel LLM (énergie, CO2, eau) avec **EcoLogits** pour les API et par mesure de puissance pour le LLM local.

Le système gère plusieurs spécifications simultanément, avec **routage automatique** par numéro (`23.501`, `TS 23.501`, `3GPP TS 24.501`…) et **planification** des questions composites ou comparatives en sous-questions.

---

## 🏗️ Architecture du pipeline

```
PDF 3GPP
   │
   ▼
┌────────────────────────────────────────────────────────────┐
│ 1. EXTRACTION (MinerU + Gemini)                            │
│    extraction/extractor.py  →  *.final.json                │
│    extraction/document_builder.py, document_mapper.py      │
└────────────────────────────────────────────────────────────┘
   │
   ▼
┌────────────────────────────────────────────────────────────┐
│ 2. CHUNKING (chunker_v2.py)                                │
│    runner_chunking_v2.py  →  chunks.json                   │
└────────────────────────────────────────────────────────────┘
   │
   ▼
┌────────────────────────────────────────────────────────────┐
│ 3. EMBEDDING + STORING (index_chunks_runner.py)            │
│    SentenceTransformer + Qdrant + BM25                     │
│    →  storage/vector/  +  storage/bm25/bm25.pkl            │
└────────────────────────────────────────────────────────────┘
   │
   ▼
┌────────────────────────────────────────────────────────────┐
│ 4. RETRIEVAL (hybrid_retriever.py)                         │
│    BM25 + Dense → RRF → (Cross-Encoder rerank)             │
└────────────────────────────────────────────────────────────┘
   │
   ▼
┌────────────────────────────────────────────────────────────┐
│ 5. GÉNÉRATION (answer_question.py + ask_cli.py)            │
│    QueryPlanner → Retrieval → LLM (API) → Citations        │
└────────────────────────────────────────────────────────────┘
```

---

## 📂 Arborescence du projet

```
chatbot_rag/
├── app/
│   ├── application/
│   │   ├── answer_question.py            # Use case principal QA
│   │   ├── ask_cli.py                    # CLI question/réponse
│   │   ├── index_chunks_runner.py        # Indexation Qdrant + BM25
│   │   ├── eval_qa_runner.py             # Évaluation QA
│   │   ├── eval_retrieval_runner.py      # Évaluation retrieval
│   │   ├── green_it_report.py            # Analyse Green IT (API vs local, top-k)
│   │   └── services/
│   │       ├── hybrid_retriever.py       # BM25 + Dense + RRF + rerank
│   │       ├── rrf_fusion.py             # Reciprocal Rank Fusion
│   │       ├── retrieval_filter.py       # Filtrage post-fusion
│   │       ├── context_builder.py        # Contexte [S#] pour le LLM
│   │       ├── citation_formatter.py     # [S#] → sources vérifiées
│   │       ├── query_planner.py          # Découpage en sous-questions
│   │       ├── retrieved_chunk.py        # Vue applicative du chunk
│   │       └── specification_routing.py  # Routage par numéro de spec
│   ├── config/
│   │   └── settings.py                   # Configuration globale
│   ├── domain/
│   │   ├── entities/                     # Document, Block, Section…
│   │   ├── repositories/                 # Ports (interfaces)
│   │   ├── value_objects/                # IDs, SectionPath
│   │   └── exceptions.py
│   └── infrastructure/
│       ├── chunking/
│       │   ├── chunker_v2.py             # Chunker hiérarchique
│       │   └── runner_chunking_v2.py     # CLI du chunker
│       ├── embeddings/
│       │   └── sentence_transformer_embedder.py
│       ├── extraction/
│       │   ├── extractor.py              # Pipeline MinerU
│       │   ├── document_builder.py       # Items → arbre de sections
│       │   ├── document_mapper.py        # JSON → Document (domaine)
│       │   ├── hierarchy.py              # Détection niveaux/titres
│       │   ├── page_filter.py            # Filtre en-têtes/pieds 3GPP
│       │   ├── table_enricher.py         # Enrichissement tableaux
│       │   ├── runner.py                 # Lancement MinerU
│       │   ├── statistics.py             # Stats + TOC
│       │   └── table_parser.py           # HTML → rows
│       ├── gemini/
│       │   ├── api.py                    # Appel Gemini (retry/parse)
│       │   ├── gemini_client.py
│       │   └── gemini_prompts.py         # Prompts d'extraction tableaux
│       ├── green/
│       │   └── impacts.py                # Énergie / CO2 / eau (EcoLogits + mesure locale)
│       ├── llm/
│       │   ├── api_llm.py                # LLM via API (Gemini, Groq, OpenAI...)
│       │   ├── factory.py                # Choix API / Ollama
│       │   └── ollama_llm.py             # LLM local (comparaison)
│       ├── bm25/
│       │   └── rank_bm25_index.py
│       ├── reranking/
│       │   └── cross_encoder_reranker.py
│       └── vector_store/
│           └── qdrant_local_store.py
├── data/
│   ├── raw/                              # PDF sources
│   ├── output/
│   │   ├── chunks.json                   # Chunks d'une spec
│   │   └── all_chunks.json               # Chunks fusionnés (toutes specs)
│   ├── debug/                            # JSON intermédiaires MinerU
│   ├── eval/                             # Jeux de questions + résultats
│   └── logs/queries.jsonl                # Traces des requêtes
├── storage/
│   ├── vector/                           # Qdrant local
│   └── bm25/bm25.pkl                     # Index BM25
├── tools/                                # Scripts utilitaires
├── .gitignore
├── pyproject.toml
└── README.md
```

---

## ✅ Prérequis

- **Python ≥ 3.10**
- **MinerU** (extraction PDF → JSON structuré) : <https://github.com/opendatalab/MinerU>
- **Une clé API LLM** (par défaut **Google Gemini**, gratuite sur <https://aistudio.google.com/apikey>) — ou Groq, OpenAI, OpenRouter, Mistral
- *(Optionnel)* **Ollama** uniquement pour la comparaison API vs LLM local : <https://ollama.com>
- **Clé API Google Gemini** (pour l'extraction enrichie des tableaux)
- **Qdrant** (mode local, pas de serveur requis)
- Modèle d'embedding Sentence-Transformers anglais : `nomic-ai/nomic-embed-text-v1.5` (768 dimensions, utilisé pour l'index fourni)
- Modèle de reranking Cross-Encoder : `cross-encoder/ms-marco-MiniLM-L-6-v2`

---

## 🚀 Installation

```bash
# 1. Cloner le dépôt
git clone <URL_DU_DEPOT>
cd chatbot_rag

# 2. Créer un environnement virtuel
python -m venv .venv
source .venv/bin/activate          # Windows : .venv\Scripts\activate

# 3. Installer le package et ses dépendances
pip install -e .
# ou
uv sync
```

Installez ensuite **MinerU** séparément (seulement si vous refaites l'extraction : les chunks et l'index sont déjà fournis).

---

## 🔧 Configuration

Copiez le modèle de configuration puis mettez votre clé :

```bash
cp .env.example .env      # Windows : copy .env.example .env
```

```env
# --- LLM via API (par défaut) ---
PAPERLENS_LLM_PROVIDER=gemini          # gemini | groq | openai | openrouter | mistral | custom | ollama
GEMINI_API_KEY=votre_cle_api           # sert aussi à l'extraction des tableaux
# PAPERLENS_LLM_API_MODEL=gemini-2.5-flash   # vide = modèle par défaut du fournisseur
PAPERLENS_TEMPERATURE=0.0
PAPERLENS_LLM_MAX_TOKENS=2048
PAPERLENS_LLM_API_MAX_RETRIES=5        # quotas gratuits : réessaie après une erreur 429

# --- Green IT (voir la section dédiée) ---
PAPERLENS_GREEN_ENABLED=true           # énergie / CO2 / eau de chaque appel LLM
PAPERLENS_GREEN_LOCAL_ZONE=FRA         # mix électrique de la machine (FRA, TUN, WOR...)
PAPERLENS_GREEN_LOCAL_POWER_W=65       # puissance du PC si aucun GPU NVIDIA n'est mesurable
```

| Fournisseur | `PAPERLENS_LLM_PROVIDER` | Variable de clé | Modèle par défaut |
|---|---|---|---|
| Google Gemini | `gemini` | `GEMINI_API_KEY` | `gemini-2.5-flash` |
| Groq | `groq` | `GROQ_API_KEY` | `llama-3.3-70b-versatile` |
| OpenAI | `openai` | `OPENAI_API_KEY` | `gpt-4o-mini` |
| OpenRouter | `openrouter` | `OPENROUTER_API_KEY` | `meta-llama/llama-3.3-70b-instruct` |
| Mistral | `mistral` | `MISTRAL_API_KEY` | `mistral-small-latest` |
| Autre serveur compatible OpenAI | `custom` | `PAPERLENS_LLM_API_KEY` + `PAPERLENS_LLM_API_BASE_URL` | à fixer avec `PAPERLENS_LLM_API_MODEL` |
| LLM local (comparaison) | `ollama` | — | `PAPERLENS_LLM_MODEL=qwen3:8b` |

Toutes les variables sont préfixées par `PAPERLENS_` (voir `app/config/settings.py`). Le choix de l'adaptateur se fait dans `app/infrastructure/llm/factory.py` ; l'adaptateur API est `app/infrastructure/llm/api_llm.py`.

**Comparaison API vs local (bonus)** : lancez l'évaluation deux fois en changeant seulement le fournisseur, le nom du LLM est enregistré dans le `config` du fichier de résultats :

```bash
python -m app.application.eval_qa_runner data/eval/qa_questions.json -o data/eval/qa_results_gemini.json
PAPERLENS_LLM_PROVIDER=ollama python -m app.application.eval_qa_runner data/eval/qa_questions.json -o data/eval/qa_results_ollama.json
```

---

## ⚙️ Pipeline pas à pas

### 1. Extraction

#### 1.1 Lancer MinerU sur un PDF

```bash
python -m app.infrastructure.extraction.extractor \
    data/raw/23501-i40.pdf \
    --base-dir data/raw
```

Le pipeline produit une série de fichiers JSON intermédiaires (voir docstring de `extractor.py`) :

| Étape | Fichier produit                         | Rôle                                               |
| ----- | --------------------------------------- | -------------------------------------------------- |
| 1     | `<stem>_content_list.json`              | Sortie brute MinerU (page_idx 0-based)             |
| 2     | `<stem>_content_list.filtered.json`     | Suppression des blocs `discarded`                  |
| 3     | `<stem>_content_list.hierarchized.json` | Correction `type`/`text_level`, suppression `bbox` |
| 4     | `<stem>_content_list.merged.json`       | Fusion des titres coupés                           |
| 5     | `<stem>_content_list.annotated.json`    | `path_section` ajouté, textes vides retirés        |
| 6     | `<stem>_content_list.no_titles.json`    | Items de titre retirés                             |
| 7     | `<stem>_content_list.final.json`        | `page_idx` converti en 1-based                     |

L'arbre final est écrit dans `data/debug/<stem>.json`.

#### 1.2 Enrichir les tableaux avec Gemini

L'extraction des tableaux complexes (multi-niveaux, cellules fusionnées) est déléguée à Gemini via `extraction/gemini_prompts.py` (prompt `PROMPT` + `GEMINI_TABLE_HINT`) et `app/infrastructure/gemini/api.py` (retry, fallback multi-modèles, parsing JSON strict).

Le module `page_filter.py` supprime automatiquement les en-têtes/pieds répétés (`Release 18`, `3GPP TS 23.501 V18.12.0 (2025-09)`, `ETSI…`) et **extrait** ces métadonnées (`specification`, `version`, `release`, `publication`).

---

### 2. Chunking

```bash
python -m app.infrastructure.chunking.runner_chunking_v2 \
    data/debug/23501-i40.json \
    -o data/output/chunks_23501.json \
    --title "3GPP TS 23.501 — System architecture for the 5G System" \
    --spec "3GPP TS 23.501" \
    --release 18 \
    --version V18.12.0 \
    --document-id "11111111-1111-1111-1111-111111111111" \
    --max-tokens 512 \
    --overlap 64
```

**Règles clés (`chunker_v2.py`)** :

- 🚫 Un chunk **ne traverse jamais deux pages**.
- 🚫 Un chunk **ne traverse jamais deux sections** (`path_section`).
- 🧩 Seuls les items texte d'une même page/section sont compactés sous `max_tokens`.
- 🔁 L'overlap est appliqué **uniquement à l'intérieur d'une page**.
- 📊 Un tableau = 1 chunk si le Markdown tient sous `max_tokens`, sinon découpé en plusieurs parties (caption + header + footnote répétés, `(part i/N)`).
- 🖼️ Une image / un chart = 1 chunk (jamais fusionné), avec caption + footnote.

**Format de sortie d'un chunk** :

```json
{
  "chunk_id": "1111..._0001",
  "document_id": "1111...",
  "document_title": "3GPP TS 23.501 — …",
  "specification": "3GPP TS 23.501",
  "release": "18",
  "version": "V18.12.0",
  "text": "Section: 5.21.2.3 Procedure for AMF Auto-recovery\n\n<texte>",
  "token_count": 412,
  "metadata": {
    "chunk_index": 1,
    "type": "text",
    "page_idx": 42,
    "path_section": "5 High level features > 5.21 ... > 5.21.2.3 ...",
    "image_path": null
  }
}
```

**Fusion multi-specs** : concaténez tous les `chunks_<spec>.json` dans `data/output/all_chunks.json` (le CLI d'indexation attend ce fichier unique).

---

### 3. Embedding + Indexation (storing)

```bash
python -m app.application.index_chunks_runner data/output/all_chunks.json --batch-size 32
```

Ce que fait le runner :

1. **Charge** `all_chunks.json` (vérifie l'absence de `chunk_id` dupliqués).
2. **Charge l'embedder** (`SentenceTransformerEmbedder`).
3. **Vectorise + upsert** dans **Qdrant local** (`storage/vector/`, collection `paperlens_chunks`) par batch.
4. **Ajoute au BM25** (`storage/bm25/bm25.pkl`) et persiste.
5. Affiche un résumé (total chunks, documents, dimension, chemins, durée).

À la sortie :

```
storage/
├── vector/           # Qdrant local
└── bm25/bm25.pkl     # Index BM25
```

---

### 4. Retrieval

Le retrieval est exposé par `HybridRetriever` et utilisé par :

- `AskCli` (`ask_cli.py`) pour les questions interactives / one-shot.
- `eval_retrieval_runner.py` pour l'évaluation du retrieval seul.

**Modes disponibles** :

| Mode         | BM25 | Dense | RRF | Reranker |
| ------------ | :--: | :---: | :-: | :------: |
| `bm25`       |  ✅  |  ❌   | ❌  |    ❌    |
| `dense`      |  ❌  |  ✅   | ❌  |    ❌    |
| `rrf`        |  ✅  |  ✅   | ✅  |    ❌    |
| `rrf_rerank` |  ✅  |  ✅   | ✅  |    ✅    |

**Chaîne de traitement** :

1. Embedding de la requête → `vector_store.search()`
2. BM25 `bm25_index.search()`
3. Fusion **RRF** (`rrf_fusion.py`, `k=60`)
4. Filtrage (`retrieval_filter.py` : `min_relevance_score`, `max_chunks`, `max_context_tokens`)
5. **Reranking Cross-Encoder** optionnel (`cross_encoder_reranker.py`)

Exemple d'appel programmatique :

```python
from app.application.services.hybrid_retriever import HybridRetriever

retriever = HybridRetriever(
    embedder=embedder,
    vector_store=qdrant,
    bm25_index=bm25,
    rrf_k=60,
    use_bm25=True,
    use_dense=True,
    use_rrf=True,
    reranker=reranker,
    use_reranker=True,
    reranker_candidate_k=30,
)
fused = retriever.retrieve("What is the role of the AMF?", top_k=50)
```

---

### 5. Génération

#### 5.1 CLI interactif / one-shot

```bash
# Une question
python -m app.application.ask_cli "What is the role of the AMF?" --spec 23.501

# Question comparative (routage multi-spec auto)
python -m app.application.ask_cli "Compare the AMF in 23.501 and 24.501"

# Réponse seule (sans trace)
python -m app.application.ask_cli "What is the role of the AMF?" --answer-only

# Voir le contexte envoyé au LLM
python -m app.application.ask_cli "What is the role of the AMF?" --show-context

# Mode interactif
python -m app.application.ask_cli
```

#### 5.2 Pipeline interne (`answer_question.py`)

```
question + spec optionnelle
    ↓
QueryPlanner  (si question composite/comparative)
    ↓  par sous-question :
expand_query (acronymes 3GPP) + question
    ↓
HybridRetriever  (BM25 + Dense + RRF + rerank)
    ↓
filtrage par spec(s) + diversité de sections
    ↓
LLM  (SYSTEM_PROMPT strict, réponses ≤ 4 phrases, citations [S#] obligatoires)
    ↓
apply_citations  ([S#] → "Source : TS 23.501, p. 42, § 5.21.2.3")
    ↓
unsupported_terms  (termes techniques non cités → log warn)
    ↓
fusion des sous-réponses
```

**Règles du system prompt** (voir `answer_question.py`) :

- ✅ Utiliser **uniquement** le contexte fourni.
- ✅ Maximum 4 phrases courtes, en anglais.
- ✅ Chaque phrase doit citer au moins un chunk `[S#]`.
- ❌ Ne jamais écrire de noms de documents, sections ou numéros bibliographiques.
- ❌ Si l'information est absente → réponse exacte : `I could not find this information in the documents.`

#### 5.3 Traces

Chaque question génère une ligne JSON dans `data/logs/queries.jsonl` :

```json
{
  "timestamp": "2025-12-04T10:00:00",
  "question": "What is the role of the AMF?",
  "sub_questions": [{ "...": "..." }],
  "final_answer": "...(Source : TS 23.501, p. 42, § 5.21.2.3)"
}
```

---

## 🖥️ Utilisation rapide (CLI)

```bash
# 1. Extraire (MinerU + Gemini)
python -m app.infrastructure.extraction.extractor data/raw/23501.pdf

# 2. Chunker
python -m app.infrastructure.chunking.runner_chunking_v2 \
    data/debug/23501.json -o data/output/chunks_23501.json \
    --spec "3GPP TS 23.501" --release 18 --version V18.12.0 \
    --document-id "11111111-1111-1111-1111-111111111111"

# 3. Fusionner les chunks de toutes les specs dans all_chunks.json

# 4. Indexer (Qdrant + BM25)
python -m app.application.index_chunks_runner data/output/all_chunks.json

# 5. Poser une question
python -m app.application.ask_cli "What is the role of the AMF?" --spec 23.501

# 6. Application de démonstration (Streamlit, affichage des sources)
streamlit run app/ui/streamlit_app.py
```

---

## 🧪 Évaluation

### 6.1 Évaluation du retrieval (annotations manuelles)

```bash
# Étape 1 : générer les résultats pour chaque mode
python -m app.application.eval_retrieval_runner \
    data/eval/questions.json \
    data/eval/config.json \
    -o data/eval/results.json

# Sortie :
#   data/eval/results_bm25.json
#   data/eval/results_dense.json
#   data/eval/results_rrf.json
#   data/eval/results_rrf_rerank.json

# Étape 2 : annoter chaque chunk ("relevant": true/false)

# Étape 3 : scorer un fichier
python -m app.application.eval_retrieval_runner \
    data/eval/questions.json data/eval/config.json \
    -o data/eval/results_rrf_rerank.json \
    --score
```

Métriques calculées : **Hit@3 / @5 / @10**, **Precision@3 / @5 / @10**, **MRR**.

#### Format `data/eval/config.json`

```json
{
  "top_k": 10,
  "max_chunks": 100,
  "max_context_tokens": 6000,
  "min_relevance_score": 0.012,
  "rrf_k": 60,
  "reranker_candidate_k": 30
}
```

> `min_relevance_score` ne s'applique **qu'au mode `rrf`** (les scores BM25, cosinus et Cross-Encoder ne sont pas comparables).

#### Format `data/eval/questions.json`

```json
[
  { "id": "q01", "query": "What is the role of the AMF?" },
  {
    "id": "q02",
    "query": "Explain the PDU session establishment",
    "expect_no_answer": false
  }
]
```

### 6.2 Évaluation du QA complet

```bash
python -m app.application.eval_qa_runner \
    data/eval/qa_questions.json \
    -o data/eval/qa_results.json
```

Chaque résultat contient : routing, chunks complets envoyés au LLM, réponse brute, réponse finale, citations vérifiées, `not_found`, `llm_stats`, durée.

#### Format `data/eval/qa_questions.json`

```json
[
  {
    "id": "qa01",
    "category": "definition",
    "spec": "23.501",
    "question": "What is the role of the AMF?"
  }
]
```

---

### 6.3 Scoring automatique (tableaux comparatifs)

Les sections attendues de chaque question et les notes manuelles des réponses sont dans `data/eval/gold.json`. Le script suivant calcule, **sans recharger aucun modèle**, Recall@1/3/5/10 et MRR pour chaque configuration (BM25, dense, hybride, hybride + reranker, avec et sans routage) ainsi que les métriques de génération (section attendue dans le contexte, précision des citations, fidélité, routage, refus hors corpus, exactitude) :

```bash
python -m app.application.eval_score_runner
```

Sortie : `data/eval/evaluation_report.md` (tableaux) et `data/eval/evaluation_scores.json` (détail).

---

## 🌱 Green IT : impact environnemental

Chaque appel au LLM est accompagné d'une estimation de son **énergie (Wh)**, de ses **émissions (g CO2e)** et de sa **consommation d'eau (mL)**. Les valeurs apparaissent dans les logs (`Green  : 0.21 Wh · 0.09 gCO2e · 0.87 mL d'eau`), dans l'interface Streamlit sous chaque réponse et dans les traces d'évaluation (`llm_stats.impacts` de `qa_results.json`).

### Comment c'est mesuré

| LLM | Méthode | Ce qui est compté |
|---|---|---|
| API (`gemini`, `openai`, `mistral`) | [EcoLogits](https://ecologits.ai) à partir du modèle et des tokens générés | GPU du datacenter, PUE, eau de refroidissement (WUE), mix électrique, fabrication des serveurs. Résultat en fourchette min–max, car la taille des modèles fermés est estimée. |
| API open source (`groq`, `openrouter` avec Llama 70B/8B) | EcoLogits, modèle ouvert de même taille | idem |
| Local (`ollama`) | Puissance mesurée × durée de l'appel | GPU mesuré avec NVML (`pip install nvidia-ml-py`) + reste de la machine (`PAPERLENS_GREEN_LOCAL_BASE_POWER_W`), sinon puissance moyenne `PAPERLENS_GREEN_LOCAL_POWER_W`. CO2 et eau avec les facteurs du mix électrique EcoLogits de `PAPERLENS_GREEN_LOCAL_ZONE`. |

Le code est dans `app/infrastructure/green/impacts.py` ; les adaptateurs `api_llm.py` et `ollama_llm.py` ajoutent le résultat à `last_stats["impacts"]`. Si EcoLogits n'est pas installé, la réponse est produite normalement et l'impact est simplement absent.

| Variable | Défaut | Rôle |
|---|---|---|
| `PAPERLENS_GREEN_ENABLED` | `true` | Active la mesure |
| `PAPERLENS_GREEN_API_ZONE` | *(vide)* | Mix électrique du datacenter de l'API (vide = valeur EcoLogits du fournisseur) |
| `PAPERLENS_GREEN_ECOLOGITS_MODEL` | *(vide)* | Force la référence EcoLogits, ex. `google/gemini-2.5-flash` |
| `PAPERLENS_GREEN_LOCAL_ZONE` | `FRA` | Mix électrique de la machine locale |
| `PAPERLENS_GREEN_LOCAL_POWER_W` | `65` | Puissance moyenne du PC sans mesure GPU |
| `PAPERLENS_GREEN_LOCAL_BASE_POWER_W` | `25` | Puissance hors GPU quand le GPU est mesuré |

### Analyse : API vs local, taille du contexte et top-k

```bash
python -m app.application.green_it_report                 # mix FRA et TUN, PC 65 W
python -m app.application.green_it_report --power-w 90 --zones FRA WOR
```

Le script relit les traces mesurées de `qa_results.json` (31 appels de `qwen3:8b` en local) et `evaluation_scores.json`, sans relancer de modèle. Sortie : [`data/eval/green_it_report.md`](data/eval/green_it_report.md) et `green_it_report.json`.

**Profil mesuré d'une réponse** : 2 844 tokens de contexte, 115 tokens générés, 21 s en local. La génération prend 81 % du temps : lire un token de contexte coûte environ 115 fois moins que d'en générer un.

**Impact par réponse** (mêmes tokens pour tous, valeur centrale) :

| Modèle | Énergie | CO2 | Eau |
|---|---|---|---|
| Local `qwen3:8b`, PC 65 W, mix France | 0,38 Wh | 0,016 g | 1,4 mL |
| Local `qwen3:8b`, PC 65 W, mix Tunisie | 0,38 Wh | 0,21 g | 1,5 mL |
| API `gemini-2.5-flash` | 0,21 Wh | 0,09 g | 0,87 mL |
| API `mistral-small-latest` | 0,04 Wh | 0,0048 g | 0,24 mL |
| API `gpt-4o-mini` | 0,0087 Wh | 0,0037 g | 0,031 mL |

**Effet du top-k** (retrieval hybride + reranker avec routage, LLM local) :

| top-k | Tokens d'entrée | Recall@k | Durée | Énergie |
|---|---|---|---|---|
| 3 | 1 499 | 80 % | 16,4 s | 0,30 Wh |
| 5 | 2 490 | 85 % | 19,2 s | 0,35 Wh |
| 10 | 4 968 | 85 % | 28,6 s | 0,52 Wh |

Doubler le contexte ralentit aussi la génération (7,1 → 5,2 tokens/s mesurés entre 5 et 10 chunks), car le cache KV grossit.

### Recommandation

1. **Envoyer 5 chunks au LLM plutôt que 10, avec le reranker** : même Recall (85 %), 50 % de tokens de contexte en moins et **33 % d'énergie en moins par réponse** en local (0,52 → 0,35 Wh, 28,6 → 19,2 s), environ 14 % côté API. Descendre à 3 chunks ne gagne que 15 % de plus et fait perdre 5 points de Recall.
2. **API ou local dépend de l'électricité** : le PC consomme plus d'énergie que toutes les API (0,38 Wh), mais avec le mix français très bas carbone il émet moins de CO2 que `gemini-2.5-flash`. Avec le mix tunisien, la même réponse locale émet 57 fois plus que `gpt-4o-mini`. Le local se justifie pour la confidentialité et la démo hors ligne ; au quotidien, une API légère dans un datacenter bas carbone est la plus sobre.
3. **Choisir le plus petit modèle qui tient la qualité** : entre les API, l'énergie par réponse varie d'un facteur 25, bien plus que le gain obtenu sur le top-k. Valider la qualité avec `eval_qa_runner` avant de changer.
4. **Plafonner les réponses** avec `PAPERLENS_LLM_MAX_TOKENS=512` : les réponses font 115 tokens en moyenne, le plafond ne coupe rien et évite qu'une génération qui s'emballe multiplie la facture.

**Limites** : EcoLogits 0.12 ne compte pas encore les tokens d'entrée (le gain côté API est estimé avec le rapport prefill/decode mesuré en local) ; la puissance du PC est une hypothèse (fourchette 40–100 W dans le rapport) tant que la mesure NVML n'est pas disponible ; la fabrication du PC local n'est pas comptée.

---

## 📦 Format des données

### `all_chunks.json`

Liste de chunks (voir §2). Champs obligatoires :

| Champ                   | Type   | Description                                 |
| ----------------------- | ------ | ------------------------------------------- |
| `chunk_id`              | string | Unique globalement (`<doc_id>_<index>`)     |
| `document_id`           | string | UUID du document                            |
| `specification`         | string | ex. `3GPP TS 23.501`                        |
| `text`                  | string | Texte préfixé par `Section: <path_section>` |
| `token_count`           | int    | Nombre de tokens approximatif               |
| `metadata.page_idx`     | int    | Page 1-based                                |
| `metadata.path_section` | string | Chemin hiérarchique de section              |
| `metadata.type`         | string | `text` / `table` / `image` / `chart`        |

### `queries.jsonl`

Une ligne par requête, avec sous-questions, chunks utilisés, citations, `not_found`, statistiques LLM.

---

## 🧩 Modules principaux

| Module                           | Rôle                                           |
| -------------------------------- | ---------------------------------------------- |
| `extraction/extractor.py`        | Orchestrateur MinerU → JSON final              |
| `extraction/document_builder.py` | Items MinerU → arbre de sections 3GPP          |
| `extraction/document_mapper.py`  | JSON → `Document` du domaine                   |
| `extraction/page_filter.py`      | Filtre headers/footers + méta 3GPP             |
| `gemini/api.py`                  | Extraction tableaux via Gemini (retry, parse)  |
| `chunking/chunker_v2.py`         | Chunker hiérarchique page/section-aware        |
| `chunking/runner_chunking_v2.py` | CLI du chunker                                 |
| `index_chunks_runner.py`         | Embedding + upsert Qdrant + BM25               |
| `hybrid_retriever.py`            | Retrieval configurable (BM25/Dense/RRF/rerank) |
| `rrf_fusion.py`                  | Reciprocal Rank Fusion                         |
| `retrieval_filter.py`            | Filtrage post-fusion                           |
| `query_planner.py`               | Découpage en sous-questions                    |
| `specification_routing.py`       | Routage par numéro de spec                     |
| `context_builder.py`             | Contexte `[S#]` pour le LLM                    |
| `citation_formatter.py`          | `[S#]` → sources vérifiées                     |
| `answer_question.py`             | Use case principal QA                          |
| `ask_cli.py`                     | CLI question/réponse + traces                  |
| `eval_retrieval_runner.py`       | Évaluation retrieval                           |
| `eval_qa_runner.py`              | Évaluation QA complet                          |
| `green/impacts.py`               | Énergie / CO2 / eau par appel LLM (EcoLogits)  |
| `green_it_report.py`             | Analyse Green IT : API vs local, top-k         |

---

## 🛠️ Dépannage

| Problème                                | Cause probable                             | Solution                                                                   |
| --------------------------------------- | ------------------------------------------ | -------------------------------------------------------------------------- |
| `FileNotFoundError: all_chunks.json`    | Pas encore fusionné les chunks             | Concaténer tous les `chunks_<spec>.json`                                   |
| `Duplicate chunk_id detected`           | Deux documents ont le même `--document-id` | Passer un UUID différent par document                                      |
| `Gemini failed after several attempts`  | Quota / réseau                             | Vérifier `GEMINI_API_KEY`, réessayer, ajuster `MAX_ATTEMPTS`               |
| Aucun chunk trouvé pour une question    | Index vide ou spec inconnue                | Relancer `index_chunks_runner`, vérifier `SpecificationRouter.available()` |
| `Cross-Encoder reranking failed`        | Modèle indisponible                        | Vérifier `RERANKER_MODEL`, un fallback RRF est appliqué                    |
| Réponse `I could not find this information in the documents.` | Aucun chunk pertinent                      | Vérifier l'indexation, la spec ciblée, `min_relevance_score`               |

---

## 📄 Licence

À définir (ex. MIT, Apache-2.0).

---

### ✍️ Notes

- Tous les chemins de stockage sont relatifs à `data/` et `storage/` (voir `settings.py`).
- Le pipeline est **idempotent** : relancer `index_chunks_runner` met à jour Qdrant et BM25 sans doublons (upsert par `chunk_id`).
- `chatbot_rag.egg-info/` est généré par `pip install -e .` — ne pas versionner.
- Le dossier `storage/` peut être volumineux ; ajoutez-le à `.gitignore`.
