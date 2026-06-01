# RAG Evaluation — Insurellm Knowledge Base

An end-to-end project for building, running, and **systematically evaluating** a
Retrieval-Augmented Generation (RAG) pipeline. Built on top of the Insurellm
fictional company knowledge base from the LLM Engineering course (Week 5), and
designed to be fully runnable locally with **Ollama + llama3.2** — no API key
required.

---

## Table of Contents

1. [What Is RAG?](#1-what-is-rag)
2. [The Two-Phase RAG Pipeline](#2-the-two-phase-rag-pipeline)
3. [The Knowledge Base](#3-the-knowledge-base)
4. [Retrieval Evaluation](#4-retrieval-evaluation)
   - [Mean Reciprocal Rank (MRR)](#41-mean-reciprocal-rank-mrr)
   - [Normalized Discounted Cumulative Gain (nDCG)](#42-normalized-discounted-cumulative-gain-ndcg)
   - [Keyword Coverage](#43-keyword-coverage)
5. [Answer Quality Evaluation — LLM-as-Judge](#5-answer-quality-evaluation--llm-as-judge)
6. [Advanced RAG: Query Rewriting and Reranking](#6-advanced-rag-query-rewriting-and-reranking)
7. [Test Dataset](#7-test-dataset)
8. [Project Structure](#8-project-structure)
9. [Setup and Usage](#9-setup-and-usage)
10. [Switching LLM Providers](#10-switching-llm-providers)
11. [Reading Evaluation Reports](#11-reading-evaluation-reports)
12. [Concepts at a Glance](#12-concepts-at-a-glance)

---

## 1. What Is RAG?

Large Language Models (LLMs) are trained on a fixed snapshot of the world. They
cannot answer questions about private, proprietary, or recently-updated
information — they simply were not trained on it.

**Retrieval-Augmented Generation (RAG)** solves this by splitting the problem in
two:

1. **Retrieval** — search a private knowledge base for the few documents most
   relevant to the user's question.
2. **Generation** — pass those documents as context to an LLM and ask it to
   answer *only* from that context.

The result is an LLM that can answer questions grounded in your own documents,
without retraining and without hallucinating facts it never learned.

```
User question
     │
     ▼
┌─────────────┐    vector similarity    ┌───────────────────┐
│  Embedding  │ ──────────────────────► │   Vector Store    │
│   Model     │                         │  (Chroma DB)      │
└─────────────┘                         └────────┬──────────┘
                                                 │ top-k chunks
                                                 ▼
                                        ┌─────────────────┐
                                        │   LLM (llama3.2)│
                                        │  + context       │
                                        └────────┬────────┘
                                                 │
                                                 ▼
                                           Final Answer
```

This project goes further: it does not just *build* a RAG system — it
**measures** how well each component works, using formal information-retrieval
metrics and LLM-based judgment.

---

## 2. The Two-Phase RAG Pipeline

### Phase 1 — Ingestion (offline, run once)

```
Markdown files  →  Text Splitter  →  Embedding Model  →  Chroma Vector DB
```

| Step | Tool | Details |
|------|------|---------|
| Load documents | `DirectoryLoader` + `TextLoader` | Loads every `.md` file; tags each with its folder name as `doc_type` |
| Split into chunks | `RecursiveCharacterTextSplitter` | 500-character chunks, 200-character overlap so context is never cut off mid-sentence |
| Embed chunks | `HuggingFaceEmbeddings` (default) | `all-MiniLM-L6-v2` — a 384-dimension sentence embedding model, runs fully locally |
| Persist | `Chroma` | SQLite-backed local vector store; re-created on every ingest run |

**Why overlap?** A 200-character overlap means each chunk shares context with
its neighbours. This prevents the situation where a critical sentence falls
exactly on a chunk boundary and is split across two non-contiguous pieces.

### Phase 2 — Answering (online, per question)

```
Question  →  Embed  →  Similarity Search  →  Prompt + Context  →  LLM  →  Answer
```

The system prompt constrains the LLM to answer *only* from the retrieved
context, and to explicitly say "I don't know" when the answer is absent. This
reduces hallucination significantly compared to a bare LLM.

---

## 3. The Knowledge Base

The knowledge base is a corpus of Markdown documents about **Insurellm**, a
fictional AI-powered insurance software company. It covers four domains:

| Folder | Contents | # Docs |
|--------|----------|--------|
| `products/` | Feature sheets and pricing tiers for 8 products (Carllm, Homellm, Lifellm, Healthllm, Bizllm, Markellm, Claimllm, Rellm) | 8 |
| `contracts/` | Client contracts with payment terms, durations, and SLA clauses | 32 |
| `employees/` | Employee profiles with job titles, salaries, locations, and achievements | 31 |
| `company/` | Company overview, culture doc, careers page, about page | 4 |

This diversity is intentional: good evaluation requires questions that span
multiple documents, force multi-hop reasoning, and test both factual recall
and inference.

---

## 4. Retrieval Evaluation

Before measuring answer quality, we measure *retrieval* quality: did the vector
store actually surface the right chunks? A perfect answer is impossible if the
relevant chunk was never retrieved.

Each test question comes with a list of **keywords** that *must* appear in the
retrieved chunks if retrieval succeeded. We measure this with three formal
information-retrieval metrics.

### 4.1 Mean Reciprocal Rank (MRR)

MRR answers the question: *"How high up in the ranked list does the first
relevant result appear?"*

For a single keyword, the **Reciprocal Rank (RR)** is:

```
RR = 1 / rank_of_first_relevant_chunk
```

If the keyword appears in the 1st chunk, RR = 1.0 (perfect).  
If it appears in the 2nd chunk, RR = 0.5.  
If it never appears, RR = 0.

For a question with multiple keywords, MRR is averaged across all keywords:

```
MRR = (1/|keywords|) × Σ RR(keyword_i)
```

**Range:** 0.0 (keyword never found) to 1.0 (always found in top position).  
**Threshold:** ≥ 0.9 is green; ≥ 0.75 is amber; < 0.75 is red.

### 4.2 Normalized Discounted Cumulative Gain (nDCG)

MRR only cares about the *first* hit. nDCG rewards systems that put *all*
relevant documents near the top of the ranking.

**Discounted Cumulative Gain (DCG)** sums relevance scores weighted by position,
applying a logarithmic discount so lower-ranked results contribute less:

```
DCG@k = Σ relevance_i / log₂(i + 1)     for i = 1 … k
```

Here we use binary relevance: 1 if the keyword is in the chunk, 0 otherwise.

**Ideal DCG (IDCG)** is the DCG you would get if all relevant chunks were
ranked first (the theoretical maximum for this query).

**nDCG** normalises DCG by IDCG so results are comparable across queries:

```
nDCG@k = DCG@k / IDCG@k
```

**Range:** 0.0 to 1.0. A score of 1.0 means every relevant chunk appeared
before every irrelevant one.

### 4.3 Keyword Coverage

The simplest metric: what percentage of expected keywords appeared *anywhere*
in the top-k retrieved chunks?

```
Coverage = (keywords_found / total_keywords) × 100
```

Coverage tells you whether the information even exists in the retrieved set —
regardless of where it was ranked. It is a useful complement to MRR/nDCG:
a low MRR with high coverage means the information is present but ranked poorly;
a low coverage means it was never retrieved at all.

---

## 5. Answer Quality Evaluation — LLM-as-Judge

Retrieval metrics only tell you whether the right *chunks* were found. They
say nothing about whether the LLM produced a *good answer* from those chunks.

We use the **LLM-as-judge** pattern: a second LLM call (using `JUDGE_MODEL`)
compares the generated answer to a human-written reference answer and scores it
on three dimensions from 1 to 5:

| Dimension | What it measures | Scores 5 when… |
|-----------|-----------------|----------------|
| **Accuracy** | Factual correctness vs. the reference | Answer is perfectly correct; any factual error forces a score of 1 |
| **Completeness** | Coverage of all information in the reference | Every fact from the reference answer is present |
| **Relevance** | Answers the question directly, without padding | The answer addresses exactly what was asked and nothing more |

**Why LLM-as-judge?** Human evaluation at scale is expensive and slow. An LLM
judge with a well-crafted rubric correlates strongly with human judgement
(a finding from the MT-Bench and Chatbot Arena papers) and can evaluate hundreds
of questions in minutes. The same model can be swapped out via `.env` so you
can compare judge consistency across providers.

**Structured outputs** enforce the schema: the judge must return a valid JSON
object with numeric scores and a feedback string. A regex-based fallback handles
models (like local llama3.2) that wrap JSON in prose or markdown fences.

---

## 6. Advanced RAG: Query Rewriting and Reranking

The simple RAG pipeline has a known weakness: the user's question may not use
the same vocabulary as the knowledge base. A question like *"Who leads the
auto product?"* will not match a document that says *"Rachel Martinez leads
product strategy for Carllm"* because the word "auto" never appears.

Setting `RAG_MODE=advanced` enables three enhancements:

### Query Rewriting

Before searching, the LLM rewrites the question into a search query optimised
for the vocabulary likely used in the knowledge base. Both the original and
rewritten queries are issued, and results are merged (deduplicating by content).

### Dual Retrieval

Retrieving `RERANK_RETRIEVAL_K` (default: 20) candidates from both queries
gives a broader pool before narrowing down to the final `RETRIEVAL_K` (default: 10).

### LLM Reranking

The LLM is shown all candidate chunks and asked to rank them by relevance to
the original question. This is more accurate than pure vector similarity because
the LLM understands semantic meaning rather than geometric distance in embedding
space. The top `RETRIEVAL_K` reranked chunks form the final context.

```
Question
   ├── Original query  ─► top-20 chunks ──┐
   └── Rewritten query ─► top-20 chunks ──┴─► merge & dedupe ─► LLM rerank ─► top-10 ─► Answer
```

The tradeoff is latency: advanced mode makes 2 extra LLM calls per question
(rewrite + rerank). Use it when retrieval quality matters more than speed.

---

## 7. Test Dataset

`evaluation/tests.jsonl` contains **150 test questions** covering the full
breadth of the Insurellm knowledge base. Each question has:

```json
{
  "question": "What is Avery Lancaster's current salary?",
  "keywords": ["$225,000", "Avery"],
  "reference_answer": "Avery Lancaster's current salary is $225,000.",
  "category": "direct_fact"
}
```

Questions are spread across eight categories designed to stress different
retrieval and reasoning capabilities:

| Category | What it tests | Example |
|----------|--------------|---------|
| `direct_fact` | Single-document lookup | "What is Carllm's Basic Tier monthly cost?" |
| `temporal` | Date/time facts | "When was Insurellm founded?" |
| `comparative` | Relative or percentage facts | "By what % did Sarah Williams improve user satisfaction?" |
| `numerical` | Counts, totals, quantities | "How many products does Insurellm offer?" |
| `relationship` | Who works on what | "Which product does Jessica Liu develop for?" |
| `spanning` | Facts that require joining two documents | "What is the salary of the CTO who joined in January 2017?" |
| `holistic` | Aggregate questions over the whole corpus | "What is the total contract value of all Healthllm contracts?" |

**Spanning and holistic questions are the hardest** — they require the retriever
to simultaneously surface chunks from multiple documents, and the LLM to
synthesise across them correctly. Poor performance on these categories
often signals that chunk size is too small or `RETRIEVAL_K` is too low.

---

## 8. Project Structure

```
rag-evaluation/
│
├── app.py                    # Gradio dashboard (Chat + Retrieval + Answer tabs)
├── cli.py                    # Command-line interface
├── config.py                 # Central configuration — reads everything from .env
├── llm.py                    # litellm wrapper: chat() and structured() (Pydantic)
│
├── rag/
│   ├── ingest.py             # Load → chunk → embed → persist to Chroma
│   └── answer.py             # Simple and advanced RAG pipeline
│
├── evaluation/
│   ├── metrics.py            # MRR, nDCG, keyword coverage functions
│   ├── evaluate.py           # Orchestrates retrieval + answer eval; saves reports
│   ├── test.py               # TestQuestion schema and JSONL loader
│   └── tests.jsonl           # 150 test questions across 8 categories
│
├── knowledge-base/
│   ├── products/             # 8 product feature sheets
│   ├── contracts/            # 32 client contracts
│   ├── employees/            # 31 employee profiles
│   └── company/              # 4 company documents
│
├── reports/                  # JSON evaluation reports (written at runtime)
├── vector_db/                # Chroma vector store (written by ingest)
│
├── .env.example              # Configuration template
└── requirements.txt          # Python dependencies
```

**Key design decisions:**

- **`config.py` as the single source of truth** — every knob (model names,
  paths, chunk sizes, RAG mode) is read from environment variables. Swapping
  providers requires only editing `.env`, not touching code.
- **`litellm` for provider abstraction** — the same `chat()` and `structured()`
  calls work against Ollama, OpenAI, or Anthropic. The model string (e.g.
  `ollama/llama3.2`, `openai/gpt-4o`) determines which provider is used.
- **Pydantic for structured outputs** — all LLM responses that need a schema
  (reranking order, judge scores) are parsed into Pydantic models, with a
  JSON-extraction fallback for local models that don't natively support
  `response_format`.

---

## 9. Setup and Usage

### Prerequisites

- Python 3.11+
- [Ollama](https://ollama.com) installed and running, with `llama3.2` pulled:
  ```bash
  ollama pull llama3.2
  ```

### Install

```bash
cd week5/rag-evaluation
pip install -r requirements.txt
cp .env.example .env          # defaults work out of the box with Ollama
```

### Step 1 — Build the vector store

```bash
python cli.py ingest
```

This loads all knowledge-base documents, splits them into chunks, embeds them
with `all-MiniLM-L6-v2`, and persists them to `vector_db/`. Run this once; re-run
whenever you change the knowledge base or chunking settings.

### Step 2a — Launch the Gradio dashboard

```bash
python app.py
```

Opens a browser with three tabs:
- **Chat** — ask questions and see retrieved source chunks alongside the answer
- **Retrieval Evaluation** — run the full 150-question retrieval benchmark
- **Answer Evaluation** — run the LLM-as-judge answer benchmark

### Step 2b — Use the CLI

```bash
# Ask a single question
python cli.py ask "Who founded Insurellm?"

# Run retrieval evaluation on the first 20 questions
python cli.py eval retrieval --limit 20

# Run answer evaluation on all questions
python cli.py eval answers

# Run both and save a report
python cli.py eval all

# Check active configuration
python cli.py config
```

Reports are saved as `reports/retrieval-YYYYMMDD-HHMMSS.json` and
`reports/answers-YYYYMMDD-HHMMSS.json`.

---

## 10. Switching LLM Providers

Edit `.env` (created from `.env.example`):

### OpenAI

```env
LLM_MODEL=openai/gpt-4.1-nano
JUDGE_MODEL=openai/gpt-4o
EMBEDDINGS=openai
OPENAI_EMBED_MODEL=text-embedding-3-large
OPENAI_API_KEY=sk-...
```

Then re-run `python cli.py ingest` to rebuild the vector store with OpenAI
embeddings. **Embeddings from different models are not interchangeable** — the
vector space changes, so retrieval will produce garbage if you mix them.

### Anthropic

```env
LLM_MODEL=anthropic/claude-haiku-4-5
JUDGE_MODEL=anthropic/claude-haiku-4-5
ANTHROPIC_API_KEY=sk-ant-...
```

Note: Anthropic does not provide embeddings. Keep `EMBEDDINGS=huggingface` and
only override the LLM and judge models.

### Advanced RAG mode

```env
RAG_MODE=advanced
RERANK_RETRIEVAL_K=20   # candidates retrieved before reranking
RETRIEVAL_K=10          # final chunks passed to the answer LLM
```

---

## 11. Reading Evaluation Reports

Reports are JSON files written to `reports/` after each evaluation run:

```json
{
  "kind": "retrieval",
  "timestamp": "20260531-143022",
  "model": "ollama/llama3.2",
  "judge_model": "ollama/llama3.2",
  "rag_mode": "simple",
  "aggregates": {
    "mrr": 0.8741,
    "ndcg": 0.8123,
    "coverage": 91.4
  },
  "rows": [
    {
      "question": "Who founded Insurellm?",
      "category": "direct_fact",
      "mrr": 1.0,
      "ndcg": 1.0,
      "coverage": 100.0,
      "keywords_found": 2,
      "total_keywords": 2
    },
    ...
  ]
}
```

Use these to compare configurations. For example, run `eval all` with
`RAG_MODE=simple`, save the report, switch to `RAG_MODE=advanced`, run again,
and diff the aggregate MRR and accuracy scores to quantify the improvement.

---

## 12. Concepts at a Glance

| Concept | Where in this project |
|---------|----------------------|
| Vector embeddings | `rag/ingest.py` → `config.get_embeddings()` |
| Cosine similarity search | `langchain_chroma.Chroma.similarity_search()` |
| Chunking strategy | `RecursiveCharacterTextSplitter` in `rag/ingest.py` |
| RAG prompt design | `SYSTEM_PROMPT` in `rag/answer.py` |
| Mean Reciprocal Rank | `evaluation/metrics.py` → `reciprocal_rank()` |
| nDCG | `evaluation/metrics.py` → `ndcg()` |
| LLM-as-judge | `evaluation/evaluate.py` → `evaluate_answer()` |
| Structured outputs | `llm.py` → `structured()` with Pydantic schema |
| Query rewriting | `rag/answer.py` → `_rewrite_query()` |
| LLM reranking | `rag/answer.py` → `_rerank()` |
| Provider abstraction | `litellm` throughout; model string set in `.env` |
| Evaluation dataset | `evaluation/tests.jsonl` — 150 questions, 8 categories |
