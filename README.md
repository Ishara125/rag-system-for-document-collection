# RAG System for Document Collection

A small Retrieval-Augmented Generation (RAG) system built on a public document
collection, with retrieval evaluated using **Precision@K**, **Recall@K**, and
**MRR**.

## Corpus

- **BEIR SciFact** (scientific abstracts, ~5,183 documents)
- Source: Hugging Face `datasets` — `BeIR/scifact` (corpus + queries) and
  `BeIR/scifact-qrels` (relevance judgments)
- Download: `src/download_corpus.py`
  → writes `data/corpus.jsonl`, `eval/queries.jsonl`, `eval/qrels.jsonl`

## Pipeline

| Script | Purpose |
|---|---|
| `src/download_corpus.py` | Download BEIR SciFact corpus + queries + qrels |
| `src/chunk.py`           | Split documents into chunks → `data/chunks.jsonl` |
| `src/index.py`           | Embed chunks with `all-MiniLM-L6-v2` → `data/index.faiss` |
| `src/retrieve.py`        | `Retriever` class (FAISS inner-product search) |
| `src/eval_retrieval.py`  | Precision@K / Recall@K / MRR evaluation |
| `src/evaluate.py`        | Entry point that calls `eval_retrieval.main()` |
| `src/generate.py`        | Answer generation over retrieved context |
| `src/build_questions.py` | Build manual question set → `eval/questions.jsonl` |

## Setup

```bash
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows:
.venv\Scripts\activate

pip install -r requirements.txt

### Results

Evaluated on the **300 SciFact test queries** that have qrels in `eval/qrels.jsonl`.

| K  | Precision@K | Recall@K | MRR    | Hit rate@K |
|----|-------------|----------|--------|------------|
| 1  | 0.4900      | 0.4715   | 0.4900 | 0.4900     |
| 5  | 0.1627      | 0.7389   | 0.5919 | 0.7567     |
| 10 | 0.0887      | 0.7916   | 0.5981 | 0.8033     |
| 20 | 0.0483      | 0.8540   | 0.6025 | 0.8633     |

Main K = 10. Per-query breakdown (sorted worst-first):
`results/retrieval_per_query.jsonl`.