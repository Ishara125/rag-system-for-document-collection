# src/download_corpus.py
import json
import os
from datasets import load_dataset

os.makedirs("data", exist_ok=True)

print("Downloading BEIR SciFact from Hugging Face...")
# Load the corpus split
corpus_ds = load_dataset("BeIR/scifact", "corpus", split="corpus")
print(f"Corpus documents: {len(corpus_ds)}")

records = []
for row in corpus_ds:
    records.append({
        "doc_id": row["_id"],
        "title": row.get("title", "") or "",
        "text": row["text"],
    })

with open("data/corpus.jsonl", "w", encoding="utf-8") as f:
    for r in records:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

print(f"Wrote {len(records)} documents → data/corpus.jsonl")

# Also save queries and qrels — you will need these for evaluation later
queries_ds = load_dataset("BeIR/scifact", "queries", split="queries")
qrels_ds = load_dataset("BeIR/scifact-qrels", split="test")

with open("eval/queries.jsonl", "w", encoding="utf-8") as f:
    for row in queries_ds:
        f.write(json.dumps({"_id": row["_id"], "text": row["text"]}) + "\n")

with open("eval/qrels.jsonl", "w", encoding="utf-8") as f:
    for row in qrels_ds:
        f.write(json.dumps({
            "query_id": row["query-id"],
            "corpus_id": row["corpus-id"],
            "score": row["score"],
        }) + "\n")

print(f"Wrote {len(queries_ds)} queries → eval/queries.jsonl")
print(f"Wrote {len(qrels_ds)} qrels → eval/qrels.jsonl")