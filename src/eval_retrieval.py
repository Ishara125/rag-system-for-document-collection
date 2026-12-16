# src/eval_retrieval.py
"""
Evaluate retrieval against SciFact qrels.
Metrics: Precision@K, Recall@K, MRR, Hit Rate.

Run from repo root:
    python -m src.eval_retrieval
or from src/:
    python eval_retrieval.py
"""
import json
import os
from collections import defaultdict

try:
    from .retrieve import Retriever
except ImportError:
    from retrieve import Retriever

K_LIST = [1, 5, 10, 20]
MAIN_K = 10


def load_qrels(path="eval/qrels.jsonl"):
    qrels = defaultdict(set)
    with open(path, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if rec["score"] > 0:
                qrels[str(rec["query_id"])].add(str(rec["corpus_id"]))
    return qrels


def load_queries(path="eval/queries.jsonl"):
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            out[str(rec["_id"])] = rec["text"]
    return out


def dedupe_by_doc(chunks):
    """Preserve rank order, keep first chunk per doc_id."""
    seen, out = set(), []
    for c in chunks:
        if c["doc_id"] not in seen:
            seen.add(c["doc_id"])
            out.append(c)
    return out


def metrics_for_k(retrieved_ids, relevant, k):
    retrieved_ids = [str(d) for d in retrieved_ids[:k]]
    n_hit = sum(1 for d in retrieved_ids if d in relevant)
    precision = n_hit / k
    recall = n_hit / len(relevant) if relevant else 0.0
    first_hit_rank = 0
    for rank, d in enumerate(retrieved_ids, 1):
        if d in relevant:
            first_hit_rank = rank
            break
    mrr = 1.0 / first_hit_rank if first_hit_rank else 0.0
    return {
        "retrieved_doc_ids": retrieved_ids,
        "n_hits": n_hit,
        "precision": precision,
        "recall": recall,
        "first_hit_rank": first_hit_rank,
        "mrr": mrr,
    }


def summarize(per_query, k):
    n = len(per_query)
    return {
        "n": n,
        "k": k,
        "precision": sum(p["precision"] for p in per_query) / n,
        "recall": sum(p["recall"] for p in per_query) / n,
        "mrr": sum(p["mrr"] for p in per_query) / n,
        "hit_rate": sum(1 for p in per_query if p["n_hits"] > 0) / n,
        "zero_hits": sum(1 for p in per_query if p["n_hits"] == 0),
    }


def main():
    os.makedirs("results", exist_ok=True)
    qrels = load_qrels()
    queries = load_queries()
    common = sorted(set(queries) & set(qrels))
    print(f"Queries: {len(queries)}  |  With qrels: {len(common)}\n")

    if len(common) == 0:
        q_sample = list(queries)[:3]
        r_sample = list(qrels)[:3]
        print("FATAL: zero overlap between queries and qrels.")
        print("  sample query keys:", q_sample,
              [type(x).__name__ for x in q_sample])
        print("  sample qrel keys: ", r_sample,
              [type(x).__name__ for x in r_sample])
        return

    retriever = Retriever()
    print("Retriever ready\n")

    # Retrieve ONCE per query at the largest K, reuse for all cutoffs
    max_k = max(K_LIST)
    ranked_docs = {}
    for qid in common:
        hits = retriever.retrieve(queries[qid], k=max(max_k * 5, 100))
        ranked_docs[qid] = [c["doc_id"] for c in dedupe_by_doc(hits)]

    # Compute metrics at each K
    per_query_main = []
    summary_rows = []
    for k in K_LIST:
        per_query = []
        for qid in common:
            m = metrics_for_k(ranked_docs[qid], qrels[qid], k)
            m.update({
                "query_id": qid,
                "query": queries[qid],
                "n_relevant": len(qrels[qid]),
            })
            per_query.append(m)

        s = summarize(per_query, k)
        summary_rows.append(s)
        print(f"=== K = {k} ===")
        print(f"  Precision@{k:<2d}   {s['precision']:.4f}")
        print(f"  Recall@{k:<2d}      {s['recall']:.4f}")
        print(f"  MRR@{k:<2d}         {s['mrr']:.4f}")
        print(f"  Hit rate@{k:<2d}    {s['hit_rate']:.4f}")
        print(f"  Zero-hit queries   {s['zero_hits']}\n")

        if k == MAIN_K:
            per_query_main = per_query

    # ── Save aggregate metrics ──
    with open("results/retrieval_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_rows, f, indent=2)
    print("Saved aggregate metrics → results/retrieval_summary.json")
    for row in summary_rows:
        print(f"  K={row['k']:<2d}  P@K={row['precision']:.4f}  "
              f"R@K={row['recall']:.4f}  MRR={row['mrr']:.4f}")

    # ── Dump worst-first for failure analysis ──
    per_query_main.sort(key=lambda x: (x["recall"], x["mrr"]))
    with open("results/retrieval_per_query.jsonl", "w", encoding="utf-8") as f:
        for pq in per_query_main:
            f.write(json.dumps(pq, ensure_ascii=False) + "\n")
    print(f"\nSaved {len(per_query_main)} per-query rows "
          f"→ results/retrieval_per_query.jsonl")

    print("\n--- 5 worst queries (K=10, worst recall first) ---")
    for pq in per_query_main[:5]:
        fhr = pq["first_hit_rank"] or "MISS"
        print(f"  recall={pq['recall']:.2f}  first_hit={fhr}  "
              f"qid={pq['query_id']}")
        print(f"    {pq['query'][:100]}")


if __name__ == "__main__":
    main()