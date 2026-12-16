# src/build_questions.py
"""
Build the 4-type question bank → eval/questions.jsonl.
Reads:  eval/queries.jsonl, eval/qrels.jsonl, eval/manual_questions.jsonl
"""
import json
import random
from collections import defaultdict

random.seed(42)               # reproducible sampling
N_EXISTS = 50
N_PARTIAL = 40


def load_jsonl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")]


def main():
    queries = load_jsonl("eval/queries.jsonl")
    qrels_rows = load_jsonl("eval/qrels.jsonl")

    # query_id -> set of relevant doc_ids
    qrels = defaultdict(set)
    for r in qrels_rows:
        if r["score"] > 0:
            qrels[str(r["query_id"])].add(str(r["corpus_id"]))

    # Partition queries by how many relevant docs they have
    single = [q for q in queries if len(qrels.get(str(q["_id"]), set())) == 1]
    multi  = [q for q in queries if len(qrels.get(str(q["_id"]), set())) >= 2]
    print(f"Queries with 1 relevant doc: {len(single)}")
    print(f"Queries with 2+ relevant docs: {len(multi)}")

    out = []

    # Type 1: answer EXISTS — queries with exactly 1 relevant doc (unambiguous gold)
    for q in random.sample(single, min(N_EXISTS, len(single))):
        qid = str(q["_id"])
        out.append({
            "question_id": f"exists_{qid}",
            "question_type": "exists",
            "question": q["text"],
            "gold_doc_ids": sorted(qrels[qid]),
            "source_query_id": qid,
        })

    # Type 2: answer PARTIALLY EXISTS — queries whose answer spans 2+ docs
    #   These require cross-doc synthesis; no single chunk has the full answer.
    for q in random.sample(multi, min(N_PARTIAL, len(multi))):
        qid = str(q["_id"])
        out.append({
            "question_id": f"partial_{qid}",
            "question_type": "partially_exists",
            "question": q["text"],
            "gold_doc_ids": sorted(qrels[qid]),
            "source_query_id": qid,
        })

    # Types 3 & 4: hand-authored in eval/manual_questions.jsonl
    manual = load_jsonl("eval/manual_questions.jsonl")
    for m in manual:
        out.append({
            "question_id": m["question_id"],
            "question_type": m["question_type"],
            "question": m["question"],
            "gold_doc_ids": [],                # by design: none exist
            "source_query_id": None,
        })

    with open("eval/questions.jsonl", "w", encoding="utf-8") as f:
        for q in out:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")

    # Summary
    from collections import Counter
    counts = Counter(q["question_type"] for q in out)
    print(f"\nWrote {len(out)} questions → eval/questions.jsonl")
    for t, n in counts.items():
        print(f"  {t:<20s} {n}")


if __name__ == "__main__":
    main()

    