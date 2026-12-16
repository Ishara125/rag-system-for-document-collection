# src/retrieve.py
"""
Retrieval interface. Usage:
    from src.retrieve import Retriever
    r = Retriever()
    hits = r.retrieve("query", k=10)   # list of dicts, sorted by descending score
"""
import json
import faiss
from sentence_transformers import SentenceTransformer

class Retriever:
    def __init__(self,
                 index_path="data/index.faiss",
                 meta_path="data/chunks_meta.jsonl",
                 index_meta_path="data/index_meta.json"):
        self.index = faiss.read_index(index_path)
        self.chunks = [json.loads(l) for l in open(meta_path, encoding="utf-8")]
        meta = json.load(open(index_meta_path))
        self.model = SentenceTransformer(meta["model_name"])
        assert self.index.ntotal == len(self.chunks), \
            f"Index ({self.index.ntotal}) ≠ chunks ({len(self.chunks)})"

    def retrieve(self, query: str, k: int = 10):
        q = self.model.encode([query], normalize_embeddings=True,
                              convert_to_numpy=True).astype("float32")
        scores, idxs = self.index.search(q, k)
        out = []
        for score, idx in zip(scores[0], idxs[0]):
            if idx < 0:
                continue
            c = self.chunks[idx]
            out.append({
                "chunk_id": c["chunk_id"],
                "doc_id": c["doc_id"],
                "title": c["title"],
                "text": c["text"],
                "score": float(score),
            })
        return out

if __name__ == "__main__":
    import sys
    r = Retriever()
    q = sys.argv[1] if len(sys.argv) > 1 else "Does vitamin D reduce COVID-19 severity?"
    print(f"\nQuery: {q}\n")
    for i, h in enumerate(r.retrieve(q, k=5), 1):
        print(f"{i}. [{h['score']:.3f}] ({h['doc_id']}) {h['title'][:80]}")