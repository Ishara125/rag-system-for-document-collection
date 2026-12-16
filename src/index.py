# src/index.py
"""
Read data/chunks.jsonl → embed → save data/index.faiss + data/chunks_meta.jsonl.
"""
import json
import faiss
from sentence_transformers import SentenceTransformer

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
BATCH_SIZE = 64

def main():
    chunks = [json.loads(l) for l in open("data/chunks.jsonl", encoding="utf-8")]
    print(f"Loaded {len(chunks)} chunks")

    print(f"Loading model {MODEL_NAME}...")
    model = SentenceTransformer(MODEL_NAME)

    print("Embedding...")
    emb = model.encode(
        [c["text"] for c in chunks],
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype("float32")

    dim = emb.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(emb)
    print(f"Built FAISS index: {index.ntotal} vectors, dim={dim}")

    faiss.write_index(index, "data/index.faiss")
    with open("data/chunks_meta.jsonl", "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    with open("data/index_meta.json", "w") as f:
        json.dump({"model_name": MODEL_NAME, "dim": dim, "n": index.ntotal}, f)
    print("Saved data/index.faiss + data/chunks_meta.jsonl")

if __name__ == "__main__":
    main()