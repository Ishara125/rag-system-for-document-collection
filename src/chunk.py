# src/chunk.py
"""
Read data/corpus.jsonl → write data/chunks.jsonl.
Each chunk maps to a parent doc_id (needed for eval).
"""
import json
import os
import re

os.makedirs("data", exist_ok=True)

MAX_WORDS = 280        # split abstracts longer than this
TARGET_WORDS = 180     # target size when splitting
OVERLAP_WORDS = 40

SENT_SPLIT = re.compile(r'(?<=[.!?])\s+')

def split_sentences(text):
    return [s.strip() for s in SENT_SPLIT.split(text.strip()) if s.strip()]

def chunk_abstract(text, title):
    full = f"{title}\n\n{text}".strip() if title else text.strip()
    if len(full.split()) <= MAX_WORDS:
        return [full]
    sents = split_sentences(full)
    chunks, current, current_len = [], [], 0
    for s in sents:
        w = len(s.split())
        if current_len + w > TARGET_WORDS and current:
            chunks.append(" ".join(current))
            overlap, olen = [], 0
            for prev in reversed(current):
                pw = len(prev.split())
                if olen + pw > OVERLAP_WORDS:
                    break
                overlap.insert(0, prev)
                olen += pw
            current, current_len = overlap, olen
        current.append(s)
        current_len += w
    if current:
        chunks.append(" ".join(current))
    return chunks

def main():
    chunks = []
    with open("data/corpus.jsonl", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            title = rec.get("title", "")
            text = rec.get("text", "")
            for i, ch in enumerate(chunk_abstract(text, title)):
                chunks.append({
                    "chunk_id": f'{rec["doc_id"]}::{i}',
                    "doc_id": rec["doc_id"],
                    "title": title,
                    "text": ch,
                })
    with open("data/chunks.jsonl", "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    n_docs = len({c["doc_id"] for c in chunks})
    print(f"Wrote {len(chunks)} chunks from {n_docs} docs")

if __name__ == "__main__":
    main()