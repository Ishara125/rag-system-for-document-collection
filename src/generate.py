# src/generate.py
"""
For every question: retrieve top-k chunks → generate a cited answer.
Writes results/generations.jsonl — the input for all Step 6 metrics.
"""
import json
import os
import re
import time
from dotenv import load_dotenv
from openai import OpenAI
from retrieve import Retriever

K = 5
MODEL = "openai/gpt-oss-120b"

SYSTEM_PROMPT = """You are a careful scientific assistant answering questions from a fixed corpus of abstracts.

You will receive a question and a set of context chunks, each prefixed with a chunk_id in brackets like [12345::0].

Rules:
1. Answer using ONLY the provided chunks. Do not use outside knowledge.
2. For every factual claim in your answer, include the chunk_id(s) you relied on in the "citations" list.
3. If the chunks fully answer the question, answer it directly.
4. If the chunks only partially answer, say what IS supported and what is NOT.
5. If the chunks do NOT contain the answer, set "cannot_answer": true and put a short explanation in "answer".
6. If chunks disagree with each other, say so explicitly and cite both sides.
7. Never invent facts. Never cite a chunk_id that is not in the provided list.

Return ONLY valid JSON, no prose outside it:
{
  "answer": "<your answer or abstention>",
  "citations": ["<chunk_id>", ...],
  "cannot_answer": <true|false>
}"""


def build_user_prompt(question, hits):
    ctx = "\n\n".join(
        f"[{h['chunk_id']}] (title: {h['title'][:100]})\n{h['text']}"
        for h in hits
    )
    return f"Question: {question}\n\nContext chunks:\n{ctx}"


def call_llm(client, messages, max_retries=6):
    """Call Groq with exponential backoff on 429."""
    for attempt in range(max_retries):
        try:
            r = client.chat.completions.create(
                model=MODEL,
                messages=messages,
                temperature=0.0,
                response_format={"type": "json_object"},
            )
            return r.choices[0].message.content
        except Exception as e:
            msg = str(e).lower()
            if "429" in msg or "rate limit" in msg or "rate_limit" in msg:
                wait = min(2 ** attempt, 30)
                print(f"    rate-limited, waiting {wait}s (attempt {attempt+1})")
                time.sleep(wait)
            else:
                raise
    raise RuntimeError("Max retries exceeded on rate limit")


def safe_parse(text):
    """Parse JSON; fall back to regex extraction; last resort wraps raw text."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.DOTALL)
        if m:
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError:
                pass
        return {"answer": text, "citations": [], "cannot_answer": False,
                "_parse_error": True}


def main():
    load_dotenv()
    os.makedirs("results", exist_ok=True)

    client = OpenAI(
        base_url="https://api.groq.com/openai/v1",
        api_key=os.environ["GROQ_API_KEY"],
    )
    retriever = Retriever()

    questions = [json.loads(l) for l in open("eval/questions.jsonl", encoding="utf-8")]
    print(f"Generating for {len(questions)} questions at K={K}\n")

    with open("results/generations.jsonl", "w", encoding="utf-8") as f:
        for i, q in enumerate(questions, 1):
            hits = retriever.retrieve(q["question"], k=K)
            user = build_user_prompt(q["question"], hits)
            raw = call_llm(client, [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": user},
            ])
            parsed = safe_parse(raw)

            record = {
                "question_id":      q["question_id"],
                "question_type":    q["question_type"],
                "question":         q["question"],
                "gold_doc_ids":     q["gold_doc_ids"],
                "retrieved_chunks": [
                    {"chunk_id": h["chunk_id"], "doc_id": h["doc_id"],
                     "title": h["title"], "score": h["score"]}
                    for h in hits
                ],
                "retrieved_context": [h["text"] for h in hits],
                "generated_answer":  parsed.get("answer", ""),
                "citations":         parsed.get("citations", []),
                "cannot_answer":     parsed.get("cannot_answer", False),
                "parse_error":       parsed.get("_parse_error", False),
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

            flag = "ABSTAIN" if record["cannot_answer"] else f"cit={len(record['citations'])}"
            print(f"  [{i:>3}/{len(questions)}] {q['question_id']:<18}  {flag}")

    print(f"\nWrote {len(questions)} rows → results/generations.jsonl")


if __name__ == "__main__":
    main()