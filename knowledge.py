"""The agent's own knowledge base: notes with embeddings, searched by cosine similarity."""
import math

EMBED_MODEL = "gemini-embedding-001"
DIMENSIONS = 768


def embed(client, text: str) -> list[float]:
    response = client.embeddings.create(model=EMBED_MODEL, input=[text], dimensions=DIMENSIONS)
    return [round(x, 5) for x in response.data[0].embedding]


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


def search(client, notes: list[dict], query: str, top_k: int = 3) -> list[dict]:
    if not notes:
        return []
    q = embed(client, query)
    scored = sorted(notes, key=lambda n: cosine(q, n["embedding"]), reverse=True)[:top_k]
    return [{"id": n["id"], "title": n["title"], "text": n["text"], "source": n["source"],
             "similarity": round(cosine(q, n["embedding"]), 3)} for n in scored]
