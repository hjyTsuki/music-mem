import hashlib
import math
import re
from collections import defaultdict


def _tokens(text):
    return re.findall(r"[a-zA-Z0-9♭#]+", str(text).lower())


def embed_text(text, dims=512):
    """Dependency-free hashed bag-of-words embedding.

    This is an embedding-style dense vector for local experiments. Replace this
    function with an embedding API/model later without changing callers.
    """
    vector = [0.0] * dims
    counts = defaultdict(int)
    for token in _tokens(text):
        counts[token] += 1

    for token, count in counts.items():
        digest = hashlib.md5(token.encode("utf-8")).digest()
        index = int.from_bytes(digest[:4], "little") % dims
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        vector[index] += sign * (1.0 + math.log(count))

    norm = math.sqrt(sum(value * value for value in vector))
    if norm:
        vector = [value / norm for value in vector]
    return vector


def cosine(left, right):
    return sum(a * b for a, b in zip(left, right))


def memory_text(memory):
    return " ".join(
        [
            str(memory.get("song_id", "")),
            f"level {memory.get('level', '')}",
            str(memory.get("question", "")),
            str(memory.get("answer", "")),
            str(memory.get("summary", "")),
        ]
    )


def retrieve_top_k(query, memories, top_k=5):
    query_vector = embed_text(query)
    scored = []
    for memory in memories:
        mem_vector = memory.get("_embedding")
        if mem_vector is None:
            mem_vector = embed_text(memory_text(memory))
            memory["_embedding"] = mem_vector
        scored.append((cosine(query_vector, mem_vector), memory))

    scored.sort(key=lambda pair: (-pair[0], pair[1].get("id", "")))
    return [
        {"score": score, "memory": memory}
        for score, memory in scored[:top_k]
        if score > 0
    ]


def retrieve_bm25_top_k(query, memories, top_k=5, k1=1.5, b=0.75):
    query_terms = _tokens(query)
    if not query_terms or not memories:
        return []

    docs = []
    document_frequency = defaultdict(int)
    for memory in memories:
        terms = _tokens(memory_text(memory))
        frequencies = defaultdict(int)
        for term in terms:
            frequencies[term] += 1
        for term in frequencies:
            document_frequency[term] += 1
        docs.append((memory, frequencies, len(terms)))

    avg_len = sum(length for _, _, length in docs) / len(docs)
    total_docs = len(docs)
    scored = []

    for memory, frequencies, doc_len in docs:
        score = 0.0
        for term in query_terms:
            tf = frequencies.get(term, 0)
            if tf == 0:
                continue
            df = document_frequency[term]
            idf = math.log(1 + (total_docs - df + 0.5) / (df + 0.5))
            denom = tf + k1 * (1 - b + b * doc_len / avg_len)
            score += idf * (tf * (k1 + 1)) / denom
        scored.append((score, memory))

    scored.sort(key=lambda pair: (-pair[0], pair[1].get("id", "")))
    return [
        {"score": score, "memory": memory}
        for score, memory in scored[:top_k]
        if score > 0
    ]


def retrieve(query, memories, top_k=5, retriever="bm25"):
    if retriever == "bm25":
        return retrieve_bm25_top_k(query, memories, top_k=top_k)
    if retriever == "hash":
        return retrieve_top_k(query, memories, top_k=top_k)
    raise ValueError(f"Unknown retriever: {retriever}")
