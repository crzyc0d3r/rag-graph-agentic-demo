"""Pattern 1 — standard (vector) RAG.

Documents are embedded with TF-IDF and retrieval is cosine similarity
between the query vector and each document vector. Great for single-hop
factual lookups; blind to relationships between chunks.
"""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class VectorRAG:
    def __init__(self, documents: list[str]):
        self.documents = documents
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.doc_matrix = self.vectorizer.fit_transform(documents)

    def retrieve(self, query: str, k: int = 3) -> list[tuple[float, str]]:
        q_vec = self.vectorizer.transform([query])
        sims = cosine_similarity(q_vec, self.doc_matrix)[0]
        order = np.argsort(sims)[::-1][:k]
        return [(float(sims[i]), self.documents[i]) for i in order if sims[i] > 0]

    def answer(self, query: str, k: int = 3) -> dict:
        hits = self.retrieve(query, k)
        context = [doc for _, doc in hits]
        return {
            "pattern": "vector RAG",
            "retrieved": [f"{score:.2f}  {doc}" for score, doc in hits],
            "answer": " ".join(context) if context else "No relevant context found.",
        }
