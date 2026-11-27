"""Recuperação semântica com MMR (Maximum Marginal Relevance)."""

from __future__ import annotations

import numpy as np

from .config import Settings, settings
from .llm import OllamaEmbedder
from .store import DocumentStore, SearchHit


def _mmr(
    query_vector: list[float],
    hits: list[SearchHit],
    k: int,
    lambda_: float,
) -> list[SearchHit]:
    """Seleciona k resultados relevantes e diversos.

    Como os embeddings são normalizados, o produto interno é a similaridade
    de cosseno.
    """
    candidates = [h for h in hits if h.embedding]
    if len(candidates) <= k:
        return hits[:k]

    matrix = np.asarray([h.embedding for h in candidates], dtype=np.float32)
    query = np.asarray(query_vector, dtype=np.float32)
    relevance = matrix @ query

    selected: list[int] = []
    remaining = list(range(len(candidates)))
    while remaining and len(selected) < k:
        if not selected:
            best = max(remaining, key=lambda i: relevance[i])
        else:
            selected_matrix = matrix[selected]
            best = max(
                remaining,
                key=lambda i: lambda_ * float(relevance[i])
                - (1.0 - lambda_) * float(np.max(selected_matrix @ matrix[i])),
            )
        selected.append(best)
        remaining.remove(best)

    return [candidates[i] for i in selected]


class Retriever:
    def __init__(
        self,
        store: DocumentStore,
        embedder: OllamaEmbedder,
        cfg: Settings | None = None,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.cfg = cfg or settings

    def retrieve(
        self,
        query: str,
        k: int | None = None,
        where: dict | None = None,
    ) -> list[SearchHit]:
        query = query.strip()
        if not query:
            return []

        k = k or self.cfg.top_k
        query_vector = self.embedder.embed_one(query)
        fetch = max(k, self.cfg.fetch_k)
        hits = self.store.search(query_vector, fetch, where=where)
        hits = [h for h in hits if h.score >= self.cfg.min_score]

        if self.cfg.use_mmr and len(hits) > k:
            return _mmr(query_vector, hits, k, self.cfg.mmr_lambda)
        return hits[:k]
