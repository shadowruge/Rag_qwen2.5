"""Persistência vetorial no ChromaDB."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import chromadb
from chromadb.config import Settings as ChromaSettings

from .config import Settings, settings
from .loader import DocumentChunk
from .llm import OllamaEmbedder


@dataclass(slots=True)
class SearchHit:
    text: str
    source: str
    title: str
    score: float
    page: int | None = None
    section: str | None = None
    chunk_index: int = 0
    embedding: list[float] | None = None

    @property
    def location(self) -> str:
        parts = [self.source]
        if self.section:
            parts.append(self.section)
        if self.page is not None:
            parts.append(f"p.{self.page}")
        return " | ".join(parts)


class DocumentStore:
    """Wrapper fino em volta de uma coleção persistente do ChromaDB."""

    def __init__(self, cfg: Settings | None = None) -> None:
        self.cfg = cfg or settings
        self.cfg.chroma_dir.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(
            path=str(self.cfg.chroma_dir),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self.collection = self.client.get_or_create_collection(
            name=self.cfg.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    # ------------------------------------------------------------------
    def count(self) -> int:
        return self.collection.count()

    def add(self, chunks: Sequence[DocumentChunk], embedder: OllamaEmbedder) -> int:
        """Insere/atualiza chunks e remove versões antigas do mesmo arquivo."""
        if not chunks:
            return 0

        by_source: dict[str, list[DocumentChunk]] = {}
        for chunk in chunks:
            by_source.setdefault(chunk.source, []).append(chunk)

        total = 0
        for source, source_chunks in by_source.items():
            embeddings = embedder.embed([c.text for c in source_chunks])
            ids = [c.id for c in source_chunks]

            self.collection.upsert(
                ids=ids,
                documents=[c.text for c in source_chunks],
                metadatas=[c.metadata() for c in source_chunks],
                embeddings=embeddings,
            )

            # Remove chunks que existiam antes mas não existem mais
            # (ex.: documento editado ou chunking alterado).
            existing = self.collection.get(
                where={"source": source}, include=["metadatas"]
            )
            stale = [i for i in existing.get("ids", []) if i not in set(ids)]
            if stale:
                self.collection.delete(ids=stale)
            total += len(source_chunks)
        return total

    # ------------------------------------------------------------------
    def search(
        self,
        query_embedding: Sequence[float],
        k: int,
        where: dict | None = None,
    ) -> list[SearchHit]:
        if self.count() == 0:
            return []

        result = self.collection.query(
            query_embeddings=[list(query_embedding)],
            n_results=min(k, self.count()),
            where=where,
            include=["documents", "metadatas", "distances", "embeddings"],
        )

        documents = (result.get("documents") or [[]])[0]
        metadatas = (result.get("metadatas") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]
        embeddings = (result.get("embeddings") or [[]])[0]

        hits: list[SearchHit] = []
        for i, text in enumerate(documents):
            meta = metadatas[i] or {}
            distance = float(distances[i]) if i < len(distances) else 1.0
            hits.append(
                SearchHit(
                    text=text or "",
                    source=str(meta.get("source", "desconhecido")),
                    title=str(meta.get("title", "")),
                    score=1.0 - distance,  # espaço de cosseno
                    page=meta.get("page"),  # type: ignore[arg-type]
                    section=meta.get("section"),  # type: ignore[arg-type]
                    chunk_index=int(meta.get("chunk_index", 0)),
                    embedding=list(embeddings[i]) if i < len(embeddings) else None,
                )
            )
        return hits

    # ------------------------------------------------------------------
    def sources(self) -> list[dict]:
        data = self.collection.get(include=["metadatas"])
        aggregated: dict[str, dict] = {}
        for meta in data.get("metadatas") or []:
            if not meta:
                continue
            source = str(meta.get("source", "desconhecido"))
            item = aggregated.setdefault(
                source,
                {
                    "source": source,
                    "title": str(meta.get("title", "")),
                    "chunks": 0,
                    "pages": set(),
                },
            )
            item["chunks"] += 1
            if meta.get("page") is not None:
                item["pages"].add(int(meta["page"]))

        result = []
        for item in aggregated.values():
            pages = sorted(item["pages"])
            result.append(
                {
                    "source": item["source"],
                    "title": item["title"],
                    "chunks": item["chunks"],
                    "pages": pages[0] if len(pages) == 1 else (len(pages) or None),
                }
            )
        return sorted(result, key=lambda x: x["source"])

    def get_chunks(
        self, source: str, offset: int = 0, limit: int = 5
    ) -> list[SearchHit]:
        data = self.collection.get(
            where={"source": source}, include=["documents", "metadatas"]
        )
        rows: list[SearchHit] = []
        for i, text in enumerate(data.get("documents") or []):
            meta = (data.get("metadatas") or [{}])[i] or {}
            rows.append(
                SearchHit(
                    text=text or "",
                    source=str(meta.get("source", source)),
                    title=str(meta.get("title", "")),
                    score=1.0,
                    page=meta.get("page"),  # type: ignore[arg-type]
                    section=meta.get("section"),  # type: ignore[arg-type]
                    chunk_index=int(meta.get("chunk_index", 0)),
                )
            )
        rows.sort(key=lambda h: (h.page or 0, h.chunk_index))
        return rows[offset : offset + limit]

    # ------------------------------------------------------------------
    def delete_source(self, source: str) -> None:
        self.collection.delete(where={"source": source})

    def prune(self, keep_sources: Sequence[str]) -> list[str]:
        keep = set(keep_sources)
        removed = [s["source"] for s in self.sources() if s["source"] not in keep]
        for source in removed:
            self.delete_source(source)
        return removed

    def reset(self) -> None:
        self.client.delete_collection(self.cfg.collection_name)
        self.collection = self.client.get_or_create_collection(
            name=self.cfg.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
