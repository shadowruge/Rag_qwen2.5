"""Integração com o Ollama: embeddings e modelo de chat."""

from __future__ import annotations

import time
from typing import Sequence

import numpy as np
import ollama
from langchain_ollama import ChatOllama

from .config import Settings, settings


class OllamaEmbedder:
    """Gera embeddings com um modelo do Ollama (padrão: bge-m3).

    Os vetores são normalizados (L2) para que o produto interno seja igual à
    similaridade de cosseno, usada pelo MMR.
    """

    def __init__(self, cfg: Settings | None = None) -> None:
        self.cfg = cfg or settings
        self.client = ollama.Client(
            host=self.cfg.ollama_host, timeout=self.cfg.request_timeout
        )
        self.model = self.cfg.embed_model
        self.batch_size = self.cfg.embed_batch_size

    def embed(self, texts: Sequence[str], retries: int = 3) -> list[list[float]]:
        if not texts:
            return []

        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = [t if t.strip() else " " for t in texts[start : start + self.batch_size]]
            last_error: Exception | None = None
            for attempt in range(retries):
                try:
                    response = self.client.embed(
                        model=self.model,
                        input=batch,
                        keep_alive=self.cfg.keep_alive,
                    )
                    embeddings = response.get("embeddings") or []
                    if len(embeddings) != len(batch):
                        raise RuntimeError(
                            f"Ollama retornou {len(embeddings)} embeddings para "
                            f"{len(batch)} textos."
                        )
                    vectors.extend(self._normalize(e) for e in embeddings)
                    break
                except Exception as exc:  # conexão, modelo ausente, timeout...
                    last_error = exc
                    if attempt < retries - 1:
                        time.sleep(1.5 * (attempt + 1))
            else:
                raise RuntimeError(
                    f"Falha ao gerar embeddings com '{self.model}' em "
                    f"{self.cfg.ollama_host}: {last_error}"
                ) from last_error
        return vectors

    def embed_one(self, text: str) -> list[float]:
        return self.embed([text])[0]

    @staticmethod
    def _normalize(vector: Sequence[float]) -> list[float]:
        arr = np.asarray(vector, dtype=np.float32)
        norm = float(np.linalg.norm(arr))
        if norm > 0:
            arr = arr / norm
        return arr.tolist()


def make_chat_model(
    cfg: Settings | None = None,
    *,
    model: str | None = None,
    temperature: float | None = None,
    num_predict: int | None = None,
) -> ChatOllama:
    """Cria um ChatOllama configurado para o projeto."""
    cfg = cfg or settings
    return ChatOllama(
        model=model or cfg.llm_model,
        base_url=cfg.ollama_host,
        temperature=cfg.llm_temperature if temperature is None else temperature,
        num_ctx=cfg.llm_num_ctx,
        num_predict=cfg.llm_num_predict if num_predict is None else num_predict,
        keep_alive=cfg.keep_alive,
    )
