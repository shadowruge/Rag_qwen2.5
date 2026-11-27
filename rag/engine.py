"""Pipeline RAG: recuperar contexto, montar prompt e gerar resposta."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any, Iterator, Sequence

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

from .config import Settings, settings
from .llm import OllamaEmbedder, make_chat_model
from .prompts import NO_ANSWER, RAG_SYSTEM, build_context, today
from .retriever import Retriever
from .store import DocumentStore, SearchHit


@dataclass(slots=True)
class Source:
    index: int
    source: str
    title: str
    score: float
    page: int | None = None
    section: str | None = None
    snippet: str = ""

    @property
    def label(self) -> str:
        parts = [self.source]
        if self.section:
            parts.append(self.section)
        if self.page is not None:
            parts.append(f"p.{self.page}")
        return " | ".join(parts)


@dataclass(slots=True)
class RAGResult:
    question: str
    answer: str
    sources: list[Source] = field(default_factory=list)
    model: str = ""
    elapsed: float = 0.0
    context_chars: int = 0

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["sources"] = [asdict(s) for s in self.sources]
        return data


def hits_to_sources(hits: Sequence[SearchHit]) -> list[Source]:
    return [
        Source(
            index=index,
            source=hit.source,
            title=hit.title,
            score=round(hit.score, 4),
            page=hit.page,
            section=hit.section,
            snippet=hit.text.strip()[:220].replace("\n", " "),
        )
        for index, hit in enumerate(hits, start=1)
    ]


def _history_messages(
    history: Sequence[BaseMessage | dict[str, str]] | None,
    max_turns: int,
) -> list[BaseMessage]:
    if not history:
        return []
    messages: list[BaseMessage] = []
    for item in list(history)[-(max_turns * 2) :]:
        if isinstance(item, BaseMessage):
            messages.append(item)
        elif isinstance(item, dict):
            content = str(item.get("content", ""))
            role = str(item.get("role", "user")).lower()
            messages.append(
                AIMessage(content=content) if role in {"assistant", "ai"} else HumanMessage(content=content)
            )
    return messages


class RAGEngine:
    def __init__(
        self,
        cfg: Settings | None = None,
        *,
        store: DocumentStore | None = None,
        embedder: OllamaEmbedder | None = None,
    ) -> None:
        self.cfg = cfg or settings
        self.store = store or DocumentStore(self.cfg)
        self.embedder = embedder or OllamaEmbedder(self.cfg)
        self.retriever = Retriever(self.store, self.embedder, self.cfg)
        self._llm = None

    @property
    def llm(self):
        if self._llm is None:
            self._llm = make_chat_model(self.cfg)
        return self._llm

    # ------------------------------------------------------------------
    def retrieve(self, question: str, k: int | None = None) -> list[SearchHit]:
        return self.retriever.retrieve(question, k=k)

    def _messages(
        self,
        question: str,
        hits: Sequence[SearchHit],
        history: Sequence[BaseMessage | dict[str, str]] | None,
    ) -> list[BaseMessage]:
        context = build_context(hits, self.cfg.max_context_chars)
        system = RAG_SYSTEM.format(today=today()) + f"\n\nCONTEXTO:\n{context}"
        return [
            SystemMessage(content=system),
            *_history_messages(history, self.cfg.history_turns),
            HumanMessage(content=question),
        ]

    @staticmethod
    def _content_to_text(content: Any) -> str:
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = []
            for block in content:
                if isinstance(block, str):
                    parts.append(block)
                elif isinstance(block, dict) and "text" in block:
                    parts.append(str(block["text"]))
            return "".join(parts)
        return str(content)

    # ------------------------------------------------------------------
    def answer_with_hits(
        self,
        question: str,
        hits: Sequence[SearchHit],
        history: Sequence[BaseMessage | dict[str, str]] | None = None,
    ) -> RAGResult:
        started = time.perf_counter()
        if not hits:
            return RAGResult(
                question=question,
                answer=NO_ANSWER,
                sources=[],
                model=self.cfg.llm_model,
                elapsed=time.perf_counter() - started,
            )

        messages = self._messages(question, hits, history)
        response = self.llm.invoke(messages)
        answer = self._content_to_text(response.content).strip()
        return RAGResult(
            question=question,
            answer=answer,
            sources=hits_to_sources(hits),
            model=self.cfg.llm_model,
            elapsed=time.perf_counter() - started,
            context_chars=len(build_context(hits, self.cfg.max_context_chars)),
        )

    def answer(
        self,
        question: str,
        k: int | None = None,
        history: Sequence[BaseMessage | dict[str, str]] | None = None,
    ) -> RAGResult:
        hits = self.retrieve(question, k=k)
        return self.answer_with_hits(question, hits, history)

    # ------------------------------------------------------------------
    def stream_answer(
        self,
        question: str,
        k: int | None = None,
        history: Sequence[BaseMessage | dict[str, str]] | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Gera eventos: sources, token e done."""
        started = time.perf_counter()
        hits = self.retrieve(question, k=k)
        sources = hits_to_sources(hits)
        yield {"type": "sources", "sources": sources}

        if not hits:
            yield {"type": "token", "content": NO_ANSWER}
            yield {
                "type": "done",
                "result": RAGResult(
                    question=question,
                    answer=NO_ANSWER,
                    sources=[],
                    model=self.cfg.llm_model,
                    elapsed=time.perf_counter() - started,
                ),
            }
            return

        messages = self._messages(question, hits, history)
        chunks: list[str] = []
        for chunk in self.llm.stream(messages):
            text = self._content_to_text(chunk.content)
            if text:
                chunks.append(text)
                yield {"type": "token", "content": text}

        answer = "".join(chunks).strip()
        yield {
            "type": "done",
            "result": RAGResult(
                question=question,
                answer=answer,
                sources=sources,
                model=self.cfg.llm_model,
                elapsed=time.perf_counter() - started,
                context_chars=len(build_context(hits, self.cfg.max_context_chars)),
            ),
        }
