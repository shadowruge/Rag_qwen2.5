"""Avaliação do pipeline: retrieval, resposta e abstenção."""

from __future__ import annotations

import json
import re
import time
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

from .config import Settings
from .engine import RAGEngine
from .llm import make_chat_model
from .prompts import JUDGE_PROMPT
from .store import SearchHit

_ABSTENTION_PATTERNS = (
    r"\bnao (encontrei|encontrou|encontrada|encontrado|consta|contem|tenho|possui|disponho|sei)\b",
    r"\bnao ha (informacao|informacoes|dados|registro|registros)\b",
    r"\bnao (foi|esta) (possivel|disponivel)\b",
    r"\bsem (informacao|informacoes|dados)\b",
    r"\bnao menciona\b",
)


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", str(text))
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def is_abstention(answer: str) -> bool:
    normalized = normalize(answer)
    return any(re.search(pattern, normalized) for pattern in _ABSTENTION_PATTERNS)


def _source_matches(expected: str, actual: str) -> bool:
    expected = normalize(expected).replace("\\", "/")
    actual = normalize(actual).replace("\\", "/")
    if actual == expected or actual.endswith("/" + expected) or expected.endswith("/" + actual):
        return True
    return expected.rsplit("/", 1)[-1] == actual.rsplit("/", 1)[-1]


def retrieval_metrics(
    hits: Sequence[SearchHit], expected_sources: Sequence[str]
) -> tuple[bool | None, float, float]:
    """Retorna (hit@k, MRR, recall de fontes)."""
    if not expected_sources:
        return None, 0.0, 0.0

    ranks: list[int] = []
    matched = 0
    for expected in expected_sources:
        rank = next(
            (
                index
                for index, hit in enumerate(hits, start=1)
                if _source_matches(expected, hit.source)
            ),
            None,
        )
        if rank is not None:
            ranks.append(rank)
            matched += 1

    hit = bool(ranks)
    mrr = 1.0 / min(ranks) if ranks else 0.0
    recall = matched / len(expected_sources)
    return hit, mrr, recall


def keyword_score(answer: str, keywords: Sequence[str]) -> float | None:
    if not keywords:
        return None
    normalized = normalize(answer)
    found = sum(1 for kw in keywords if normalize(kw) in normalized)
    return found / len(keywords)


def load_golden(path: Path) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"JSON inválido em {path}:{line_no}: {exc}") from exc
            if "question" not in item:
                raise ValueError(f"Campo 'question' ausente em {path}:{line_no}")
            item.setdefault("expected_sources", [])
            item.setdefault("keywords", [])
            item.setdefault("unanswerable", False)
            items.append(item)
    return items


def judge_answer(
    llm,
    question: str,
    reference: str,
    answer: str,
) -> bool | None:
    if not reference:
        return None
    prompt = JUDGE_PROMPT.format(question=question, reference=reference, answer=answer)
    response = llm.invoke(prompt)
    words = re.findall(r"[a-z]+", normalize(str(response.content)))
    verdict = words[0] if words else ""
    if verdict in {"sim", "yes"}:
        return True
    if verdict in {"nao", "no"}:
        return False
    return None


@dataclass(slots=True)
class EvalRecord:
    question: str
    answer: str
    sources: list[str] = field(default_factory=list)
    expected_sources: list[str] = field(default_factory=list)
    retrieval_hit: bool | None = None
    mrr: float = 0.0
    source_recall: float = 0.0
    keyword_score: float | None = None
    abstained: bool = False
    unanswerable: bool = False
    judge: bool | None = None
    retrieval_s: float = 0.0
    generation_s: float = 0.0
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def summarize(records: Sequence[EvalRecord]) -> dict[str, Any]:
    answerable = [r for r in records if not r.unanswerable and r.retrieval_hit is not None]
    judged = [r.judge for r in records if r.judge is not None]
    keyword_scores = [r.keyword_score for r in records if r.keyword_score is not None]
    abstention_correct = [
        (r.abstained if r.unanswerable else not r.abstained) for r in records
    ]
    return {
        "total": len(records),
        "errors": sum(1 for r in records if r.error),
        "retrieval_hit_rate": round(_mean([1.0 if r.retrieval_hit else 0.0 for r in answerable]), 4),
        "mrr": round(_mean([r.mrr for r in answerable]), 4),
        "source_recall": round(_mean([r.source_recall for r in answerable]), 4),
        "keyword_score": round(_mean(keyword_scores), 4) if keyword_scores else None,
        "abstention_accuracy": round(_mean([1.0 if ok else 0.0 for ok in abstention_correct]), 4),
        "judge_accuracy": round(_mean([1.0 if j else 0.0 for j in judged]), 4) if judged else None,
        "avg_retrieval_s": round(_mean([r.retrieval_s for r in records]), 3),
        "avg_generation_s": round(_mean([r.generation_s for r in records]), 3),
    }


def evaluate(
    engine: RAGEngine,
    golden: Sequence[dict[str, Any]],
    *,
    k: int | None = None,
    judge: bool = False,
    cfg: Settings | None = None,
    progress=None,
) -> tuple[list[EvalRecord], dict[str, Any]]:
    cfg = cfg or engine.cfg
    judge_llm = None
    if judge:
        judge_llm = make_chat_model(
            cfg,
            model=cfg.judge_model or cfg.llm_model,
            temperature=0.0,
            num_predict=32,
        )

    records: list[EvalRecord] = []
    for index, item in enumerate(golden, start=1):
        question = str(item["question"])
        expected_sources = list(item.get("expected_sources") or [])
        keywords = list(item.get("keywords") or [])
        unanswerable = bool(item.get("unanswerable", False))

        if progress:
            progress(index, len(golden), question)

        started = time.perf_counter()
        try:
            hits = engine.retrieve(question, k=k)
            retrieval_s = time.perf_counter() - started
            result = engine.answer_with_hits(question, hits)
            generation_s = result.elapsed
            hit, mrr, recall = retrieval_metrics(hits, expected_sources)
            record = EvalRecord(
                question=question,
                answer=result.answer,
                sources=[s.source for s in result.sources],
                expected_sources=expected_sources,
                retrieval_hit=hit,
                mrr=mrr,
                source_recall=recall,
                keyword_score=keyword_score(result.answer, keywords),
                abstained=is_abstention(result.answer),
                unanswerable=unanswerable,
                retrieval_s=retrieval_s,
                generation_s=generation_s,
            )
            if judge_llm is not None and item.get("reference") and not unanswerable:
                try:
                    record.judge = judge_answer(
                        judge_llm,
                        question,
                        str(item["reference"]),
                        result.answer,
                    )
                except Exception as exc:
                    record.error = f"juiz: {exc}"
            records.append(record)
        except Exception as exc:
            records.append(
                EvalRecord(
                    question=question,
                    answer="",
                    expected_sources=expected_sources,
                    unanswerable=unanswerable,
                    error=str(exc),
                )
            )

    return records, summarize(records)
