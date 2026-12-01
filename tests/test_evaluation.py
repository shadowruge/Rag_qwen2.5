"""Testes das métricas puras de avaliação (rag.evaluation)."""

from __future__ import annotations

import json

import pytest

from rag.evaluation import (
    EvalRecord,
    is_abstention,
    keyword_score,
    load_golden,
    normalize,
    retrieval_metrics,
    summarize,
)
from rag.store import SearchHit


def hit(source: str, score: float = 0.9) -> SearchHit:
    return SearchHit(text="t", source=source, title=source, score=score)


# ---- normalize / abstenção ----
def test_normalize_accents_case_space():
    assert normalize("  Férias   COLETIVAS ") == "ferias coletivas"
    assert normalize("Ação") == "acao"


def test_is_abstention_pt():
    assert is_abstention("Não encontrei informações sobre isso.")
    assert is_abstention("não há informações no documento.")
    assert is_abstention("Não sei responder.")
    assert is_abstention("Sem informações disponíveis.")


def test_is_abstention_negative():
    assert not is_abstention("Os colaboradores têm 30 dias de férias.")
    assert not is_abstention("")


# ---- retrieval ----
def test_retrieval_metrics_hit_mrr_recall():
    hits = [hit("a/x.md"), hit("rh/politica_ferias.md"), hit("b/y.md")]
    hit_, mrr, recall = retrieval_metrics(hits, ["rh/politica_ferias.md"])
    assert hit_ is True
    assert mrr == 0.5  # rank 2
    assert recall == 1.0


def test_retrieval_metrics_no_expected():
    assert retrieval_metrics([hit("a")], []) == (None, 0.0, 0.0)


def test_retrieval_metrics_miss():
    hit_, mrr, recall = retrieval_metrics([hit("a")], ["zzz.md"])
    assert hit_ is False and mrr == 0.0 and recall == 0.0


def test_source_matches_basename_and_suffix():
    hit_, _, _ = retrieval_metrics([hit("rh/politica_ferias.md")], ["politica_ferias.md"])
    assert hit_ is True
    hit_, _, _ = retrieval_metrics([hit("rh/politica_ferias.md")], ["rh/politica_ferias.md"])
    assert hit_ is True


def test_recall_partial_multiple_expected():
    hits = [hit("a.md")]
    _, _, recall = retrieval_metrics(hits, ["a.md", "b.md"])
    assert recall == 0.5


# ---- keywords ----
def test_keyword_score():
    assert keyword_score("tem 30 dias e 1/3", ["30 dias", "1/3"]) == 1.0
    assert keyword_score("tem 30 dias", ["30 dias", "1/3"]) == 0.5
    assert keyword_score("nada", []) is None


def test_keyword_accent_insensitive():
    assert keyword_score("férias coletivas", ["ferias coletivas"]) == 1.0


# ---- golden ----
def test_load_golden(tmp_path):
    p = tmp_path / "q.jsonl"
    p.write_text(
        "\n# comentário\n"
        + json.dumps({"question": "q1", "expected_sources": ["a.md"], "keywords": ["x"]}) + "\n"
        + json.dumps({"question": "q2", "unanswerable": True}) + "\n",
        encoding="utf-8",
    )
    items = load_golden(p)
    assert len(items) == 2
    assert items[0]["question"] == "q1" and items[0]["keywords"] == ["x"]
    assert items[1]["unanswerable"] is True
    assert items[1]["expected_sources"] == []  # default


def test_load_golden_requires_question(tmp_path):
    p = tmp_path / "q.jsonl"
    p.write_text(json.dumps({"keywords": ["x"]}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_golden(p)


def test_load_golden_invalid_json(tmp_path):
    p = tmp_path / "q.jsonl"
    p.write_text("{not json}\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_golden(p)


# ---- summarize ----
def test_summarize_basic():
    records = [
        EvalRecord(question="q", answer="a", retrieval_hit=True, mrr=1.0, source_recall=1.0,
                   keyword_score=1.0, abstained=False, unanswerable=False),
        EvalRecord(question="q", answer="nao encontrei", retrieval_hit=None, mrr=0.0,
                   source_recall=0.0, keyword_score=None, abstained=True, unanswerable=True),
    ]
    s = summarize(records)
    assert s["total"] == 2
    assert s["retrieval_hit_rate"] == 1.0
    assert s["mrr"] == 1.0
    assert s["abstention_accuracy"] == 1.0
    assert s["keyword_score"] == 1.0


def test_summarize_abstention_correctness():
    records = [
        EvalRecord(question="q", answer="x", abstained=True, unanswerable=False),   # errou (absteve sem precisar)
        EvalRecord(question="q", answer="x", abstained=False, unanswerable=True),   # errou (não absteve)
    ]
    assert summarize(records)["abstention_accuracy"] == 0.0
