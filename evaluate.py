#!/usr/bin/env python3
"""Avalia o RAG com um conjunto de perguntas de referência.

Formato do arquivo JSONL (uma pergunta por linha):
    {"question": "...", "expected_sources": ["rh/ferias.md"],
     "keywords": ["30 dias"], "reference": "resposta esperada",
     "unanswerable": false}

Exemplos:
    python evaluate.py
    python evaluate.py --judge --limit 5
    python evaluate.py --k 8 --output eval/report.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from rag.config import PROJECT_ROOT, settings
from rag.engine import RAGEngine
from rag.evaluation import evaluate, load_golden


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Avaliação do pipeline RAG.")
    parser.add_argument(
        "--golden",
        type=Path,
        default=PROJECT_ROOT / "eval" / "questions.jsonl",
        help="arquivo JSONL com as perguntas de referência",
    )
    parser.add_argument("-k", type=int, help="trechos recuperados por pergunta")
    parser.add_argument("--limit", type=int, help="avalia apenas as N primeiras")
    parser.add_argument(
        "--judge",
        action="store_true",
        help="usa o LLM como juiz (mais lento, requer 'reference')",
    )
    parser.add_argument("--model", help="sobrescreve o modelo de chat")
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "eval" / "report.json",
        help="arquivo JSON de saída",
    )
    parser.add_argument(
        "--show-answers", action="store_true", help="imprime pergunta e resposta completas"
    )
    return parser.parse_args()


def _ok(value: bool | None) -> str:
    if value is None:
        return "[dim]-[/]"
    return "[green]OK[/]" if value else "[red]X[/]"


def main() -> int:
    args = parse_args()
    console = Console()

    cfg = settings
    if args.model:
        cfg = cfg.model_copy(update={"llm_model": args.model})
    if args.k:
        cfg = cfg.model_copy(update={"top_k": args.k})

    golden_path = args.golden.expanduser().resolve()
    if not golden_path.is_file():
        console.print(f"[red]Arquivo não encontrado:[/] {golden_path}")
        return 1

    items = load_golden(golden_path)
    if args.limit:
        items = items[: args.limit]
    if not items:
        console.print("[red]Nenhuma pergunta no arquivo golden.[/]")
        return 1

    engine = RAGEngine(cfg)
    if engine.store.count() == 0:
        console.print("[red]A base está vazia. Rode `python ingest.py` primeiro.[/]")
        return 1

    console.print(
        f"Avaliando [bold]{len(items)}[/] pergunta(s) | modelo "
        f"[cyan]{cfg.llm_model}[/] | k={cfg.top_k} | juiz={'sim' if args.judge else 'não'}"
    )

    def progress(index: int, total: int, question: str) -> None:
        print(f"[{index}/{total}] {question[:80]}", file=sys.stderr, flush=True)

    records, summary = evaluate(
        engine,
        items,
        k=cfg.top_k,
        judge=args.judge,
        cfg=cfg,
        progress=progress,
    )

    table = Table(title="Resultados por pergunta", show_lines=False)
    table.add_column("#", justify="right", style="dim")
    table.add_column("Pergunta", overflow="ellipsis", max_width=42)
    table.add_column("Fonte", justify="center")
    table.add_column("MRR", justify="right")
    table.add_column("Kw", justify="right")
    table.add_column("Abst.", justify="center")
    table.add_column("Juiz", justify="center")
    table.add_column("Tempo", justify="right")

    for index, record in enumerate(records, start=1):
        question = record.question if len(record.question) <= 42 else record.question[:39] + "..."
        keyword = "-" if record.keyword_score is None else f"{record.keyword_score:.0%}"
        abstention = (
            None
            if record.error
            else (record.abstained if record.unanswerable else not record.abstained)
        )
        elapsed = record.retrieval_s + record.generation_s
        table.add_row(
            str(index),
            question,
            _ok(record.retrieval_hit),
            f"{record.mrr:.2f}",
            keyword,
            _ok(abstention),
            _ok(record.judge),
            f"{elapsed:.1f}s",
        )

    console.print(table)

    judge_line = (
        f"juiz: [bold]{summary['judge_accuracy']:.1%}[/]  |  "
        if summary["judge_accuracy"] is not None
        else ""
    )
    console.print(
        Panel(
            f"retrieval hit@{cfg.top_k}: [bold]{summary['retrieval_hit_rate']:.1%}[/]  |  "
            f"MRR: [bold]{summary['mrr']:.3f}[/]  |  "
            f"recall de fontes: [bold]{summary['source_recall']:.1%}[/]\n"
            f"keywords: [bold]{(summary['keyword_score'] or 0):.1%}[/]  |  "
            f"abstenção: [bold]{summary['abstention_accuracy']:.1%}[/]  |  "
            f"{judge_line}"
            f"latência média: [bold]{summary['avg_retrieval_s'] + summary['avg_generation_s']:.1f}s[/]",
            title="Resumo",
        )
    )

    if args.show_answers:
        for index, record in enumerate(records, start=1):
            console.print(f"\n[bold cyan]{index}. {record.question}[/]")
            console.print(f"[dim]Fontes recuperadas:[/] {', '.join(record.sources) or '-'}")
            console.print(f"[bold]Resposta:[/] {record.answer or record.error or '-'}")

    if args.output:
        output = args.output.expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        report = {
            "config": {
                "model": cfg.llm_model,
                "embed_model": cfg.embed_model,
                "k": cfg.top_k,
                "judge": args.judge,
                "golden": str(golden_path),
            },
            "summary": summary,
            "records": [record.to_dict() for record in records],
        }
        output.write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        console.print(f"\nRelatório salvo em [bold]{output}[/]")

    return 0 if summary["errors"] == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
