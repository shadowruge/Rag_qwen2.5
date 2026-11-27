#!/usr/bin/env python3
"""Perguntas e respostas sobre a base de documentos (RAG puro).

Exemplos:
    python ask.py "Quantos dias de férias os funcionários têm?"
    python ask.py "Qual o SLA de incidentes críticos?" --show-context
    python ask.py --interactive
    python ask.py "Qual o preço do plano Pro?" --json
"""

from __future__ import annotations

import argparse
import json
import sys

from langchain_core.messages import AIMessage, HumanMessage

from rag.config import settings
from rag.engine import RAGEngine, RAGResult


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RAG local com Ollama + ChromaDB.")
    parser.add_argument("question", nargs="*", help="pergunta a ser respondida")
    parser.add_argument("-i", "--interactive", action="store_true", help="modo conversa")
    parser.add_argument("-k", type=int, help="número de trechos recuperados")
    parser.add_argument("--model", help="sobrescreve o modelo de chat")
    parser.add_argument(
        "--no-stream", action="store_true", help="não usar streaming de tokens"
    )
    parser.add_argument(
        "--show-context",
        action="store_true",
        help="mostra um trecho de cada fonte usada",
    )
    parser.add_argument("--json", action="store_true", help="saída JSON")
    return parser.parse_args()


def print_sources(result: RAGResult, show_context: bool = False) -> None:
    if not result.sources:
        print("\nFontes: nenhuma")
        return
    print("\nFontes:")
    for source in result.sources:
        print(f"  [{source.index}] {source.label} (similaridade {source.score:.3f})")
        if show_context:
            print(f"      {source.snippet}...")


def answer_once(engine: RAGEngine, question: str, args: argparse.Namespace) -> None:
    if args.json:
        result = engine.answer(question, k=args.k)
        print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
        return

    if args.no_stream or not sys.stdout.isatty():
        result = engine.answer(question, k=args.k)
        print(result.answer)
        print_sources(result, args.show_context)
        return

    result: RAGResult | None = None
    for event in engine.stream_answer(question, k=args.k):
        if event["type"] == "token":
            print(event["content"], end="", flush=True)
        elif event["type"] == "done":
            result = event["result"]
    print()
    if result:
        print_sources(result, args.show_context)


def interactive(engine: RAGEngine, args: argparse.Namespace) -> None:
    print("Modo interativo. Comandos: /sair, /limpar")
    history: list = []
    while True:
        try:
            question = input("\nVocê: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not question:
            continue
        if question.lower() in {"/sair", "sair", "exit", "quit"}:
            break
        if question.lower() == "/limpar":
            history.clear()
            print("Histórico limpo.")
            continue

        result = engine.answer(question, k=args.k, history=history)
        print(f"\nAssistente: {result.answer}")
        print_sources(result, args.show_context)
        history.extend(
            [HumanMessage(content=question), AIMessage(content=result.answer)]
        )


def main() -> int:
    args = parse_args()
    cfg = settings
    if args.model:
        cfg = cfg.model_copy(update={"llm_model": args.model})

    question = " ".join(args.question).strip()
    if not question and not args.interactive:
        print(
            'Informe uma pergunta, por exemplo:\n  python ask.py "Qual o SLA de incidentes críticos?"',
            file=sys.stderr,
        )
        return 1

    engine = RAGEngine(cfg)
    if engine.store.count() == 0:
        print(
            "A base está vazia. Rode `python ingest.py` primeiro.",
            file=sys.stderr,
        )
        return 1

    if question:
        answer_once(engine, question, args)
    else:
        interactive(engine, args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
