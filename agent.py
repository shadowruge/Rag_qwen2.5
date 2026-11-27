#!/usr/bin/env python3
"""Agente de conhecimento com LangGraph + RAG.

Modos:
    python agent.py -q "Como faço para abrir um chamado de TI?"
    python agent.py                      # modo interativo
    python agent.py --react -q "..."     # ReAct com ferramentas
    python agent.py --self-check -q "..." # reescreve a busca se o contexto for fraco

O modo padrão (grafo) não depende de tool calling nativo e funciona com
modelos pequenos. O modo ReAct requer um modelo com suporte a ferramentas.
"""

from __future__ import annotations

import argparse
import json
import sys
import uuid

from langchain_core.messages import AIMessage, HumanMessage

from rag.agent import AgentResult, KnowledgeAgent
from rag.config import settings


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Agente RAG local (LangGraph + Ollama).")
    parser.add_argument("-q", "--question", help="pergunta única (sem modo interativo)")
    parser.add_argument(
        "--react",
        action="store_true",
        help="usa o agente ReAct com ferramentas (exige tool calling nativo)",
    )
    parser.add_argument(
        "--self-check",
        action="store_true",
        help="avalia o contexto e reescreve a busca uma vez se necessário",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="mostra o passo a passo")
    parser.add_argument("--thread", default="default", help="id da conversa (memória)")
    parser.add_argument("-k", type=int, help="trechos recuperados por busca")
    parser.add_argument("--model", help="sobrescreve o modelo de chat")
    parser.add_argument("--json", action="store_true", help="saída JSON")
    return parser.parse_args()


def print_sources(result: AgentResult) -> None:
    if not result.sources:
        print("\nFontes: nenhuma")
        return
    print("\nFontes:")
    for source in result.sources:
        print(f"  [{source.index}] {source.label} (similaridade {source.score:.3f})")


def make_event_printer(enabled: bool):
    def printer(node: str, payload) -> None:
        if not enabled:
            return
        if node == "route":
            print(f"  [route] {payload.get('route')}", file=sys.stderr)
        elif node == "retrieve":
            print(
                f"  [retrieve] {len(payload.get('sources', []))} trecho(s)",
                file=sys.stderr,
            )
        elif node == "grade":
            print(f"  [grade] refazer busca={payload.get('retry')}", file=sys.stderr)
        elif node == "generate":
            print("  [generate] resposta gerada", file=sys.stderr)
        elif node == "direct":
            print("  [direct] resposta direta", file=sys.stderr)
        elif node == "agent":
            calls = [
                call
                for message in payload.get("messages", [])
                for call in (getattr(message, "tool_calls", None) or [])
            ]
            if calls:
                for call in calls:
                    args = json.dumps(call.get("args"), ensure_ascii=False)
                    print(
                        f"  [agent] ferramenta {call.get('name')}({args})",
                        file=sys.stderr,
                    )
            else:
                print("  [agent] resposta final", file=sys.stderr)
        elif node == "tools":
            print("  [tools] resultado recebido", file=sys.stderr)

    return printer


def run_once(
    bot: KnowledgeAgent,
    question: str,
    args: argparse.Namespace,
    thread_id: str,
    history: list,
) -> AgentResult:
    result = bot.ask(
        question,
        thread_id=thread_id,
        history=history,
        on_event=make_event_printer(args.verbose and not args.json),
    )
    if args.json:
        print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    else:
        print(f"\nAssistente: {result.answer}")
        print_sources(result)
    return result


def main() -> int:
    args = parse_args()

    cfg = settings
    if args.model:
        cfg = cfg.model_copy(update={"llm_model": args.model})
    if args.k:
        cfg = cfg.model_copy(update={"top_k": args.k})

    mode = "react" if args.react else "graph"
    bot = KnowledgeAgent(
        cfg, mode=mode, self_check=True if args.self_check else None
    )
    if bot.engine.store.count() == 0:
        print(
            "A base está vazia. Rode `python ingest.py` primeiro.",
            file=sys.stderr,
        )
        return 1

    if args.question:
        run_once(bot, args.question, args, args.thread, [])
        return 0

    print(f"Agente ({mode}) pronto. Comandos: /sair, /novo")
    thread_id = args.thread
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
        if question.lower() == "/novo":
            thread_id = f"thread-{uuid.uuid4().hex[:8]}"
            history.clear()
            print("Nova conversa iniciada.")
            continue

        result = run_once(bot, question, args, thread_id, history)
        history.extend(
            [HumanMessage(content=question), AIMessage(content=result.answer)]
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
