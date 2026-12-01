#!/usr/bin/env python3
"""Exemplo: consumir servidores MCP dentro do nosso agente LangGraph.

Memória persistente: CHECKPOINT_DB=checkpoints.sqlite (async → AsyncSqliteSaver; sync usa SqliteSaver).

Carrega ferramentas de servidores MCP (ex.: o nosso `mcp_server.py`, ou
servidores externos) e as entrega a um agente ReAct, junto com as nossas
ferramentas locais.

Requisito: um modelo de chat com **tool calling nativo** no Ollama
(ex.: llama3.2:3b, qwen2.5:7b-instruct). Os modelos de 1,5B testados neste
projeto NÃO emitem tool_calls; para eles use `KnowledgeAgent(mode="graph")`.

Uso:
    LLM_MODEL=llama3.2:3b .venv/bin/python mcp_client.py "Qual é o preço do plano Pro?"

Requer `pip install langchain-mcp-adapters`.
"""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.prebuilt import create_react_agent

from rag.config import settings
from rag.engine import RAGEngine
from rag.extra_tools import make_extra_tools
from rag.llm import make_chat_model
from rag.tools import make_tools

PROJECT_ROOT = Path(__file__).resolve().parent

# Servidores MCP. Nosso próprio servidor via stdio + exemplos externos.
MCP_SERVERS: dict = {
    "nimbus-rag": {
        "transport": "stdio",
        "command": str(PROJECT_ROOT / ".venv" / "bin" / "python"),
        "args": ["mcp_server.py"],
        "cwd": str(PROJECT_ROOT),
    },
    # Servidor MCP externo (adicionado em 'ajust prompts'): dados da internet.
    # Faz chamadas HTTPS externas (open-meteo, infomoney, news.google). NÃO é
    # 100% local. Requer `feedparser`. Para uso estritamente local/air-gapped,
    # remova esta entrada. Observação: `obter_noticias_cidade` em mcp_internet.py
    # monta URL provavelmente quebrada (https://google.com{query}...).
    "internet-dados": {
        "transport": "stdio",
        "command": str(PROJECT_ROOT / ".venv" / "bin" / "python"),
        "args": ["mcp_internet.py"],
        "cwd": str(PROJECT_ROOT),
    },
}


async def build_agent_with_mcp(cfg=settings, *, checkpointer=None):
    """Cria um agente ReAct com nossas ferramentas + ferramentas MCP."""
    client = MultiServerMCPClient(MCP_SERVERS)
    mcp_tools = await client.get_tools()

    engine = RAGEngine(cfg)
    local_tools = make_tools(engine, engine.store) + make_extra_tools()

    model = os.environ.get("LLM_MODEL", cfg.llm_model)
    llm = make_chat_model(cfg, model=model)
    return create_react_agent(
        llm,
        local_tools + mcp_tools,
        checkpointer=checkpointer or MemorySaver(),
    )


async def main() -> int:
    question = sys.argv[1] if len(sys.argv) > 1 else "Qual é o preço do plano Pro?"

    # Inspeção rápida: listar ferramentas MCP carregadas.
    client = MultiServerMCPClient(MCP_SERVERS)
    tools = await client.get_tools()
    print("Ferramentas MCP carregadas:", sorted(t.name for t in tools))

    thread_id = os.environ.get("MCP_THREAD", "mcp")
    messages = {"messages": [{"role": "user", "content": question}]}
    config = {"configurable": {"thread_id": thread_id}}

    async def _run(checkpointer):
        agent = await build_agent_with_mcp(checkpointer=checkpointer)
        result = await agent.ainvoke(messages, config=config)
        print("\nResposta:", result["messages"][-1].content)

    # Async + memória persistente exige AsyncSqliteSaver (NÃO SqliteSaver).
    db = (settings.checkpoint_db or "").strip()
    if db:
        async with AsyncSqliteSaver.from_conn_string(db) as saver:
            await saver.setup()
            await _run(saver)
    else:
        await _run(MemorySaver())
    return 0


def cli() -> int:
    """Entry point síncrono (console script `rag-mcp-client`)."""
    return asyncio.run(main())


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
