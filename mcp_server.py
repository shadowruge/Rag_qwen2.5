#!/usr/bin/env python3
"""Servidor MCP (Model Context Protocol) que expõe a base RAG e o agente.

Roda em `stdio` por padrão (para clientes como Claude Desktop, OpenCode, etc.):

    .venv/bin/python mcp_server.py

Ou como servidor HTTP streamável:

    MCP_TRANSPORT=streamable-http MCP_HOST=127.0.0.1 MCP_PORT=8765 \
        .venv/bin/python mcp_server.py

Ferramentas expostas:
    responder_pergunta   RAG puro (retrieval + LLM), sem memória
    perguntar_agente     agente LangGraph com memória por thread_id
    buscar_documentos    retrieval puro (sem LLM)
    listar_documentos    arquivos indexados
    ler_documento        trechos de um documento
    calculadora          aritmética segura

Requer Ollama rodando com os modelos do `.env` (ex.: embeddinggemma:300m +
qwen2.5:1.5b-instruct) e uma base indexada (`python ingest.py`).
"""

from __future__ import annotations

import os
import sys
from typing import Any

from mcp.server.fastmcp import FastMCP

from rag.agent import KnowledgeAgent
from rag.config import settings
from rag.engine import RAGEngine
from rag.extra_tools import make_extra_tools
from rag.store import DocumentStore
from rag.tools import _resolve_source, format_hits, safe_calculate


def build_server() -> FastMCP:
    engine = RAGEngine(settings)
    store: DocumentStore = engine.store
    agent = KnowledgeAgent(settings, mode="graph", engine=engine)

    mcp = FastMCP(
        "nimbus-rag",
        instructions=(
            "Base de conhecimento interna (RAG local). Use 'responder_pergunta' "
            "para respostas completas, 'buscar_documentos' para trechos crus, "
            "'listar_documentos'/'ler_documento' para explorar a base. Se a "
            "informação não estiver nos documentos, a ferramenta diz que não "
            "encontrou; não invente."
        ),
        host=os.environ.get("MCP_HOST", "127.0.0.1"),
        port=int(os.environ.get("MCP_PORT", "8765")),
    )

    def _require_index() -> str | None:
        try:
            if store.count() == 0:
                return "A base de conhecimento está vazia. Rode `python ingest.py` primeiro."
        except Exception as exc:  # noqa: BLE001
            return f"Não foi possível acessar o índice: {exc}"
        return None

    # ------------------------------------------------------------------
    @mcp.tool(
        name="responder_pergunta",
        description=(
            "Responde uma pergunta em português com base nos documentos "
            "indexados (RAG). Usa somente o contexto recuperado; abstém-se se "
            "não houver informação. Devolve a resposta e as fontes [n]."
        ),
    )
    def responder_pergunta(pergunta: str) -> str:
        problema = _require_index()
        if problema:
            return problema
        result = engine.answer(pergunta.strip())
        sources = "\n".join(f"[{s.index}] {s.label} (sim {s.score:.3f})" for s in result.sources)
        return result.answer + ("\n\nFontes:\n" + sources if sources else "\n\nFontes: nenhuma")

    @mcp.tool(
        name="perguntar_agente",
        description=(
            "Pergunta ao agente LangGraph (RAG + memória + roteamento). "
            "'thread_id' separa conversas; a mesma thread mantém histórico. "
            "Requer LLM local; pode ser lento em CPU."
        ),
    )
    def perguntar_agente(pergunta: str, thread_id: str = "default") -> str:
        problema = _require_index()
        if problema:
            return problema
        result = agent.ask(pergunta.strip(), thread_id=thread_id or "default")
        sources = "\n".join(f"[{s.index}] {s.label}" for s in result.sources)
        return result.answer + ("\n\nFontes:\n" + sources if sources else "\n\nFontes: nenhuma")

    @mcp.tool(
        name="buscar_documentos",
        description=(
            "Busca semântica pura (sem LLM): devolve até 'quantidade' trechos "
            "com fonte, seção e similaridade."
        ),
    )
    def buscar_documentos(consulta: str, quantidade: int = 5) -> str:
        problema = _require_index()
        if problema:
            return problema
        quantidade = max(1, min(int(quantidade), 10))
        return format_hits(engine.retrieve(consulta.strip(), k=quantidade))

    @mcp.tool(
        name="listar_documentos",
        description="Lista os documentos indexados, com quantidade de trechos e páginas.",
    )
    def listar_documentos() -> str:
        problema = _require_index()
        if problema:
            return problema
        sources = store.sources()
        if not sources:
            return "A base de conhecimento está vazia."
        lines = ["Documentos indexados:"]
        for item in sources:
            extra = f" — {item['chunks']} trechos"
            if item.get("pages"):
                extra += f", {item['pages']} página(s)"
            lines.append(f"- {item['source']}{extra}")
        return "\n".join(lines)

    @mcp.tool(
        name="ler_documento",
        description=(
            "Lê trechos de um documento específico. 'arquivo' aceita caminho, "
            "nome ou parte do nome. 'inicio' começa em 1."
        ),
    )
    def ler_documento(arquivo: str, inicio: int = 1, limite: int = 5) -> str:
        problema = _require_index()
        if problema:
            return problema
        sources = store.sources()
        matches = _resolve_source(sources, arquivo)
        if not matches:
            nomes = ", ".join(s["source"] for s in sources) or "(base vazia)"
            return f"Documento '{arquivo}' não encontrado. Disponíveis: {nomes}"
        if len(matches) > 1:
            return (
                f"'{arquivo}' corresponde a vários documentos: "
                + ", ".join(matches)
                + ". Informe o caminho completo."
            )
        inicio = max(1, int(inicio))
        limite = max(1, min(int(limite), 10))
        chunks = store.get_chunks(matches[0], offset=inicio - 1, limit=limite)
        if not chunks:
            return f"O documento '{matches[0]}' não possui trechos nesse intervalo."
        return format_hits(chunks)

    @mcp.tool(
        name="calculadora",
        description="Avalia uma expressão aritmética segura (+, -, *, /, **, %, parênteses).",
    )
    def calculadora(expressao: str) -> str:
        try:
            value = safe_calculate(expressao)
        except Exception as exc:  # noqa: BLE001
            return f"Erro ao calcular '{expressao}': {exc}"
        return str(int(value)) if value.is_integer() else f"{value:.6g}"

    # ------------------------------------------------------------------
    # Ferramentas extra (e-mail + planilhas + texto), reaproveitadas de
    # rag.extra_tools.make_extra_tools (mesmas impls usadas no ReAct).
    for _t in make_extra_tools():
        mcp.add_tool(_t.func, name=_t.name, description=_t.description)

    # ------------------------------------------------------------------
    @mcp.resource(
        "rag://documentos",
        name="documentos_indexados",
        description="Lista de documentos indexados na base.",
        mime_type="text/plain",
    )
    def documentos_indexados() -> str:
        sources = store.sources()
        if not sources:
            return "(base vazia)"
        return "\n".join(f"- {s['source']} ({s['chunks']} trechos)" for s in sources)

    return mcp


def main() -> int:
    transport = os.environ.get("MCP_TRANSPORT", "stdio").lower()
    server = build_server()
    if transport in {"http", "streamable-http"}:
        server.run(transport="streamable-http")
    elif transport == "sse":
        server.run(transport="sse")
    else:
        server.run(transport="stdio")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
