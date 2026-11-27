"""Ferramentas expostas ao agente ReAct."""

from __future__ import annotations

import ast
import operator
from typing import Sequence

from langchain_core.tools import BaseTool, tool

from .engine import RAGEngine
from .store import DocumentStore, SearchHit

_MAX_TOOL_CHARS = 4_000


def format_hits(hits: Sequence[SearchHit], max_chars: int = _MAX_TOOL_CHARS) -> str:
    if not hits:
        return "Nenhum trecho relevante encontrado na base de conhecimento."

    blocks: list[str] = []
    used = 0
    for index, hit in enumerate(hits, start=1):
        header = f"[{index}] fonte: {hit.source}"
        if hit.section:
            header += f" | seção: {hit.section}"
        if hit.page is not None:
            header += f" | página: {hit.page}"
        header += f" | similaridade: {hit.score:.3f}"
        block = f"{header}\n{hit.text.strip()}\n"
        if used + len(block) > max_chars:
            break
        blocks.append(block)
        used += len(block)
    return "\n".join(blocks)


def _resolve_source(sources: Sequence[dict], name: str) -> list[str]:
    """Encontra um arquivo por caminho, nome ou trecho do nome."""
    wanted = name.strip().lower().replace("\\", "/")
    available = [s["source"] for s in sources]
    exact = [s for s in available if s.lower() == wanted]
    if exact:
        return exact
    basename = [s for s in available if s.rsplit("/", 1)[-1].lower() == wanted]
    if basename:
        return basename
    partial = [s for s in available if wanted in s.lower()]
    return partial


_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def _safe_eval(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _safe_eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left = _safe_eval(node.left)
        right = _safe_eval(node.right)
        if isinstance(node.op, ast.Pow) and (abs(right) > 100 or abs(left) > 1e6):
            raise ValueError("expoente/base muito grande")
        return _BIN_OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_safe_eval(node.operand))
    raise ValueError("expressão não permitida")


def safe_calculate(expression: str) -> float:
    expression = expression.replace(",", ".").strip()
    tree = ast.parse(expression, mode="eval")
    return _safe_eval(tree)


def make_tools(engine: RAGEngine, store: DocumentStore) -> list[BaseTool]:
    """Cria as ferramentas com acesso ao índice e ao RAG."""

    @tool
    def buscar_documentos(consulta: str, quantidade: int = 6) -> str:
        """Busca trechos relevantes na base de conhecimento.

        Args:
            consulta: pergunta ou termos de busca.
            quantidade: número máximo de trechos (1 a 10).
        """
        quantidade = max(1, min(int(quantidade), 10))
        hits = engine.retrieve(consulta, k=quantidade)
        return format_hits(hits)

    @tool
    def listar_documentos() -> str:
        """Lista os documentos indexados, com quantidade de trechos."""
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

    @tool
    def ler_documento(arquivo: str, inicio: int = 1, limite: int = 5) -> str:
        """Lê trechos de um documento específico.

        Args:
            arquivo: nome ou caminho do documento (ex.: rh/politica_ferias.md).
            inicio: índice do primeiro trecho (começa em 1).
            limite: quantidade de trechos a retornar (1 a 10).
        """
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

    @tool
    def calculadora(expressao: str) -> str:
        """Calcula uma expressão aritmética simples (+, -, *, /, **, %)."""
        try:
            value = safe_calculate(expressao)
        except Exception as exc:
            return f"Erro ao calcular '{expressao}': {exc}"
        if value.is_integer():
            return str(int(value))
        return f"{value:.6g}"

    return [buscar_documentos, listar_documentos, ler_documento, calculadora]
