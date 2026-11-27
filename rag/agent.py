"""Agente de conhecimento em LangGraph.

Dois modos:

* ``graph`` (padrão): grafo determinístico e agêntico — roteia a pergunta,
  recupera contexto, opcionalmente avalia/reescreve a busca e gera a resposta.
  Funciona com qualquer modelo, inclusive os que não suportam tool calling.
* ``react``: agente ReAct clássico com ferramentas (buscar_documentos,
  listar_documentos, ler_documento, calculadora). Recomendado apenas para
  modelos com suporte nativo a ferramentas (qwen2.5 3B+, llama3.2 3B+, etc.).
"""

from __future__ import annotations

import json
import re
import sqlite3
import time
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Annotated, Any, Callable, Sequence, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import create_react_agent

from .config import Settings, settings
from .engine import RAGEngine, Source, hits_to_sources
from .llm import make_chat_model
from .prompts import (
    AGENT_SYSTEM,
    DIRECT_SYSTEM,
    GRADE_PROMPT,
    NO_ANSWER,
    REACT_SYSTEM,
    REWRITE_PROMPT,
    build_context,
    today,
)
from .extra_tools import make_extra_tools
from .tools import make_tools

_SMALLTALK_PHRASES = {
    "oi",
    "ola",
    "eai",
    "e ai",
    "bom dia",
    "boa tarde",
    "boa noite",
    "tudo bem",
    "oi tudo bem",
    "ola tudo bem",
    "bom dia tudo bem",
    "como vai",
    "obrigado",
    "obrigada",
    "muito obrigado",
    "muito obrigada",
    "valeu",
    "tchau",
    "ate logo",
    "quem e voce",
    "o que voce faz",
    "ajuda",
    "help",
}


class AgentState(TypedDict, total=False):
    messages: Annotated[list[Any], add_messages]
    search_query: str
    context: str
    sources: list[dict]
    attempts: int
    route: str
    retry: bool


@dataclass(slots=True)
class AgentResult:
    question: str
    answer: str
    sources: list[Source] = field(default_factory=list)
    elapsed: float = 0.0
    mode: str = "graph"
    trace: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "answer": self.answer,
            "sources": [asdict(s) for s in self.sources],
            "elapsed": round(self.elapsed, 3),
            "mode": self.mode,
            "trace": self.trace,
        }


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------
def _last_human(state: AgentState) -> str:
    for message in reversed(state.get("messages", [])):
        if isinstance(message, HumanMessage):
            return str(message.content)
    return ""


def _is_smalltalk(text: str) -> bool:
    normalized = unicodedata.normalize("NFKD", text.lower())
    normalized = "".join(ch for ch in normalized if not unicodedata.combining(ch))
    normalized = re.sub(r"[^a-z0-9\s]", " ", normalized)
    normalized = re.sub(r"\s+", " ", normalized).strip()
    return normalized in _SMALLTALK_PHRASES


def _is_yes(text: str) -> bool:
    words = re.findall(r"[a-záéíóúãõâêôç]+", text.lower())
    return bool(words and words[0] in {"sim", "yes"})


def _looks_like_textual_tool_call(text: str) -> bool:
    """Detecta modelos pequenos que devolvem a chamada como JSON no conteúdo."""
    stripped = text.strip().strip("`")
    if not stripped.startswith("{"):
        return False
    if '"name"' not in stripped:
        return False
    if '"arguments"' not in stripped and '"args"' not in stripped:
        return False
    try:
        data = json.loads(stripped)
    except (json.JSONDecodeError, ValueError):
        return True  # JSON quebrado, mas claramente uma tentativa de tool call
    return isinstance(data, dict) and "name" in data


def _summarize_payload(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        return {"value": str(payload)[:300]}

    summary: dict[str, Any] = {}
    if "route" in payload:
        summary["route"] = payload["route"]
    if "search_query" in payload:
        summary["search_query"] = payload["search_query"]
    if "sources" in payload:
        summary["sources"] = [s.get("source") for s in payload["sources"]]
    if "retry" in payload:
        summary["retry"] = payload["retry"]
    if "messages" in payload:
        messages = []
        for message in payload["messages"]:
            messages.append(
                {
                    "type": getattr(message, "type", "?"),
                    "content": str(getattr(message, "content", ""))[:400],
                    "tool_calls": [
                        {
                            "name": call.get("name"),
                            "args": call.get("args"),
                        }
                        for call in (getattr(message, "tool_calls", None) or [])
                    ],
                }
            )
        summary["messages"] = messages
    return summary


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
                AIMessage(content=content)
                if role in {"assistant", "ai"}
                else HumanMessage(content=content)
            )
    return messages


# ----------------------------------------------------------------------
# Grafo principal
# ----------------------------------------------------------------------
def _route_node(state: AgentState) -> dict[str, Any]:
    question = _last_human(state)
    route = "direct" if _is_smalltalk(question) else "rag"
    return {"route": route, "search_query": question}


def _retrieve_node(engine: RAGEngine, cfg: Settings):
    def node(state: AgentState) -> dict[str, Any]:
        query = state.get("search_query") or _last_human(state)
        hits = engine.retrieve(query, k=cfg.top_k)
        return {
            "context": build_context(hits, cfg.max_context_chars) if hits else "",
            "sources": [asdict(s) for s in hits_to_sources(hits)],
        }

    return node


def _grade_node(engine: RAGEngine):
    def node(state: AgentState) -> dict[str, Any]:
        context = state.get("context") or ""
        question = _last_human(state)
        if not context:
            return {"retry": False}

        verdict = engine.llm.invoke(
            GRADE_PROMPT.format(question=question, context=context)
        )
        if _is_yes(str(verdict.content)) or state.get("attempts", 0) >= 1:
            return {"retry": False}

        rewritten = engine.llm.invoke(
            REWRITE_PROMPT.format(question=question, context=context)
        )
        new_query = str(rewritten.content).strip().splitlines()[0][:300]
        return {
            "retry": True,
            "attempts": state.get("attempts", 0) + 1,
            "search_query": new_query or question,
        }

    return node


def _generate_node(engine: RAGEngine):
    def node(state: AgentState) -> dict[str, Any]:
        context = state.get("context") or ""
        if not context:
            return {"messages": [AIMessage(content=NO_ANSWER)]}

        system = AGENT_SYSTEM.format(today=today()) + f"\n\nCONTEXTO:\n{context}"
        response = engine.llm.invoke([SystemMessage(content=system), *state["messages"]])
        return {"messages": [response]}

    return node


def _direct_node(engine: RAGEngine):
    def node(state: AgentState) -> dict[str, Any]:
        response = engine.llm.invoke(
            [SystemMessage(content=DIRECT_SYSTEM), *state["messages"]]
        )
        return {"messages": [response]}

    return node


def make_checkpointer(cfg: Settings):
    """Memória: RAM (MemorySaver) por padrão, ou SQLite persistente.

    `cfg.checkpoint_db` vazio → MemorySaver (não sobrevive a reinícios).
    `cfg.checkpoint_db='checkpoints.sqlite'` → SqliteSaver persistente.
    `:memory:` → SQLite em RAM.

    Retorna o checkpointer **síncrono**. Para agentes **async** (ex.: `ainvoke`),
    use `AsyncSqliteSaver` (langgraph.checkpoint.sqlite.aio); ver mcp_client.py.
    """
    db = (cfg.checkpoint_db or "").strip()
    if not db:
        return MemorySaver()
    if db != ":memory:":
        Path(db).expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db, check_same_thread=False)
    saver = SqliteSaver(conn)
    saver.setup()
    return saver


def build_graph(
    engine: RAGEngine,
    cfg: Settings,
    checkpointer=None,
):
    graph = StateGraph(AgentState)
    graph.add_node("route", _route_node)
    graph.add_node("retrieve", _retrieve_node(engine, cfg))
    graph.add_node("generate", _generate_node(engine))
    graph.add_node("direct", _direct_node(engine))

    graph.add_edge(START, "route")
    graph.add_conditional_edges(
        "route",
        lambda state: "direct" if state.get("route") == "direct" else "retrieve",
        {"direct": "direct", "retrieve": "retrieve"},
    )
    graph.add_edge("direct", END)

    if cfg.agent_self_check:
        graph.add_node("grade", _grade_node(engine))
        graph.add_edge("retrieve", "grade")
        graph.add_conditional_edges(
            "grade",
            lambda state: "retrieve" if state.get("retry") else "generate",
            {"retrieve": "retrieve", "generate": "generate"},
        )
    else:
        graph.add_edge("retrieve", "generate")

    graph.add_edge("generate", END)
    return graph.compile(
        checkpointer=checkpointer if checkpointer is not None else make_checkpointer(cfg)
    )


# ----------------------------------------------------------------------
# Fachada do agente
# ----------------------------------------------------------------------
class KnowledgeAgent:
    def __init__(
        self,
        cfg: Settings | None = None,
        *,
        mode: str = "graph",
        engine: RAGEngine | None = None,
        self_check: bool | None = None,
    ) -> None:
        self.cfg = cfg or settings
        if self_check is not None:
            self.cfg = self.cfg.model_copy(update={"agent_self_check": self_check})

        if mode not in {"graph", "react"}:
            raise ValueError("mode deve ser 'graph' ou 'react'")

        self.mode = mode
        self.engine = engine or RAGEngine(self.cfg)

        self.checkpointer = make_checkpointer(self.cfg)
        self._persistent_memory = bool((self.cfg.checkpoint_db or "").strip())
        if mode == "graph":
            self.graph = build_graph(self.engine, self.cfg, self.checkpointer)
        else:
            tools = make_tools(self.engine, self.engine.store) + make_extra_tools()
            self.graph = create_react_agent(
                make_chat_model(self.cfg),
                tools,
                checkpointer=self.checkpointer,
            )

    # ------------------------------------------------------------------
    def ask(
        self,
        question: str,
        *,
        thread_id: str = "default",
        history: Sequence[BaseMessage | dict[str, str]] | None = None,
        on_event: Callable[[str, Any], None] | None = None,
    ) -> AgentResult:
        started = time.perf_counter()
        if self.mode == "graph":
            result = self._ask_graph(question, thread_id, on_event)
        else:
            result = self._ask_react(question, thread_id, history, on_event)
        result.elapsed = time.perf_counter() - started
        return result

    # ------------------------------------------------------------------
    def _ask_graph(
        self,
        question: str,
        thread_id: str,
        on_event: Callable[[str, Any], None] | None,
    ) -> AgentResult:
        inputs: AgentState = {
            "messages": [HumanMessage(content=question)],
            "search_query": question,
            "context": "",
            "sources": [],
            "attempts": 0,
            "route": "",
            "retry": False,
        }
        config = {
            "configurable": {"thread_id": thread_id},
            "recursion_limit": self.cfg.agent_max_steps,
        }

        answer = ""
        sources: list[Source] = []
        trace: list[dict[str, Any]] = []

        for update in self.graph.stream(inputs, config=config, stream_mode="updates"):
            for node, payload in update.items():
                trace.append({"node": node, "data": _summarize_payload(payload)})
                if on_event:
                    on_event(node, payload)

                if isinstance(payload, dict):
                    if node == "retrieve":
                        sources = [Source(**item) for item in payload.get("sources", [])]
                    for message in payload.get("messages", []) or []:
                        if (
                            isinstance(message, AIMessage)
                            and not getattr(message, "tool_calls", None)
                            and str(message.content).strip()
                        ):
                            answer = str(message.content).strip()

        if not answer:
            snapshot = self.graph.get_state(config)
            for message in reversed(snapshot.values.get("messages", [])):
                if isinstance(message, AIMessage) and str(message.content).strip():
                    answer = str(message.content).strip()
                    break

        return AgentResult(
            question=question,
            answer=answer or NO_ANSWER,
            sources=sources,
            mode="graph",
            trace=trace,
        )

    # ------------------------------------------------------------------
    def _ask_react(
        self,
        question: str,
        thread_id: str,
        history: Sequence[BaseMessage | dict[str, str]] | None,
        on_event: Callable[[str, Any], None] | None,
    ) -> AgentResult:
        hits = self.engine.retrieve(question, k=self.cfg.top_k)
        context = (
            build_context(hits, self.cfg.max_context_chars)
            if hits
            else "(nenhum trecho recuperado automaticamente)"
        )
        system = REACT_SYSTEM.format(today=today()) + f"\n\nCONTEXTO:\n{context}"
        messages: list[BaseMessage] = [SystemMessage(content=system)]
        # Sem memória persistente, acrescenta histórico manual; com
        # checkpointer (SqliteSaver), o próprio LangGraph restaura por thread.
        if not self._persistent_memory:
            messages.extend(_history_messages(history, self.cfg.history_turns))
        messages.append(HumanMessage(content=question))

        answer = ""
        sources = hits_to_sources(hits)
        trace: list[dict[str, Any]] = []
        config = {
            "configurable": {"thread_id": thread_id or "default"},
            "recursion_limit": self.cfg.agent_max_steps,
        }

        for update in self.graph.stream(
            {"messages": messages}, config=config, stream_mode="updates"
        ):
            for node, payload in update.items():
                trace.append({"node": node, "data": _summarize_payload(payload)})
                if on_event:
                    on_event(node, payload)

                for message in (payload or {}).get("messages", []) or []:
                    if (
                        isinstance(message, AIMessage)
                        and not getattr(message, "tool_calls", None)
                        and str(message.content).strip()
                    ):
                        answer = str(message.content).strip()

        if answer and _looks_like_textual_tool_call(answer):
            answer = (
                "O modelo tentou chamar uma ferramenta como texto, mas não emitiu "
                "tool_calls nativos. Use o modo padrão (sem --react) ou um modelo "
                "maior, como qwen2.5:7b-instruct ou llama3.2:3b."
            )

        return AgentResult(
            question=question,
            answer=answer or NO_ANSWER,
            sources=sources,
            mode="react",
            trace=trace,
        )
