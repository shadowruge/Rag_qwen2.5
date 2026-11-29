"""Agente de conhecimento em LangGraph.

Dois modos:

* ``graph`` (padrão): grafo determinístico e agêntico — roteia a pergunta,
  recupera contexto (RAG local ou dados da internet), opcionalmente
  avalia/reescreve a busca e gera a resposta.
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

import feedparser
import httpx
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import create_react_agent

from .config import Settings, settings
from .engine import RAGEngine, Source, hits_to_sources
from .extra_tools import make_extra_tools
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

_CLIMA_KEYWORDS = {
    "clima",
    "tempo",
    "temperatura",
    "previsao",
    "chover",
    "chuva",
    "calor",
    "frio",
}
_FINANCAS_KEYWORDS = {
    "financas",
    "financeiras",
    "financeiro",
    "dolar",
    "euro",
    "bitcoin",
    "cotacao",
    "cotacoes",
    "bolsa",
    "valores",
    "ibovespa",
    "b3",
    "mercado",
    "economia",
    "acoes",
    "selic",
}
_NOTICIAS_KEYWORDS = {
    "noticia",
    "noticias",
    "acontecendo",
    "jornal",
    "manchetes",
    "rio",
    "rj",
    "cidade",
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
# Helpers & Buscas na Internet
# ----------------------------------------------------------------------
def _normalize_text(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", text.lower())
    normalized = "".join(ch for ch in normalized if not unicodedata.combining(ch))
    normalized = re.sub(r"[^a-z0-9\s]", " ", normalized)
    return re.sub(r"\s+", " ", normalized).strip()


def _last_human(state: AgentState) -> str:
    for message in reversed(state.get("messages", [])):
        if isinstance(message, HumanMessage):
            return str(message.content)
    return ""


def _is_smalltalk(text: str) -> bool:
    return _normalize_text(text) in _SMALLTALK_PHRASES


def _detect_web_intent(text: str) -> str | None:
    norm = _normalize_text(text)
    words = set(norm.split())
    if words & _CLIMA_KEYWORDS:
        return "clima"
    if (words & _FINANCAS_KEYWORDS) or ("bolsa de valores" in norm):
        return "financas"
    if (words & _NOTICIAS_KEYWORDS) or ("rio de janeiro" in norm):
        return "cidade"
    return None


def _fetch_clima_rio() -> tuple[str, str]:
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": -22.9068,
        "longitude": -43.1729,
        "current": "temperature_2m,relative_humidity_2m,apparent_temperature,wind_speed_10m",
        "timezone": "America/Sao_Paulo",
    }
    resp = httpx.get(url, params=params, timeout=10.0)
    resp.raise_for_status()
    dados = resp.json().get("current", {})
    texto = (
        f"Dados meteorológicos atuais para o Rio de Janeiro (hoje, {today()}):\n"
        f"- Temperatura atual: {dados.get('temperature_2m')}°C\n"
        f"- Sensação térmica: {dados.get('apparent_temperature')}°C\n"
        f"- Umidade relativa do ar: {dados.get('relative_humidity_2m')}%\n"
        f"- Velocidade do vento: {dados.get('wind_speed_10m')} km/h"
    )
    return texto, "Open-Meteo API (Rio de Janeiro)"


def _fetch_noticias_financeiras(limite: int = 5) -> tuple[str, str]:
    linhas = [f"Resumo financeiro e bolsa de valores ({today()}):"]

    # 1. Cotações de moedas (Dólar, Euro, Bitcoin) via AwesomeAPI
    try:
        resp = httpx.get(
            "https://economia.awesomeapi.com.br/last/USD-BRL,EUR-BRL,BTC-BRL",
            timeout=8.0,
        )
        if resp.status_code == 200:
            cot = resp.json()
            usd = cot.get("USDBRL", {})
            eur = cot.get("EURBRL", {})
            btc = cot.get("BTCBRL", {})
            if usd:
                linhas.append(
                    f"- Dólar Comercial (USD/BRL): R$ {float(usd['bid']):.2f} ({usd.get('pctChange')}%)"
                )
            if eur:
                linhas.append(
                    f"- Euro (EUR/BRL): R$ {float(eur['bid']):.2f} ({eur.get('pctChange')}%)"
                )
            if btc:
                linhas.append(
                    f"- Bitcoin (BTC/BRL): R$ {float(btc['bid']):,.2f} ({btc.get('pctChange')}%)"
                )
    except Exception:
        pass

    # 2. Ibovespa via Yahoo Finance
    try:
        yf = httpx.get(
            "https://query1.finance.yahoo.com/v8/finance/chart/%5EBVSP?interval=1d&range=1d",
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=8.0,
        )
        if yf.status_code == 200:
            results = yf.json().get("chart", {}).get("result") or []
            if results:
                meta = results[0].get("meta", {})
                pontos = meta.get("regularMarketPrice")
                if pontos:
                    linhas.append(f"- Ibovespa (^BVSP): {pontos:,.0f} pontos")
    except Exception:
        pass

    # 3. Manchetes de mercado via InfoMoney RSS
    feed = feedparser.parse("https://www.infomoney.com.br/mercados/feed/")
    if feed.entries:
        linhas.append("\nÚltimas manchetes do mercado:")
        for entry in feed.entries[:limite]:
            linhas.append(f"- {entry.title}")

    if len(linhas) == 1:
        return "", ""

    return "\n".join(linhas), "AwesomeAPI / Yahoo Finance / InfoMoney RSS"


def _fetch_noticias_cidade(limite: int = 5) -> tuple[str, str]:
    url = "https://news.google.com/rss/search?q=Rio+de+Janeiro&hl=pt-BR&gl=BR&ceid=BR:pt-419"
    feed = feedparser.parse(url)
    if not feed.entries:
        return "", ""
    linhas = [f"Últimas notícias do Rio de Janeiro ({today()}):"]
    for entry in feed.entries[:limite]:
        linhas.append(f"- {entry.title}")
    return "\n".join(linhas), "Google News RSS (Rio de Janeiro)"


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
        return True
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
    if _is_smalltalk(question):
        route = "direct"
    elif _detect_web_intent(question) is not None:
        route = "web"
    else:
        route = "rag"
    return {"route": route, "search_query": question}


def _web_search_node(state: AgentState) -> dict[str, Any]:
    question = state.get("search_query") or _last_human(state)
    intent = _detect_web_intent(question)
    context = ""
    source_name = ""

    try:
        if intent == "clima":
            context, source_name = _fetch_clima_rio()
        elif intent == "financas":
            context, source_name = _fetch_noticias_financeiras()
        elif intent == "cidade":
            context, source_name = _fetch_noticias_cidade()
    except Exception as exc:
        context = f"Erro ao consultar serviço externo: {exc}"
        source_name = "Internet (Falha na consulta)"

    sources = (
        [
            asdict(
                Source(
                    index=1,
                    title=source_name,
                    source=source_name,
                    score=1.0,
                    snippet=context[:200],
                )
            )
        ]
        if source_name
        else []
    )
    return {
        "context": context,
        "sources": sources,
    }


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
        lines = str(rewritten.content).strip().splitlines()
        new_query = lines[0][:300] if lines else ""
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

    `cfg.checkpoint_db` vazio -> MemorySaver (não sobrevive a reinícios).
    `cfg.checkpoint_db='checkpoints.sqlite'` -> SqliteSaver persistente.
    `:memory:` -> SQLite em RAM.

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
    graph.add_node("web_search", _web_search_node)
    graph.add_node("retrieve", _retrieve_node(engine, cfg))
    graph.add_node("generate", _generate_node(engine))
    graph.add_node("direct", _direct_node(engine))

    graph.add_edge(START, "route")
    graph.add_conditional_edges(
        "route",
        lambda state: state.get("route", "rag"),
        {
            "direct": "direct",
            "web": "web_search",
            "rag": "retrieve",
        },
    )
    graph.add_edge("direct", END)
    graph.add_edge("web_search", "generate")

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
        base_cfg = cfg or settings
        # Força estritamente o modelo qwen2.5:1.5b-instruct em qualquer execução
        self.cfg = base_cfg.model_copy(update={"llm_model": "qwen2.5:1.5b-instruct"})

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
                    if node in {"retrieve", "web_search"}:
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