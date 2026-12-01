#!/usr/bin/env python3
"""UI web mínima (Starlette) + API + auth mínima + audit log.

Sem dependência nova de UI: reusa Starlette (vindo do `mcp`) e o motor
RAG existente. **Não é produção**: para empresa, ponha atrás de SSO/TLS
e revisão de segurança (ver LIMITACOES.md).

CONCORRÊNCIA (correção): handlers são `async`, mas todo trabalho
BLOQUEANTE (ChromaDB, Ollama, ingestão) roda em **threadpool**
(`starlette.concurrency.run_in_threadpool`). Antes, chamadas síncronas
na event loop podiam travar o servidor inteiro (porta aberta, mas sem
responder; nem desligar gracioso). ChromaDB é local/single-writer:
**não rode várias instâncias sobre o mesmo `chroma_db/`.**

Rotas:
  GET  /health            (sem auth) status + nº de chunks
  GET  /                  (sem auth) página simples
  POST /ask   {question, k?, history?}        (reader)
  POST /agent {question, thread_id?}          (reader)
  POST /ingest                              (admin)

Auth: defina RAG_API_KEY (reader) e/ou RAG_ADMIN_API_KEY (admin).
Sem nenhuma chave => auth desligada (uso local).
Chave via header `X-API-Key` ou `Authorization: Bearer <key>`.
"""

from __future__ import annotations

import os

from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, PlainTextResponse
from starlette.routing import Route

from rag.agent import KnowledgeAgent
from rag.audit import log_event
from rag.auth import auth_enabled, extract_key, is_allowed, role_for_key
from rag.config import settings
from rag.engine import RAGEngine

_engine: RAGEngine | None = None
_agent: KnowledgeAgent | None = None


def get_engine() -> RAGEngine:
    global _engine
    if _engine is None:
        _engine = RAGEngine(settings)
    return _engine


def get_agent() -> KnowledgeAgent:
    global _agent
    if _agent is None:
        _agent = KnowledgeAgent(settings, mode="graph")
    return _agent


def _unauthorized() -> JSONResponse:
    return JSONResponse(
        {"error": "unauthorized"},
        status_code=401,
        headers={"WWW-Authenticate": "Bearer"},
    )


def _role(request: Request) -> str | None:
    return role_for_key(extract_key(request.headers)) if auth_enabled() else "local"


def render_text(answer: str, sources) -> str:
    """Resposta limpa em texto puro: resposta + fontes numeradas. Sem JSON."""
    answer = (answer or "").strip()
    lines: list[str] = [answer] if answer else []
    lines.append("")
    if sources:
        lines.append("Fontes:")
        for s in sources:
            score = f" (similaridade {s.score:.3f})" if getattr(s, "score", None) is not None else ""
            label = getattr(s, "label", None) or getattr(s, "source", "")
            index = getattr(s, "index", "")
            lines.append(f"[{index}] {label}{score}")
    else:
        lines.append("Fontes: nenhuma")
    return "\n".join(lines).strip()


def _format(request: Request, body: dict) -> str:
    """`format`: 'text' (padrão, limpo) | 'json' (estrutura completa)."""
    raw = body.get("format") or request.query_params.get("format") or "text"
    return str(raw).strip().lower()


async def health(request: Request) -> JSONResponse:
    try:
        engine = await run_in_threadpool(get_engine)
        chunks = await run_in_threadpool(engine.store.count)
    except Exception as exc:  # noqa: BLE001
        return JSONResponse({"status": "degraded", "error": str(exc)}, status_code=503)
    return JSONResponse({"status": "ok", "chunks": chunks, "auth": auth_enabled()})


async def homepage(request: Request) -> HTMLResponse:
    return HTMLResponse(HOMEPAGE)


async def ask(request: Request) -> JSONResponse:
    key = extract_key(request.headers)
    if not is_allowed(key):
        return _unauthorized()
    try:
        body = await request.json()
    except Exception:  # noqa: BLE001
        return JSONResponse({"error": "JSON inválido"}, status_code=400)
    question = str(body.get("question") or "").strip()
    if not question:
        return JSONResponse({"error": "campo 'question' obrigatório"}, status_code=422)
    k = body.get("k")
    k = int(k) if isinstance(k, int) or (isinstance(k, str) and k.isdigit()) else None
    history = body.get("history")

    engine = await run_in_threadpool(get_engine)
    result = await run_in_threadpool(engine.answer, question, k=k, history=history)
    log_event({
        "route": "/ask", "role": _role(request), "question": question,
        "sources": [s.source for s in result.sources],
        "elapsed": round(result.elapsed, 3),
    })
    if _format(request, body) == "json":
        return JSONResponse(result.to_dict())
    return PlainTextResponse(render_text(result.answer, result.sources))


async def agent(request: Request) -> JSONResponse:
    key = extract_key(request.headers)
    if not is_allowed(key):
        return _unauthorized()
    try:
        body = await request.json()
    except Exception:  # noqa: BLE001
        return JSONResponse({"error": "JSON inválido"}, status_code=400)
    question = str(body.get("question") or "").strip()
    if not question:
        return JSONResponse({"error": "campo 'question' obrigatório"}, status_code=422)
    thread_id = str(body.get("thread_id") or "default")

    bot = await run_in_threadpool(get_agent)
    result = await run_in_threadpool(bot.ask, question, thread_id=thread_id)
    log_event({
        "route": "/agent", "role": _role(request), "question": question,
        "thread_id": thread_id, "elapsed": round(result.elapsed, 3),
    })
    if _format(request, body) == "json":
        return JSONResponse(result.to_dict())
    return PlainTextResponse(render_text(result.answer, result.sources))


def _do_ingest(eng: RAGEngine) -> int:
    from rag.loader import load_documents

    chunks, _ = load_documents(
        eng.cfg.docs_dir,
        chunk_size=eng.cfg.chunk_size,
        chunk_overlap=eng.cfg.chunk_overlap,
    )
    eng.store.reset()
    return eng.store.add(chunks, eng.embedder)


async def ingest(request: Request) -> JSONResponse:
    if not is_allowed(extract_key(request.headers), admin=True):
        return _unauthorized()
    eng = await run_in_threadpool(get_engine)
    indexed = await run_in_threadpool(_do_ingest, eng)
    total = await run_in_threadpool(eng.store.count)
    log_event({"route": "/ingest", "role": "admin", "indexed": indexed})
    return JSONResponse({"status": "ok", "indexed": indexed, "total": total})


def create_app() -> Starlette:
    return Starlette(
        routes=[
            Route("/health", health, methods=["GET"]),
            Route("/", homepage, methods=["GET"]),
            Route("/ask", ask, methods=["POST"]),
            Route("/agent", agent, methods=["POST"]),
            Route("/ingest", ingest, methods=["POST"]),
        ]
    )


def main() -> int:
    import uvicorn

    host = os.environ.get("WEB_HOST", "127.0.0.1")
    port = int(os.environ.get("WEB_PORT", "8000"))
    uvicorn.run(create_app(), host=host, port=port)
    return 0


app = create_app()

HOMEPAGE = """<!doctype html>
<html lang="pt-BR"><head><meta charset="utf-8">
<title>RAG local — Qwen 2.5</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
body{font-family:system-ui,sans-serif;max-width:760px;margin:2rem auto;padding:0 1rem;color:#111}
textarea{width:100%;min-height:5rem;font:inherit}
button{padding:.5rem 1rem;font:inherit;margin-top:.5rem}
pre{white-space:pre-wrap;background:#f5f5f5;padding:1rem;border-radius:.5rem}
small{color:#555}
</style></head><body>
<h1>RAG local — Qwen 2.5</h1>
<p><small>100% local (Ollama + ChromaDB + LangGraph). Responde sobre seus documentos com fontes; abstém-se quando não sabe.</small></p>
<textarea id="q" placeholder="Pergunte sobre seus documentos..."></textarea><br>
<button id="askBtn">Perguntar (RAG)</button>
<button id="agentBtn">Perguntar (Agente)</button>
<pre id="out">...</pre>
<small>API: POST /ask e /agent (resposta limpa; format=json p/ estrutura) · GET /health · POST /ingest (admin). Auth opcional por RAG_API_KEY / RAG_ADMIN_API_KEY.</small>
<script>
const q=document.getElementById('q'),out=document.getElementById('out');
async function go(url,extra={}){
  out.textContent='…';
  try{
    const key=localStorage.getItem('rag_key')||'';
    const r=await fetch(url,{method:'POST',headers:{'Content-Type':'application/json',...(key?{'X-API-Key':key}:{})},body:JSON.stringify({question:q.value,format:'text',...extra})});
    const t=await r.text();
    out.textContent=t;
  }catch(e){out.textContent='Erro: '+e}
}
document.getElementById('askBtn').onclick=()=>go('/ask');
document.getElementById('agentBtn').onclick=()=>go('/agent',{thread_id:'web'});
</script></body></html>"""

if __name__ == "__main__":
    raise SystemExit(main())
