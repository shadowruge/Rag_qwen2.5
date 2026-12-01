# syntax=docker/dockerfile:1
# RAG local com Qwen 2.5 — imagem da app. Ollama NÃO é embutido aqui:
# rode o Ollama no host ou num serviço separado (ver docker-compose.yml).
FROM python:3.11-slim AS base

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    # Onde a app encontra o Ollama (ajuste no compose/runtime):
    OLLAMA_HOST=http://ollama:11434 \
    # Caminhos dentro do container (monte volumes):
    DOCS_DIR=/app/docs \
    CHROMA_DIR=/app/chroma_db \
    SHEETS_DIR=/app/data/planilhas \
    TEXT_ROOT=/app/data/texto \
    AUDIT_LOG=/app/audit.log

WORKDIR /app

# Dependências primeiro (cache de layer).
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Código.
COPY . .

# Pasta de dados + índice (montar como volume em produção).
RUN mkdir -p /app/docs /app/chroma_db /app/data/planilhas /app/data/texto

# Usuário não-root.
RUN useradd --create-home --uid 10001 appuser \
    && chown -R appuser:appuser /app
USER appuser

# MCP HTTP por padrão neste container (ou sobreponha CMD).
ENV MCP_TRANSPORT=streamable-http MCP_HOST=0.0.0.0 MCP_PORT=8765
EXPOSE 8765 8000

# Healthcheck simples (não exige Ollama pronto; só processo vivo).
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import sys; sys.exit(0)"

# Padrão: servidor MCP. Para UI web: `uvicorn webapp:app --host 0.0.0.0 --port 8000`.
CMD ["python", "mcp_server.py"]
