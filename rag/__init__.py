"""RAG local com Ollama, ChromaDB e LangGraph.

Módulos:
    config      configurações (variáveis de ambiente / .env)
    llm         embeddings e modelo de chat via Ollama
    loader      leitura e chunking de PDF/Markdown/texto
    store       persistência vetorial no ChromaDB
    retriever   busca semântica com MMR
    engine      pipeline RAG (retrieve -> prompt -> resposta)
    agent       agente LangGraph (RAG agêntico + modo ReAct opcional)
    evaluation  avaliação de retrieval e respostas
"""

from .config import settings

__all__ = ["settings"]
