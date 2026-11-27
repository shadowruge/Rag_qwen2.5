"""Configuração central do projeto.

Todos os campos podem ser sobrescritos por variáveis de ambiente ou por um
arquivo `.env` na raiz do projeto. Exemplo:

    LLM_MODEL=qwen2.5:7b-instruct
    TOP_K=8
"""

from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # --- Ollama -----------------------------------------------------------
    ollama_host: str = "http://localhost:11434"
    llm_model: str = "qwen2.5:1.5b-instruct"
    embed_model: str = "embeddinggemma:300m"
    llm_temperature: float = 0.1
    llm_num_ctx: int = 4096
    llm_num_predict: int = 256
    keep_alive: str = "15m"
    request_timeout: float = 600.0

    # --- Caminhos ---------------------------------------------------------
    docs_dir: Path = PROJECT_ROOT / "docs"
    chroma_dir: Path = PROJECT_ROOT / "chroma_db"
    collection_name: str = "documentos"

    # --- Indexação --------------------------------------------------------
    chunk_size: int = 900
    chunk_overlap: int = 150
    embed_batch_size: int = 16

    # --- Recuperação ------------------------------------------------------
    top_k: int = 3
    fetch_k: int = 12
    use_mmr: bool = False
    mmr_lambda: float = 0.7
    min_score: float = 0.4
    max_context_chars: int = 12_000

    # --- Agente -----------------------------------------------------------
    history_turns: int = 4
    agent_max_steps: int = 12
    agent_self_check: bool = False
    # Memória persistente do LangGraph. Vazio = RAM (MemorySaver).
    # Caminho de um arquivo SQLite (ex.: checkpoints.sqlite) = SqliteSaver.
    checkpoint_db: str = ""

    # --- Ferramentas extra -----------------------------------------------
    sheets_dir: Path = PROJECT_ROOT / "data" / "planilhas"
    text_root: Path = PROJECT_ROOT / "data" / "texto"

    # --- Avaliação --------------------------------------------------------
    judge_model: str | None = None  # None => usa llm_model


settings = Settings()
