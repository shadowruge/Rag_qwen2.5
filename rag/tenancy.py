"""Multi-tenant ESQUELETO (não é isolamento de produção).

Ideia: um *tenant* = coleção ChromaDB separada + docs separados +
checkpoint separado. Isolamento real exige controle de acesso por
tenant, revisão de segurança e testes — ver LIMITACOES.

NOTA HONESTA: as ferramentas de planilha (`rag.extra_tools`) usam a
variável de ambiente `SHEETS_DIR`, NÃO `Settings.sheets_dir`. Por isso
este scaffold NÃO isola planilhas por tenant; você precisaria setar
`SHEETS_DIR` por contexto de tenant (ainda não wired). 

Uso:
    cfg = tenant_settings(settings, tenant_id="acme")
    engine = RAGEngine(cfg)
"""

from __future__ import annotations

import re

from .config import Settings

_SAFE = re.compile(r"[^a-zA-Z0-9_-]+")


def tenant_slug(tenant: str) -> str:
    """Slug seguro p/ nome de coleção/diretório. Rejeita vazio/escape."""
    slug = _SAFE.sub("-", (tenant or "").strip()).strip("-").lower()
    if not slug or slug in {".", ".."}:
        raise ValueError("tenant inválido")
    return slug


def tenant_settings(base: Settings, tenant: str) -> Settings:
    """Deriva Settings isolados por tenant (coleção + chroma + docs + checkpoint)."""
    slug = tenant_slug(tenant)
    root = base.chroma_dir.parent / "tenants" / slug
    return base.model_copy(
        update={
            "collection_name": f"tenant_{slug}",
            "chroma_dir": root / "chroma_db",
            "docs_dir": root / "docs",
            "checkpoint_db": str(root / "checkpoints.sqlite"),
        }
    )
