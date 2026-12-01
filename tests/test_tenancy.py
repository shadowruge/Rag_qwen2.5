"""Testes do scaffold multi-tenant (rag.tenancy)."""

from __future__ import annotations

import pytest

from rag.config import Settings
from rag.tenancy import tenant_settings, tenant_slug


def test_tenant_slug_safe():
    assert tenant_slug("Acme Corp") == "acme-corp"
    assert tenant_slug("  X/Y\\Z  ") == "x-y-z"
    assert tenant_slug("a_b-1") == "a_b-1"


def test_tenant_slug_rejects_escape_and_empty():
    for bad in ["", "   ", ".", "..", "/", "..."]:
        with pytest.raises(ValueError):
            tenant_slug(bad)


def test_tenant_settings_isolates_collection_and_paths():
    base = Settings()
    a = tenant_settings(base, "acme")
    b = tenant_settings(base, "globex")
    assert a.collection_name == "tenant_acme" and b.collection_name == "tenant_globex"
    assert a.collection_name != b.collection_name
    assert a.chroma_dir != b.chroma_dir and a.chroma_dir != base.chroma_dir
    assert str(a.chroma_dir).endswith("acme/chroma_db")
    assert a.docs_dir != b.docs_dir
    assert a.checkpoint_db != b.checkpoint_db
    # base intacto
    assert base.collection_name == "documentos"
