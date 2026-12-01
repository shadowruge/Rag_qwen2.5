"""Testes de leitura + chunking (rag.loader)."""

from __future__ import annotations

from rag.loader import (
    SUPPORTED_SUFFIXES,
    DocumentChunk,
    _build_splitter,
    _split_markdown,
    load_documents,
)


def test_supported_suffixes():
    assert {".md", ".markdown", ".txt", ".pdf"} == SUPPORTED_SUFFIXES


def test_split_markdown_sections_and_prefix():
    text = "# Título\n\nintro\n\n## Férias\n\ntem 30 dias\n\n## TI\n\nabra chamado\n"
    splitter = _build_splitter(900, 150)
    pieces = _split_markdown(text, splitter)
    sections = {sec for sec, _ in pieces}
    assert any(s and "Férias" in s for s in sections)
    # título da seção é prefixado no texto do chunk e aparece no conteúdo
    assert any("Férias" in txt for _, txt in pieces)


def test_chunk_size_overlap_respected():
    splitter = _build_splitter(50, 10)
    long_text = "palavra " * 100
    chunks = splitter.split_text(long_text)
    assert len(chunks) > 1
    assert all(len(c) <= 50 for c in chunks)


def test_load_documents_txt_and_md(tmp_path):
    docs = tmp_path / "docs"
    (docs / "rh").mkdir(parents=True)
    (docs / "rh" / "ferias.md").write_text("# Férias\n\n30 dias corridos.\n", encoding="utf-8")
    (docs / "nota.txt").write_text("Nota simples em texto puro.", encoding="utf-8")
    (docs / "ignorado.pdf.bak").write_text("lixo", encoding="utf-8")
    (docs / ".oculto.md").write_text("# x\n\ny", encoding="utf-8")

    chunks, loaded = load_documents(docs, chunk_size=900, chunk_overlap=150)
    sources = {c.source for c in chunks}
    assert "rh/ferias.md" in sources
    assert "nota.txt" in sources
    assert not any(s.endswith(".bak") for s in sources)
    assert not any(".oculto" in s for s in sources)
    # metadados
    md = next(c for c in chunks if c.source == "rh/ferias.md")
    assert md.doc_type == "markdown" and md.title == "ferias.md"
    assert md.section and "Férias" in md.section


def test_load_documents_missing_dir(tmp_path):
    chunks, loaded = load_documents(tmp_path / "nao_existe")
    assert chunks == [] and loaded == []


def test_document_chunk_id_stable_and_unique():
    a = DocumentChunk(text="oi", source="a", title="a", chunk_index=0)
    b = DocumentChunk(text="oi", source="a", title="a", chunk_index=0)
    c = DocumentChunk(text="oi", source="a", title="a", chunk_index=1)
    assert a.id == b.id and a.id != c.id
    assert len(a.id) == 40  # sha1 hex


def test_metadata():
    c = DocumentChunk(text="t", source="a.md", title="a.md", page=2, section="S", chunk_index=3, doc_type="pdf")
    m = c.metadata()
    assert m["source"] == "a.md" and m["page"] == 2 and m["section"] == "S"
    assert m["chunk_index"] == 3 and m["doc_type"] == "pdf"
