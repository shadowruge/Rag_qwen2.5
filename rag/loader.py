"""Leitura de documentos e divisão em chunks."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)
from pypdf import PdfReader

SUPPORTED_SUFFIXES = {".md", ".markdown", ".txt", ".pdf"}
MARKDOWN_SUFFIXES = {".md", ".markdown"}


@dataclass(slots=True)
class DocumentChunk:
    text: str
    source: str          # caminho relativo à pasta de docs
    title: str           # nome do arquivo
    page: int | None = None
    section: str | None = None
    chunk_index: int = 0
    doc_type: str = "text"

    def metadata(self) -> dict[str, str | int | float | bool]:
        meta: dict[str, str | int | float | bool] = {
            "source": self.source,
            "title": self.title,
            "chunk_index": self.chunk_index,
            "doc_type": self.doc_type,
        }
        if self.page is not None:
            meta["page"] = self.page
        if self.section:
            meta["section"] = self.section
        return meta

    @property
    def id(self) -> str:
        raw = f"{self.source}|{self.page}|{self.chunk_index}|{self.text}"
        return hashlib.sha1(raw.encode("utf-8")).hexdigest()


@dataclass(slots=True)
class LoadedFile:
    path: Path
    relative: str
    chunks: list[DocumentChunk] = field(default_factory=list)


def _iter_files(docs_dir: Path) -> Iterator[Path]:
    if not docs_dir.exists():
        return
    for path in sorted(docs_dir.rglob("*")):
        if not path.is_file():
            continue
        if any(part.startswith(".") for part in path.relative_to(docs_dir).parts):
            continue
        if path.suffix.lower() in SUPPORTED_SUFFIXES:
            yield path


def _read_pdf(path: Path) -> list[tuple[int, str]]:
    reader = PdfReader(str(path))
    pages: list[tuple[int, str]] = []
    for number, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception:
            text = ""
        if text.strip():
            pages.append((number, text))
    return pages


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def _build_splitter(chunk_size: int, chunk_overlap: int) -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ", ""],
        length_function=len,
    )


def _split_markdown(
    text: str,
    splitter: RecursiveCharacterTextSplitter,
) -> list[tuple[str | None, str]]:
    """Divide Markdown por cabeçalhos e depois em chunks.

    Retorna pares (seção, texto). O título da seção é incluído no texto do
    chunk para melhorar a recuperação de trechos pequenos.
    """
    header_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[("#", "h1"), ("##", "h2"), ("###", "h3")],
        strip_headers=True,
    )
    try:
        sections = header_splitter.split_text(text)
    except Exception:
        sections = []

    pieces: list[tuple[str | None, str]] = []
    if not sections:
        for chunk in splitter.split_text(text):
            pieces.append((None, chunk))
        return pieces

    for section in sections:
        headers = [
            section.metadata[key]
            for key in ("h1", "h2", "h3")
            if section.metadata.get(key)
        ]
        section_name = " > ".join(headers) if headers else None
        for chunk in splitter.split_text(section.page_content):
            prefix = f"[{section_name}]\n" if section_name else ""
            pieces.append((section_name, prefix + chunk))
    return pieces


def load_documents(
    docs_dir: Path,
    chunk_size: int = 900,
    chunk_overlap: int = 150,
) -> tuple[list[DocumentChunk], list[LoadedFile]]:
    """Lê todos os documentos suportados e devolve os chunks."""
    splitter = _build_splitter(chunk_size, chunk_overlap)
    all_chunks: list[DocumentChunk] = []
    loaded_files: list[LoadedFile] = []

    for path in _iter_files(docs_dir):
        relative = path.relative_to(docs_dir).as_posix()
        title = path.name
        doc_type = "pdf" if path.suffix.lower() == ".pdf" else (
            "markdown" if path.suffix.lower() in MARKDOWN_SUFFIXES else "text"
        )

        if doc_type == "pdf":
            parts: list[tuple[int | None, str, str | None]] = [
                (page, text, None) for page, text in _read_pdf(path)
            ]
        else:
            text = _read_text(path)
            if doc_type == "markdown":
                parts = [
                    (None, chunk, section)
                    for section, chunk in _split_markdown(text, splitter)
                ]
            else:
                parts = [(None, chunk, None) for chunk in splitter.split_text(text)]

        loaded = LoadedFile(path=path, relative=relative)
        for page, text_part, section in parts:
            if not text_part.strip():
                continue
            loaded.chunks.append(
                DocumentChunk(
                    text=text_part.strip(),
                    source=relative,
                    title=title,
                    page=page,
                    section=section,
                    chunk_index=len(loaded.chunks),
                    doc_type=doc_type,
                )
            )

        all_chunks.extend(loaded.chunks)
        loaded_files.append(loaded)

    return all_chunks, loaded_files
