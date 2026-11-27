#!/usr/bin/env python3
"""Indexa os documentos de `docs/` no ChromaDB.

Exemplos:
    python ingest.py
    python ingest.py --reset
    python ingest.py --docs-dir ./meus_docs --prune
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from rag.config import settings
from rag.loader import load_documents
from rag.llm import OllamaEmbedder
from rag.store import DocumentStore


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Indexa PDF/Markdown/texto no ChromaDB usando embeddings do Ollama."
    )
    parser.add_argument("--docs-dir", type=Path, help="pasta com os documentos")
    parser.add_argument(
        "--reset", action="store_true", help="apaga a coleção antes de indexar"
    )
    parser.add_argument(
        "--prune",
        action="store_true",
        help="remove do índice arquivos que não existem mais em docs/",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="não reindexa arquivos cuja quantidade de chunks já confere",
    )
    parser.add_argument("--chunk-size", type=int, help="tamanho do chunk em caracteres")
    parser.add_argument("--chunk-overlap", type=int, help="sobreposição entre chunks")
    parser.add_argument("--batch-size", type=int, help="tamanho do lote de embeddings")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="só mostra o que seria indexado, sem gravar",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    overrides: dict = {}
    if args.chunk_size:
        overrides["chunk_size"] = args.chunk_size
    if args.chunk_overlap is not None:
        overrides["chunk_overlap"] = args.chunk_overlap
    if args.batch_size:
        overrides["embed_batch_size"] = args.batch_size
    cfg = settings.model_copy(update=overrides) if overrides else settings

    docs_dir = (args.docs_dir or cfg.docs_dir).expanduser().resolve()
    if not docs_dir.is_dir():
        print(f"Pasta de documentos não encontrada: {docs_dir}", file=sys.stderr)
        return 1

    print(f"Lendo documentos de: {docs_dir}")
    started = time.perf_counter()
    chunks, files = load_documents(
        docs_dir, chunk_size=cfg.chunk_size, chunk_overlap=cfg.chunk_overlap
    )

    if not chunks:
        print(
            "Nenhum documento suportado encontrado (.md, .markdown, .txt, .pdf).",
            file=sys.stderr,
        )
        return 1

    for item in files:
        if item.chunks:
            print(f"  {item.relative}: {len(item.chunks)} chunk(s)")

    print(
        f"\nTotal: {len(chunks)} chunks de {sum(1 for f in files if f.chunks)} arquivo(s) "
        f"em {time.perf_counter() - started:.2f}s"
    )

    if args.dry_run:
        print("Dry-run: nada foi gravado.")
        return 0

    store = DocumentStore(cfg)
    if args.reset:
        store.reset()
        print("Coleção apagada (--reset).")

    if args.skip_existing and not args.reset:
        existing = {item["source"]: item["chunks"] for item in store.sources()}
        expected: dict[str, int] = {}
        for chunk in chunks:
            expected[chunk.source] = expected.get(chunk.source, 0) + 1
        before = len(chunks)
        chunks = [
            chunk
            for chunk in chunks
            if existing.get(chunk.source, 0) != expected[chunk.source]
        ]
        skipped = before - len(chunks)
        if skipped:
            print(f"Pulando {skipped} chunk(s) de arquivos já indexados.")
        if not chunks:
            print("Nada a indexar.")
            return 0

    print(f"Gerando embeddings com '{cfg.embed_model}' e gravando no ChromaDB...")
    index_started = time.perf_counter()
    try:
        indexed = store.add(chunks, OllamaEmbedder(cfg))
    except Exception as exc:
        print(f"\nFalha na indexação: {exc}", file=sys.stderr)
        return 1

    if args.prune:
        keep = [item.relative for item in files if item.chunks]
        removed = store.prune(keep)
        if removed:
            print("Removidos do índice: " + ", ".join(removed))

    print(
        f"Indexados {indexed} chunks em {time.perf_counter() - index_started:.2f}s. "
        f"A coleção agora tem {store.count()} chunks."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
