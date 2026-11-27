#!/usr/bin/env python3
"""Ingestão por e-mail: recebe informações via IMAP e indexa no ChromaDB.

Requer configuração de e-mail (IMAP) no `.env`. Veja DOCUMENTACAO.md,
seção "Configuração de e-mail". Nenhuma senha vai para o repositório;
leia de EMAIL_PASSWORD (app password).

Exemplo:
    .venv/bin/python ingest_emails.py --quantidade 20 --pasta INBOX
    .venv/bin/python ask.py "O que chegou por e-mail sobre férias?"
"""

from __future__ import annotations

import argparse
import sys

from rag.config import settings
from rag.extra_tools import (
    _decode_header_value,
    _email_config,
    _fetch_messages,
    _imap_connect,
    _message_text,
)
from rag.llm import OllamaEmbedder
from rag.loader import DocumentChunk
from rag.store import DocumentStore


def fetch_email_chunks(quantidade: int, pasta: str, consulta: str = "") -> list[DocumentChunk]:
    cfg = _email_config()
    if not (cfg["imap_host"] and cfg["user"] and cfg["password"]):
        raise SystemExit(
            "E-mail não configurado. Defina EMAIL_IMAP_HOST, EMAIL_USER, "
            "EMAIL_PASSWORD, EMAIL_MAILBOX. Veja DOCUMENTACAO.md."
        )
    mailbox = pasta or cfg["mailbox"]
    conn = _imap_connect(cfg)
    try:
        conn.select(mailbox)
        criterio = f'(TEXT "{consulta.strip()}")' if consulta.strip() else "ALL"
        typ, data = conn.search(None, criterio)
        if typ != "OK":
            raise SystemExit(f"Falha na busca IMAP: {data}")
        uids = data[0].split()
    finally:
        try:
            conn.close()
        except Exception:  # noqa: BLE001
            pass
        conn.logout()

    if not uids:
        return []
    selecionados = uids[-max(1, quantidade):][::-1]
    messages = _fetch_messages(cfg, selecionados, mailbox)

    chunks: list[DocumentChunk] = []
    for uid, msg in messages:
        assunto = _decode_header_value(msg.get("Subject")) or "(sem assunto)"
        remetente = _decode_header_value(msg.get("From"))
        data_msg = _decode_header_value(msg.get("Date"))
        corpo = _message_text(msg)
        texto = (
            f"[E-mail] Assunto: {assunto}\nDe: {remetente}\nData: {data_msg}\n\n{corpo}"
        ).strip()
        if not texto:
            continue
        source = f"email/{uid}.txt"
        chunks.append(
            DocumentChunk(
                text=texto,
                source=source,
                title=assunto,
                section=remetente or None,
                chunk_index=0,
                doc_type="email",
            )
        )
    return chunks


def main() -> int:
    parser = argparse.ArgumentParser(description="Indexa e-mails no ChromaDB.")
    parser.add_argument("--quantidade", type=int, default=20, help="quantos e-mails recentes")
    parser.add_argument("--pasta", default="INBOX", help="pasta IMAP (ex.: INBOX, [Gmail]/Importante)")
    parser.add_argument("--consulta", default="", help="critério TEXT do IMAP")
    args = parser.parse_args()

    chunks = fetch_email_chunks(args.quantidade, args.pasta, args.consulta)
    if not chunks:
        print("Nenhum e-mail para indexar.")
        return 0

    store = DocumentStore(settings)
    embedder = OllamaEmbedder(settings)
    added = store.add(chunks, embedder)
    print(f"Indexados {added} e-mail(s). A coleção agora tem {store.count()} chunks.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
