"""Audit log (JSON Lines) para ações do agente/API.

Cada evento vira uma linha JSON. Nada sensível deve ser logado aqui
(sem senhas/tokens; perguntas podem conter PII — trate o arquivo como
dado sensível em produção). Caminho via `AUDIT_LOG`.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def audit_path() -> Path:
    raw = os.environ.get("AUDIT_LOG", "").strip()
    return Path(raw).resolve() if raw else (PROJECT_ROOT / "audit.log")


def log_event(event: dict[str, Any]) -> None:
    """Acrescenta um evento JSON-lines. Nunca lança (audit não quebra a app)."""
    try:
        record = {"ts": round(time.time(), 3), **event}
        path = audit_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception:  # noqa: BLE001 - auditoria não pode derrubar o fluxo
        pass
