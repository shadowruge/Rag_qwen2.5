"""Autenticação/autorização MÍNIMA (API key) + papéis (RBAC esqueleto).

NÃO é um sistema de identidade de produção. Objetivo: sair do estado
"sem auth". Para empresa, coloque atrás de SSO/OIDC + gateway (ou
reverse proxy com TLS/auth) e trate isto como defesa em profundidade.

Config (variáveis de ambiente):
  RAG_API_KEY         chave de leitura (role 'reader'). Se nenhuma chave
                      estiver definida, a auth fica DESLIGADA (uso local).
  RAG_ADMIN_API_KEY   chave de administração (role 'admin'); implica leitura.
Roles: 'admin' > 'reader'.
"""

from __future__ import annotations

import hmac
import os

ROLE_READER = "reader"
ROLE_ADMIN = "admin"

READER_KEY_ENV = "RAG_API_KEY"
ADMIN_KEY_ENV = "RAG_ADMIN_API_KEY"


def _norm(value: str | None) -> str:
    return (value or "").strip()


def reader_key() -> str:
    return _norm(os.environ.get(READER_KEY_ENV))


def admin_key() -> str:
    return _norm(os.environ.get(ADMIN_KEY_ENV))


def auth_enabled() -> bool:
    """Auth ligada se qualquer chave estiver configurada."""
    return bool(reader_key() or admin_key())


def _safe_eq(a: str, b: str) -> bool:
    return hmac.compare_digest(a.encode("utf-8"), b.encode("utf-8"))


def role_for_key(provided: str | None) -> str | None:
    """Retorna 'admin' | 'reader' | None (chave inválida)."""
    key = _norm(provided)
    if not key:
        return None
    adm = admin_key()
    if adm and _safe_eq(key, adm):
        return ROLE_ADMIN
    rdr = reader_key()
    if rdr and _safe_eq(key, rdr):
        return ROLE_READER
    return None


def is_allowed(provided: str | None, *, admin: bool = False) -> bool:
    """Decisão de acesso. Se auth desligada, libera. admin exige role admin."""
    if not auth_enabled():
        return True
    role = role_for_key(provided)
    if role is None:
        return False
    if admin:
        return role == ROLE_ADMIN
    return role in {ROLE_READER, ROLE_ADMIN}


def extract_key(headers) -> str:
    """Extrai chave de `X-API-Key` ou `Authorization: Bearer <key>`."""
    try:
        x_api_key = headers.get("x-api-key") or headers.get("X-API-Key")
    except Exception:  # noqa: BLE001
        x_api_key = None
    if x_api_key and x_api_key.strip():
        return x_api_key.strip()
    try:
        auth = headers.get("authorization") or headers.get("Authorization") or ""
    except Exception:  # noqa: BLE001
        auth = ""
    auth = auth.strip()
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return auth
