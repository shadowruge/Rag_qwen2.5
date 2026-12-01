"""Configuração dos testes. Não exige Ollama: só lógica pura + filesystem."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


@pytest.fixture
def tmp_sheets(tmp_path, monkeypatch):
    """Redireciona SHEETS_DIR para um diretório temporário isolado."""
    from rag import extra_tools

    root = tmp_path / "planilhas"
    root.mkdir()
    monkeypatch.setattr(extra_tools, "sheets_dir", lambda: root.resolve())
    return root
