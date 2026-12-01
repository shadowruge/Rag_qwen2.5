"""Testes do audit log JSON-lines (rag.audit)."""

from __future__ import annotations

import json

from rag import audit


def test_log_event_appends_jsonlines(tmp_path, monkeypatch):
    p = tmp_path / "audit.log"
    monkeypatch.setenv("AUDIT_LOG", str(p))
    audit.log_event({"route": "/ask", "question": "oi"})
    audit.log_event({"route": "/agent", "thread_id": "t"})
    lines = p.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    first = json.loads(lines[0])
    assert first["route"] == "/ask" and first["question"] == "oi"
    assert isinstance(first["ts"], (int, float))
    assert json.loads(lines[1])["route"] == "/agent"


def test_log_event_never_raises(tmp_path, monkeypatch):
    # caminho impossível (parent é um arquivo) não pode derrubar a app
    blocker = tmp_path / "afile"
    blocker.write_text("x", encoding="utf-8")
    monkeypatch.setenv("AUDIT_LOG", str(blocker / "child.log"))
    audit.log_event({"x": 1})  # não lança


def test_audit_path_default_and_env(tmp_path, monkeypatch):
    monkeypatch.delenv("AUDIT_LOG", raising=False)
    assert audit.audit_path().name == "audit.log"
    monkeypatch.setenv("AUDIT_LOG", str(tmp_path / "a.jsonl"))
    assert audit.audit_path() == (tmp_path / "a.jsonl").resolve()
