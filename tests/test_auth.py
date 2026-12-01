"""Testes da auth mínima + RBAC (rag.auth)."""

from __future__ import annotations

from rag import auth


def test_auth_disabled_when_no_keys(monkeypatch):
    monkeypatch.delenv(auth.READER_KEY_ENV, raising=False)
    monkeypatch.delenv(auth.ADMIN_KEY_ENV, raising=False)
    assert auth.auth_enabled() is False
    assert auth.is_allowed(None) is True
    assert auth.is_allowed("", admin=True) is True  # auth off => tudo liberado


def test_reader_key_readonly(monkeypatch):
    monkeypatch.setenv(auth.READER_KEY_ENV, "r")
    monkeypatch.delenv(auth.ADMIN_KEY_ENV, raising=False)
    assert auth.auth_enabled() is True
    assert auth.role_for_key("r") == auth.ROLE_READER
    assert auth.is_allowed("r") is True
    assert auth.is_allowed("r", admin=True) is False  # reader não faz admin
    assert auth.is_allowed("nope") is False
    assert auth.is_allowed(None) is False


def test_admin_key_implies_reader(monkeypatch):
    monkeypatch.setenv(auth.READER_KEY_ENV, "r")
    monkeypatch.setenv(auth.ADMIN_KEY_ENV, "a")
    assert auth.role_for_key("a") == auth.ROLE_ADMIN
    assert auth.is_allowed("a") is True
    assert auth.is_allowed("a", admin=True) is True
    assert auth.role_for_key("r") == auth.ROLE_READER


def test_admin_only_env(monkeypatch):
    monkeypatch.delenv(auth.READER_KEY_ENV, raising=False)
    monkeypatch.setenv(auth.ADMIN_KEY_ENV, "a")
    assert auth.auth_enabled() is True
    assert auth.is_allowed("a") is True
    assert auth.is_allowed("a", admin=True) is True


def test_extract_key_variants():
    assert auth.extract_key({"x-api-key": "k"}) == "k"
    assert auth.extract_key({"X-API-Key": "k"}) == "k"
    assert auth.extract_key({"authorization": "Bearer tok"}) == "tok"
    assert auth.extract_key({"Authorization": "Bearer tok"}) == "tok"
    assert auth.extract_key({"authorization": "tok"}) == "tok"
    assert auth.extract_key({}) == ""


def test_keys_are_trimmed(monkeypatch):
    monkeypatch.setenv(auth.READER_KEY_ENV, "  r  ")
    assert auth.reader_key() == "r"
    assert auth.role_for_key(" r ") == auth.ROLE_READER


def test_constant_time_compare_does_not_crash(monkeypatch):
    monkeypatch.setenv(auth.READER_KEY_ENV, "r")
    assert auth.role_for_key("") is None
    assert auth.role_for_key(None) is None
