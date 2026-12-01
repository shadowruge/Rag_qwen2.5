"""Testes da calculadora segura (rag.tools)."""

from __future__ import annotations

import pytest

from rag.tools import safe_calculate


def test_precedence():
    assert safe_calculate("1 + 2 * 3") == 7.0


def test_parentheses():
    assert safe_calculate("(1 + 2) * 3") == 9.0


def test_power_and_unary():
    assert safe_calculate("2 ** 10") == 1024.0
    assert safe_calculate("-5 + 3") == -2.0
    assert safe_calculate("10 % 3") == 1.0
    assert safe_calculate("7 // 2") == 3.0


def test_division():
    assert safe_calculate("10 / 4") == 2.5


def test_comma_decimal_pt_br():
    assert safe_calculate("1,5 + 1,5") == 3.0


def test_whitespace():
    assert safe_calculate("   2   +   2   ") == 4.0


def test_rejects_names_and_calls():
    with pytest.raises(ValueError):
        safe_calculate("__import__('os')")
    with pytest.raises(ValueError):
        safe_calculate("os.system('x')")
    with pytest.raises(ValueError):
        safe_calculate("abs(1)")
    with pytest.raises(ValueError):
        safe_calculate("foo")


def test_rejects_attribute_and_subscript():
    with pytest.raises(ValueError):
        safe_calculate("(1).__class__")
    with pytest.raises(ValueError):
        safe_calculate("[1,2][0]")


def test_rejects_huge_exponent():
    with pytest.raises(ValueError):
        safe_calculate("9 ** 9 ** 9")
    with pytest.raises(ValueError):
        safe_calculate("999999999 ** 2")


def test_rejects_invalid_syntax():
    with pytest.raises(Exception):
        safe_calculate("1 +")


def test_empty_raises():
    with pytest.raises(Exception):
        safe_calculate("")
