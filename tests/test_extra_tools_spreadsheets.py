"""Testes de planilhas (CSV/XLSX) em rag.extra_tools — sandbox SHEETS_DIR."""

from __future__ import annotations

import csv

import pytest

from rag import extra_tools


def test_criar_csv_com_cabecalho_e_linhas(tmp_sheets):
    msg = extra_tools.criar_planilha_impl(
        "lista.csv", cabecalho=["nome", "equipe"], linhas=[["Ana", "TI"], ["Bruno", "RH"]]
    )
    assert "Planilha criada" in msg
    assert "linhas=3" in msg  # 1 cabeçalho + 2 linhas
    rows = list(csv.reader((tmp_sheets / "lista.csv").open(encoding="utf-8")))
    assert rows == [["nome", "equipe"], ["Ana", "TI"], ["Bruno", "RH"]]


def test_criar_csv_sem_cabecalho(tmp_sheets):
    extra_tools.criar_planilha_impl("x.csv", linhas=[["1", "2"], ["3", "4"]])
    rows = list(csv.reader((tmp_sheets / "x.csv").open(encoding="utf-8")))
    assert rows == [["1", "2"], ["3", "4"]]


def test_criar_tsv(tmp_sheets):
    extra_tools.criar_planilha_impl("x.tsv", cabecalho=["a", "b"], linhas=[["1", "2"]])
    text = (tmp_sheets / "x.tsv").read_text(encoding="utf-8")
    assert "a\tb" in text and "1\t2" in text


def test_criar_xlsx(tmp_sheets):
    openpyxl = pytest.importorskip("openpyxl")
    msg = extra_tools.criar_planilha_impl(
        "relatorio.xlsx", cabecalho=["produto", "qtd"], linhas=[["Jira", "50"]], planilha="MeuTeste"
    )
    assert "Planilha criada" in msg
    wb = openpyxl.load_workbook(tmp_sheets / "relatorio.xlsx")
    assert wb.sheetnames == ["MeuTeste"]
    assert list(wb.active.iter_rows(values_only=True)) == [("produto", "qtd"), ("Jira", "50")]


def test_sobrescrever_false_recusa_existente(tmp_sheets):
    extra_tools.criar_planilha_impl("x.csv", cabecalho=["a"])
    msg = extra_tools.criar_planilha_impl("x.csv", cabecalho=["a"], sobrescrever=False)
    assert "já existe" in msg and "sobrescrever=false" in msg


def test_sobrescrever_true_padrao(tmp_sheets):
    extra_tools.criar_planilha_impl("x.csv", cabecalho=["a"], linhas=[["1"]])
    extra_tools.criar_planilha_impl("x.csv", cabecalho=["a"], linhas=[["2"]])
    rows = list(csv.reader((tmp_sheets / "x.csv").open(encoding="utf-8")))
    assert rows == [["a"], ["2"]]


def test_extensao_invalida(tmp_sheets):
    msg = extra_tools.criar_planilha_impl("x.txt", cabecalho=["a"])
    assert "Use extensão" in msg
    assert not (tmp_sheets / "x.txt").exists()


def test_sandbox_recusa_escape(tmp_sheets):
    msg = extra_tools.criar_planilha_impl("../fora.csv", cabecalho=["a"])
    assert "recusado" in msg
    assert not (tmp_sheets.parent / "fora.csv").exists()


def test_sandbox_recusa_absoluto_fora(tmp_sheets, tmp_path):
    alvo = tmp_path / "abs.csv"
    msg = extra_tools.criar_planilha_impl(str(alvo), cabecalho=["a"])
    assert "recusado" in msg
    assert not alvo.exists()


def test_subpasta_dentro_do_sandbox(tmp_sheets):
    msg = extra_tools.criar_planilha_impl("sub/dir/x.csv", cabecalho=["a"], linhas=[["1"]])
    assert "Planilha criada" in msg
    assert (tmp_sheets / "sub" / "dir" / "x.csv").exists()


def test_valores_convertidos_para_str(tmp_sheets):
    extra_tools.criar_planilha_impl("n.csv", cabecalho=["a", "b"], linhas=[[1, 2], [3.5, None]])
    rows = list(csv.reader((tmp_sheets / "n.csv").open(encoding="utf-8")))
    assert rows[1] == ["1", "2"]
    assert rows[2] == ["3.5", "None"]


def test_adicionar_linha_csv(tmp_sheets):
    extra_tools.criar_planilha_impl("x.csv", cabecalho=["a", "b"], linhas=[["1", "2"]])
    msg = extra_tools.adicionar_linha_impl("x.csv", ["3", "4"])
    assert "Linha adicionada" in msg
    rows = list(csv.reader((tmp_sheets / "x.csv").open(encoding="utf-8")))
    assert rows == [["a", "b"], ["1", "2"], ["3", "4"]]


def test_adicionar_linha_planilha_inexistente(tmp_sheets):
    msg = extra_tools.adicionar_linha_impl("nao_existe.csv", ["1"])
    assert "não encontrada" in msg
