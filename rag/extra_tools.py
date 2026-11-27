"""Ferramentas extra reutilizáveis: e-mail, planilhas e arquivos de texto.

Todas leem configuração de variáveis de ambiente (nunca hardcode senhas).
As funções `*_impl` são puras (testáveis) e são reaproveitadas como
ferramentas LangChain (ReAct) e como ferramentas MCP.
"""

from __future__ import annotations

import csv
import imaplib
import os
import smtplib
from email import message_from_bytes
from email.header import decode_header, make_header
from email.message import EmailMessage
from email.utils import formataddr
from pathlib import Path
from typing import Sequence

from langchain_core.tools import BaseTool, tool

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# ======================================================================
# Configuração
# ======================================================================

_DOTENV_CACHE: dict | None = None


def _dotenv() -> dict:
    """Lê `.env` na raiz (simples KEY=VALUE; # comentários; aspas). Não sobrepõe os.environ."""
    global _DOTENV_CACHE
    if _DOTENV_CACHE is not None:
        return _DOTENV_CACHE
    data: dict = {}
    envfile = PROJECT_ROOT / ".env"
    try:
        for line in envfile.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, val = line.partition("=")
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key:
                data[key] = val
    except (OSError, ValueError):
        pass
    _DOTENV_CACHE = data
    return data


def _env(name: str, default: str = "") -> str:
    # 1) ambiente real tem prioridade; 2) arquivo .env; 3) default.
    raw = os.environ.get(name)
    if raw is not None and raw.strip():
        return raw.strip()
    raw = _dotenv().get(name)
    if raw is not None and raw.strip():
        return raw.strip()
    return default.strip() if isinstance(default, str) else default


def _env_bool(name: str, default: bool) -> bool:
    raw = _env(name, str(default)).lower()
    return raw in {"1", "true", "yes", "y", "on", "sim"}


def sheets_dir() -> Path:
    return Path(_env("SHEETS_DIR", str(PROJECT_ROOT / "data" / "planilhas"))).resolve()


def text_root() -> Path:
    return Path(_env("TEXT_ROOT", str(PROJECT_ROOT / "data" / "texto"))).resolve()


# ======================================================================
# E-mail (receber via IMAP + enviar via SMTP)
# ======================================================================

def _email_config() -> dict:
    return {
        "imap_host": _env("EMAIL_IMAP_HOST"),
        "imap_port": int(_env("EMAIL_IMAP_PORT", "993") or 993),
        "imap_ssl": _env_bool("EMAIL_IMAP_SSL", True),
        "smtp_host": _env("EMAIL_SMTP_HOST"),
        "smtp_port": int(_env("EMAIL_SMTP_PORT", "587") or 587),
        "smtp_starttls": _env_bool("EMAIL_SMTP_STARTTLS", True),
        "smtp_ssl": _env_bool("EMAIL_SMTP_SSL", False),
        "user": _env("EMAIL_USER"),
        "password": _env("EMAIL_PASSWORD"),
        "address": _env("EMAIL_ADDRESS") or _env("EMAIL_USER"),
        "from_name": _env("EMAIL_FROM_NAME", "Assistente RAG"),
        "mailbox": _env("EMAIL_MAILBOX", "INBOX"),
    }


def _decode_header_value(value: str | None) -> str:
    if not value:
        return ""
    try:
        return str(make_header(decode_header(value)))
    except Exception:  # noqa: BLE001
        return value


def _message_text(msg) -> str:
    """Extrai o corpo em texto puro (prefere text/plain)."""
    if msg.is_multipart():
        parts: list[str] = []
        for part in msg.walk():
            ctype = part.get_content_type()
            disp = str(part.get("Content-Disposition", ""))
            if "attachment" in disp.lower():
                continue
            if ctype == "text/plain":
                payload = part.get_payload(decode=True) or b""
                parts.append(payload.decode(part.get_content_charset() or "utf-8", "replace"))
        if parts:
            return "\n".join(parts).strip()
        # fallback: text/html
        for part in msg.walk():
            if part.get_content_type() == "text/html":
                payload = part.get_payload(decode=True) or b""
                return payload.decode(part.get_content_charset() or "utf-8", "replace").strip()
        return ""
    payload = msg.get_payload(decode=True) or b""
    return payload.decode(msg.get_content_charset() or "utf-8", "replace").strip()


def _imap_connect(cfg: dict):
    if cfg["imap_ssl"]:
        conn = imaplib.IMAP4_SSL(cfg["imap_host"], cfg["imap_port"])
    else:
        conn = imaplib.IMAP4(cfg["imap_host"], cfg["imap_port"])
    conn.login(cfg["user"], cfg["password"])
    conn.select(cfg["mailbox"])
    return conn


def _fetch_messages(cfg: dict, uids: Sequence[bytes], mailbox: str | None = None):
    conn = _imap_connect(cfg)
    try:
        if mailbox:
            conn.select(mailbox)
        out = []
        for uid in uids:
            typ, data = conn.fetch(uid, "(RFC822)")
            if typ != "OK" or not data or not data[0]:
                continue
            raw = data[0][1] if isinstance(data[0], tuple) else b""
            msg = message_from_bytes(raw)
            out.append((uid.decode() if isinstance(uid, bytes) else str(uid), msg))
        return out
    finally:
        try:
            conn.close()
        except Exception:  # noqa: BLE001
            pass
        conn.logout()


def buscar_emails_impl(consulta: str = "", quantidade: int = 5, pasta: str | None = None) -> str:
    """Recebe informações via e-mail: busca na caixa (IMAP) e devolve remetente/assunto/corpo."""
    cfg = _email_config()
    if not (cfg["imap_host"] and cfg["user"] and cfg["password"]):
        return (
            "E-mail não configurado. Defina EMAIL_IMAP_HOST, EMAIL_USER, "
            "EMAIL_PASSWORD (app password), EMAIL_MAILBOX. Veja DOCUMENTACAO.md."
        )
    quantidade = max(1, min(int(quantidade), 20))
    mailbox = pasta or cfg["mailbox"]
    try:
        conn = _imap_connect(cfg)
        try:
            conn.select(mailbox)
            criterio = f'(TEXT "{consulta.strip()}")' if consulta.strip() else "ALL"
            typ, data = conn.search(None, criterio)
            if typ != "OK":
                return f"Falha na busca IMAP: {data}"
            uids = data[0].split()
        finally:
            try:
                conn.close()
            except Exception:  # noqa: BLE001
                pass
            conn.logout()
    except Exception as exc:  # noqa: BLE001
        return f"Erro IMAP ao conectar/listar: {exc}"

    if not uids:
        return "Nenhum e-mail encontrado."
    selecionados = uids[-quantidade:][::-1]
    try:
        messages = _fetch_messages(cfg, selecionados, mailbox)
    except Exception as exc:  # noqa: BLE001
        return f"Erro ao baixar e-mails: {exc}"

    lines: list[str] = []
    for uid, msg in messages:
        assunto = _decode_header_value(msg.get("Subject"))
        remetente = _decode_header_value(msg.get("From"))
        data_msg = _decode_header_value(msg.get("Date"))
        corpo = _message_text(msg)
        corpo_curto = corpo[:800] + ("..." if len(corpo) > 800 else "")
        lines.append(
            f"--- id={uid}\nDe: {remetente}\nAssunto: {assunto}\nData: {data_msg}\n{corpo_curto}\n"
        )
    return "\n".join(lines) if lines else "Nenhum e-mail encontrado."


def ler_email_impl(id_email: str, pasta: str | None = None) -> str:
    """Lê um e-mail específico pelo id (uid IMAP)."""
    cfg = _email_config()
    if not (cfg["imap_host"] and cfg["user"] and cfg["password"]):
        return "E-mail não configurado (EMAIL_IMAP_HOST/EMAIL_USER/EMAIL_PASSWORD)."
    uid = id_email.strip().encode() or b"1"
    try:
        messages = _fetch_messages(cfg, [uid], pasta or cfg["mailbox"])
    except Exception as exc:  # noqa: BLE001
        return f"Erro ao ler e-mail {id_email}: {exc}"
    if not messages:
        return f"E-mail id={id_email} não encontrado."
    _, msg = messages[0]
    return (
        f"De: {_decode_header_value(msg.get('From'))}\n"
        f"Para: {_decode_header_value(msg.get('To'))}\n"
        f"Assunto: {_decode_header_value(msg.get('Subject'))}\n"
        f"Data: {_decode_header_value(msg.get('Date'))}\n\n{_message_text(msg)}"
    )


def enviar_email_impl(para: str, assunto: str, corpo: str, cc: str = "", html: bool = False) -> str:
    """Envia um e-mail via SMTP. Requer configuração EMAIL_SMTP_*."""
    cfg = _email_config()
    if not (cfg["smtp_host"] and cfg["user"] and cfg["password"]):
        return (
            "Envio de e-mail não configurado. Defina EMAIL_SMTP_HOST, "
            "EMAIL_SMTP_PORT, EMAIL_USER, EMAIL_PASSWORD, EMAIL_ADDRESS."
        )
    msg = EmailMessage()
    msg["From"] = formataddr((cfg["from_name"], cfg["address"]))
    msg["To"] = para
    if cc:
        msg["Cc"] = cc
    msg["Subject"] = assunto
    if html:
        msg.set_content(corpo, subtype="html")
    else:
        msg.set_content(corpo)
    try:
        if cfg["smtp_ssl"]:
            smtp = smtplib.SMTP_SSL(cfg["smtp_host"], cfg["smtp_port"])
        else:
            smtp = smtplib.SMTP(cfg["smtp_host"], cfg["smtp_port"])
        with smtp:
            if cfg["smtp_starttls"] and not cfg["smtp_ssl"]:
                smtp.starttls()
            smtp.login(cfg["user"], cfg["password"])
            smtp.send_message(msg)
    except Exception as exc:  # noqa: BLE001
        return f"Erro ao enviar e-mail: {exc}"
    return f"E-mail enviado para {para}."


# ======================================================================
# Planilhas (CSV + XLSX)
# ======================================================================

def _resolve_sheet(arquivo: str) -> Path | None:
    root = sheets_dir()
    candidato = (root / arquivo).resolve()
    try:
        candidato.relative_to(root)
    except ValueError:
        return None
    if candidato.exists():
        return candidato
    # tenta pelo nome em qualquer subpasta
    nome = Path(arquivo).name.lower()
    for p in root.rglob("*"):
        if p.is_file() and p.name.lower() == nome:
            return p
    return None


def _resolve_new(arquivo: str) -> Path | None:
    """Caminho sandboxado em SHEETS_DIR para CRIAR um arquivo (não precisa existir)."""
    root = sheets_dir()
    root.mkdir(parents=True, exist_ok=True)
    candidato = (root / arquivo).resolve()
    try:
        candidato.relative_to(root)
    except ValueError:
        return None
    candidato.parent.mkdir(parents=True, exist_ok=True)
    return candidato


def listar_planilhas_impl() -> str:
    root = sheets_dir()
    if not root.exists():
        return f"Pasta de planilhas não existe: {root}. Crie e defina SHEETS_DIR."
    files = sorted(
        p for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in {".csv", ".xlsx", ".xlsm", ".tsv"}
    )
    if not files:
        return f"Nenhuma planilha em {root}."
    return "\n".join(f"- {p.relative_to(root)}" for p in files)


def _read_csv(path: Path) -> tuple[list[str], list[list[str]]]:
    with path.open(encoding="utf-8-sig", newline="") as fh:
        sample = fh.read(2048)
        fh.seek(0)
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
        except csv.Error:
            dialect = csv.excel
        if path.suffix.lower() == ".tsv":
            dialect.delimiter = "\t"
        rows = [list(r) for r in csv.reader(fh, dialect)]
    if not rows:
        return [], []
    header, data = rows[0], rows[1:]
    return header, data


def listar_abas_impl(arquivo: str) -> str:
    path = _resolve_sheet(arquivo)
    if path is None:
        return f"Planilha '{arquivo}' não encontrada em {sheets_dir()}."
    if path.suffix.lower() == ".csv" or path.suffix.lower() == ".tsv":
        return "CSV não tem abas; use ler_planilha."
    try:
        import openpyxl

        wb = openpyxl.load_workbook(path, read_only=True)
        return "\n".join(f"- {name}" for name in wb.sheetnames)
    except Exception as exc:  # noqa: BLE001
        return f"Erro ao abrir '{arquivo}': {exc}"


def ler_planilha_impl(arquivo: str, planilha: str | None = None, inicio: int = 1, limite: int = 50) -> str:
    """Lê linhas de uma planilha (CSV ou XLSX). 'inicio' começa em 1 (após o cabeçalho)."""
    path = _resolve_sheet(arquivo)
    if path is None:
        return f"Planilha '{arquivo}' não encontrada em {sheets_dir()}."
    inicio = max(1, int(inicio))
    limite = max(1, min(int(limite), 500))
    suf = path.suffix.lower()
    try:
        if suf in {".csv", ".tsv"}:
            header, data = _read_csv(path)
            aba = "CSV"
        else:
            import openpyxl

            wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
            ws = wb[planilha] if planilha else wb.active
            rows = [["" if c is None else str(c) for c in r] for r in ws.iter_rows(values_only=True)]
            if not rows:
                return "Planilha vazia."
            header, data = rows[0], rows[1:]
            aba = ws.title
    except Exception as exc:  # noqa: BLE001
        return f"Erro ao ler '{arquivo}': {exc}"

    total = len(data)
    janela = data[inicio - 1 : inicio - 1 + limite]
    cab = " | ".join(header)
    out = [f"Aba: {aba} | linhas: {total} | colunas: {len(header)}", f"Cabeçalho: {cab}"]
    for i, row in enumerate(janela, start=inicio):
        out.append(f"{i}: " + " | ".join(str(c) for c in row))
    if inicio - 1 + limite < total:
        out.append(f"... ({total - (inicio - 1 + limite)} linhas restantes)")
    return "\n".join(out)


def buscar_planilha_impl(arquivo: str, consulta: str, planilha: str | None = None, limite: int = 20) -> str:
    """Filtra linhas que contêm o texto em alguma célula."""
    path = _resolve_sheet(arquivo)
    if path is None:
        return f"Planilha '{arquivo}' não encontrada em {sheets_dir()}."
    suf = path.suffix.lower()
    try:
        if suf in {".csv", ".tsv"}:
            header, data = _read_csv(path)
        else:
            import openpyxl

            wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
            ws = wb[planilha] if planilha else wb.active
            rows = [["" if c is None else str(c) for c in r] for r in ws.iter_rows(values_only=True)]
            if not rows:
                return "Planilha vazia."
            header, data = rows[0], rows[1:]
    except Exception as exc:  # noqa: BLE001
        return f"Erro ao ler '{arquivo}': {exc}"

    alvo = consulta.strip().lower()
    matches = [(i + 1, r) for i, r in enumerate(data) if any(alvo in str(c).lower() for c in r)]
    if not matches:
        return f"Nenhuma linha com '{consulta}'."
    out = ["Cabeçalho: " + " | ".join(header)]
    for i, r in matches[: max(1, int(limite))]:
        out.append(f"{i}: " + " | ".join(str(c) for c in r))
    return "\n".join(out)


def adicionar_linha_impl(arquivo: str, valores: list[str], planilha: str | None = None) -> str:
    """Adiciona uma linha ao final. CSV: append; XLSX: append na aba."""
    path = _resolve_sheet(arquivo)
    if path is None:
        return f"Planilha '{arquivo}' não encontrada em {sheets_dir()}."
    vals = [str(v) for v in valores]
    suf = path.suffix.lower()
    try:
        if suf in {".csv", ".tsv"}:
            with path.open("a", encoding="utf-8", newline="") as fh:
                w = csv.writer(fh, delimiter="\t" if suf == ".tsv" else ",")
                w.writerow(vals)
        else:
            import openpyxl

            wb = openpyxl.load_workbook(path)
            ws = wb[planilha] if planilha else wb.active
            ws.append(vals)
            wb.save(path)
    except Exception as exc:  # noqa: BLE001
        return f"Erro ao adicionar linha: {exc}"
    return f"Linha adicionada a {path.name}: {' | '.join(vals)}"


def criar_planilha_impl(
    arquivo: str,
    cabecalho: list[str] | None = None,
    linhas: list[list[str]] | None = None,
    planilha: str = "Planilha1",
    sobrescrever: bool = True,
) -> str:
    """CRIA uma planilha nova (CSV/XLSX) com cabeçalho e linhas. Sandbox SHEETS_DIR."""
    path = _resolve_new(arquivo)
    if path is None:
        return f"Caminho '{arquivo}' fora de {sheets_dir()}; recusado."
    suf = path.suffix.lower()
    if suf not in {".csv", ".tsv", ".xlsx", ".xlsm"}:
        return "Use extensão .csv, .tsv ou .xlsx."
    if path.exists() and not sobrescrever:
        return f"Planilha '{arquivo}' já existe e sobrescrever=false."
    header = [str(c) for c in (cabecalho or [])]
    data = [[str(c) for c in row] for row in (linhas or [])]
    rows = ([header] if header else []) + data
    aba = "CSV"
    try:
        if suf in {".csv", ".tsv"}:
            with path.open("w", encoding="utf-8", newline="") as fh:
                w = csv.writer(fh, delimiter="\t" if suf == ".tsv" else ",")
                w.writerows(rows)
            aba = "CSV" if suf == ".csv" else "TSV"
        else:
            import openpyxl

            wb = openpyxl.Workbook()
            ws = wb.active
            ws.title = (planilha or "Planilha1")[:31]  # limite Excel de 31 chars
            for row in rows:
                ws.append(row)
            wb.save(path)
            aba = ws.title
    except Exception as exc:  # noqa: BLE001
        return f"Erro ao criar planilha: {exc}"
    rel = path.relative_to(sheets_dir())
    return f"Planilha criada: {rel} | aba={aba} | linhas={len(rows)}"


# ======================================================================
# Arquivos de texto
# ======================================================================

def _resolve_text(caminho: str, *, must_exist: bool = True) -> Path | None:
    root = text_root()
    candidato = (root / caminho).resolve()
    try:
        candidato.relative_to(root)
    except ValueError:
        return None
    if must_exist and not candidato.exists():
        return None
    return candidato


def ler_arquivo_texto_impl(caminho: str, limite_chars: int = 8000) -> str:
    path = _resolve_text(caminho)
    if path is None or not path.is_file():
        return f"Arquivo de texto '{caminho}' não encontrado em {text_root()}."
    try:
        texto = path.read_text(encoding="utf-8", errors="replace")
    except Exception as exc:  # noqa: BLE001
        return f"Erro ao ler '{caminho}': {exc}"
    return texto if len(texto) <= limite_chars else texto[:limite_chars] + "\n[...]"


def escrever_arquivo_texto_impl(caminho: str, conteudo: str, modo: str = "append") -> str:
    """Escreve texto. modo='append' acrescenta; modo='overwrite' sobrescreve."""
    root = text_root()
    root.mkdir(parents=True, exist_ok=True)
    path = _resolve_text(caminho, must_exist=False)
    if path is None:
        return f"Caminho '{caminho}' fora de {root}; recusado."
    path.parent.mkdir(parents=True, exist_ok=True)
    flag = "a" if modo.lower().startswith("a") or modo.lower() in {"append", "adicionar"} else "w"
    try:
        with path.open(flag, encoding="utf-8") as fh:
            fh.write(conteudo)
            if flag == "a" and not conteudo.endswith("\n"):
                fh.write("\n")
    except Exception as exc:  # noqa: BLE001
        return f"Erro ao escrever '{caminho}': {exc}"
    return f"Texto {'acrescentado em' if flag == 'a' else 'gravado em'} {path.name}."


def criar_texto_impl(caminho: str, conteudo: str, modo: str = "overwrite") -> str:
    """CRIA um arquivo de texto (alias de escrever_arquivo_texto). Padrão overwrite."""
    return escrever_arquivo_texto_impl(caminho, conteudo, modo)


def listar_arquivos_impl(diretorio: str = ".", padrao: str = "*") -> str:
    root = text_root()
    base = _resolve_text(diretorio, must_exist=False)
    if base is None or not base.exists():
        return f"Diretório '{diretorio}' não encontrado em {root}."
    files = sorted(p for p in base.rglob(padrao) if p.is_file())
    if not files:
        return "Nenhum arquivo."
    return "\n".join(f"- {p.relative_to(root)}" for p in files[:200])


def buscar_em_arquivos_impl(termo: str, diretorio: str = ".", padrao: str = "*", limite: int = 20) -> str:
    root = text_root()
    base = _resolve_text(diretorio, must_exist=False)
    if base is None or not base.exists():
        return f"Diretório '{diretorio}' não encontrado em {root}."
    alvo = termo.lower()
    out: list[str] = []
    for p in sorted(base.rglob(padrao)):
        if not p.is_file():
            continue
        try:
            for n, line in enumerate(p.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                if alvo in line.lower():
                    out.append(f"{p.relative_to(root)}:{n}: {line.strip()[:200]}")
                    if len(out) >= limite:
                        return "\n".join(out)
        except Exception:  # noqa: BLE001
            continue
    return "\n".join(out) if out else f"Nenhuma ocorrência de '{termo}'."


# ======================================================================
# Ferramentas LangChain (ReAct)
# ======================================================================

def make_extra_tools() -> list[BaseTool]:
    """Ferramentas extra (e-mail + planilha + texto) para o agente ReAct."""

    @tool
    def buscar_emails(consulta: str = "", quantidade: int = 5, pasta: str | None = None) -> str:
        """Recebe informações via e-mail: busca na caixa (IMAP) e devolve remetente/assunto/corpo."""
        return buscar_emails_impl(consulta, quantidade, pasta)

    @tool
    def ler_email(id_email: str, pasta: str | None = None) -> str:
        """Lê um e-mail específico pelo id (uid IMAP)."""
        return ler_email_impl(id_email, pasta)

    @tool
    def enviar_email(para: str, assunto: str, corpo: str, cc: str = "") -> str:
        """Envia um e-mail via SMTP. Informe para, assunto e corpo."""
        return enviar_email_impl(para, assunto, corpo, cc)

    @tool
    def listar_planilhas() -> str:
        """Lista planilhas (CSV/XLSX) disponíveis."""
        return listar_planilhas_impl()

    @tool
    def listar_abas(arquivo: str) -> str:
        """Lista as abas de uma planilha XLSX."""
        return listar_abas_impl(arquivo)

    @tool
    def ler_planilha(arquivo: str, planilha: str | None = None, inicio: int = 1, limite: int = 50) -> str:
        """Lê linhas de uma planilha. inicio começa em 1 (após o cabeçalho)."""
        return ler_planilha_impl(arquivo, planilha, inicio, limite)

    @tool
    def buscar_planilha(arquivo: str, consulta: str, planilha: str | None = None, limite: int = 20) -> str:
        """Filtra linhas que contêm o texto."""
        return buscar_planilha_impl(arquivo, consulta, planilha, limite)

    @tool
    def adicionar_linha(arquivo: str, valores: list[str], planilha: str | None = None) -> str:
        """Adiciona uma linha ao final da planilha."""
        return adicionar_linha_impl(arquivo, valores, planilha)

    @tool
    def criar_planilha(
        arquivo: str,
        cabecalho: list[str] | None = None,
        linhas: list[list[str]] | None = None,
        planilha: str = "Planilha1",
        sobrescrever: bool = True,
    ) -> str:
        """CRIA uma planilha nova (CSV ou XLSX). cabecalho=lista; linhas=lista de listas. Padrão sobrescrever=true."""
        return criar_planilha_impl(arquivo, cabecalho, linhas, planilha, sobrescrever)

    @tool
    def ler_arquivo_texto(caminho: str, limite_chars: int = 8000) -> str:
        """Lê um arquivo de texto."""
        return ler_arquivo_texto_impl(caminho, limite_chars)

    @tool
    def escrever_arquivo_texto(caminho: str, conteudo: str, modo: str = "append") -> str:
        """Escreve texto em arquivo. modo='append' acrescenta; 'overwrite' sobrescreve."""
        return escrever_arquivo_texto_impl(caminho, conteudo, modo)

    @tool
    def criar_texto(caminho: str, conteudo: str, modo: str = "overwrite") -> str:
        """CRIA um arquivo de texto. modo='overwrite' (default) sobrescreve; 'append' acrescenta."""
        return criar_texto_impl(caminho, conteudo, modo)

    @tool
    def listar_arquivos(diretorio: str = ".", padrao: str = "*") -> str:
        """Lista arquivos em um diretório."""
        return listar_arquivos_impl(diretorio, padrao)

    @tool
    def buscar_em_arquivos(termo: str, diretorio: str = ".", padrao: str = "*", limite: int = 20) -> str:
        """Busca um termo no conteúdo dos arquivos de texto."""
        return buscar_em_arquivos_impl(termo, diretorio, padrao, limite)

    return [
        buscar_emails, ler_email, enviar_email,
        listar_planilhas, listar_abas, ler_planilha, buscar_planilha, adicionar_linha, criar_planilha,
        ler_arquivo_texto, escrever_arquivo_texto, criar_texto, listar_arquivos, buscar_em_arquivos,
    ]
