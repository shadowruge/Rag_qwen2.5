# Documentação completa — RAG + Agente + MCP + Ferramentas (local, sem API keys)

> **Idioma:** português do Brasil. **Execução:** 100% local (Ollama + ChromaDB +
> LangChain + LangGraph + MCP). **Sem chaves de API.** Este guia é *de ponta a
> ponta*: instalação, configuração, ingestão, pergunta, agente, memória, MCP,
> ferramentas (**e-mail**, **planilha**, **texto**), avaliação, segurança e
> solução de problemas. Os comentários `#`/`//` indicam o que cada coisa faz.
>
> Visão rápida em `README.md`. Aqui vai o detalhe.

---

## 0. Mapa de uma tela

```
            documentos (docs/)                    Ollama (local, :11434)
   .md/.txt/.pdf  +  e-mail (IMAP)  ──chunks──►  embeddings (embeddinggemma:300m)
                                                        │
                                                        ▼
                                          ChromaDB (chroma_db/, cosseno, L2)
                                                        ▲  │
   ───────────────────────────────────────────────────┼──┼──────────────────────
   ask.py (RAG puro) ──retrieve──► LLM (qwen2.5:1.5b-instruct / llama3.2:3b)
   agent.py (LangGraph)            │
              graph: route→retrieve→[grade→retrieve]→generate   (sem tool calling)
              react: ReAct + ferramentas (exige tool calling nativo)
                                                        │
                    memória: MemorySaver (RAM) | SqliteSaver (checkpoints.sqlite)
                                                        │
   mcp_server.py (FastMCP) ──stdio/HTTP──► OpenCode / Claude Desktop / qualquer MCP
   mcp_client.py  ──consome servidores MCP externos──► agente ReAct
   ferramentas: buscar_documentos, listar/ler_documento, calculadora (+e-mail +
                planilha + texto via rag/extra_tools.py)
```

---

## 1. Requisitos

| Item | Recomendado | Comentário |
| --- | --- | --- |
| Python | 3.11+ | venv `.venv` |
| [Ollama](https://ollama.com) | recente | `http://localhost:11434`, **rodando** |
| RAM | ~3 GB livres (8 GB total confortável) | modelos ~1,3 GB + Chroma + Python; **sem GPU** funciona |
| CPU | 2+ núcleos | nesta máquina ~1–4 min por resposta; **lento é normal** |
| Disco | ~5 GB | modelos + `chroma_db/` |
| API keys | **nenhuma** | tudo local |

### Modelos Ollama

```bash
ollama pull embeddinggemma:300m     # embeddings multilíngue (621 MB) — padrão
ollama pull qwen2.5:1.5b-instruct   # chat Q&A PT-BR (986 MB) — padrão, SEM tool calling
# Para MCP/ReAct consumindo ferramentas (tool calling nativo), use um modelo maior:
ollama pull llama3.2:3b             # ou qwen2.5:7b-instruct (mais lento)
# Opcional: embedding com mais qualidade (1,2 GB, ~2x mais lento):
# ollama pull bge-m3
```

> **Comentário honesto:** os modelos de 1,5B (`qwen2.5:1.5b-instruct`,
> `qwen2.5-coder:1.5b`) **não emitem `tool_calls` nativos** no Ollama (devolvem
> JSON como texto). Por isso o **modo `graph` é o padrão** (não usa tool calling)
> e funciona com o modelo local. O **modo `react` + ferramentas + MCP consumido**
> exige um modelo com tool calling (`llama3.2:3b`, `qwen2.5:7b-instruct`, …).
> **Servir** MCP não exige isso (quem chama é outro cliente).

---

## 2. Instalação

```bash
git clone <repo> Rag_qwen2.5 2>/dev/null || true
cd Rag_qwen2.5

python3.11 -m venv .venv
.venv/bin/pip install -U pip
.venv/bin/pip install -r requirements.txt

# opcional (MCP + consumir MCP + memória SQLite + planilhas já inclusos no requirements;
# se quiser garantir):
# .venv/bin/pip install mcp langchain-mcp-adapters langgraph-checkpoint-sqlite openpyxl

cp .env.example .env                 # depois edite .env (NÃO commitar)
```

### Verificar

```bash
ollama list                          # modelos baixados
curl http://localhost:11434          # servidor respondendo ("Ollama is running")
.venv/bin/python -m compileall -q rag *.py
```

### Requirements (o que é instalado)

`chromadb`, `langchain-core`, `langchain-ollama`, `langchain-text-splitters`,
`langgraph`, `ollama`, `pypdf`, `pydantic-settings`, `numpy`, `rich`,
**`mcp`**, **`langchain-mcp-adapters`**, **`langgraph-checkpoint-sqlite`**,
**`openpyxl`**. Tudo local.

---

## 3. Configuração — `.env` e variáveis

Tudo em `rag/config.py` pode ser sobrescrito por **variável de ambiente** ou
`.env` na raiz (case-insensitive; `extra="ignore"`). `cp .env.example .env`.

### Ollama / modelos

| Variável | Padrão | Comentário |
| --- | --- | --- |
| `OLLAMA_HOST` | `http://localhost:11434` | servidor Ollama |
| `LLM_MODEL` | `qwen2.5:1.5b-instruct` | chat; use `llama3.2:3b` p/ tool calling |
| `EMBED_MODEL` | `embeddinggemma:300m` | embeddings; trocar exige `ingest.py --reset` |
| `LLM_TEMPERATURE` | `0.1` | baixo = mais fiel ao contexto |
| `LLM_NUM_CTX` | `4096` | janela de contexto do chat |
| `LLM_NUM_PREDICT` | `256` | limite de tokens da resposta |
| `KEEP_ALIVE` | `15m` | tempo que o Ollama mantém o modelo em RAM; `-1` = sempre |
| `REQUEST_TIMEOUT` | `600` | timeout (s) por request ao Ollama |

### Índice (ChromaDB)

| Variável | Padrão | Comentário |
| --- | --- | --- |
| `DOCS_DIR` | `docs/` | pasta de documentos (`.md/.markdown/.txt/.pdf`) |
| `CHROMA_DIR` | `chroma_db/` | persistência vetorial |
| `COLLECTION_NAME` | `documentos` | coleção Chroma |
| `CHUNK_SIZE` | `900` | caracteres por chunk |
| `CHUNK_OVERLAP` | `150` | sobreposição |
| `EMBED_BATCH_SIZE` | `16` | lote de embeddings |

### Recuperação

| Variável | Padrão | Comentário |
| --- | --- | --- |
| `TOP_K` | `3` | trechos enviados ao LLM (**principal controle de latência**) |
| `FETCH_K` | `12` | candidatos antes do filtro/MMR |
| `MIN_SCORE` | `0.4` | similaridade mínima (embeddinggemma; ~0.3 p/ bge-m3); baixar ajuda consultas curtas |
| `USE_MMR` | `false` | diversidade; pode demover o trecho-chave |
| `MMR_LAMBDA` | `0.7` | 1=só relevância, 0=só diversidade |
| `MAX_CONTEXT_CHARS` | `12000` | teto de contexto |

### Agente

| Variável | Padrão | Comentário |
| --- | --- | --- |
| `HISTORY_TURNS` | `4` | turnos de histórico (modo sem checkpointer) |
| `AGENT_MAX_STEPS` | `12` | `recursion_limit` |
| `AGENT_SELF_CHECK` | `false` | nó `grade` + reescrita de busca |
| **`CHECKPOINT_DB`** | *(vazio)* | **memória**: vazio=RAM `MemorySaver`; `checkpoints.sqlite`=`SqliteSaver` persistente; `:memory:`=SQLite RAM |
| `JUDGE_MODEL` | *(igual ao LLM)* | juiz em `evaluate.py --judge` |

### Ferramentas extra

| Variável | Padrão | Comentário |
| --- | --- | --- |
| `SHEETS_DIR` | `data/planilhas` | pasta das planilhas CSV/XLSX |
| `TEXT_ROOT` | `data/texto` | **sandbox** das ferramentas de texto (não sai dela) |

### MCP

| Variável | Padrão | Comentário |
| --- | --- | --- |
| `MCP_TRANSPORT` | `stdio` | `stdio` \| `streamable-http` \| `sse` |
| `MCP_HOST` | `127.0.0.1` | para transporte HTTP |
| `MCP_PORT` | `8765` | para transporte HTTP |
| `MCP_THREAD` | `mcp` | `thread_id` usado por `mcp_client.py` |

### E-mail — ver **seção 8** (explícita)

---

## 4. Pipeline de ponta a ponta

### 4.1 Ingestão (`ingest.py`)

Lê `DOCS_DIR`, divide em chunks, gera embeddings (Ollama) e grava no ChromaDB.
**Markdown** por cabeçalhos `#/##/###` + recursivo ~900 chars + `[Seção]` no
início do chunk; **PDF** página a página; **.txt** simples. `.pdf`+`.md`+`.txt`.
`upsert` por id; remove chunks obsoletos; chunk reaproveitado se arquivo não mudou
(`--skip-existing`).

```bash
.venv/bin/python ingest.py                 # indexa DOCS_DIR
.venv/bin/python ingest.py --reset         # apaga a coleção e reindexa TUDO
.venv/bin/python ingest.py --skip-existing # só novos/alterados; retoma interrompida
.venv/bin/python ingest.py --prune         # remove do índice arquivos excluídos
.venv/bin/python ingest.py --dry-run       # só mostra chunks, NÃO grava
.venv/bin/python ingest.py --docs docs --reset
# OU: make ingest / make reset
```

> **Comentário:** `--reset` em `stdio`/MCP **não** combina com leitores ativos.
> Reindexe **antes** de servir. Não escreva no índice enquanto consulta.

### 4.2 RAG puro (`ask.py`, `rag.engine.RAGEngine`)

`pergunta → embed → ChromaDB.search → filtra MIN_SCORE → MMR(opcional) → TOP_K
→ contexto [1..n] → LLM(só contexto) → resposta + fontes`. **Abstenção** fixa
quando não há contexto: `"Não encontrei essa informação nos documentos
disponíveis."` — nunca inventa.

```bash
.venv/bin/python ask.py "Quantos dias de férias os colaboradores têm direito?"
.venv/bin/python ask.py "..." --show-context --no-stream
.venv/bin/python ask.py -k 5 --model llama3.2:3b "..."
# python -i ...  → engine.answer(q); engine.retrieve(q, k=4)
```

### 4.3 Agente (`agent.py`, `rag.agent.KnowledgeAgent`)

Dois modos:

**`graph` (padrão)** — grafo determinístico/agêntico, **não usa tool calling**:

```
START → route
   ├─ smalltalk/sem base → direct → END          (não consulta RAG)
   └─ rag → retrieve → [grade → retrieve (1x)] → generate → END
                         (grade só com --self-check / AGENT_SELF_CHECK=true)
```

- `route`: smalltalk exato → `direct`; senão `retrieve`.
- `retrieve`: busca + filtra; se vazio e `self_check`, reescreve (`REWRITE`) 1x.
- `grade`: pergunta se o contexto basta (SIM/NÃO tolerante a markdown).
- `generate`: resposta só com contexto + `[n]` + `NO_ANSWER` se vazio.
- Memória por `thread_id` (checkpointer). `history_turns` usado quando sem checkpointer persistente.

```bash
.venv/bin/python agent.py -q "Como faço para abrir um chamado de TI?" -v
.venv/bin/python agent.py -q "..." --self-check
.venv/bin/python agent.py                          # interativo: /sair, /novo
.venv/bin/python agent.py --thread projeto         # thread nomeada
.venv/bin/python agent.py -q "..." --json          # saída JSON
.venv/bin/python agent.py -k 5 --model llama3.2:3b -q "..."
```

**`react`** — `create_react_agent` com ferramentas (exige tool calling nativo):

```bash
LLM_MODEL=llama3.2:3b .venv/bin/python agent.py --react -q "Liste os documentos." -v
```

Ferramentas (modo `react`, `rag.tools.make_tools` + `rag.extra_tools.make_extra_tools`):

- Núcleo: `buscar_documentos`, `listar_documentos`, `ler_documento`, `calculadora`
- Extra (ver §7/§8/§9): `buscar_emails`, `ler_email`, `enviar_email`,
  `listar_planilhas`, `listar_abas`, `ler_planilha`, `buscar_planilha`,
  `adicionar_linha`, **`criar_planilha`**, `ler_arquivo_texto`,
  `escrever_arquivo_texto`, **`criar_texto`**, `listar_arquivos`, `buscar_em_arquivos`
  — **`criar_planilha` cria CSV/XLSX nova; `criar_texto` cria arquivo de texto.**

> **Calculadora segura:** `ast`, só `+ - * / // % **` e unário, limites. ``,``→`.``.
> **Modelo de 1,5B:** detecta tool call como **texto** e mostra mensagem clara em
> vez de JSON; use `graph`.

### 4.4 Memória — `MemorySaver` vs **`SqliteSaver`**

Por padrão `CHECKPOINT_DB` vazio → **`MemorySaver`** (RAM; perde tudo ao sair;
`/novo` reseta). Defina **`CHECKPOINT_DB=checkpoints.sqlite`** → **`SqliteSaver`**
persistente (`sqlite3` + `check_same_thread=False` + `saver.setup()`; cria
`checkpoints`/`writes`). Conversas sobrevivem a reinícios; `thread_id` separa
conversas. `CHECKPOINT_DB=:memory:` = SQLite em RAM.

```bash
# .env
CHECKPOINT_DB=checkpoints.sqlite
# agent.py interativo + agente react + mcp_server.perguntar_agente + mcp_client usam isto
```

- `KnowledgeAgent.checkpointer` guarda a instância; `make_checkpointer(cfg)` (sync).
- `thread_id` obrigatório quando há checkpointer (LangGraph). `agent.py` sempre manda.
- **Com memória persistente, não mandamos histórico manual** (evita duplicar).
- Arquivo `checkpoints.sqlite` está no `.gitignore`. `/novo` → nova `thread_id`.
- Não rode dois processos escrevendo a **mesma** thread simultaneamente.
- **Sync vs async:** `KnowledgeAgent` (`.stream` síncrono) e `mcp_server.py`
  (FastMCP) usam **`SqliteSaver`** (síncrono). **`mcp_client.py` usa `ainvoke`
  (async)** → exige **`AsyncSqliteSaver`** (`langgraph.checkpoint.sqlite.aio`,
  `aiosqlite`, `async with ...from_conn_string(db)`, `await saver.setup()`).
  `SqliteSaver` em código async dá `NotImplementedError`. `make_checkpointer`
  retorna o **síncrono**; `mcp_client` monta o **async**.

---

## 5. MCP (Model Context Protocol)

### 5.1 Servidor MCP — `mcp_server.py` (FastMCP)

Expõe RAG + agente + ferramentas para qualquer cliente MCP. **Stdio** por padrão;
**streamable-http**/**sse** opcional. Logs em `stderr` (não corrompem stdio).
Memória `SqliteSaver` se `CHECKPOINT_DB`.

```bash
.venv/bin/python mcp_server.py                                   # stdio
MCP_TRANSPORT=streamable-http MCP_HOST=127.0.0.1 MCP_PORT=8765 .venv/bin/python mcp_server.py
make mcp
```

Ferramentas (`tools/list`, **20**):

| Ferramenta | Args | O que faz |
| --- | --- | --- |
| `responder_pergunta` | `pergunta` | RAG + LLM; fontes; abstém-se |
| `perguntar_agente` | `pergunta`, `thread_id="default"` | agente `graph` + memória |
| `buscar_documentos` | `consulta`, `quantidade=5` | retrieval puro, sem LLM |
| `listar_documentos` | — | arquivos + trechos + páginas |
| `ler_documento` | `arquivo`, `inicio=1`, `limite=5` | trechos de 1 doc |
| `calculadora` | `expressao` | aritmética segura |
| `buscar_emails` | `consulta=""`, `quantidade=5`, `pasta=null` | **receber info via e-mail** (IMAP) |
| `ler_email` | `id_email`, `pasta=null` | lê 1 e-mail (uid) |
| `enviar_email` | `para`, `assunto`, `corpo`, `cc=""` | envia (SMTP) |
| `listar_planilhas` | — | CSV/XLSX em `SHEETS_DIR` |
| `listar_abas` | `arquivo` | abas XLSX |
| `ler_planilha` | `arquivo`, `planilha=null`, `inicio=1`, `limite=50` | linhas |
| `buscar_planilha` | `arquivo`, `consulta`, `planilha=null`, `limite=20` | filtra linhas |
| `adicionar_linha` | `arquivo`, `valores`, `planilha=null` | append (CSV/XLSX) |
| `criar_planilha` | `arquivo`, `cabecalho=null`, `linhas=null`, `planilha="Planilha1"`, `sobrescrever=true` | **cria CSV/XLSX nova** |
| `ler_arquivo_texto` | `caminho`, `limite_chars=8000` | lê texto (sandbox `TEXT_ROOT`) |
| `escrever_arquivo_texto` | `caminho`, `conteudo`, `modo="append"` | `append`/`overwrite` |
| `criar_texto` | `caminho`, `conteudo`, `modo="overwrite"` | **cria arquivo de texto** |
| `listar_arquivos` | `diretorio="."`, `padrao="*"` | lista |
| `buscar_em_arquivos` | `termo`, `diretorio="."`, `padrao="*"`, `limite=20` | grep |

Recurso MCP: **`rag://documentos`**. Base vazia → mensagem clara; índice
inacessível → erro claro; **não reindexe** enquanto serve.

### 5.2 Registrar no OpenCode (V2)

Crie/edite `opencode.jsonc`. `mcp.servers`, `type:"local"`, `command`, `cwd`,
`environment`. `{env:NOME}` para **não gravar segredos**. Pronto em
`mcp/opencode.jsonc`. `opencode mcp list` mostra conexão. (Em Code Mode:
`tools.nimbus_rag.<tool>`; `codemode:false` expõe direto.)

```jsonc
{
  "$schema": "https://opencode.ai/config.json",
  "mcp": {
    "timeout": { "startup": 45000, "catalog": 30000, "execution": 600000 },
    "servers": {
      "nimbus-rag": {
        "type": "local",
        "command": ["/caminho/Rag_qwen2.5/.venv/bin/python", "/caminho/Rag_qwen2.5/mcp_server.py"],
        "cwd": "/caminho/Rag_qwen2.5",
        "environment": {
          "OLLAMA_HOST": "http://localhost:11434",
          "CHECKPOINT_DB": "/caminho/Rag_qwen2.5/checkpoints.sqlite",
          "EMAIL_IMAP_HOST": "{env:EMAIL_IMAP_HOST}",
          "EMAIL_SMTP_HOST": "{env:EMAIL_SMTP_HOST}",
          "EMAIL_USER": "{env:EMAIL_USER}",
          "EMAIL_PASSWORD": "{env:EMAIL_PASSWORD}",
          "EMAIL_ADDRESS": "{env:EMAIL_ADDRESS}"
        }
      }
    }
  }
}
```

CLI OpenCode: `opencode mcp add nimbus-rag -- /caminho/.venv/bin/python /caminho/mcp_server.py`
(+ `--env K=V`, `--global`; `opencode mcp list`; `opencode mcp logout ...`).

### 5.3 Registrar no Claude Desktop

`claude_desktop_config.json`: `mcpServers` + `command`/`args`/`env`. Pronto em
`mcp/claude_desktop_config.json`. Reinicie o app.

```json
{ "mcpServers": { "nimbus-rag": {
  "command": "/caminho/Rag_qwen2.5/.venv/bin/python",
  "args": ["/caminho/Rag_qwen2.5/mcp_server.py"],
  "env": { "CHECKPOINT_DB": "/caminho/Rag_qwen2.5/checkpoints.sqlite" } } } }
```

### 5.4 Consumir MCP dentro do nosso agente — `mcp_client.py`

`MultiServerMCPClient` (`langchain-mcp-adapters`) + `create_react_agent`. Carrega
MCP (nosso `stdio`, externos `streamable_http`, `npx ...`) + nossas ferramentas +
extra; `thread_id`. Com `CHECKPOINT_DB`, usa **`AsyncSqliteSaver`** (async;
`aiosqlite`); sem, `MemorySaver`. `CHECKPOINT_DB=... python mcp_client.py ...`.

```bash
# EXIGE tool calling nativo!
LLM_MODEL=llama3.2:3b CHECKPOINT_DB=checkpoints.sqlite \
  .venv/bin/python mcp_client.py "Qual é o preço do plano Pro?"
```

Servidores em `mcp_client.MCP_SERVERS`. **Não rode ReAct+MCP com modelo de 1,5B.**

### 5.5 Simultâneo

- Leitura ChromaDB multi-processo OK; **não reindexar durante uso**.
- Ollama enfileira por modelo (1 slot); **CPU não paraleliza**; `OLLAMA_NUM_PARALLEL`.
- `SqliteSaver`: não duas escritas na mesma thread. `stdio`=1 cliente/processo.
- MCP exposto + `ask.py` + `agent.py` podem ler ao mesmo tempo (leitura). Ver README §"MCP".

---

## 6. Ferramentas — ReAct e MCP (resumo técnico)

`rag/tools.py make_tools` (núcleo) + `rag/extra_tools.py make_extra_tools` (extra),
reutilizadas em ReAct e MCP. `*_impl` pura + wrapper `@tool`. **Modo `graph` não
usa ferramentas.** Ferramentas exigem **tool calling nativo** no LLM.

### 6.1 Cuidado com efeitos colaterais

- `enviar_email`, `adicionar_linha`, `escrever_arquivo_texto`, `criar_texto`,
  **`criar_planilha`** **mudam** estado (enviam e-mail / alteram/criam arquivo).
  Em agente autônomo, revise. `overwrite`/`sobrescrever` destrói. Confirme antes.
- Texto só dentro de `TEXT_ROOT` (bloqueia `..`/fora). Planilha só dentro de `SHEETS_DIR`.
- `calculadora` não executa código. Sem `eval` inseguro.

---

## 7. Ferramentas de planilha (CSV + XLSX)

`rag/extra_tools.py`. `SHEETS_DIR` (padrão `data/planilhas`). Exemplos criados:
`data/planilhas/colaboradores.csv`, `licencas.csv`, `planos.xlsx`. Sufixos:
`.csv`, `.tsv`, `.xlsx`, `.xlsm`. CSV: `utf-8-sig`, detecta `; , \t`, sniffer.
XLSX: `openpyxl` (`read_only`, `data_only`); abas. Resolução de nome (caminho,
nome, parte; `rglob`). Cabeçalho = 1ª linha; `inicio` após o cabeçalho.

| Ferramenta | Comentário |
| --- | --- |
| `listar_planilhas` | arquivos em `SHEETS_DIR` |
| `listar_abas` | abas XLSX |
| `ler_planilha(arquivo, planilha, inicio, limite)` | `limite` ≤500; restantes avisado |
| `buscar_planilha(arquivo, consulta, planilha, limite)` | substring case-insensitive em células |
| `adicionar_linha(arquivo, valores, planilha)` | CSV append / XLSX `ws.append`+save |
| `criar_planilha(arquivo, cabecalho, linhas, planilha, sobrescrever)` | **CRIA planilha nova** `.csv/.tsv/.xlsx`; `cabecalho` + `linhas`; sandbox; `sobrescrever=true`; aba ≤31 |

---

## 8. **Configuração de e-mail — receber informações via e-mail** (explícita)

**Nada de senhas no repositório.** Use `.env` (gitignored) ou `{env:...}` no MCP.
**App password**, não a senha da conta. **IMAP para receber; SMTP para enviar.**

### 8.1 Variáveis (explícitas)

```bash
# ---------- RECEBER (IMAP) ----------
EMAIL_IMAP_HOST=imap.gmail.com      # servidor IMAP
EMAIL_IMAP_PORT=993                 # 993 (SSL) ; 143 se IMAP sem SSL
EMAIL_IMAP_SSL=true                 # true => IMAP4_SSL ; false => IMAP4
EMAIL_MAILBOX=INBOX                 # pasta: INBOX | [Gmail]/Importante | "Sent" ...
# ---------- ENVIAR (SMTP) ----------
EMAIL_SMTP_HOST=smtp.gmail.com      # servidor SMTP
EMAIL_SMTP_PORT=587                 # 587 (STARTTLS) ; 465 (SSL) ; 25 (inseguro)
EMAIL_SMTP_STARTTLS=true            # STARTTLS quando não for SSL
EMAIL_SMTP_SSL=false                # true => SMTP_SSL (ex.: porta 465)
# ---------- CREDENCIAIS ----------
EMAIL_USER=voce@example.com         # usuário IMAP/SMTP (o e-mail)
EMAIL_PASSWORD=sua_app_password     # APP PASSWORD (não a senha normal!)
EMAIL_ADDRESS=voce@example.com      # remetente (From); default = EMAIL_USER
EMAIL_FROM_NAME=Assistente RAG      # nome exibido no remetente
```

Sem `EMAIL_IMAP_HOST`/`EMAIL_USER`/`EMAIL_PASSWORD` → `buscar_emails` avisa; sem
SMTP_* → `enviar_email` avisa. **Conexão/IMAP/SMTP erros → mensagem clara.**

### 8.2 Exemplos por provedor (confirme no seu provedor)

**Gmail**
```bash
# Conta Google com 2FA; gere App Password: Conta Google → Segurança →
# verificação em 2 etapas → Senhas de app. Ative IMAP no Gmail.
EMAIL_IMAP_HOST=imap.gmail.com
EMAIL_IMAP_PORT=993
EMAIL_IMAP_SSL=true
EMAIL_SMTP_HOST=smtp.gmail.com
EMAIL_SMTP_PORT=587
EMAIL_SMTP_STARTTLS=true
EMAIL_USER=voce@gmail.com
EMAIL_PASSWORD=app_password_16_chars   # NÃO a senha do Google
EMAIL_ADDRESS=voce@gmail.com
EMAIL_MAILBOX=INBOX                    # ou [Gmail]/Importante, [Gmail]/Sent Mail...
```

**Outlook / Microsoft 365**
```bash
EMAIL_IMAP_HOST=outlook.office365.com
EMAIL_IMAP_PORT=993
EMAIL_IMAP_SSL=true
EMAIL_SMTP_HOST=smtp.office365.com
EMAIL_SMTP_PORT=587
EMAIL_SMTP_STARTTLS=true
EMAIL_USER=voce@outlook.com            # ou voce@empresa.com
EMAIL_PASSWORD=app_password_ou_token   # org pode exigir OAuth/2FA app password
EMAIL_ADDRESS=voce@outlook.com
EMAIL_MAILBOX=INBOX
```

**IMAP/SMTP genérico (host próprio)**
```bash
EMAIL_IMAP_HOST=imap.suaempresa.com
EMAIL_IMAP_PORT=993
EMAIL_IMAP_SSL=true
EMAIL_SMTP_HOST=smtp.suaempresa.com
EMAIL_SMTP_PORT=587
EMAIL_SMTP_STARTTLS=true
EMAIL_USER=voce@suaempresa.com
EMAIL_PASSWORD=senha_app
EMAIL_ADDRESS=voce@suaempresa.com
EMAIL_MAILBOX=INBOX
```

### 8.3 Receber informações via e-mail — duas formas

1. **Como ferramenta** (o agente consulta sua caixa em tempo de chamada):
   - `buscar_emails(consulta="", quantidade=5, pasta="INBOX")` → últimos N;
     `consulta` usa **IMAP `TEXT`**; filtra; **remetente/assunto/data** decodificados
     (`decode_header`); **corpo** `text/plain` (fallback `text/html`; ignora
     anexos); resumo 800 chars; ordena recente.
   - `ler_email(id_email, pasta)` → e-mail completo por **uid IMAP**.
   - Disponível no ReAct (`--react`, `LLM_MODEL=llama3.2:3b`) **e** no MCP
     (`nimbus-rag_buscar_emails`, `nimbus-rag_ler_email`).
   ```bash
   LLM_MODEL=llama3.2:3b .venv/bin/python agent.py --react -q "O que chegou por e-mail sobre férias?"
   ```
2. **Ingerir na base RAG** (`ingest_emails.py`): **recebe** e-mails via IMAP e
   **indexa no ChromaDB**; depois `ask.py`/`agent.py` respondem com base neles.
   ```bash
   .venv/bin/python ingest_emails.py --quantidade 20 --pasta INBOX
   .venv/bin/python ingest_emails.py --quantidade 10 --consulta "férias"
   .venv/bin/python ask.py "O que chegou por e-mail sobre férias?"
   ```
   Fonte `email/<uid>.txt`, `doc_type=email`, `[E-mail] Assunto/De/Data` no texto.

### 8.4 Enviar e-mail

`enviar_email(para, assunto, corpo, cc="")` → `smtplib` (`starttls`/`SSL`),
`login`, `send_message`, `From=EMAIL_FROM_NAME <EMAIL_ADDRESS>`. **Efeito
colateral; revise.** Ferramenta só disponível com SMTP configurado.

### 8.5 Segurança de e-mail

- **App password**, não senha da conta. **2FA** recomendado. `EMAIL_PASSWORD` só
  em `.env`/`{env:}`; `.gitignore` inclui `.env`. Nunca imprimimos a senha.
- IMAP `SSL` + SMTP `STARTTLS`/`SSL`. **Não** desative TLS sem motivo.
- Conteúdo de e-mail é **dado não-confiável** (possível *prompt injection*).
  Agente só usa como contexto; não executa instruções de dentro do e-mail;
  `enviar_email` não dispara automático. Revise antes de enviar.
- Anexos ignorados na leitura.
- **Não foi possível verificar IMAP/SMTP reais aqui** (sem caixa/credenciais).
  Configure e teste `buscar_emails`/`ler_email`/`enviar_email` na sua conta.

---

## 9. Ferramentas de texto

`rag/extra_tools.py`, **sandbox `TEXT_ROOT`** (padrão `data/texto`; bloqueia
saída com `..`; `must_exist`). Não é o `ler_documento` do índice — isto lê/
escreve arquivos crus. Exemplo `data/texto/notas.txt`.

| Ferramenta | Comentário |
| --- | --- |
| `ler_arquivo_texto(caminho, limite_chars=8000)` | `utf-8`, `errors=replace`; `[...]` se truncar |
| `escrever_arquivo_texto(caminho, conteudo, modo)` | `append`(default, `\n`)/`overwrite`; cria pasta |
| `criar_texto(caminho, conteudo, modo)` | **CRIA arquivo**; `overwrite`(default)/`append`; cria pasta; sandbox |
| `listar_arquivos(diretorio=".", padrao="*")` | `rglob`, até 200 |
| `buscar_em_arquivos(termo, diretorio=".", padrao="*", limite=20)` | `arq:linha: texto`, case-insensitive |

> **`escrever_arquivo_texto` muda arquivos.** `overwrite` destrói. Revise.
> Para documentos indexados no RAG, prefira `ingest.py` + `ler_documento`.

---

## 10. Avaliação (`evaluate.py`)

`eval/questions.jsonl`, JSON por linha: `{question, expected_sources[],
keywords[], reference, unanswerable}`. `retrieval_hit@k`, `MRR`,
`source_recall`, `keyword_score`, `abstention_accuracy`, `judge_accuracy`
(`--judge`, `JUDGE_MODEL`). `eval/report.json`.

```bash
.venv/bin/python evaluate.py --limit 4 --show-answers   # rápido em CPU
.venv/bin/python evaluate.py --output eval/report.json
.venv/bin/python evaluate.py --judge                    # juiz LLM (lento)
# Resultado medido (12 perg., k=3, sem juiz): retrieval 100%, MRR 1.00,
# recall 100%, keyword 90.9%, abstenção 100%, ~106s geração média, 0 erros.
```

---

## 11. Desempenho (máquina de referência) e honestidade

CPU Pentium B960, 2 núcleos, sem AVX2, ~7,3 GB RAM, sem GPU, swap. **Sem
internet o Ollama local funciona.** `ollama ps`, `free -h`.

- Carregar `embeddinggemma:300m` ~10–30s; embedding ~10–15s/chunk; indexar 30
  ~7min. **Prefill** domina: `TOP_K=3`, `CHUNK_SIZE~600`, `LLM_NUM_PREDICT=256`.
- Resposta `TOP_K=1` ~15–70s; `TOP_K=3` ~30s–2,5min. LLM ~90s 1ª vez.
- **Paralelo não acelera em CPU.** Keep-alive evita recarregar.
- `bge-m3` + LLM ~2,7GB; **pode forçar swap**. `embeddinggemma` + 1.5B ~2GB; `llama3.2:3b` + ~0.7GB ~3GB.
- **E-mail/planilha/texto** rápidas; **e-mail real não testado**. **ReAct+MCP não
  testado ponta a ponta com 1.5B** (não emite `tool_calls`); use `llama3.2:3b`.
- **Carregamento de ferramentas MCP verificado**; ferramentas extra verificadas
  via MCP. **ReAct + MCP + memória persistente ponta a ponta verificado** com
  `llama3.2:3b` em **sync** (`SqliteSaver`, `KnowledgeAgent`, checkpoints=5) e
  **async** (`AsyncSqliteSaver`, `mcp_client`, restart reload=4 msgs); **1.5B não
  emite `tool_calls`**. **Não reindexar em uso.**
- **`qwen2.5:1.5b-instruct` qualidade**: retrieval perfeito; geração 1.5B às
  vezes omite detalhe (ex.: nome do helpdesk) ou tem padrão negativo fraco
  ("não posso..."); abstenção **prompt + filtro + detector**; modelo maior ajuda.

---

## 12. Segurança & limites

- **Sem API keys**; tudo local. **Não reindexar com leitores.** `checkpoints.sqlite`
  pode conter conversa; gitignored. `.env` gitignored; `{env:}` no MCP.
- **Nada garante perfeição**; **abstenção** reduz alucinação mas não elimina.
  **Citações** verificáveis. **Tool calling fraco** em modelos pequenos.
- **Acesso a arquivos/e-mail** só via ferramentas; texto/planilha sandboxed;
  e-mail é dado; não autorizamos escrita fora do pedido. Não usamos `eval`.
- Chroma **cosseno + L2 normalizado**. `MIN_SCORE`. **Chunking** pode separar
  contexto. **PDF** extração imperfeita. **MMR opcional**.
- Concorrência (leitura ok, escrita não; threads; Ollama fila; `MemorySaver` vs `SqliteSaver`).
- `KnowledgeAgent` não é *thread-safe* na mesma `thread_id`.

---

## 13. Solução de problemas

| Sintoma | Ação |
| --- | --- |
| `model ... not found` | `ollama pull embeddinggemma:300m` / `ollama pull qwen2.5:1.5b-instruct` / `ollama pull llama3.2:3b` |
| Conexão Ollama | `ollama serve`; `curl :11434`; `OLLAMA_HOST` |
| Base vazia | `python ingest.py --reset` |
| Respostas genéricas/erradas | `--show-context`, `TOP_K`, `MIN_SCORE`, reindexe, `LLM_MODEL` maior |
| Pergunta curta não recupera | `MIN_SCORE` menor (ex.: 0.3), pergunte mais completa |
| Lento/swap | `TOP_K=1`, `ollama stop ...`, `free -h`, reduza modelos carregados, `LLM_NUM_PREDICT`, sem paralelo |
| `--react` sem ferramentas / JSON textual | modelo 1.5B não emite `tool_calls`; `LLM_MODEL=llama3.2:3b`; `graph` |
| `thread_id` erro checkpointer | checkpointer exige `thread_id`; `agent.py` manda; `mcp_client` manda `mcp` |
| `CHECKPOINT_DB` lock | não dois processos na mesma thread/arquivo |
| `NotImplementedError: SqliteSaver does not support async` | em `mcp_client.py`/`ainvoke` use `AsyncSqliteSaver`, não `SqliteSaver` |
| Reindexar com leitores | pare leitores; `ingest.py` não concorre com `ask/agent` |
| MCP não conecta (OpenCode) | `opencode mcp list`; `type local`, `command`, `cwd`, `environment`; venv python; `disabled`; timeout; `opencode service status` |
| MCP stdio quebrado | logs em `stderr`, nada extra no `stdout`; `MCP_TRANSPORT=stdio` |
| MCP HTTP | `MCP_TRANSPORT=streamable-http`, `MCP_PORT`, `url .../mcp` |
| E-mail não recebe | `EMAIL_IMAP_*`, `EMAIL_USER`, **app password**, 2FA, `EMAIL_MAILBOX`, `EMAIL_IMAP_SSL/PORT`, provedor libera IMAP |
| E-mail não envia | `EMAIL_SMTP_*`, `EMAIL_ADDRESS`, app password, `STARTTLS/SSL/porta`, provedor libera SMTP |
| Planilha não acha | `SHEETS_DIR`, nome, `.csv/.tsv/.xlsx`, `listar_planilhas`, `listar_abas` |
| XLSX erro | `openpyxl`, arquivo não corrompido, aba `planilha` |
| CSV separador | `, ; \t` autodetect; `.tsv` |
| Texto não acha | `TEXT_ROOT`, sandbox, `listar_arquivos`, `padrao` |
| `mcp`/`langgraph-checkpoint-sqlite`/`openpyxl` import | `pip install -r requirements.txt` |

---

## 14. Mapa de arquivos

```
Rag_qwen2.5/
├── DOCUMENTACAO.md            # ESTA documentação ponta a ponta
├── README.md                  # visão rápida
├── requirements.txt           # + mcp, langchain-mcp-adapters, langgraph-checkpoint-sqlite, openpyxl
├── .env.example               # TODAS as variáveis (copie p/ .env; segredos NÃO no git)
├── .gitignore                 # .env, chroma_db, checkpoints.sqlite, ...
├── Makefile                   # install/ingest/ask/agent/eval/eval-judge/reset/mcp
│
├── ingest.py                  # CLI ingestão (--reset/--prune/--skip-existing/--dry-run)
├── ingest_emails.py           # CLI ingestão por e-mail IMAP → ChromaDB
├── ask.py                     # CLI RAG puro
├── agent.py                   # CLI agente (graph/react, thread, json, verbose)
├── evaluate.py                # CLI avaliação
│
├── mcp_server.py              # FastMCP: 20 ferramentas + rag://documentos
├── mcp_client.py              # consumir MCP + nossas + extra (ReAct, SqliteSaver)
├── mcp/
│   ├── opencode.jsonc         # OpenCode V2 (mcp.servers, {env:})
│   └── claude_desktop_config.json
│
├── rag/
│   ├── config.py              # Settings; +checkpoint_db, sheets_dir, text_root
│   ├── llm.py                 # OllamaEmbedder (L2) + ChatOllama + keep_alive
│   ├── loader.py              # Markdown/PDF/TXT → chunks
│   ├── store.py               # ChromaDB (cosine), add/search/sources/get_chunks/reset
│   ├── retriever.py           # + MMR
│   ├── prompts.py             # system + GRADE/REWRITE/JUDGE + NO_ANSWER + [n]
│   ├── engine.py              # RAGEngine: retrieve/answer/stream
│   ├── agent.py               # LangGraph; make_checkpointer (MemorySaver|SqliteSaver); react+thread
│   ├── tools.py               # núcleo: buscar/listar/ler/calculadora segura
│   ├── extra_tools.py         # e-mail(IMAP/SMTP)+planilha(CSV/XLSX)+texto; *_impl
│   ├── evaluation.py          # métricas + juiz
│   └── __init__.py
│
├── docs/                      # base RAG (NÃO coloque segredos aqui!)
├── data/planilhas/            # CSV/XLSX (samples)
├── data/texto/                # texto (samples)
├── eval/questions.jsonl       # gabarito
└── chroma_db/                 # índice persistente
```

---

## 15. Receita rápida (end-to-end)

```bash
# 1. Ollama
ollama serve &
ollama pull embeddinggemma:300m
ollama pull llama3.2:3b            # p/ MCP/ReAct; ou qwen2.5:1.5b-instruct p/ graph

# 2. Projeto
python3.11 -m venv .venv && .venv/bin/pip install -r requirements.txt
cp .env.example .env               # edite; NUNCA commitar segredos
echo 'CHECKPOINT_DB=checkpoints.sqlite' >> .env

# 3. Indexar
.venv/bin/python ingest.py --reset
# (opcional e-mail) .venv/bin/python ingest_emails.py --quantidade 20

# 4. RAG puro
.venv/bin/python ask.py "Quantos dias de férias os colaboradores têm direito?" --show-context

# 5. Agente + memória persistente
.venv/bin/python agent.py --thread main                 # graph; /novo; /sair
# LLM_MODEL=llama3.2:3b .venv/bin/python agent.py --react --thread main -q "Use uma ferramenta..."

# 6. MCP
.venv/bin/python mcp_server.py                          # stdio; ou make mcp
# registre mcp/opencode.jsonc (OpenCode) ou mcp/claude_desktop_config.json (Claude)
opencode mcp list                                       # se usar OpenCode

# 7. Consumir MCP dentro do agente (tool calling!)
LLM_MODEL=llama3.2:3b .venv/bin/python mcp_client.py "Qual é o preço do plano Pro?"

# 8. Avaliar
.venv/bin/python evaluate.py --limit 4
```

---

## 16. Comentários relevantes (por que as decisões)

- **ChromaDB direto** (não `langchain-chroma`): controle, leitura, `upsert`, `where`, leitura multi-processo.
- **Cosseno + L2**: `hnsw:space=cosine` + normalização; distância→similaridade `1-d`.
- **`MIN_SCORE` + abstenção**: reduz alucinação; não garante.
- **`graph` sem tool calling**: modelos pequenos locais confiáveis; ReAct só com tool calling.
- **Detecção de tool call textual**: não mostrar JSON cru; mensagem clara.
- **`SqliteSaver`/`AsyncSqliteSaver`**: memória persistente sem servidor; `MemorySaver` default; `thread_id`; sync↔async.
- **MCP FastMCP**: protocolo padrão; stdio + HTTP; reuso das mesmas `*_impl`; segredos `{env:}`; nada extra no stdout.
- **`mcp_client`**: consumir ecossistema MCP; exige modelo com tool calling; soma nossas + MCP + extra.
- **E-mail**: IMAP receber + SMTP enviar; **app password**; `EMAIL_*`; ingestão RAG (`ingest_emails.py`); conteúdo não-confiável; sem verificar real sem credenciais; **nunca** segredo no repo.
- **Planilha**: CSV/XLSX, `SHEETS_DIR`, cabeçalho, `inicio`, `buscar`, `adicionar_linha`, **`criar_planilha`**; `openpyxl`.
- **Texto**: `TEXT_ROOT` sandbox, append/overwrite, listar/buscar; **não** `eval`; `ler_documento` (índice) ≠ `ler_arquivo_texto` (arquivo).
- **Honestidade**: o que foi **testado** vs **não**; latência real; swap; limitação 1.5B; e-mail real não testado; ReAct+MCP com 1.5B não; leitura vs escrita concorrência.

---

*Documento gerado para este projeto local. Sem API keys. Sem garantias de
perfeição. Conteúdo de documentos/e-mail é dado; revise ações com efeito
colateral (enviar e-mail, escrever arquivos, adicionar linhas, reindexar).*
