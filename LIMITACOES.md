# Limitações e o que ainda precisa de endurecimento para produção

Este arquivo é honesto sobre o que os "bloqueadores" **não** resolvem
totalmente. Os artefatos adicionados reduzem o gap; **não** tornam o
projeto comercializável por si só.

## Resolvido concretamente neste incremento

- **Licença:** `LICENSE` (proprietário, padrão p/ comercial; verificar
  com advogado; há nota open-core/permissivo; **preencher [TITULAR]**).
  Corrigido `license` em `pyproject.toml`. **Revisão jurídica pendente.**
- **Pacote / CLI instalável:** `pyproject.toml` (setuptools, pacote
  `rag`, `py-modules`, **entry points** `rag-ingest`, `rag-ask`,
  `rag-agent`, `rag-eval`, `rag-ingest-emails`, `rag-mcp`,
  `rag-mcp-client`, `rag-web`, extras `dev`/`web`/`test`).
  `pip install -e .`. *(Empacotamento de dados não-Python (docs/, eval/,
  .env.example) e build de wheel não-confiável ainda dependem do
  ambiente; editável funciona.)*
- **UI web + pacote:** `webapp.py` (Starlette, sem dep nova de UI):
  `GET /health`, `GET /`, `POST /ask`, `POST /agent`, `POST /ingest`
  (admin); `rag-web`/`uvicorn`. **Mínima; não é produto.**
- **Docker:** `Dockerfile`, `docker-compose.yml`, `.dockerignore`
  (app + Ollama; volumes; healthcheck; non-root). ***Não verificado
  `docker build`*** aqui (daemon sem permissão); revisar antes de usar.*
- **Testes + CI:** `tests/` (pytest, 46 testes de lógica pura; sem
  Ollama); `.github/workflows/ci.yml` (compileall + pytest + ruff
  opcional). Verificado localmente `pytest -q`. ***A execução no GitHub
  Actions não foi testada.***
- **Auth mínima + RBAC esqueleto + audit log:** `rag/auth.py` (API key,
  roles reader/admin, compare-digest; `RAG_API_KEY`/`RAG_ADMIN_API_KEY`;
  auth desligada se não houver chave) wired no `webapp.py`;
  `rag/audit.py` (JSON-lines `audit.log`, `AUDIT_LOG`); **`MCP HTTP
  ainda sem auth nativa*** (use proxy/gateway ou rede privada);
  `rag/tenancy.py` **multi-tenant esqueleto**.

## ⚠️ Correção importante sobre "100% local" + commit pré-existente `5b78873`

Um commit **não-meu** ("ajust prompts", `5b78873`, já em `origin/main`)
entrou antes deste incremento e **altera a premissa de local-first**:

- **`rag/agent.py` (modo `graph`) pode buscar dados da INTERNET**, não só
  RAG local. Por palavras-chave (`_CLIMA_KEYWORDS`, `_FINANCAS_KEYWORDS`,
  `_NOTICIAS_KEYWORDS`, "bolsa de valores", "rio de janeiro"), `_route_node`
  chama HTTPS externo e usa isso como contexto:
  - clima: `https://api.open-meteo.com/v1/forecast` (Rio; **sem enviar
    pergunta**, mas **chamada externa**);
  - finanças: `https://www.infomoney.com.br/...`, `feedparser`, e uma URL
    de cotação via `httpx`;
  - notícias: `https://news.google.com/rss/search?q=Rio+de+Janeiro...`.
  **Seus documentos não são enviados** (os argumentos externos são fixos,
  conforme leitura do código), **mas há saída de rede**. **Não é mais
  "100% local / sem enviar dados para fora".** Para produto comercial
  local-first/air-gapped, **remova/desligue** essa rota e o `internet-dados`.
- **`mcp_internet.py`** (adicionado lá): servidor MCP `InternetDataServer`
  com `obter_clima_rio`, `obter_noticias_financeiras`, `obter_noticias_cidade`;
  **chamadas HTTPS externas**; `mcp_client.py` registra `internet-dados`.
  - **`obter_noticias_cidade` parece quebrada:** monta
    `https://google.com{query}&hl=...` em vez de `https://news.google.com/rss/search?q=...`.
  - **faltava `feedparser`** em `requirements.txt`/`pyproject.toml`
    (e `rag/agent.py` importa `feedparser`+`httpx`); **adicionado** aqui.
- **`mcp_client.py` estava sintaticamente QUEBRADO em `5b78873`**
  (`MCP_SERVERS` sem `}` fechando) e referenciava `mcp_internet.py`
  inexistente *naquele commit*; **corrigido** (e sintaxe revalidada).
- Minha afirmação anterior de "compileall passou" no push inicial **não
  cobria** `mcp_client.py`; correção registrada. `pytest` não importa
  `mcp_client`, por isso não pegava. Agora `compileall` em todos os `.py`
  rastreados retorna 0 e há verificação de `import`.

> Decisão comercial: escolha explicitamente entre **local-first estrito**
> (remover rota de internet + `mcp_internet` + `internet-dados`, exigir
> `feedparser` só se sobrar algo) ou **híbrido local+internet** (declarar
> claramente saída de rede, revisar LGPD, validar as URLs externas).

## AINDA pendente (não é "resolvido", só reduzido)

- **Autenticação/SSO/OIDC real**, sessões, MFA, gestão de usuários. A
  API-key mínima **não** substitui SSO/gateway. Recomenda-se atrás de
  proxy reverso (OAuth2-Proxy, Traefik/Nginx + TLS) ou API gateway.
- **RBAC completo**: hoje reader/admin binário; sem políticas por rota/
  recurso/atributo, sem escopo por tenant, sem rotação/revogação de
  chaves, sem rate limiting.
- **Multi-tenant real**: `tenancy_settings` isola coleção ChromaDB +
  docs + checkpoint por tenant, mas **não** isola **planilhas**
  (`rag.extra_tools` usa env `SHEETS_DIR`, não `Settings.sheets_dir`) e
  não há isolamento de memória/LLM por tenant nem testes de
  vazamento entre tenants. Não é isolamento de produção.
- **Audit log**: append-only simples; sem rotação, sem imutabilidade,
  sem PII-redaction (**perguntas podem conter dados sensíveis**; trate
  `audit.log` como sensível), sem shipping p/ SIEM.
- **MCP HTTP auth**: `mcp_server.py` não valida token; `streamable-http`
  por padrão `127.0.0.1`. Em produção, não exponha sem auth na frente.
- **Persistência/escala**: ChromaDB local single-user (lock; sem HA/
  clustering); `chroma_db/` local; checkpoints SQLite locais; sem fila/
  worker assíncrono; sem cache; `RAGEngine`/`KnowledgeAgent` em processo.
- **Qualidade**: modelo pequeno (`qwen2.5:1.5b-instruct`) lento em CPU e
  errante (ex.: número-chave); ReAct exige tool-calling nativo
  (`llama3.2:3b`/`qwen2.5:7b`+); sem OCR; sem híbrido/BM25; sem
  reranker. Use `evaluate.py` como gate. *(Histórico real registrado
  nas sessões; teste e2e `criar_planilha` por agente foi cancelado por
  restart; a impl. `criar_planilha_impl` é testada.)*
- **Operação**: sem observabilidade (métricas/tracing), sem logs
  estruturados além do audit mínimo, sem billing/metering, sem backup/
  restore de `chroma_db/`, sem secret manager, sem hardening de
  container (sandbox, seccomp), sem TLS.
- **Jurídico**: `LICENSE` é template; revisar; verificar licenças de
  **dependências** e de **modelos** (Qwen 2.5, embeddinggemma); LGPD/
  contratos; dados de exemplo são fictícios.
