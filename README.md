# RAG + Agente local com Qwen 2.5

Assistente que responde perguntas sobre documentos internos usando **100% de
execução local**: Ollama para modelos, ChromaDB para busca vetorial e
LangGraph para o agente. Sem API keys, sem enviar dados para fora.

O projeto já vem com um pipeline completo:

| Arquivo | Função |
| --- | --- |
| `ingest.py` | lê `docs/`, divide em chunks, gera embeddings e grava no ChromaDB |
| `ask.py` | RAG puro: pergunta → recuperação → resposta com fontes |
| `agent.py` | agente LangGraph com roteamento, autoavaliação opcional e modo ReAct |
| `evaluate.py` | mede retrieval, respostas, abstenção e latência com um gabarito |
| `rag/` | biblioteca com loader, store, retriever, engine, agente, avaliação |

> 📖 **Documentação completa ponta a ponta:** [DOCUMENTACAO.md](DOCUMENTACAO.md)

## Arquitetura

```
docs/ (PDF, MD, TXT)
   │
   ▼
ingest.py ── chunking ── embeddinggemma (Ollama) ──► ChromaDB (chroma_db/)
                                                │
pergunta ───────────────────────────────────────┤
                                                ▼
                             busca vetorial + MMR (top-k)
                                                │
                                                ▼
                          prompt com contexto numerado [1], [2]...
                                                │
                                                ▼
                             Qwen 2.5 (Ollama) ──► resposta + fontes
```

Agente (modo padrão, grafo LangGraph):

```
START ──► route ──► retrieve ──► generate ──► END
            │            ▲
            │            └── grade (--self-check: reescreve a busca 1x)
            └──► direct ──► END   (saudações e conversa casual)
```

## Requisitos

- Python 3.11+
- [Ollama](https://ollama.com) rodando em `http://localhost:11434`
- Modelos:

```bash
ollama pull embeddinggemma:300m      # embeddings multilíngues (621 MB)
ollama pull qwen2.5:1.5b-instruct    # chat para Q&A em PT-BR (986 MB)

# Opcional: embedding com mais qualidade, porém ~1,2 GB e bem mais lento em CPU
# ollama pull bge-m3
```

> **RAM:** ~3 GB livres são suficientes para `embeddinggemma:300m` + um modelo
> de 1,5B. Em máquinas sem GPU o gargalo é o *prefill* do contexto: quanto menor
> o `TOP_K`, mais rápida a resposta. O Ollama mantém os modelos em memória por
> 15 min.

## Instalação

```bash
cd Rag_qwen2.5
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # opcional: ajuste modelos e parâmetros
```

O venv já existente neste projeto pode ser usado com `.venv/bin/python`.

## Uso rápido

```bash
# 1. indexar os documentos de docs/
.venv/bin/python ingest.py

# 2. perguntar
.venv/bin/python ask.py "Quantos dias de férias os colaboradores têm?"

# 3. usar o agente (com passo a passo)
.venv/bin/python agent.py -q "Como abro um chamado de TI?" -v

# 4. avaliar o pipeline (comece com um subconjunto em CPU)
.venv/bin/python evaluate.py --limit 4
```

Os arquivos em `docs/` são **exemplos** (RH, TI, produto e financeiro da
fictícia Nimbus). Substitua-os pelos seus documentos.

## Comandos

### Ingestão

```bash
python ingest.py                       # indexa docs/ (atualiza o que mudou)
python ingest.py --reset               # apaga a coleção e reindexa tudo
python ingest.py --prune               # remove do índice arquivos excluídos
python ingest.py --skip-existing       # indexa só arquivos novos/alterados (heurística)
python ingest.py --dry-run             # só mostra os chunks, sem gravar
python ingest.py --docs-dir ./outra    # outra pasta de documentos
python ingest.py --chunk-size 1200 --chunk-overlap 200
```

Formatos suportados: `.md`, `.markdown`, `.txt`, `.pdf` (PDFs com texto).
Pastas e subpastas são lidas recursivamente.

### RAG puro (`ask.py`)

```bash
python ask.py "Qual é o SLA para incidentes críticos?"
python ask.py -i                                    # modo conversa (com histórico)
python ask.py "Qual o preço do plano Pro?" --json
python ask.py "..." --show-context                  # trecho de cada fonte
python ask.py "..." -k 8 --model qwen2.5:3b-instruct
```

A resposta cita as fontes como `[1]`, `[2]` e o rodapé lista arquivo, seção,
página e similaridade.

### Agente (`agent.py`)

```bash
python agent.py -q "Como faço para abrir um chamado de TI?"
python agent.py -q "..." -v              # mostra route/retrieve/generate
python agent.py -q "..." --self-check    # reescreve a busca se o contexto for fraco
python agent.py -q "..." --react         # agente ReAct com ferramentas
python agent.py                          # modo interativo (/sair, /novo)
```

Modos:

- **`graph` (padrão):** grafo determinístico e agêntico. Roteia a pergunta,
  recupera contexto, opcionalmente avalia a suficiência e reescreve a consulta,
  e só então gera a resposta. Funciona com qualquer modelo, inclusive os que
  **não** suportam tool calling nativo.
- **`react`:** agente ReAct clássico com ferramentas:
  - `buscar_documentos(consulta, quantidade)`
  - `listar_documentos()`
  - `ler_documento(arquivo, inicio, limite)`
  - `calculadora(expressao)`

> Os modelos de 1,5B testados (`qwen2.5:1.5b-instruct` e
> `qwen2.5-coder:1.5b`) **não emitem tool_calls nativos** no Ollama: devolvem o
> JSON da chamada como texto. Use o modo `graph` com eles. Para `--react`,
> prefira `llama3.2:3b`, `qwen2.5:7b-instruct` ou maior. O agente detecta esse
> caso e mostra uma mensagem explicativa em vez do JSON.

### Avaliação (`evaluate.py`)

O gabarito fica em `eval/questions.jsonl`, um JSON por linha:

```json
{"question": "...", "expected_sources": ["rh/politica_ferias.md"],
 "keywords": ["30 dias"], "reference": "resposta esperada",
 "unanswerable": false}
```

```bash
python evaluate.py                     # métricas + eval/report.json
python evaluate.py --judge             # usa o LLM como juiz (mais lento)
python evaluate.py --limit 3 --show-answers
python evaluate.py --k 8 --output /tmp/report.json
```

> Em CPU, `--judge` e o conjunto completo podem levar bastante tempo. Use
> `--limit 3` para um teste rápido e reserve o conjunto completo para quando
> trocar de modelo ou ajustar o pipeline.

Métricas:

| Métrica | O que mede |
| --- | --- |
| `retrieval_hit@k` | alguma fonte esperada apareceu no top-k |
| `MRR` | posição da primeira fonte correta (1/rank) |
| `source_recall` | fração das fontes esperadas recuperadas |
| `keyword_score` | fração das palavras-chave presentes na resposta |
| `abstention_accuracy` | diz "não encontrei" quando não há resposta (e responde quando há) |
| `judge_accuracy` | LLM julga a resposta contra a referência (`--judge`) |

**Resultado nesta máquina** (`eval/questions.jsonl`, 12 perguntas, `k=3`,
sem juiz, `eval/report.json` gerado): `retrieval_hit@k` = **100%**, `MRR` =
**1,00**, `source_recall` = **100%**, `keyword_score` = **90,9%** (o modelo
de 1,5B omitiu o nome do helpdesk em uma pergunta "como", mas acertou os
passos), `abstention_accuracy` = **100%**, 0 erros, ~106 s de geração média.
O retrieval não é o gargalo; a qualidade da resposta depende do LLM.

## MCP e ferramentas

**Servidor MCP.** `mcp_server.py` expõe a base e o agente via
[Model Context Protocol](https://modelcontextprotocol.io), para qualquer
cliente MCP (OpenCode, Claude Desktop, etc.):

```bash
.venv/bin/pip install mcp langchain-mcp-adapters
.venv/bin/python ingest.py                 # garanta a base indexada
.venv/bin/python mcp_server.py             # stdio (padrão)
# ou servidor HTTP:
MCP_TRANSPORT=streamable-http MCP_HOST=127.0.0.1 MCP_PORT=8765 .venv/bin/python mcp_server.py
```

Ferramentas expostas (`tools/list`):

| Ferramenta | O que faz |
| --- | --- |
| `responder_pergunta(pergunta)` | RAG puro + LLM; abstém-se sem informação; devolve fontes |
| `perguntar_agente(pergunta, thread_id)` | agente LangGraph com memória por `thread_id` |
| `buscar_documentos(consulta, quantidade)` | retrieval semântico puro, sem LLM |
| `listar_documentos()` | arquivos indexados |
| `ler_documento(arquivo, inicio, limite)` | trechos de um documento |
| `calculadora(expressao)` | aritmética segura |

Recurso: `rag://documentos`. Configuração para um cliente MCP (formato comum):

```json
{
  "mcpServers": {
    "nimbus-rag": {
      "command": "/caminho/para/Rag_qwen2.5/.venv/bin/python",
      "args": ["/caminho/para/Rag_qwen2.5/mcp_server.py"]
    }
  }
}
```

(No OpenCode, registre o mesmo `command`/`args` na seção de servidores MCP.)
Requer Ollama rodando e os modelos do `.env`. No modo `stdio`, logs vão para
`stderr` para não corromper o protocolo.

**Consumir MCP no agente.** `mcp_client.py` carrega ferramentas de servidores
MCP e as junta às nossas num agente ReAct (`MultiServerMCPClient` +
`create_react_agent`). **Atenção:** modelos de 1,5B testados não emitem
`tool_calls`; use um modelo com tool calling nativo
(`LLM_MODEL=llama3.2:3b` ou `qwen2.5:7b-instruct`). O carregamento das
ferramentas MCP foi verificado; a execução com modelo pequeno herda a
limitação. Modo `graph` (`KnowledgeAgent`) não usa tool calling e funciona com
o modelo local atual. Exemplo:

```bash
LLM_MODEL=llama3.2:3b .venv/bin/python mcp_client.py "Qual é o preço do plano Pro?"
```

## Configuração

Tudo em `rag/config.py` pode ser sobrescrito por `.env` ou variável de ambiente.

| Variável | Padrão | Descrição |
| --- | --- | --- |
| `LLM_MODEL` | `qwen2.5:1.5b-instruct` | modelo de chat |
| `EMBED_MODEL` | `embeddinggemma:300m` | modelo de embeddings |
| `OLLAMA_HOST` | `http://localhost:11434` | servidor Ollama |
| `TOP_K` | `3` | trechos enviados ao LLM (principal controle de latência) |
| `FETCH_K` | `12` | candidatos antes do MMR |
| `USE_MMR` | `false` | diversifica os trechos recuperados (pode demover o trecho-chave) |
| `MMR_LAMBDA` | `0.7` | 1 = só relevância, 0 = só diversidade |
| `MIN_SCORE` | `0.4` | similaridade mínima (embeddinggemma) |
| `CHUNK_SIZE` | `900` | tamanho do chunk (caracteres) |
| `CHUNK_OVERLAP` | `150` | sobreposição entre chunks |
| `LLM_NUM_CTX` | `4096` | janela de contexto do chat |
| `LLM_NUM_PREDICT` | `256` | limite de tokens da resposta |
| `AGENT_SELF_CHECK` | `false` | liga o nó `grade` por padrão |
| `JUDGE_MODEL` | igual ao LLM | modelo usado em `evaluate.py --judge` |

## Como funciona

1. **Chunking:** Markdown é dividido por cabeçalhos (`#`, `##`, `###`) e depois
   em trechos de ~900 caracteres; o título da seção é prefixado no chunk. PDFs
   são lidos página a página com `pypdf`.
2. **Embeddings:** `embeddinggemma:300m` via Ollama, vetores normalizados (L2).
   A coleção usa distância de cosseno.
3. **Recuperação:** busca os `FETCH_K` melhores candidatos, filtra por
   `MIN_SCORE` e devolve `TOP_K`. O MMR é opcional (`USE_MMR=true`); em bases
   pequenas ele pode demover o trecho que contém a resposta.
4. **Prompt:** contexto numerado com fonte/seção/página; o modelo é instruído a
   citar `[n]`, não inventar e admitir quando não sabe.
5. **Agente:** o grafo decide entre conversa direta e consulta à base; com
   `--self-check`, um nó avalia se o contexto basta e reescreve a busca uma vez.
6. **Abstenção:** sem contexto recuperado, a resposta é fixa e explícita — evita
   alucinação de um modelo pequeno.

## Desempenho nesta máquina

Medições aproximadas neste ambiente (Pentium B960, 2 núcleos, sem GPU):

| Etapa | Tempo |
| --- | --- |
| Carregar `embeddinggemma:300m` | ~10–30 s |
| Embedding de 1 chunk (~300 caracteres) | ~10–15 s |
| Indexar 30 chunks (modelo quente) | ~7 min |
| Carregar o LLM (primeira vez) | ~90 s |
| Resposta com 1 trecho de contexto | ~15–70 s |
| Resposta com 3 trechos de contexto | ~30 s–2,5 min |

O custo dominante é o *prefill* do prompt (o modelo lê o contexto antes de
responder). Se estiver lento demais, reduza `TOP_K` para 1–2 e `CHUNK_SIZE` para
600; se tiver GPU, aumente `TOP_K` sem medo.

Se a indexação for interrompida, `python ingest.py --skip-existing` retoma sem
re-embeddar os arquivos que já estão completos.

Sugestões para acelerar/melhorar:

- **Qualidade da resposta:** `ollama pull qwen2.5:3b-instruct` e
  `LLM_MODEL=qwen2.5:3b-instruct` (mais lento, porém melhor).
- **Tool calling confiável:** `llama3.2:3b` ou `qwen2.5:7b-instruct`.
- **Indexação mais rápida:** mantenha `embeddinggemma:300m`; `nomic-embed-text`
  é ainda mais leve, mas menos preciso em PT-BR. `bge-m3` tem mais qualidade,
  porém usa 1,2 GB e é ~2x mais lento. Trocar o modelo de embeddings exige
  `python ingest.py --reset`.
- **Grandes bases:** reduza `FETCH_K`, aumente `CHUNK_SIZE` e considere um
  reranker (`bge-reranker`) em uma segunda etapa.

## Estrutura

```
Rag_qwen2.5/
├── DOCUMENTACAO.md        # documentação completa ponta a ponta
├── docs/                  # seus documentos (exemplos incluídos)
├── eval/
│   ├── questions.jsonl    # gabarito de avaliação
│   └── report.json        # gerado por evaluate.py
├── chroma_db/             # índice persistente (gerado)
├── rag/
│   ├── config.py
│   ├── llm.py             # embeddings + ChatOllama
│   ├── loader.py          # PDF/MD/TXT + chunking
│   ├── store.py           # ChromaDB
│   ├── retriever.py       # busca + MMR
│   ├── prompts.py
│   ├── engine.py          # pipeline RAG
│   ├── tools.py           # ferramentas do agente
│   ├── agent.py           # grafo LangGraph + ReAct
│   └── evaluation.py
├── ingest.py
├── ask.py
├── agent.py
├── evaluate.py
├── requirements.txt
├── .env.example
└── Makefile
```

## Adicionando seus documentos

1. Copie os arquivos para `docs/` (subpastas são permitidas).
2. Rode `python ingest.py` (ou `--reset` se mudou o chunking/embedding).
3. Use `python ingest.py --prune` para remover do índice arquivos apagados.

PDFs escaneados (imagem) não têm texto extraível; precisariam de OCR, que não
está incluído.

## Limitações

- Sem OCR, sem reranker e sem busca híbrida (BM25) nesta versão.
- Índice e checkpoints são locais e de usuário único.
- O histórico do agente `graph` fica em memória: reiniciar o processo zera as
  conversas (o índice em `chroma_db/` permanece).
- Modelos pequenos (1,5B) erram mais, citam menos e às vezes ignoram instruções.
  A avaliação serve justamente para medir isso antes de trocar de modelo.

## Solução de problemas

| Sintoma | Causa provável / solução |
| --- | --- |
| `Falha ao gerar embeddings ... Connection refused` | Ollama não está rodando: `ollama serve` |
| `model ... not found` | `ollama pull embeddinggemma:300m` / `ollama pull qwen2.5:1.5b-instruct` |
| `A base está vazia` | rode `python ingest.py` |
| Primeira resposta muito lenta | carregamento do modelo; chamadas seguintes são mais rápidas |
| `--react` responde sem usar ferramentas | modelo sem tool calling nativo; use `graph` ou um modelo maior |
| Respostas genéricas/erradas | troque `LLM_MODEL`, aumente `TOP_K` ou reindexe com chunks menores |
| Erro de lock no ChromaDB | feche outros processos que usam `chroma_db/` |

## Próximos passos sugeridos

- Reranker local (`bge-reranker-v2-m3`) sobre os candidatos do MMR.
- Busca híbrida (BM25 + vetorial) para nomes, códigos e siglas.
- Interface web (Streamlit/FastAPI) reaproveitando `RAGEngine` e `KnowledgeAgent`.
- Persistir checkpoints do agente (SQLite) e citações clicáveis.
