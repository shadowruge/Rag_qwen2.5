PYTHON ?= .venv/bin/python

.PHONY: help install ingest ask agent eval eval-judge reset mcp

help:
	@echo "make install     - instala dependências no .venv"
	@echo "make ingest      - indexa docs/ no ChromaDB"
	@echo "make ask         - pergunta única: make ask Q='...'"
	@echo "make agent       - agente: make agent Q='...'"
	@echo "make eval        - avalia o RAG com eval/questions.jsonl"
	@echo "make eval-judge  - avaliação com juiz LLM (mais lenta)"
	@echo "make reset       - recria o índice do zero"
	@echo "make mcp         - servidor MCP em stdio"

install:
	python3 -m venv .venv
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -r requirements.txt

ingest:
	$(PYTHON) ingest.py

ask:
	$(PYTHON) ask.py "$(Q)"

agent:
	$(PYTHON) agent.py -q "$(Q)"

eval:
	$(PYTHON) evaluate.py

eval-judge:
	$(PYTHON) evaluate.py --judge

mcp:
	$(PYTHON) mcp_server.py

reset:
	$(PYTHON) ingest.py --reset
