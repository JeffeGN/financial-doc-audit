# Financial Document Audit & AI Assistant

<details>
<summary><strong>🇧🇷 Ler em Português (Clique para expandir)</strong></summary>

## Auditoria Automática de Documentos Financeiros e Assistente de IA

Pipeline automatizado de ponta a ponta e aplicação web interativa para geração sintética de documentos financeiros brasileiros em PDF, extração multimodal estruturada via Google Gemini, auditoria determinística matemática e fiscal (Módulo 11) e assistente RAG com citação exata de página.

### Visão Geral

Fluxos de auditoria financeira perdem confiabilidade quando modelos de linguagem são encarregados de fazer contas ou validar cadastros fiscais diretamente. Este projeto separa a extração probabilística da verificação determinística:

1. **Gerador de Documentos Sintéticos (`src/generator`):** Gera 18 PDFs financeiros brasileiros divididos em três categorias — notas fiscais de serviço (`service_invoice`), extratos bancários corporativos (`bank_statement`) e recibos digitalizados (`scanned_receipt`) com ruído visual e inclinação — acompanhados de um gabarito (`data/ground_truth/ground_truth.json`) com falhas propositais de soma e cadastro.
2. **Extração Multimodal Estruturada (`src/extraction`):** Utiliza o SDK oficial `google-genai` com seleção dinâmica de modelo, processamento paralelo em lotes (`max_concurrency=3`), baixa latência (`thinking` desativado, `temperature=0.0`) e rastreamento de página.
3. **Auditor Matemático e Fiscal Determinístico (`src/auditor`):** Executa conferências com precisão `Decimal` exata (soma de itens, totais de notas e conciliação de saldos em extratos) e validação pelo algoritmo Módulo 11 para CNPJ e CPF, comparando os resultados com o gabarito (Precision, Recall e F1-Score).
4. **Motor de Consulta RAG Fundamentado (`src/rag`):** Constrói um banco vetorial local em NumPy com similaridade de cosseno sobre os trechos auditados e emite pareceres em linguagem natural com citações clicáveis de arquivo e página.
5. **Interface Web Bilíngue e API REST (`src/api`):** Servidor FastAPI com progresso em tempo real via Server-Sent Events (SSE), configuração da chave de API pela interface, visualização direta de PDFs na página citada (`#page=N`) e alternância instantânea entre Português e Inglês.

### Estrutura do Projeto

```text
financial-doc-audit/
├── data/
│   ├── raw_pdfs/          # Documentos PDF gerados
│   ├── ground_truth/      # Gabarito esperado da auditoria (ground_truth.json)
│   ├── extracted/         # Saídas JSON estruturadas extraídas pelo Gemini
│   ├── audit_reports/     # Relatórios determinísticos individuais e consolidado
│   └── vector_store/      # Embeddings locais em NumPy e manifesto de trechos
├── src/
│   ├── api/
│   │   ├── main.py        # Aplicação FastAPI, rotas SSE e endpoints de Auditoria/RAG
│   │   └── static/
│   │       └── index.html # Interface web bilíngue de página única
│   ├── auditor/
│   │   ├── auditor.py     # Regras matemáticas Decimal e validadores Módulo 11 (CNPJ/CPF)
│   │   └── run_audit.py   # Executor da auditoria em lote e cálculo de métricas
│   ├── extraction/
│   │   ├── extractor.py   # Cliente multimodal Gemini e extração em lotes
│   │   └── run_extraction.py
│   ├── generator/
│   │   └── run_generator.py
│   ├── rag/
│   │   ├── chunker.py     # Construtor de trechos por página com status de auditoria
│   │   ├── vector_store.py# Índice vetorial local em NumPy
│   │   ├── qa_engine.py   # Motor de perguntas e respostas com citação de página
│   │   └── run_rag.py
│   └── logger.py          # Logging estruturado no padrão ISO 8601
├── tests/                 # Testes automatizados da API e do auditor
├── .env.example           # Modelo de variáveis de ambiente
├── LICENSE                # Licença MIT
├── README.md              # Documentação bilíngue (Inglês + Português expansível)
├── requirements.txt       # Dependências do projeto
└── run.py                 # Inicializador automático (cria .venv, instala pacotes e abre a UI)
```

### Como Instalar e Executar

#### Opção 1: Inicialização Automática (Dois Cliques ou 1 Comando)

Basta dar **dois cliques** no arquivo `run.py` (no Windows) ou executar no terminal:

```bash
python run.py
```

O script cria automaticamente o ambiente virtual `.venv`, instala todas as dependências do `requirements.txt`, inicia o servidor Uvicorn e abre a aplicação no navegador.

#### Opção 2: Instalação e Execução Manual (Sem o `run.py`)

**No Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

**No Linux / macOS:**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

Após iniciar o servidor, abra `http://127.0.0.1:8000/` no navegador e configure sua chave `GEMINI_API_KEY` pelo painel superior da interface (ou defina-a previamente em um arquivo `.env` na raiz do projeto).

### Principais Endpoints da API

| Método | Endpoint | Descrição |
| :--- | :--- | :--- |
| `GET` | `/` | Interface web interativa bilíngue |
| `GET` | `/health` | Status do serviço, artefatos gerados e configuração da chave de API |
| `GET` | `/audit/summary` | Relatório consolidado da auditoria e métricas Precision/Recall/F1 |
| `GET` | `/audit/documents` | Lista documentos auditados com filtros por `status` (`PASS`/`FAIL`) e `doc_type` |
| `GET` | `/audit/documents/{doc_id}` | Constatações determinísticas de um documento específico |
| `POST` | `/rag/query` | Consulta em linguagem natural fundamentada nas páginas auditadas |
| `GET` | `/docs` | Documentação interativa OpenAPI (Swagger) |

### Autor e Licença

Desenvolvido por **Jefferson Nhan** — [GitHub](https://github.com/JeffeGN) | [LinkedIn](https://www.linkedin.com/in/jefferson-nhan/)  
Licenciado sob a [Licença MIT](LICENSE).

</details>

---

Automated end-to-end pipeline and interactive web application for synthetic Brazilian financial PDF generation, multimodal structured extraction via Google Gemini, deterministic decimal & Modulo-11 tax auditing, and page-cited Retrieval-Augmented Generation (RAG).

## Overview

Financial auditing workflows lose reliability when Large Language Models are asked to perform arithmetic or validate tax identifiers directly. This project separates probabilistic perception from deterministic verification:

1. **Synthetic Dataset Generator (`src/generator`):** Produces 18 Brazilian financial PDFs across three document families—service invoices (`service_invoice`), corporate bank statements (`bank_statement`), and simulated scanned receipts (`scanned_receipt`) with visual noise and skew—alongside a ground-truth manifest (`data/ground_truth/ground_truth.json`) containing intentional math and tax ID anomalies.
2. **Multimodal Structured Extraction (`src/extraction`):** Uses the official `google-genai` SDK with dynamic model resolution, parallel batch processing (`max_concurrency=3`), low-latency settings (`thinking` disabled, `temperature=0.0`), and page-level metadata tracking.
3. **Deterministic Financial & Tax Auditor (`src/auditor`):** Performs exact `Decimal` arithmetic checks (line-item sums, invoice totals, and bank statement ledger reconciliation) and Modulo-11 check-digit validation for Brazilian CNPJ and CPF numbers, benchmarking results against the ground truth (Precision, Recall, and F1-Score).
4. **Grounded RAG Q&A Engine (`src/rag`):** Builds a local NumPy cosine-similarity vector store over audited document chunks and generates natural-language verdicts and answers with clickable page-level PDF citations.
5. **Interactive Bilingual Web UI & REST API (`src/api`):** FastAPI server featuring real-time Server-Sent Events (SSE) progress streaming, in-browser API key management, inline PDF page navigation (`#page=N`), and a live EN / PT-BR interface toggle.

## Project Structure

```text
financial-doc-audit/
├── data/
│   ├── raw_pdfs/          # Generated PDF documents
│   ├── ground_truth/      # Expected audit labels (ground_truth.json)
│   ├── extracted/         # Structured JSON outputs from Gemini
│   ├── audit_reports/     # Deterministic per-document and consolidated reports
│   └── vector_store/      # Local NumPy embeddings and chunk manifest
├── src/
│   ├── api/
│   │   ├── main.py        # FastAPI application, SSE endpoints, and RAG/Audit routes
│   │   └── static/
│   │       └── index.html # Bilingual single-page web interface
│   ├── auditor/
│   │   ├── auditor.py     # Decimal math rules & Modulo-11 CNPJ/CPF validators
│   │   └── run_audit.py   # Batch audit runner and ground-truth benchmarking
│   ├── extraction/
│   │   ├── extractor.py   # Gemini multimodal client and batch extractor
│   │   └── run_extraction.py
│   ├── generator/
│   │   └── run_generator.py
│   ├── rag/
│   │   ├── chunker.py     # Page-aware chunk builder with audit status metadata
│   │   ├── vector_store.py# Local NumPy vector index
│   │   ├── qa_engine.py   # Grounded Q&A engine with page citations
│   │   └── run_rag.py
│   └── logger.py          # ISO 8601 structured logging
├── tests/                 # Automated API and auditor tests
├── .env.example           # Environment variable template
├── LICENSE                # MIT License
├── README.md              # Bilingual documentation (English + expandable Portuguese)
├── requirements.txt       # Project dependencies
└── run.py                 # One-click launcher (creates .venv, installs deps, opens UI)
```

## Installation & Running

### Option 1: One-Click Automatic Launcher (`run.py`)

Double-click `run.py` (on Windows) or run it from your terminal:

```bash
python run.py
```

The launcher automatically creates the `.venv` virtual environment, installs all dependencies listed in `requirements.txt`, starts the Uvicorn server, and opens the web application in your default browser.

### Option 2: Manual Setup & Execution (Without `run.py`)

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

**Linux / macOS:**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

Once the server is running, open `http://127.0.0.1:8000/` in your browser and enter your `GEMINI_API_KEY` in the top configuration panel (or place it inside a `.env` file at the repository root).

## Key API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Interactive bilingual web application |
| `GET` | `/health` | Service health, artifact readiness, and API key status |
| `GET` | `/audit/summary` | Consolidated audit report and Precision/Recall/F1 metrics |
| `GET` | `/audit/documents` | List audited documents with `status` (`PASS`/`FAIL`) and `doc_type` filters |
| `GET` | `/audit/documents/{doc_id}` | Deterministic audit findings for a single document |
| `POST` | `/rag/query` | Ask natural-language questions grounded in audited pages |
| `GET` | `/docs` | Interactive OpenAPI (Swagger) documentation |

## Author & License

Developed by **Jefferson Nhan** — [GitHub](https://github.com/JeffeGN) | [LinkedIn](https://www.linkedin.com/in/jefferson-nhan/)  
Licensed under the [MIT License](LICENSE).