# Auditoria Automática de Documentos Financeiros e Assistente de IA

[English](README.md) | **Português**

Pipeline automatizado de ponta a ponta e aplicação web interativa para geração sintética de documentos financeiros brasileiros em PDF, extração multimodal estruturada via Google Gemini, auditoria determinística matemática e fiscal (Módulo 11) e assistente RAG com citação exata de página.

## Visão Geral

Fluxos de auditoria financeira perdem confiabilidade quando modelos de linguagem são encarregados de fazer contas ou validar cadastros fiscais diretamente. Este projeto separa a extração probabilística da verificação determinística:

1. **Gerador de Documentos Sintéticos (`src/generator`):** Gera 18 PDFs financeiros brasileiros divididos em três categorias — notas fiscais de serviço (`service_invoice`), extratos bancários corporativos (`bank_statement`) e recibos digitalizados (`scanned_receipt`) com ruído visual e inclinação — acompanhados de um gabarito (`data/ground_truth/ground_truth.json`) com falhas propositais de soma e cadastro.
2. **Extração Multimodal Estruturada (`src/extraction`):** Utiliza o SDK oficial `google-genai` com seleção dinâmica de modelo, processamento paralelo em lotes (`max_concurrency=3`), baixa latência (`thinking` desativado, `temperature=0.0`) e rastreamento de página.
3. **Auditor Matemático e Fiscal Determinístico (`src/auditor`):** Executa conferências com precisão `Decimal` exata (soma de itens, totais de notas e conciliação de saldos em extratos) e validação pelo algoritmo Módulo 11 para CNPJ e CPF, comparando os resultados com o gabarito (Precision, Recall e F1-Score).
4. **Motor de Consulta RAG Fundamentado (`src/rag`):** Constrói um banco vetorial local em NumPy com similaridade de cosseno sobre os trechos auditados e emite pareceres em linguagem natural com citações clicáveis de arquivo e página.
5. **Interface Web Bilíngue e API REST (`src/api`):** Servidor FastAPI com progresso em tempo real via Server-Sent Events (SSE), configuração da chave de API pela interface, visualização direta de PDFs na página citada (`#page=N`) e alternância instantânea entre Português e Inglês.

## Estrutura do Projeto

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
├── .env                   # Variáveis de ambiente locais (ignorado no Git)
├── LICENSE                # Licença MIT
├── README.md              # Documentação principal em Inglês
└── README.pt-BR.md        # Documentação em Português
```

## Principais Endpoints da API

| Método | Endpoint | Descrição |
| :--- | :--- | :--- |
| `GET` | `/` | Interface web interativa bilíngue |
| `GET` | `/health` | Status do serviço, artefatos gerados e configuração da chave de API |
| `GET` | `/audit/summary` | Relatório consolidado da auditoria e métricas Precision/Recall/F1 |
| `GET` | `/audit/documents` | Lista documentos auditados com filtros por `status` (`PASS`/`FAIL`) e `doc_type` |
| `GET` | `/audit/documents/{doc_id}` | Constatações determinísticas de um documento específico |
| `POST` | `/rag/query` | Consulta em linguagem natural fundamentada nas páginas auditadas |
| `GET` | `/docs` | Documentação interativa OpenAPI (Swagger) |

## Como Executar

1. Crie e ative um ambiente virtual Python e instale as dependências do projeto (`fastapi`, `uvicorn`, `google-genai`, `pydantic`, `python-dotenv`, `numpy` e as bibliotecas de geração/renderização de PDF).
2. Configure `GEMINI_API_KEY` em um arquivo `.env` na raiz do projeto ou informe a chave diretamente no painel superior da interface web ao iniciar.
3. Inicie o servidor com o Uvicorn apontando para `src.api.main:app` em `127.0.0.1:8000` e acesse `http://127.0.0.1:8000/` no navegador.

## Autor e Licença

Desenvolvido por **Jefferson Nhan** — [GitHub](https://github.com/JeffeGN) | [LinkedIn](https://www.linkedin.com/in/jefferson-nhan/)  
Licenciado sob a [Licença MIT](LICENSE).
