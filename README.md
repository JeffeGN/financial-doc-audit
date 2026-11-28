# Financial Document Audit & AI Assistant

**English** | [Português](README.pt-BR.md)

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
├── .env                   # Local environment variables (not committed)
├── LICENSE                # MIT License
├── README.md              # English documentation (default landing page)
└── README.pt-BR.md        # Portuguese documentation
```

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

## Running the Application

1. Create and activate a Python virtual environment, then install the project dependencies (`fastapi`, `uvicorn`, `google-genai`, `pydantic`, `python-dotenv`, `numpy`, and PDF generation/rendering libraries).
2. Configure `GEMINI_API_KEY` in a `.env` file at the project root or paste it directly in the web interface after startup.
3. Start the server with Uvicorn targeting `src.api.main:app` on `127.0.0.1:8000` and open `http://127.0.0.1:8000/` in your browser.

## Author & License

Developed by **Jefferson Nhan** — [GitHub](https://github.com/JeffeGN) | [LinkedIn](https://www.linkedin.com/in/jefferson-nhan/)  
Licensed under the [MIT License](LICENSE).
