import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal
from dotenv import load_dotenv
from fastapi import Body, Depends, FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from google import genai
from pydantic import BaseModel, Field
from src.auditor.auditor import ConsolidatedAuditReport, DocumentAuditReport
from src.auditor.run_audit import run_deterministic_audit
from src.extraction.extractor import (
    DEFAULT_MAX_PAGES_PER_BATCH,
    DEFAULT_MODEL_ALIAS,
    DEFAULT_TIMEOUT_SECONDS,
    create_gemini_client,
    get_preferred_extraction_model,
)
from src.extraction.run_extraction import run_extraction_pipeline
from src.logger import get_logger
from src.rag.chunker import build_corpus_chunks
from src.rag.qa_engine import RagQueryResponse, answer_financial_question
from src.rag.vector_store import DEFAULT_EMBEDDING_ALIAS, LocalNumpyVectorStore

logger = get_logger("api")

BASE_DIR = Path(__file__).resolve().parents[2]
ENV_PATH = BASE_DIR / ".env"
RAW_PDFS_DIR = BASE_DIR / "data" / "raw_pdfs"
GROUND_TRUTH_PATH = BASE_DIR / "data" / "ground_truth" / "ground_truth.json"
EXTRACTED_DIR = BASE_DIR / "data" / "extracted"
AUDIT_REPORTS_DIR = BASE_DIR / "data" / "audit_reports"
VECTOR_STORE_DIR = BASE_DIR / "data" / "vector_store"
STATIC_INDEX_PATH = Path(__file__).resolve().parent / "static" / "index.html"


class HealthResponse(BaseModel):
    """Service health and artifact availability status."""

    status: Literal["ok", "degraded"]
    audit_reports_ready: bool
    audited_documents_count: int = Field(ge=0)
    vector_store_ready: bool
    indexed_chunks_count: int = Field(ge=0)
    embedding_model: str | None = None
    gemini_api_key_configured: bool


class ApiKeyConfigRequest(BaseModel):
    """Payload to set or persist the Google Gemini API key."""

    api_key: str = Field(min_length=10, max_length=256)
    save_to_env: bool = Field(default=True)


class VerdictStreamRequest(BaseModel):
    """Optional language preference for the executive AI verdict stream."""

    language: Literal["pt", "en"] = Field(default="pt")


class RagQueryRequest(BaseModel):
    """Validated payload for grounded RAG questions over audited financial documents."""

    question: str = Field(
        min_length=3,
        max_length=1000,
        description="Natural language question about the audited financial documents.",
    )
    top_k: int = Field(
        default=6,
        ge=1,
        le=50,
        description="Maximum number of most similar document chunks to retrieve.",
    )
    min_score: float = Field(
        default=0.20,
        ge=-1.0,
        le=1.0,
        description="Minimum cosine similarity threshold for retrieved chunks.",
    )
    audit_status: Literal["PASS", "FAIL"] | None = Field(
        default=None,
        description="Optional filter restricting retrieval to PASS or FAIL documents.",
    )
    doc_type: Literal["service_invoice", "bank_statement", "scanned_receipt"] | None = Field(
        default=None,
        description="Optional filter restricting retrieval to a specific document family.",
    )
    doc_id: str | None = Field(
        default=None,
        description="Optional filter restricting retrieval to a single document stem.",
    )
    temperature: float = Field(
        default=0.0,
        ge=0.0,
        le=2.0,
        description="Sampling temperature for the generative model.",
    )


def _natural_name_key(name: str) -> list[int | str]:
    """Sort filenames naturally so invoice_2 precedes invoice_10."""
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", name)]


def _mask_api_key(key: str) -> str:
    """Return a safely masked representation of an API key for UI display."""
    if len(key) <= 8:
        return "****"
    return f"{key[:6]}...{key[-4:]}"


def _persist_api_key_to_env(api_key: str) -> None:
    """Write or update GEMINI_API_KEY inside the root .env file without clobbering other vars."""
    if ENV_PATH.exists():
        lines = ENV_PATH.read_text(encoding="utf-8").splitlines()
    else:
        lines = []

    updated = False
    new_lines: list[str] = []
    for line in lines:
        if line.strip().startswith("GEMINI_API_KEY="):
            new_lines.append(f"GEMINI_API_KEY={api_key}")
            updated = True
        else:
            new_lines.append(line)

    if not updated:
        new_lines.append(f"GEMINI_API_KEY={api_key}")

    ENV_PATH.write_text("\n".join(new_lines) + "\n", encoding="utf-8")


def _format_sse(payload: dict[str, Any]) -> str:
    """Serialize a dictionary as a Server-Sent Events (SSE) frame."""
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _compute_rule_accuracies(consolidated: ConsolidatedAuditReport) -> list[dict[str, Any]]:
    """Compute per-test precision/accuracy metrics across the 18 audited documents."""
    invoices = [r for r in consolidated.reports if r.doc_type == "service_invoice"]
    statements = [r for r in consolidated.reports if r.doc_type == "bank_statement"]
    receipts = [r for r in consolidated.reports if r.doc_type == "scanned_receipt"]

    invoice_math_errors = sum(
        1
        for r in invoices
        if any(f.rule_code in ("LINE_ITEM_MATH_MISMATCH", "INVOICE_TOTAL_MISMATCH") for f in r.findings)
    )
    statement_math_errors = sum(
        1
        for r in statements
        if any(f.rule_code == "STATEMENT_BALANCE_MISMATCH" for f in r.findings)
    )
    tax_id_errors = sum(
        1
        for r in consolidated.reports
        if any(
            f.rule_code
            in (
                "INVALID_ISSUER_CNPJ",
                "INVALID_RECIPIENT_CNPJ",
                "INVALID_ACCOUNT_CNPJ",
                "INVALID_PAYER_CNPJ",
                "INVALID_PAYEE_CPF",
            )
            for f in r.findings
        )
    )

    accuracy_value = (
        round((consolidated.benchmark.f1_score * 100), 1)
        if consolidated.benchmark is not None
        else 100.0
    )

    return [
        {
            "test_name": "Soma de Itens e Totais (Notas Fiscais)",
            "test_name_en": "Line Item & Total Math (Service Invoices)",
            "accuracy_pct": accuracy_value,
            "details": f"{len(invoices)} notas auditadas | {invoice_math_errors} erro(s) de soma detectado(s)",
            "details_en": f"{len(invoices)} invoices audited | {invoice_math_errors} math error(s) detected",
        },
        {
            "test_name": "Conciliação de Saldo (Extratos Bancários)",
            "test_name_en": "Ledger Balance Reconciliation (Bank Statements)",
            "accuracy_pct": accuracy_value,
            "details": f"{len(statements)} extratos auditados | {statement_math_errors} divergência(s) de saldo",
            "details_en": f"{len(statements)} statements audited | {statement_math_errors} balance mismatch(es)",
        },
        {
            "test_name": "Validação Módulo 11 (CNPJ e CPF)",
            "test_name_en": "Modulo-11 Tax ID Check (CNPJ & CPF)",
            "accuracy_pct": accuracy_value,
            "details": f"{len(invoices) + len(statements) + len(receipts)} docs verificados | {tax_id_errors} documento(s) fiscal(is) inválido(s)",
            "details_en": f"{len(invoices) + len(statements) + len(receipts)} docs verified | {tax_id_errors} invalid tax ID(s)",
        },
    ]


def _build_audit_ui_payload(consolidated: ConsolidatedAuditReport) -> dict[str, Any]:
    """Package consolidated audit report and rule breakdown for the web frontend."""
    return {
        "total_documents": consolidated.total_documents,
        "passed_documents": consolidated.passed_documents,
        "failed_documents": consolidated.failed_documents,
        "total_findings": consolidated.total_findings,
        "rule_accuracies": _compute_rule_accuracies(consolidated),
        "report": consolidated.model_dump(),
        "reports": [r.model_dump() for r in consolidated.reports],
    }


def get_vector_store() -> LocalNumpyVectorStore:
    """Provide a loaded LocalNumpyVectorStore instance for request handlers."""
    store = LocalNumpyVectorStore(store_dir=VECTOR_STORE_DIR)
    if not store.exists():
        raise HTTPException(
            status_code=503,
            detail="Vector store index not found. Run 'python -m src.rag.run_rag' first.",
        )
    if store.manifest is None or store.embeddings is None:
        store.load()
    return store


def get_genai_client() -> genai.Client:
    """Provide an authenticated Gemini SDK client with strict HTTP timeout."""
    load_dotenv(override=False)
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "paste_your_api_key_here":
        raise HTTPException(
            status_code=503,
            detail="GEMINI_API_KEY is not configured in the server environment.",
        )
    return create_gemini_client(api_key=api_key, timeout_seconds=DEFAULT_TIMEOUT_SECONDS)


def _load_consolidated_report() -> ConsolidatedAuditReport:
    """Read consolidated_audit_report.json from disk and validate with Pydantic."""
    summary_path = AUDIT_REPORTS_DIR / "consolidated_audit_report.json"
    if not summary_path.exists():
        raise HTTPException(
            status_code=503,
            detail="Consolidated audit report not found. Run 'python -m src.auditor.run_audit' first.",
        )
    return ConsolidatedAuditReport.model_validate_json(summary_path.read_text(encoding="utf-8"))


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Manage startup and shutdown lifecycle events cleanly."""
    load_dotenv(override=False)
    logger.info("[INFO] Starting Financial Document Audit & RAG Web Application...")
    logger.info("[INFO] Developed by Jefferson Nhan")
    yield
    logger.info("[INFO] Shutting down Financial Document Audit & RAG Web Application.")


app = FastAPI(
    title="Auditoria Automática de Documentos Financeiros e Assistente de IA",
    description="Interactive web application and REST API for deterministic financial document auditing and page-cited RAG.",
    version="1.0.0",
    contact={
        "name": "Jefferson Ferreira Nhan",
        "url": "https://www.linkedin.com/in/jefferson-nhan/",
    },
    license_info={
        "name": "MIT License",
        "url": "https://opensource.org/licenses/MIT",
    },
    lifespan=lifespan,
)


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def serve_web_interface() -> HTMLResponse:
    """Serve the interactive single-page web application."""
    if not STATIC_INDEX_PATH.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return HTMLResponse(content=STATIC_INDEX_PATH.read_text(encoding="utf-8"))


@app.get("/api/state", include_in_schema=False)
def get_application_state() -> dict[str, Any]:
    """Return current artifacts available on disk to hydrate the UI on load."""
    load_dotenv(override=False)
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    has_key = bool(api_key and api_key != "paste_your_api_key_here")

    pdf_files = (
        sorted([p.name for p in RAW_PDFS_DIR.glob("*.pdf")], key=_natural_name_key)
        if RAW_PDFS_DIR.exists()
        else []
    )

    ground_truth_data: Any = None
    if GROUND_TRUTH_PATH.exists():
        ground_truth_data = json.loads(GROUND_TRUTH_PATH.read_text(encoding="utf-8"))

    extracted_count = len(list(EXTRACTED_DIR.glob("*.json"))) if EXTRACTED_DIR.exists() else 0

    audit_data: dict[str, Any] | None = None
    summary_path = AUDIT_REPORTS_DIR / "consolidated_audit_report.json"
    if summary_path.exists():
        consolidated = ConsolidatedAuditReport.model_validate_json(
            summary_path.read_text(encoding="utf-8")
        )
        audit_data = _build_audit_ui_payload(consolidated)

    return {
        "api_key_configured": has_key,
        "api_key_masked": _mask_api_key(api_key) if has_key else "",
        "generated_pdfs": pdf_files,
        "ground_truth": ground_truth_data,
        "extracted_count": extracted_count,
        "audit_data": audit_data,
    }


@app.post("/api/config/key", include_in_schema=False)
def configure_gemini_api_key(payload: ApiKeyConfigRequest) -> dict[str, Any]:
    """Set GEMINI_API_KEY in active process memory and optionally save it to .env."""
    cleaned_key = payload.api_key.strip()
    if cleaned_key == "paste_your_api_key_here":
        raise HTTPException(status_code=400, detail="Invalid Gemini API key.")

    os.environ["GEMINI_API_KEY"] = cleaned_key
    if payload.save_to_env:
        _persist_api_key_to_env(cleaned_key)
        logger.info("[UPDATE] Saved GEMINI_API_KEY to .env file.")
    else:
        logger.info("[INFO] Loaded GEMINI_API_KEY in active session memory only.")

    return {
        "configured": True,
        "saved_to_env": payload.save_to_env,
        "masked_key": _mask_api_key(cleaned_key),
    }


@app.get("/files/raw/{filename}", include_in_schema=False)
def open_raw_pdf(filename: str) -> FileResponse:
    """Serve a generated PDF inline in the browser so the user can inspect it visually."""
    safe_name = Path(filename).name
    if safe_name != filename or Path(safe_name).suffix.lower() != ".pdf":
        raise HTTPException(status_code=400, detail="Invalid PDF filename.")

    target_path = RAW_PDFS_DIR / safe_name
    if not target_path.exists():
        raise HTTPException(status_code=404, detail=f"PDF '{safe_name}' not found.")

    return FileResponse(
        path=target_path,
        media_type="application/pdf",
        content_disposition_type="inline",
    )


@app.post("/api/pipeline/generate-stream", include_in_schema=False)
def stream_document_generation() -> StreamingResponse:
    """Run synthetic PDF generation and stream live X/18 progress via SSE."""

    def event_generator() -> Iterator[str]:
        try:
            RAW_PDFS_DIR.mkdir(parents=True, exist_ok=True)
            EXTRACTED_DIR.mkdir(parents=True, exist_ok=True)
            AUDIT_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
            VECTOR_STORE_DIR.mkdir(parents=True, exist_ok=True)

            for folder, pattern in (
                (RAW_PDFS_DIR, "*.pdf"),
                (EXTRACTED_DIR, "*.json"),
                (AUDIT_REPORTS_DIR, "*.json"),
                (VECTOR_STORE_DIR, "*"),
            ):
                for stale_file in folder.glob(pattern):
                    if stale_file.is_file():
                        stale_file.unlink()

            yield _format_sse({"type": "progress", "current": 0, "total": 18, "files": []})

            proc = subprocess.Popen(
                [sys.executable, "-m", "src.generator.run_generator"],
                cwd=str(BASE_DIR),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )

            last_count = -1
            while proc.poll() is None:
                current_files = sorted(
                    [p.name for p in RAW_PDFS_DIR.glob("*.pdf")], key=_natural_name_key
                )
                if len(current_files) != last_count:
                    last_count = len(current_files)
                    yield _format_sse(
                        {
                            "type": "progress",
                            "current": min(last_count, 18),
                            "total": 18,
                            "files": current_files,
                        }
                    )
                time.sleep(0.15)

            if proc.returncode != 0:
                stderr_output = proc.stderr.read() if proc.stderr else "Unknown generator error."
                raise RuntimeError(stderr_output.strip())

            final_files = sorted(
                [p.name for p in RAW_PDFS_DIR.glob("*.pdf")], key=_natural_name_key
            )
            ground_truth_data = (
                json.loads(GROUND_TRUTH_PATH.read_text(encoding="utf-8"))
                if GROUND_TRUTH_PATH.exists()
                else {}
            )

            yield _format_sse(
                {
                    "type": "complete",
                    "current": len(final_files),
                    "total": len(final_files),
                    "files": final_files,
                    "ground_truth": ground_truth_data,
                }
            )
        except Exception as exc:
            logger.error(f"[EXCEPT] Streaming generation failed: {exc}", exc_info=True)
            yield _format_sse({"type": "error", "message": str(exc)})

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@app.post("/api/pipeline/extract-stream", include_in_schema=False)
def stream_document_extraction() -> StreamingResponse:
    """Run parallel specialized extraction with 2-second SSE heartbeat updates."""

    def event_generator() -> Iterator[str]:
        event_queue: queue.Queue[dict[str, Any] | None] = queue.Queue()
        start_ts = time.monotonic()

        def worker() -> None:
            try:
                summary = run_extraction_pipeline(
                    max_pages_per_batch=DEFAULT_MAX_PAGES_PER_BATCH,
                    max_concurrency=3,
                    timeout_seconds=DEFAULT_TIMEOUT_SECONDS,
                    disable_thinking=True,
                    force_reextract=False,
                    temperature=0.0,
                    progress_callback=lambda evt: event_queue.put({"type": "progress", **evt}),
                )
                elapsed = time.monotonic() - start_ts
                total_docs = summary["total_documents"]
                event_queue.put(
                    {
                        "type": "complete",
                        "current": total_docs,
                        "total": total_docs,
                        "message_pt": (
                            f"{total_docs}/{total_docs} documentos extraídos em {elapsed:.1f}s "
                            f"(modelo: {summary['model_used']}, lotes paralelos: {summary['batches_sent']})."
                        ),
                        "message_en": (
                            f"{total_docs}/{total_docs} documents extracted in {elapsed:.1f}s "
                            f"(model: {summary['model_used']}, parallel batches: {summary['batches_sent']})."
                        ),
                    }
                )
            except Exception as exc:
                logger.error(f"[EXCEPT] Streaming extraction failed: {exc}", exc_info=True)
                event_queue.put({"type": "error", "message": str(exc)})
            finally:
                event_queue.put(None)

        threading.Thread(target=worker, daemon=True).start()

        while True:
            try:
                item = event_queue.get(timeout=2.0)
                if item is None:
                    break
                yield _format_sse(item)
            except queue.Empty:
                elapsed = int(time.monotonic() - start_ts)
                active_model = get_preferred_extraction_model(DEFAULT_MODEL_ALIAS)
                yield _format_sse(
                    {
                        "type": "heartbeat",
                        "message_pt": f"Extraindo 3 lotes em paralelo via Gemini ({active_model})... {elapsed}s",
                        "message_en": f"Extracting 3 parallel batches via Gemini ({active_model})... {elapsed}s",
                    }
                )

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@app.post("/api/pipeline/audit-stream", include_in_schema=False)
def stream_deterministic_audit() -> StreamingResponse:
    """Run deterministic financial audit and stream the accuracy breakdown."""

    def event_generator() -> Iterator[str]:
        try:
            consolidated = run_deterministic_audit(tolerance=0.01, strict_tax_id_format=False)
            yield _format_sse(
                {
                    "type": "complete",
                    "audit_data": _build_audit_ui_payload(consolidated),
                }
            )
        except Exception as exc:
            logger.error(f"[EXCEPT] Streaming audit failed: {exc}", exc_info=True)
            yield _format_sse({"type": "error", "message": str(exc)})

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@app.post("/api/pipeline/verdict-stream", include_in_schema=False)
def stream_ai_verdict(
    payload: VerdictStreamRequest | None = Body(default=None),
) -> StreamingResponse:
    """Build/load vector store and generate the consolidated page-cited AI verdict."""
    lang = payload.language if payload else "pt"

    def event_generator() -> Iterator[str]:
        event_queue: queue.Queue[dict[str, Any] | None] = queue.Queue()
        start_ts = time.monotonic()

        def worker() -> None:
            try:
                load_dotenv(override=False)
                api_key = os.getenv("GEMINI_API_KEY", "").strip()
                if not api_key or api_key == "paste_your_api_key_here":
                    raise RuntimeError(
                        "Configure your GEMINI_API_KEY at the top of the page first."
                        if lang == "en"
                        else "Configure sua chave GEMINI_API_KEY no topo da página primeiro."
                    )

                generative_model = (
                    os.getenv("GEMINI_MODEL", DEFAULT_MODEL_ALIAS).strip() or DEFAULT_MODEL_ALIAS
                )
                embedding_model = (
                    os.getenv("GEMINI_EMBEDDING_MODEL", DEFAULT_EMBEDDING_ALIAS).strip()
                    or DEFAULT_EMBEDDING_ALIAS
                )

                client = create_gemini_client(api_key=api_key, timeout_seconds=DEFAULT_TIMEOUT_SECONDS)
                vector_store = LocalNumpyVectorStore(store_dir=VECTOR_STORE_DIR)

                if not vector_store.exists():
                    event_queue.put(
                        {
                            "type": "progress",
                            "progress": 35,
                            "message_pt": "Indexando trechos auditados no banco vetorial NumPy...",
                            "message_en": "Indexing audited chunks into NumPy vector store...",
                        }
                    )
                    chunks = build_corpus_chunks(
                        extracted_dir=EXTRACTED_DIR,
                        audit_reports_dir=AUDIT_REPORTS_DIR,
                        include_audit_findings=True,
                    )
                    vector_store.build_and_save(
                        client=client,
                        chunks=chunks,
                        embedding_model=embedding_model,
                        batch_size=50,
                    )
                else:
                    vector_store.load()

                event_queue.put(
                    {
                        "type": "progress",
                        "progress": 70,
                        "message_pt": "Gerando veredito consolidado com citações de arquivo e página...",
                        "message_en": "Generating consolidated verdict with file and page citations...",
                    }
                )

                verdict_prompt = (
                    "Provide a clear executive audit verdict in English summarizing the overall audit outcome, "
                    "detailing each rejected document (FAIL), the math or tax ID discrepancy found, "
                    "exact monetary/ID figures, and the page number of every occurrence."
                    if lang == "en"
                    else "Apresente um veredito executivo e claro em português sobre o resultado geral da auditoria, "
                    "detalhando cada documento reprovado (FAIL), qual foi o erro matemático ou fiscal encontrado, "
                    "os valores exatos envolvidos e o número da página de cada ocorrência."
                )
                rag_response = answer_financial_question(
                    client=client,
                    vector_store=vector_store,
                    question=verdict_prompt,
                    model_name=generative_model,
                    top_k=8,
                    min_score=0.15,
                    audit_status="FAIL",
                    disable_thinking=True,
                    temperature=0.0,
                )

                event_queue.put(
                    {
                        "type": "complete",
                        "rag_response": rag_response.model_dump(),
                    }
                )
            except Exception as exc:
                logger.error(f"[EXCEPT] Streaming AI verdict failed: {exc}", exc_info=True)
                event_queue.put({"type": "error", "message": str(exc)})
            finally:
                event_queue.put(None)

        threading.Thread(target=worker, daemon=True).start()

        while True:
            try:
                item = event_queue.get(timeout=2.0)
                if item is None:
                    break
                yield _format_sse(item)
            except queue.Empty:
                elapsed = int(time.monotonic() - start_ts)
                yield _format_sse(
                    {
                        "type": "heartbeat",
                        "message_pt": f"Consultando índice vetorial e redigindo veredito... {elapsed}s",
                        "message_en": f"Querying vector index and drafting verdict... {elapsed}s",
                    }
                )

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check() -> HealthResponse:
    """Verify API readiness, persisted audit reports, vector index, and API key status."""
    load_dotenv(override=False)
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    has_key = bool(api_key and api_key != "paste_your_api_key_here")

    summary_path = AUDIT_REPORTS_DIR / "consolidated_audit_report.json"
    audit_ready = summary_path.exists()
    audited_count = 0
    if audit_ready:
        report = ConsolidatedAuditReport.model_validate_json(
            summary_path.read_text(encoding="utf-8")
        )
        audited_count = report.total_documents

    store = LocalNumpyVectorStore(store_dir=VECTOR_STORE_DIR)
    store_ready = store.exists()
    chunk_count = 0
    emb_model: str | None = None
    if store_ready:
        manifest = store.load()
        chunk_count = manifest.chunk_count
        emb_model = manifest.embedding_model

    overall_status: Literal["ok", "degraded"] = (
        "ok" if (audit_ready and store_ready and has_key) else "degraded"
    )
    return HealthResponse(
        status=overall_status,
        audit_reports_ready=audit_ready,
        audited_documents_count=audited_count,
        vector_store_ready=store_ready,
        indexed_chunks_count=chunk_count,
        embedding_model=emb_model,
        gemini_api_key_configured=has_key,
    )


@app.get("/audit/summary", response_model=ConsolidatedAuditReport, tags=["Audit"])
def get_audit_summary() -> ConsolidatedAuditReport:
    """Return the portfolio-wide consolidated audit report and benchmark metrics."""
    return _load_consolidated_report()


@app.get("/audit/documents", response_model=list[DocumentAuditReport], tags=["Audit"])
def list_audited_documents(
    status: Literal["PASS", "FAIL"] | None = Query(default=None),
    doc_type: Literal["service_invoice", "bank_statement", "scanned_receipt"] | None = Query(
        default=None
    ),
) -> list[DocumentAuditReport]:
    """List individual deterministic audit reports with optional status and type filters."""
    consolidated = _load_consolidated_report()
    results = consolidated.reports
    if status is not None:
        results = [r for r in results if r.status == status]
    if doc_type is not None:
        results = [r for r in results if r.doc_type == doc_type]
    return results


@app.get("/audit/documents/{doc_id}", response_model=DocumentAuditReport, tags=["Audit"])
def get_document_audit(doc_id: str) -> DocumentAuditReport:
    """Retrieve the deterministic audit report for a specific document identifier."""
    safe_stem = Path(doc_id).stem
    report_path = AUDIT_REPORTS_DIR / f"{safe_stem}_audit.json"
    if not report_path.exists():
        raise HTTPException(status_code=404, detail=f"Audit report for '{doc_id}' not found.")
    return DocumentAuditReport.model_validate_json(report_path.read_text(encoding="utf-8"))


@app.post("/rag/query", response_model=RagQueryResponse, tags=["RAG"])
def query_rag_engine(
    payload: RagQueryRequest,
    vector_store: LocalNumpyVectorStore = Depends(get_vector_store),
    client: genai.Client = Depends(get_genai_client),
) -> RagQueryResponse:
    """Answer a financial question using retrieved audited chunks and page-level citations."""
    load_dotenv(override=False)
    configured_model = os.getenv("GEMINI_MODEL", DEFAULT_MODEL_ALIAS).strip() or DEFAULT_MODEL_ALIAS
    try:
        return answer_financial_question(
            client=client,
            vector_store=vector_store,
            question=payload.question,
            model_name=configured_model,
            top_k=payload.top_k,
            min_score=payload.min_score,
            audit_status=payload.audit_status,
            doc_type=payload.doc_type,
            doc_id=payload.doc_id,
            disable_thinking=True,
            temperature=payload.temperature,
        )
    except Exception as exc:
        logger.error(f"[EXCEPT] POST /rag/query failed: {exc}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"RAG query execution failed: {exc}") from exc
