import re
import threading
import time
from pathlib import Path
from typing import Any
from google import genai
from google.genai import errors, types
from src.extraction.schemas import (
    BankStatementSchema,
    BatchBankStatementResponse,
    BatchMixedDocumentResponse,
    BatchScannedReceiptResponse,
    BatchServiceInvoiceResponse,
    DocumentFamily,
    ScannedReceiptSchema,
    ServiceInvoiceSchema,
)
from src.logger import get_logger

logger = get_logger("extractor")

DEFAULT_MODEL_ALIAS = "gemini-flash-latest"
DEFAULT_MAX_PAGES_PER_BATCH = 20
DEFAULT_TIMEOUT_SECONDS = 45.0

_MODEL_CACHE_LOCK = threading.Lock()
_CACHED_WORKING_MODEL: str | None = None

EXCLUDED_MODEL_KEYWORDS = (
    "embedding",
    "aqa",
    "imagen",
    "veo",
    "tts",
    "audio",
    "robotics",
    "computer-use",
    "bisect",
    "deep-research",
)

BATCH_EXTRACTION_PROMPT = (
    "You are a precision financial document extraction engine. "
    "You are receiving multiple Brazilian financial PDFs of the same document category. "
    "Each PDF is preceded by a header marker formatted as '--- DOCUMENT FILE: <filename> ---'. "
    "Extract the structured fields for EVERY attached PDF into the 'documents' list, preserving the exact "
    "'source_filename' from its header marker. "
    "Rules: "
    "1) Convert Brazilian currency strings (e.g., 'R$ 1.250,50') into standard floats (1250.50). "
    "2) Convert negative values formatted with parentheses (e.g., '(R$ 410,50)') into negative floats (-410.50). "
    "3) Normalize all dates to ISO 8601 format 'YYYY-MM-DD'. "
    "4) Preserve CNPJ and CPF strings exactly as printed, without correcting check digits. "
    "5) Do not recalculate or alter declared totals; extract the exact numbers printed on each document. "
    "6) Record the exact 1-based page_number relative to each individual PDF (starting at 1 for each file)."
)

BatchResponseT = (
    BatchMixedDocumentResponse
    | BatchServiceInvoiceResponse
    | BatchBankStatementResponse
    | BatchScannedReceiptResponse
)
DocumentPayloadT = ServiceInvoiceSchema | BankStatementSchema | ScannedReceiptSchema

FAMILY_BATCH_SCHEMAS: dict[DocumentFamily, type[BatchResponseT]] = {
    "service_invoice": BatchServiceInvoiceResponse,
    "bank_statement": BatchBankStatementResponse,
    "scanned_receipt": BatchScannedReceiptResponse,
}


def get_preferred_extraction_model(configured_model: str = DEFAULT_MODEL_ALIAS) -> str:
    """Return the cached healthy model if discovered in this session, else the configured alias."""
    with _MODEL_CACHE_LOCK:
        if _CACHED_WORKING_MODEL:
            return _CACHED_WORKING_MODEL
    return configured_model.removeprefix("models/")


def set_cached_working_model(model_name: str) -> None:
    """Memorize a responsive Gemini model in session memory to skip future 404 probes."""
    clean = model_name.removeprefix("models/")
    with _MODEL_CACHE_LOCK:
        global _CACHED_WORKING_MODEL
        _CACHED_WORKING_MODEL = clean


def create_gemini_client(
    api_key: str,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
) -> genai.Client:
    """Instantiate a Gemini SDK client with a strict per-request HTTP timeout."""
    if not 5.0 <= timeout_seconds <= 180.0:
        raise ValueError(f"timeout_seconds must be between 5.0 and 180.0, got {timeout_seconds}")
    timeout_ms = int(timeout_seconds * 1000)
    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=timeout_ms),
    )


def count_pdf_pages(pdf_path: Path) -> int:
    """Count the number of pages inside a PDF file using structural page dictionary markers."""
    raw_bytes = pdf_path.read_bytes()
    page_markers = re.findall(rb"/Type\s*/Page\b", raw_bytes)
    return max(1, len(page_markers))


def classify_document_family(
    pdf_path: Path,
) -> tuple[DocumentFamily, type[DocumentPayloadT]]:
    """Return the document family key and expected payload schema from filename prefix."""
    stem = pdf_path.stem.lower()
    if stem.startswith("invoice_"):
        return ("service_invoice", ServiceInvoiceSchema)
    if stem.startswith("statement_"):
        return ("bank_statement", BankStatementSchema)
    if stem.startswith("receipt_scan_"):
        return ("scanned_receipt", ScannedReceiptSchema)
    raise ValueError(f"Unsupported document naming pattern: {pdf_path.name}")


def _natural_sort_key(path: Path) -> list[int | str]:
    """Sort filenames naturally so invoice_2 precedes invoice_10."""
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", path.name)]


def build_page_budget_batches(
    pdf_paths: list[Path],
    max_pages_per_batch: int = DEFAULT_MAX_PAGES_PER_BATCH,
) -> list[tuple[DocumentFamily, type[BatchResponseT], list[Path], int]]:
    """Group PDFs by document family into specialized batches bounded by max_pages_per_batch."""
    if not 1 <= max_pages_per_batch <= 100:
        raise ValueError(
            f"max_pages_per_batch must be between 1 and 100, got {max_pages_per_batch}"
        )

    grouped: dict[DocumentFamily, list[tuple[Path, int]]] = {
        "service_invoice": [],
        "bank_statement": [],
        "scanned_receipt": [],
    }

    for pdf_path in sorted(pdf_paths, key=_natural_sort_key):
        family, _ = classify_document_family(pdf_path)
        pages = count_pdf_pages(pdf_path)
        grouped[family].append((pdf_path, pages))

    batches: list[tuple[DocumentFamily, type[BatchResponseT], list[Path], int]] = []
    for family, items in grouped.items():
        if not items:
            continue
        batch_schema_cls = FAMILY_BATCH_SCHEMAS[family]
        current_files: list[Path] = []
        current_pages = 0

        for pdf_path, pages in items:
            if current_files and (current_pages + pages > max_pages_per_batch):
                batches.append((family, batch_schema_cls, current_files, current_pages))
                current_files = []
                current_pages = 0

            current_files.append(pdf_path)
            current_pages += pages

        if current_files:
            batches.append((family, batch_schema_cls, current_files, current_pages))

    return batches


def _score_candidate_model(model_name: str) -> tuple[int, int, tuple[int, ...], int]:
    """Rank candidate Gemini models by family, stability, version number, and tier."""
    lowered = model_name.lower()
    is_flash = 1 if "flash" in lowered else 0
    is_stable = 0 if any(tag in lowered for tag in ("exp", "preview", "experimental")) else 1
    is_standard_tier = 0 if "lite" in lowered else 1

    version_match = re.search(r"gemini-(\d+(?:\.\d+)*)", lowered)
    if version_match:
        version_tuple = tuple(int(part) for part in version_match.group(1).split("."))
    else:
        version_tuple = (0,)

    return (is_flash, is_stable, version_tuple, is_standard_tier)


def discover_next_available_model(
    client: genai.Client,
    blocked_models: set[str],
) -> str:
    """Query the Gemini API to find the highest-ranked active model not in blocked_models."""
    normalized_blocked = {m.removeprefix("models/").lower() for m in blocked_models}
    candidates: list[str] = []

    for model_info in client.models.list():
        raw_name = getattr(model_info, "name", "") or ""
        clean_name = raw_name.removeprefix("models/")
        lowered = clean_name.lower()

        if not lowered.startswith("gemini-") or lowered in normalized_blocked:
            continue
        if any(keyword in lowered for keyword in EXCLUDED_MODEL_KEYWORDS):
            continue

        supported_actions = getattr(model_info, "supported_actions", None) or []
        if "generateContent" not in supported_actions:
            continue

        candidates.append(clean_name)

    if not candidates:
        raise RuntimeError(
            "All candidate Gemini models are unavailable or exhausted for this API key."
        )

    return max(candidates, key=_score_candidate_model)


def _is_daily_quota_error(api_err: errors.APIError) -> bool:
    """Detect whether a 429 error indicates an exhausted daily quota rather than per-minute RPM."""
    if api_err.code != 429:
        return False

    full_error_text = f"{api_err.message or ''} {api_err.details or ''} {api_err}".lower()
    daily_indicators = (
        "per day",
        "perday",
        "per_day",
        "requestsperday",
        "generate_content_free_tier_requests",
    )
    return any(indicator in full_error_text for indicator in daily_indicators)


def _is_timeout_exception(exc: Exception) -> bool:
    """Check whether an exception represents an HTTP or socket read timeout."""
    name = type(exc).__name__.lower()
    msg = str(exc).lower()
    return "timeout" in name or "timed out" in msg or "deadline" in msg


def extract_document_batch(
    client: genai.Client,
    pdf_paths: list[Path],
    batch_schema_cls: type[BatchResponseT],
    model_name: str = DEFAULT_MODEL_ALIAS,
    blocked_models: set[str] | None = None,
    state_lock: threading.Lock | None = None,
    disable_thinking: bool = True,
    temperature: float = 0.0,
    max_retries: int = 3,
    base_retry_delay: float = 3.0,
    max_model_switches: int = 6,
) -> tuple[dict[str, DocumentPayloadT], str]:
    """Extract structured data for a homogeneous PDF batch with zero-thinking latency optimization."""
    if not pdf_paths:
        raise ValueError("pdf_paths cannot be empty.")
    if not 0.0 <= temperature <= 2.0:
        raise ValueError(f"temperature must be between 0.0 and 2.0, got {temperature}")
    if not 1 <= max_retries <= 10:
        raise ValueError(f"max_retries must be between 1 and 10, got {max_retries}")
    if not 0.5 <= base_retry_delay <= 60.0:
        raise ValueError(f"base_retry_delay must be between 0.5 and 60.0, got {base_retry_delay}")
    if not 1 <= max_model_switches <= 15:
        raise ValueError(
            f"max_model_switches must be between 1 and 15, got {max_model_switches}"
        )

    contents: list[str | types.Part] = []
    for pdf_path in pdf_paths:
        contents.append(f"--- DOCUMENT FILE: {pdf_path.name} ---")
        contents.append(types.Part.from_bytes(data=pdf_path.read_bytes(), mime_type="application/pdf"))
    contents.append(BATCH_EXTRACTION_PROMPT)

    shared_blocked = blocked_models if blocked_models is not None else set()
    active_model = get_preferred_extraction_model(model_name)
    use_zero_thinking = disable_thinking
    attempt = 1
    model_switches = 0

    def _switch_model(reason: str) -> str:
        nonlocal active_model, model_switches, attempt
        if state_lock:
            with state_lock:
                shared_blocked.add(active_model)
                next_model = discover_next_available_model(
                    client=client, blocked_models=shared_blocked
                )
        else:
            shared_blocked.add(active_model)
            next_model = discover_next_available_model(
                client=client, blocked_models=shared_blocked
            )
        logger.warning(
            f"[EXCEPT] Model '{active_model}' unavailable ({reason}). "
            f"Switched to '{next_model}'."
        )
        active_model = next_model
        model_switches += 1
        attempt = 1
        return next_model

    while attempt <= max_retries:
        try:
            config_kwargs: dict[str, Any] = {
                "temperature": temperature,
                "response_mime_type": "application/json",
                "response_schema": batch_schema_cls,
            }
            if use_zero_thinking:
                config_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)

            config = types.GenerateContentConfig(**config_kwargs)

            logger.debug(
                f"[DEBUG] Sending batch of {len(pdf_paths)} PDF(s) to '{active_model}' "
                f"(zero_thinking={use_zero_thinking}, attempt {attempt}/{max_retries})."
            )
            response = client.models.generate_content(
                model=active_model,
                contents=contents,
                config=config,
            )

            parsed_batch: BatchResponseT | None = None
            if response.parsed is not None and isinstance(response.parsed, batch_schema_cls):
                parsed_batch = response.parsed
            elif response.text:
                parsed_batch = batch_schema_cls.model_validate_json(response.text)

            if parsed_batch is None:
                raise RuntimeError("Empty structured batch response returned by Gemini.")

            extracted_map: dict[str, DocumentPayloadT] = {
                item.source_filename: item.extracted_data for item in parsed_batch.documents
            }

            missing_files = [p.name for p in pdf_paths if p.name not in extracted_map]
            if missing_files:
                raise RuntimeError(
                    f"Model '{active_model}' omitted files from batch output: {missing_files}"
                )

            set_cached_working_model(active_model)
            return extracted_map, active_model

        except errors.APIError as api_err:
            if (
                api_err.code == 400
                and use_zero_thinking
                and "thinking" in (api_err.message or "").lower()
            ):
                logger.info(
                    f"[UPDATE] Model '{active_model}' does not accept thinking_budget=0; retrying with default thinking."
                )
                use_zero_thinking = False
                continue

            daily_quota_hit = _is_daily_quota_error(api_err)
            should_failover_model = (
                api_err.code in (404, 503, 504) or daily_quota_hit
            ) and model_switches < max_model_switches

            if should_failover_model:
                reason = (
                    "429 DAILY QUOTA EXHAUSTED"
                    if daily_quota_hit
                    else f"HTTP {api_err.code}"
                )
                _switch_model(reason)
                continue

            is_retryable = api_err.code in (429, 500, 502, 503, 504)
            if is_retryable and attempt < max_retries:
                wait_seconds = base_retry_delay * (2 ** (attempt - 1))
                logger.warning(
                    f"[EXCEPT] Transient API error (code={api_err.code}) on batch. "
                    f"Retrying in {wait_seconds:.1f}s..."
                )
                time.sleep(wait_seconds)
                attempt += 1
                continue

            logger.error(
                f"[EXCEPT] Gemini API error on batch (code={api_err.code}): {api_err.message}"
            )
            raise

        except Exception as exc:
            if _is_timeout_exception(exc) and model_switches < max_model_switches:
                _switch_model("REQUEST TIMEOUT")
                continue
            logger.error(f"[EXCEPT] Unexpected batch extraction failure: {exc}")
            raise

    raise RuntimeError(f"Exhausted {max_retries} attempts for batch {[p.name for p in pdf_paths]}")