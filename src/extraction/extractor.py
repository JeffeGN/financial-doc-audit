import re
import time
from pathlib import Path
from google import genai
from google.genai import errors, types
from src.extraction.schemas import (
    BankStatementSchema,
    BatchBankStatementResponse,
    BatchScannedReceiptResponse,
    BatchServiceInvoiceResponse,
    ScannedReceiptSchema,
    ServiceInvoiceSchema,
)
from src.logger import get_logger

logger = get_logger("extractor")

DEFAULT_MODEL_ALIAS = "gemini-flash-latest"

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
    "You are receiving multiple Brazilian financial PDFs in a single batch. Each PDF is preceded by a "
    "header marker formatted as '--- DOCUMENT FILE: <filename> ---'. "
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
    BatchServiceInvoiceResponse | BatchBankStatementResponse | BatchScannedReceiptResponse
)
DocumentPayloadT = ServiceInvoiceSchema | BankStatementSchema | ScannedReceiptSchema


def count_pdf_pages(pdf_path: Path) -> int:
    """Count the number of pages inside a PDF file using structural page dictionary markers."""
    raw_bytes = pdf_path.read_bytes()
    page_markers = re.findall(rb"/Type\s*/Page\b", raw_bytes)
    return max(1, len(page_markers))


def classify_document_family(
    pdf_path: Path,
) -> tuple[str, type[BatchResponseT]]:
    """Return the document family key and corresponding batch Pydantic schema."""
    stem = pdf_path.stem.lower()
    if stem.startswith("invoice_"):
        return ("service_invoice", BatchServiceInvoiceResponse)
    if stem.startswith("statement_"):
        return ("bank_statement", BatchBankStatementResponse)
    if stem.startswith("receipt_scan_"):
        return ("scanned_receipt", BatchScannedReceiptResponse)
    raise ValueError(f"Unsupported document naming pattern: {pdf_path.name}")


def build_page_budget_batches(
    pdf_paths: list[Path],
    max_pages_per_batch: int = 15,
) -> list[tuple[str, type[BatchResponseT], list[Path], int]]:
    """Group PDFs by document family while respecting a maximum page budget per request."""
    if not 1 <= max_pages_per_batch <= 100:
        raise ValueError(
            f"max_pages_per_batch must be between 1 and 100, got {max_pages_per_batch}"
        )

    grouped_by_family: dict[str, tuple[type[BatchResponseT], list[tuple[Path, int]]]] = {}
    for pdf_path in sorted(pdf_paths):
        family_key, batch_schema = classify_document_family(pdf_path)
        pages = count_pdf_pages(pdf_path)
        if family_key not in grouped_by_family:
            grouped_by_family[family_key] = (batch_schema, [])
        grouped_by_family[family_key][1].append((pdf_path, pages))

    batches: list[tuple[str, type[BatchResponseT], list[Path], int]] = []
    for family_key, (batch_schema, items_with_pages) in grouped_by_family.items():
        current_files: list[Path] = []
        current_pages = 0

        for pdf_path, pages in items_with_pages:
            if current_files and (current_pages + pages > max_pages_per_batch):
                batches.append((family_key, batch_schema, current_files, current_pages))
                current_files = []
                current_pages = 0

            current_files.append(pdf_path)
            current_pages += pages

        if current_files:
            batches.append((family_key, batch_schema, current_files, current_pages))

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


def extract_document_batch(
    client: genai.Client,
    pdf_paths: list[Path],
    batch_schema_cls: type[BatchResponseT],
    model_name: str = DEFAULT_MODEL_ALIAS,
    blocked_models: set[str] | None = None,
    temperature: float = 0.0,
    max_retries: int = 3,
    base_retry_delay: float = 5.0,
    max_model_switches: int = 5,
) -> tuple[dict[str, DocumentPayloadT], str, set[str]]:
    """Extract structured data for a batch of PDFs in one multimodal request."""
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

    config = types.GenerateContentConfig(
        temperature=temperature,
        response_mime_type="application/json",
        response_schema=batch_schema_cls,
    )

    blocked = set(blocked_models or set())
    active_model = model_name.removeprefix("models/")
    attempt = 1
    model_switches = 0

    while attempt <= max_retries:
        try:
            logger.debug(
                f"[DEBUG] Sending batch of {len(pdf_paths)} PDF(s) to '{active_model}' "
                f"(attempt {attempt}/{max_retries})."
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

            return extracted_map, active_model, blocked

        except errors.APIError as api_err:
            daily_quota_hit = _is_daily_quota_error(api_err)
            if (api_err.code == 404 or daily_quota_hit) and model_switches < max_model_switches:
                reason = "404 NOT_FOUND" if api_err.code == 404 else "429 DAILY QUOTA EXHAUSTED"
                logger.warning(
                    f"[EXCEPT] Model '{active_model}' unavailable ({reason}). "
                    "Discovering next active model..."
                )
                blocked.add(active_model)
                active_model = discover_next_available_model(client=client, blocked_models=blocked)
                model_switches += 1
                attempt = 1
                logger.info(
                    f"[UPDATE] Switched active extraction model to '{active_model}'."
                )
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
            logger.error(f"[EXCEPT] Unexpected batch extraction failure: {exc}")
            raise

    raise RuntimeError(f"Exhausted {max_retries} attempts for batch {[p.name for p in pdf_paths]}")