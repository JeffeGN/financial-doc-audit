from concurrent.futures import ThreadPoolExecutor, as_completed
import os
from pathlib import Path
import threading
from typing import Any
from collections.abc import Callable
from dotenv import load_dotenv
from src.extraction.extractor import (
    DEFAULT_MAX_PAGES_PER_BATCH,
    DEFAULT_MODEL_ALIAS,
    DEFAULT_TIMEOUT_SECONDS,
    _natural_sort_key,
    build_page_budget_batches,
    classify_document_family,
    create_gemini_client,
    extract_document_batch,
    get_preferred_extraction_model,
)
from src.extraction.schemas import ExtractedDocumentEnvelope
from src.logger import get_logger

logger = get_logger("extraction_runner")


def run_extraction_pipeline(
    max_pages_per_batch: int = DEFAULT_MAX_PAGES_PER_BATCH,
    max_concurrency: int = 3,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    disable_thinking: bool = True,
    force_reextract: bool = False,
    temperature: float = 0.0,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Extract structured JSON data from all raw PDFs using parallel specialized batches."""
    if not 1 <= max_pages_per_batch <= 100:
        raise ValueError(
            f"max_pages_per_batch must be between 1 and 100, got {max_pages_per_batch}"
        )
    if not 1 <= max_concurrency <= 6:
        raise ValueError(f"max_concurrency must be between 1 and 6, got {max_concurrency}")
    if not 5.0 <= timeout_seconds <= 180.0:
        raise ValueError(f"timeout_seconds must be between 5.0 and 180.0, got {timeout_seconds}")
    if not 0.0 <= temperature <= 2.0:
        raise ValueError(f"temperature must be between 0.0 and 2.0, got {temperature}")

    load_dotenv(override=False)
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "paste_your_api_key_here":
        raise EnvironmentError("GEMINI_API_KEY is missing or not configured.")

    configured_model = os.getenv("GEMINI_MODEL", DEFAULT_MODEL_ALIAS).strip() or DEFAULT_MODEL_ALIAS
    starting_model = get_preferred_extraction_model(configured_model)

    base_dir = Path(__file__).resolve().parents[2]
    raw_pdfs_dir = base_dir / "data" / "raw_pdfs"
    extracted_dir = base_dir / "data" / "extracted"
    extracted_dir.mkdir(parents=True, exist_ok=True)

    all_pdfs = sorted(raw_pdfs_dir.glob("*.pdf"), key=_natural_sort_key)
    if not all_pdfs:
        raise FileNotFoundError("No PDF files found in data/raw_pdfs/. Generate documents first.")

    total_docs = len(all_pdfs)
    pending_pdfs: list[Path] = []
    skipped_count = 0

    for pdf_path in all_pdfs:
        out_json = extracted_dir / f"{pdf_path.stem}.json"
        if out_json.exists() and not force_reextract:
            skipped_count += 1
        else:
            pending_pdfs.append(pdf_path)

    if skipped_count > 0:
        logger.info(
            f"[INFO] Checkpoint active: skipping {skipped_count} already extracted document(s)."
        )

    if progress_callback:
        progress_callback(
            {
                "stage": "extract",
                "current": skipped_count,
                "total": total_docs,
                "active_model": starting_model,
                "status": "running",
                "message_pt": f"{skipped_count}/{total_docs} documentos verificados...",
                "message_en": f"{skipped_count}/{total_docs} documents checked...",
            }
        )

    if not pending_pdfs:
        logger.info(
            f"[SUCCESS] All {total_docs}/{total_docs} documents are already extracted in data/extracted/."
        )
        return {
            "extracted_new": 0,
            "total_documents": total_docs,
            "model_used": starting_model,
            "batches_sent": 0,
        }

    batches = build_page_budget_batches(
        pdf_paths=pending_pdfs,
        max_pages_per_batch=max_pages_per_batch,
    )
    workers = min(max_concurrency, len(batches))
    logger.info(
        f"[INFO] Packed {len(pending_pdfs)} pending PDF(s) into {len(batches)} parallel batch(es) "
        f"(workers={workers}, budget <= {max_pages_per_batch} pages/request, timeout={timeout_seconds}s) "
        f"starting with '{starting_model}'."
    )

    if progress_callback:
        progress_callback(
            {
                "stage": "extract",
                "current": skipped_count,
                "total": total_docs,
                "active_model": starting_model,
                "status": "running",
                "message_pt": f"Processando {len(batches)} lotes em paralelo ({starting_model})...",
                "message_en": f"Processing {len(batches)} parallel batches ({starting_model})...",
            }
        )

    client = create_gemini_client(api_key=api_key, timeout_seconds=timeout_seconds)
    state_lock = threading.Lock()
    blocked_models: set[str] = set()
    completed_count = skipped_count
    newly_extracted = 0
    last_model_used = starting_model

    def _process_single_batch(
        batch_idx: int,
        family_label: str,
        batch_schema_cls: Any,
        batch_files: list[Path],
        batch_pages: int,
    ) -> str:
        nonlocal completed_count, newly_extracted, last_model_used
        logger.info(
            f"[INFO] Parallel batch {batch_idx}/{len(batches)} started "
            f"(family={family_label}, files={len(batch_files)}, pages={batch_pages})."
        )
        extracted_map, used_model = extract_document_batch(
            client=client,
            pdf_paths=batch_files,
            batch_schema_cls=batch_schema_cls,
            model_name=starting_model,
            blocked_models=blocked_models,
            state_lock=state_lock,
            disable_thinking=disable_thinking,
            temperature=temperature,
        )

        with state_lock:
            last_model_used = used_model
            for pdf_path in batch_files:
                doc_family, _ = classify_document_family(pdf_path)
                envelope = ExtractedDocumentEnvelope(
                    doc_id=pdf_path.stem,
                    source_filename=pdf_path.name,
                    doc_type=doc_family,
                    model_used=used_model,
                    extracted_data=extracted_map[pdf_path.name],
                )
                out_path = extracted_dir / f"{pdf_path.stem}.json"
                out_path.write_text(envelope.model_dump_json(indent=2), encoding="utf-8")
                completed_count += 1
                newly_extracted += 1
                logger.info(f"[ADD] Saved {out_path.name} (model={used_model})")

                if progress_callback:
                    progress_callback(
                        {
                            "stage": "extract",
                            "current": completed_count,
                            "total": total_docs,
                            "active_model": used_model,
                            "status": "running",
                            "message_pt": f"{completed_count}/{total_docs} documentos extraídos ({pdf_path.name})",
                            "message_en": f"{completed_count}/{total_docs} documents extracted ({pdf_path.name})",
                        }
                    )
        return used_model

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [
            executor.submit(
                _process_single_batch,
                idx,
                family_label,
                batch_schema_cls,
                batch_files,
                batch_pages,
            )
            for idx, (family_label, batch_schema_cls, batch_files, batch_pages) in enumerate(
                batches, start=1
            )
        ]
        for future in as_completed(futures):
            future.result()

    logger.info(
        f"[SUCCESS] Extraction completed: {newly_extracted} new file(s) extracted, "
        f"{completed_count}/{total_docs} total JSON files ready in data/extracted/."
    )
    return {
        "extracted_new": newly_extracted,
        "total_documents": total_docs,
        "model_used": last_model_used,
        "batches_sent": len(batches),
    }


if __name__ == "__main__":
    run_extraction_pipeline()