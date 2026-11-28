import os
import time
from pathlib import Path
from dotenv import load_dotenv
from google import genai
from src.extraction.extractor import (
    DEFAULT_MODEL_ALIAS,
    build_page_budget_batches,
    extract_document_batch,
)
from src.extraction.schemas import ExtractedDocumentEnvelope
from src.logger import get_logger

logger = get_logger("extraction_runner")


def run_batch_extraction(
    model_name: str = DEFAULT_MODEL_ALIAS,
    max_pages_per_batch: int = 15,
    temperature: float = 0.0,
    request_interval: float = 2.0,
    force_reprocess: bool = False,
) -> None:
    """Execute checkpointed, page-budgeted multimodal extraction across raw PDFs."""
    if not 1 <= max_pages_per_batch <= 100:
        raise ValueError(
            f"max_pages_per_batch must be between 1 and 100, got {max_pages_per_batch}"
        )
    if not 0.0 <= request_interval <= 30.0:
        raise ValueError(f"request_interval must be between 0.0 and 30.0, got {request_interval}")

    load_dotenv(override=False)
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "paste_your_api_key_here":
        raise EnvironmentError(
            "GEMINI_API_KEY is missing or still set to placeholder in .env file."
        )

    active_model = os.getenv("GEMINI_MODEL", model_name).strip() or model_name

    base_dir = Path(__file__).resolve().parents[2]
    raw_pdfs_dir = base_dir / "data" / "raw_pdfs"
    extracted_dir = base_dir / "data" / "extracted"
    extracted_dir.mkdir(parents=True, exist_ok=True)

    all_pdfs = sorted(raw_pdfs_dir.glob("*.pdf"))
    if not all_pdfs:
        logger.warning("[EXCEPT] No PDF files found in data/raw_pdfs/.")
        return

    pending_pdfs: list[Path] = []
    skipped_count = 0
    for pdf_path in all_pdfs:
        target_json = extracted_dir / f"{pdf_path.stem}.json"
        if target_json.exists() and not force_reprocess:
            skipped_count += 1
        else:
            pending_pdfs.append(pdf_path)

    if skipped_count > 0:
        logger.info(
            f"[INFO] Checkpoint active: skipping {skipped_count} already extracted document(s)."
        )

    if not pending_pdfs:
        logger.info(
            f"[SUCCESS] All {len(all_pdfs)} documents are already extracted in data/extracted/."
        )
        return

    batches = build_page_budget_batches(
        pdf_paths=pending_pdfs,
        max_pages_per_batch=max_pages_per_batch,
    )
    logger.info(
        f"[INFO] Packed {len(pending_pdfs)} pending PDF(s) into {len(batches)} request batch(es) "
        f"(budget <= {max_pages_per_batch} pages/request) using '{active_model}'."
    )

    client = genai.Client(api_key=api_key)
    blocked_models: set[str] = set()
    newly_extracted = 0

    for batch_idx, (family_key, batch_schema, batch_paths, total_pages) in enumerate(
        batches, start=1
    ):
        try:
            file_names = [p.name for p in batch_paths]
            logger.info(
                f"[INFO] Processing batch {batch_idx}/{len(batches)} "
                f"(family={family_key}, files={len(batch_paths)}, pages={total_pages}): {file_names}"
            )

            extracted_map, resolved_model, blocked_models = extract_document_batch(
                client=client,
                pdf_paths=batch_paths,
                batch_schema_cls=batch_schema,
                model_name=active_model,
                blocked_models=blocked_models,
                temperature=temperature,
            )
            active_model = resolved_model

            for pdf_path in batch_paths:
                payload = extracted_map[pdf_path.name]
                envelope = ExtractedDocumentEnvelope(
                    doc_id=pdf_path.stem,
                    source_filename=pdf_path.name,
                    doc_type=payload.doc_type,
                    model_used=resolved_model,
                    extracted_data=payload,
                )
                output_file = extracted_dir / f"{pdf_path.stem}.json"
                output_file.write_text(envelope.model_dump_json(indent=2), encoding="utf-8")
                newly_extracted += 1
                logger.info(f"[ADD] Saved {output_file.name} (model={resolved_model})")

            if batch_idx < len(batches) and request_interval > 0.0:
                time.sleep(request_interval)

        except Exception as exc:
            logger.error(
                f"[EXCEPT] Failed processing batch {batch_idx}/{len(batches)}: {exc}",
                exc_info=True,
            )
            raise

    total_ready = skipped_count + newly_extracted
    logger.info(
        f"[SUCCESS] Extraction completed: {newly_extracted} new file(s) extracted, "
        f"{total_ready}/{len(all_pdfs)} total JSON files ready in data/extracted/."
    )


if __name__ == "__main__":
    run_batch_extraction()