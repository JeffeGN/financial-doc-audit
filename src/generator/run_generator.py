import json
from pathlib import Path
from src.generator.builders import build_synthetic_dataset
from src.generator.renderers import (
    render_bank_statement,
    render_scanned_receipt,
    render_service_invoice,
)
from src.logger import get_logger

logger = get_logger("generator")


def main() -> None:
    """Generate synthetic financial PDFs and save ground truth metadata."""
    logger.info("[INFO] Starting synthetic financial document generation pipeline.")

    base_dir = Path(__file__).resolve().parents[2]
    raw_pdfs_dir = base_dir / "data" / "raw_pdfs"
    ground_truth_dir = base_dir / "data" / "ground_truth"

    raw_pdfs_dir.mkdir(parents=True, exist_ok=True)
    ground_truth_dir.mkdir(parents=True, exist_ok=True)

    try:
        documents = build_synthetic_dataset(seed=42)
        for doc in documents:
            pdf_path = raw_pdfs_dir / doc["filename"]
            doc_type = doc["doc_type"]

            if doc_type == "service_invoice":
                render_service_invoice(doc, pdf_path)
            elif doc_type == "bank_statement":
                render_bank_statement(doc, pdf_path)
            elif doc_type == "scanned_receipt":
                render_scanned_receipt(doc, pdf_path)

            logger.info(
                f"[ADD] Created {doc['filename']} "
                f"(type={doc_type}, expected_pass={doc['expected_audit_pass']})"
            )

        gt_path = ground_truth_dir / "ground_truth.json"
        with gt_path.open("w", encoding="utf-8") as f:
            json.dump(documents, f, ensure_ascii=False, indent=2)

        logger.info(f"[ADD] Saved ground truth dataset to {gt_path.name}")
        logger.info(
            f"[SUCCESS] Generation completed: {len(documents)} PDFs ready in data/raw_pdfs/."
        )
    except Exception as exc:
        logger.error(f"[EXCEPT] Failed during synthetic generation: {exc}", exc_info=True)
        raise


if __name__ == "__main__":
    main()