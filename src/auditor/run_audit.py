import json
from pathlib import Path
from typing import Any
from src.auditor.auditor import (
    BenchmarkMetrics,
    ConsolidatedAuditReport,
    DocumentAuditReport,
    audit_document,
)
from src.extraction.schemas import ExtractedDocumentEnvelope
from src.logger import get_logger

logger = get_logger("audit_runner")


def _parse_ground_truth_labels(ground_truth_path: Path) -> dict[str, bool]:
    """Load ground_truth.json and map each doc_id to a boolean indicating expected anomaly presence."""
    raw_content = json.loads(ground_truth_path.read_text(encoding="utf-8"))

    records: list[dict[str, Any]] = []
    if isinstance(raw_content, list):
        records = [item for item in raw_content if isinstance(item, dict)]
    elif isinstance(raw_content, dict):
        for container_key in ("documents", "records", "items", "files", "dataset"):
            if isinstance(raw_content.get(container_key), list):
                records = [item for item in raw_content[container_key] if isinstance(item, dict)]
                break
        if not records:
            for key, val in raw_content.items():
                if isinstance(val, dict):
                    entry = dict(val)
                    entry.setdefault("doc_id", key)
                    records.append(entry)

    labels: dict[str, bool] = {}
    for item in records:
        raw_id = (
            item.get("doc_id")
            or item.get("id")
            or item.get("filename")
            or item.get("source_filename")
            or item.get("file")
            or ""
        )
        if not raw_id:
            continue
        doc_id = Path(str(raw_id)).stem

        if "has_anomaly" in item:
            is_anomalous = bool(item["has_anomaly"])
        elif "is_anomalous" in item:
            is_anomalous = bool(item["is_anomalous"])
        elif "anomaly" in item and isinstance(item["anomaly"], bool):
            is_anomalous = item["anomaly"]
        elif "corrupted" in item:
            is_anomalous = bool(item["corrupted"])
        elif "is_valid" in item:
            is_anomalous = not bool(item["is_valid"])
        elif "valid" in item:
            is_anomalous = not bool(item["valid"])
        elif isinstance(item.get("anomalies"), list):
            is_anomalous = len(item["anomalies"]) > 0
        elif isinstance(item.get("injected_anomalies"), list):
            is_anomalous = len(item["injected_anomalies"]) > 0
        elif isinstance(item.get("errors"), list):
            is_anomalous = len(item["errors"]) > 0
        elif "anomaly_type" in item:
            is_anomalous = str(item["anomaly_type"]).strip().lower() not in (
                "",
                "none",
                "null",
                "clean",
                "valid",
            )
        else:
            is_anomalous = False

        labels[doc_id] = is_anomalous

    return labels


def compute_benchmark_metrics(
    reports: list[DocumentAuditReport],
    ground_truth_labels: dict[str, bool],
) -> BenchmarkMetrics:
    """Compute Precision, Recall, and F1-Score comparing audit FAIL predictions vs ground truth."""
    tp = fp = fn = tn = 0
    evaluated = 0

    for report in reports:
        if report.doc_id not in ground_truth_labels:
            continue
        evaluated += 1
        expected_anomaly = ground_truth_labels[report.doc_id]
        predicted_anomaly = report.status == "FAIL"

        if predicted_anomaly and expected_anomaly:
            tp += 1
        elif predicted_anomaly and not expected_anomaly:
            fp += 1
        elif not predicted_anomaly and expected_anomaly:
            fn += 1
        else:
            tn += 1

    precision = round(tp / (tp + fp), 4) if (tp + fp) > 0 else 0.0
    recall = round(tp / (tp + fn), 4) if (tp + fn) > 0 else 0.0
    f1_score = (
        round((2 * precision * recall) / (precision + recall), 4)
        if (precision + recall) > 0
        else 0.0
    )

    return BenchmarkMetrics(
        evaluated_documents=evaluated,
        true_positives=tp,
        false_positives=fp,
        false_negatives=fn,
        true_negatives=tn,
        precision=precision,
        recall=recall,
        f1_score=f1_score,
    )


def run_deterministic_audit(
    tolerance: float = 0.01,
    strict_tax_id_format: bool = False,
) -> ConsolidatedAuditReport:
    """Audit all extracted JSON documents and save individual and consolidated reports."""
    if not 0.0 <= tolerance <= 1.0:
        raise ValueError(f"tolerance must be between 0.0 and 1.0, got {tolerance}")

    base_dir = Path(__file__).resolve().parents[2]
    extracted_dir = base_dir / "data" / "extracted"
    reports_dir = base_dir / "data" / "audit_reports"
    ground_truth_path = base_dir / "data" / "ground_truth" / "ground_truth.json"

    reports_dir.mkdir(parents=True, exist_ok=True)
    json_files = sorted(extracted_dir.glob("*.json"))

    if not json_files:
        raise FileNotFoundError(
            "No extracted JSON files found in data/extracted/. Run Etapa 2 first."
        )

    logger.info(
        f"[INFO] Starting deterministic financial audit on {len(json_files)} document(s) "
        f"(tolerance={tolerance:.2f}, strict_tax_id_format={strict_tax_id_format})."
    )

    reports: list[DocumentAuditReport] = []
    for json_path in json_files:
        try:
            envelope = ExtractedDocumentEnvelope.model_validate_json(
                json_path.read_text(encoding="utf-8")
            )
            doc_report = audit_document(
                envelope=envelope,
                tolerance=tolerance,
                strict_tax_id_format=strict_tax_id_format,
            )
            reports.append(doc_report)

            per_doc_output = reports_dir / f"{doc_report.doc_id}_audit.json"
            per_doc_output.write_text(doc_report.model_dump_json(indent=2), encoding="utf-8")

            if doc_report.status == "FAIL":
                logger.warning(
                    f"[EXCEPT] {doc_report.source_filename} -> FAIL "
                    f"({doc_report.finding_count} finding(s)): "
                    f"{[f.rule_code for f in doc_report.findings]}"
                )
            else:
                logger.info(f"[ADD] {doc_report.source_filename} -> PASS")

        except Exception as exc:
            logger.error(f"[EXCEPT] Failed auditing {json_path.name}: {exc}", exc_info=True)
            raise

    benchmark: BenchmarkMetrics | None = None
    if ground_truth_path.exists():
        gt_labels = _parse_ground_truth_labels(ground_truth_path)
        benchmark = compute_benchmark_metrics(reports=reports, ground_truth_labels=gt_labels)
        logger.info(
            f"[INFO] Benchmark vs ground_truth.json (n={benchmark.evaluated_documents}): "
            f"TP={benchmark.true_positives}, FP={benchmark.false_positives}, "
            f"FN={benchmark.false_negatives}, TN={benchmark.true_negatives} | "
            f"Precision={benchmark.precision:.2%}, Recall={benchmark.recall:.2%}, "
            f"F1={benchmark.f1_score:.2%}"
        )

    passed_count = sum(1 for r in reports if r.status == "PASS")
    failed_count = sum(1 for r in reports if r.status == "FAIL")
    total_findings = sum(r.finding_count for r in reports)

    consolidated = ConsolidatedAuditReport(
        total_documents=len(reports),
        passed_documents=passed_count,
        failed_documents=failed_count,
        total_findings=total_findings,
        benchmark=benchmark,
        reports=reports,
    )

    summary_path = reports_dir / "consolidated_audit_report.json"
    summary_path.write_text(consolidated.model_dump_json(indent=2), encoding="utf-8")

    logger.info(
        f"[SUCCESS] Deterministic audit completed: {passed_count} PASS, {failed_count} FAIL, "
        f"{total_findings} total anomaly finding(s) saved in data/audit_reports/."
    )
    return consolidated


if __name__ == "__main__":
    run_deterministic_audit()