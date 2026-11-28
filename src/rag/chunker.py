from pathlib import Path
from typing import Literal
from pydantic import BaseModel, Field
from src.auditor.auditor import DocumentAuditReport
from src.extraction.schemas import (
    BankStatementSchema,
    ExtractedDocumentEnvelope,
    ScannedReceiptSchema,
    ServiceInvoiceSchema,
)
from src.logger import get_logger

logger = get_logger("rag_chunker")

ChunkSection = Literal[
    "header_summary",
    "line_item",
    "bank_transaction",
    "audit_finding",
]


class DocumentChunk(BaseModel):
    """Granular semantic text passage enriched with audit and page-level metadata."""

    chunk_id: str = Field(description="Unique deterministic identifier for the chunk.")
    doc_id: str = Field(description="Document identifier matching the PDF stem.")
    source_filename: str = Field(description="Original PDF filename for citation.")
    doc_type: Literal["service_invoice", "bank_statement", "scanned_receipt"]
    audit_status: Literal["PASS", "FAIL"] = Field(
        description="Deterministic audit outcome for this document."
    )
    page_number: int = Field(ge=1, description="1-based source page number in the PDF.")
    section: ChunkSection = Field(description="Structural category of the extracted passage.")
    text: str = Field(description="Self-contained semantic text used for embedding and synthesis.")


def build_chunks_for_document(
    envelope: ExtractedDocumentEnvelope,
    audit_report: DocumentAuditReport,
    include_audit_findings: bool = True,
) -> list[DocumentChunk]:
    """Convert one extracted document and its deterministic audit report into semantic chunks."""
    chunks: list[DocumentChunk] = []
    payload = envelope.extracted_data
    status = audit_report.status
    base_prefix = f"[{envelope.source_filename} | Audit Status: {status}]"

    if isinstance(payload, ServiceInvoiceSchema):
        chunks.append(
            DocumentChunk(
                chunk_id=f"{envelope.doc_id}_p1_summary",
                doc_id=envelope.doc_id,
                source_filename=envelope.source_filename,
                doc_type=envelope.doc_type,
                audit_status=status,
                page_number=1,
                section="header_summary",
                text=(
                    f"{base_prefix} Service Invoice (NFS-e) {payload.invoice_number} "
                    f"issued on {payload.issue_date}. "
                    f"Issuer: {payload.issuer_name} (CNPJ {payload.issuer_cnpj}). "
                    f"Recipient: {payload.recipient_name} (CNPJ {payload.recipient_cnpj}). "
                    f"Total billed items: {len(payload.items)}. "
                    f"Declared invoice total on page {payload.page_number}: BRL {payload.declared_total:.2f}."
                ),
            )
        )

        for idx, item in enumerate(payload.items):
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{envelope.doc_id}_p{item.page_number}_item_{idx}",
                    doc_id=envelope.doc_id,
                    source_filename=envelope.source_filename,
                    doc_type=envelope.doc_type,
                    audit_status=status,
                    page_number=item.page_number,
                    section="line_item",
                    text=(
                        f"{base_prefix} Invoice {payload.invoice_number} line item #{idx + 1} "
                        f"(page {item.page_number}): '{item.description}', "
                        f"quantity={item.quantity}, unit_price=BRL {item.unit_price:.2f}, "
                        f"declared_subtotal=BRL {item.subtotal:.2f}."
                    ),
                )
            )

    elif isinstance(payload, BankStatementSchema):
        chunks.append(
            DocumentChunk(
                chunk_id=f"{envelope.doc_id}_p{payload.page_number}_summary",
                doc_id=envelope.doc_id,
                source_filename=envelope.source_filename,
                doc_type=envelope.doc_type,
                audit_status=status,
                page_number=payload.page_number,
                section="header_summary",
                text=(
                    f"{base_prefix} Corporate Bank Statement from {payload.bank_name}. "
                    f"Account holder: {payload.account_holder} (CNPJ {payload.account_cnpj}), "
                    f"Agency {payload.agency}, Account {payload.account_number}. "
                    f"Opening balance: BRL {payload.opening_balance:.2f}. "
                    f"Declared closing balance on page {payload.page_number}: "
                    f"BRL {payload.declared_closing_balance:.2f} "
                    f"across {len(payload.transactions)} transaction(s)."
                ),
            )
        )

        for idx, tx in enumerate(payload.transactions):
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{envelope.doc_id}_p{tx.page_number}_tx_{idx}",
                    doc_id=envelope.doc_id,
                    source_filename=envelope.source_filename,
                    doc_type=envelope.doc_type,
                    audit_status=status,
                    page_number=tx.page_number,
                    section="bank_transaction",
                    text=(
                        f"{base_prefix} Bank Statement ({payload.bank_name}, {payload.account_holder}) "
                        f"transaction #{idx + 1} on {tx.date} (page {tx.page_number}): "
                        f"'{tx.description}', signed_amount=BRL {tx.amount:+.2f}."
                    ),
                )
            )

    elif isinstance(payload, ScannedReceiptSchema):
        chunks.append(
            DocumentChunk(
                chunk_id=f"{envelope.doc_id}_p{payload.page_number}_summary",
                doc_id=envelope.doc_id,
                source_filename=envelope.source_filename,
                doc_type=envelope.doc_type,
                audit_status=status,
                page_number=payload.page_number,
                section="header_summary",
                text=(
                    f"{base_prefix} Scanned Payment Receipt {payload.receipt_number} "
                    f"dated {payload.issue_date} (page {payload.page_number}). "
                    f"Payer: {payload.payer_name} (CNPJ {payload.payer_cnpj}). "
                    f"Payee: {payload.payee_name} (CPF {payload.payee_cpf}). "
                    f"Service description: '{payload.service_description}'. "
                    f"Declared total paid: BRL {payload.declared_total:.2f}."
                ),
            )
        )

    if include_audit_findings:
        for idx, finding in enumerate(audit_report.findings):
            discrepancy_note = (
                f" Discrepancy: BRL {finding.discrepancy}." if finding.discrepancy else ""
            )
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{envelope.doc_id}_p{finding.page_number}_audit_{idx}",
                    doc_id=envelope.doc_id,
                    source_filename=envelope.source_filename,
                    doc_type=envelope.doc_type,
                    audit_status=status,
                    page_number=finding.page_number,
                    section="audit_finding",
                    text=(
                        f"{base_prefix} DETERMINISTIC AUDIT ANOMALY [{finding.severity}] "
                        f"Rule={finding.rule_code} on page {finding.page_number} "
                        f"(field '{finding.field_path}'): expected '{finding.expected_value}', "
                        f"actual '{finding.actual_value}'.{discrepancy_note} "
                        f"Details: {finding.message}"
                    ),
                )
            )

    return chunks


def build_corpus_chunks(
    extracted_dir: Path,
    audit_reports_dir: Path,
    include_audit_findings: bool = True,
) -> list[DocumentChunk]:
    """Load all extracted documents and audit reports to construct the full RAG chunk corpus."""
    json_files = sorted(extracted_dir.glob("*.json"))
    if not json_files:
        raise FileNotFoundError(
            f"No extracted JSON files found in {extracted_dir}. Run Etapa 2 first."
        )

    all_chunks: list[DocumentChunk] = []
    for json_path in json_files:
        envelope = ExtractedDocumentEnvelope.model_validate_json(
            json_path.read_text(encoding="utf-8")
        )
        audit_path = audit_reports_dir / f"{envelope.doc_id}_audit.json"
        if not audit_path.exists():
            raise FileNotFoundError(
                f"Missing audit report {audit_path.name}. Run Etapa 3 (src.auditor.run_audit) first."
            )

        audit_report = DocumentAuditReport.model_validate_json(
            audit_path.read_text(encoding="utf-8")
        )
        doc_chunks = build_chunks_for_document(
            envelope=envelope,
            audit_report=audit_report,
            include_audit_findings=include_audit_findings,
        )
        all_chunks.extend(doc_chunks)

    logger.info(
        f"[INFO] Built {len(all_chunks)} semantic chunk(s) across {len(json_files)} audited document(s)."
    )
    return all_chunks