from decimal import Decimal
from typing import Literal
from pydantic import BaseModel, Field
from src.auditor.validators import to_currency_decimal, validate_cnpj, validate_cpf
from src.extraction.schemas import (
    BankStatementSchema,
    ExtractedDocumentEnvelope,
    ScannedReceiptSchema,
    ServiceInvoiceSchema,
)
from src.logger import get_logger

logger = get_logger("auditor")

AuditRuleCode = Literal[
    "LINE_ITEM_MATH_MISMATCH",
    "INVOICE_TOTAL_MISMATCH",
    "STATEMENT_BALANCE_MISMATCH",
    "INVALID_ISSUER_CNPJ",
    "INVALID_RECIPIENT_CNPJ",
    "INVALID_ACCOUNT_CNPJ",
    "INVALID_PAYER_CNPJ",
    "INVALID_PAYEE_CPF",
]

AuditSeverity = Literal["CRITICAL", "HIGH", "MEDIUM"]


class AuditFinding(BaseModel):
    """Single deterministic anomaly detected inside a financial document."""

    rule_code: AuditRuleCode = Field(description="Machine-readable audit rule identifier.")
    severity: AuditSeverity = Field(description="Risk classification of the anomaly.")
    page_number: int = Field(ge=1, description="1-based page number where the anomaly occurs.")
    field_path: str = Field(description="JSON path to the audited field.")
    expected_value: str = Field(description="Deterministically computed or expected value.")
    actual_value: str = Field(description="Value declared/extracted in the document.")
    discrepancy: str | None = Field(
        default=None, description="Signed monetary difference (actual - expected) if applicable."
    )
    message: str = Field(description="Human-readable explanation for audit trail and RAG citations.")


class DocumentAuditReport(BaseModel):
    """Complete deterministic audit result for a single extracted document."""

    doc_id: str
    source_filename: str
    doc_type: Literal["service_invoice", "bank_statement", "scanned_receipt"]
    status: Literal["PASS", "FAIL"]
    finding_count: int = Field(ge=0)
    findings: list[AuditFinding]


class BenchmarkMetrics(BaseModel):
    """Classification metrics comparing deterministic audit findings against ground_truth.json."""

    evaluated_documents: int = Field(ge=0)
    true_positives: int = Field(ge=0)
    false_positives: int = Field(ge=0)
    false_negatives: int = Field(ge=0)
    true_negatives: int = Field(ge=0)
    precision: float = Field(ge=0.0, le=1.0)
    recall: float = Field(ge=0.0, le=1.0)
    f1_score: float = Field(ge=0.0, le=1.0)


class ConsolidatedAuditReport(BaseModel):
    """Portfolio-wide audit summary across all processed financial documents."""

    total_documents: int = Field(ge=0)
    passed_documents: int = Field(ge=0)
    failed_documents: int = Field(ge=0)
    total_findings: int = Field(ge=0)
    benchmark: BenchmarkMetrics | None = None
    reports: list[DocumentAuditReport]


def _audit_service_invoice(
    data: ServiceInvoiceSchema,
    tolerance: Decimal,
    strict_tax_id_format: bool,
) -> list[AuditFinding]:
    """Run arithmetic and CNPJ checks on a structured service invoice."""
    findings: list[AuditFinding] = []

    issuer_ok, issuer_reason = validate_cnpj(data.issuer_cnpj, strict_format=strict_tax_id_format)
    if not issuer_ok:
        findings.append(
            AuditFinding(
                rule_code="INVALID_ISSUER_CNPJ",
                severity="HIGH",
                page_number=data.page_number,
                field_path="extracted_data.issuer_cnpj",
                expected_value="Valid 14-digit Modulo-11 CNPJ",
                actual_value=data.issuer_cnpj,
                message=f"Issuer CNPJ check failed on page {data.page_number}: {issuer_reason}",
            )
        )

    recipient_ok, recipient_reason = validate_cnpj(
        data.recipient_cnpj, strict_format=strict_tax_id_format
    )
    if not recipient_ok:
        findings.append(
            AuditFinding(
                rule_code="INVALID_RECIPIENT_CNPJ",
                severity="HIGH",
                page_number=data.page_number,
                field_path="extracted_data.recipient_cnpj",
                expected_value="Valid 14-digit Modulo-11 CNPJ",
                actual_value=data.recipient_cnpj,
                message=f"Recipient CNPJ check failed on page {data.page_number}: {recipient_reason}",
            )
        )

    sum_of_declared_subtotals = Decimal("0.00")
    for idx, item in enumerate(data.items):
        qty_dec = Decimal(item.quantity)
        unit_dec = to_currency_decimal(item.unit_price)
        declared_sub = to_currency_decimal(item.subtotal)
        expected_sub = to_currency_decimal(qty_dec * unit_dec)

        diff_sub = declared_sub - expected_sub
        if abs(diff_sub) > tolerance:
            findings.append(
                AuditFinding(
                    rule_code="LINE_ITEM_MATH_MISMATCH",
                    severity="CRITICAL",
                    page_number=item.page_number,
                    field_path=f"extracted_data.items[{idx}].subtotal",
                    expected_value=f"{expected_sub:.2f}",
                    actual_value=f"{declared_sub:.2f}",
                    discrepancy=f"{diff_sub:+.2f}",
                    message=(
                        f"Line item '{item.description}' on page {item.page_number}: "
                        f"{item.quantity} x {unit_dec:.2f} = {expected_sub:.2f}, "
                        f"but subtotal is {declared_sub:.2f} (diff {diff_sub:+.2f})."
                    ),
                )
            )
        sum_of_declared_subtotals += declared_sub

    declared_total = to_currency_decimal(data.declared_total)
    expected_total = to_currency_decimal(sum_of_declared_subtotals)
    diff_total = declared_total - expected_total
    if abs(diff_total) > tolerance:
        findings.append(
            AuditFinding(
                rule_code="INVOICE_TOTAL_MISMATCH",
                severity="CRITICAL",
                page_number=data.page_number,
                field_path="extracted_data.declared_total",
                expected_value=f"{expected_total:.2f}",
                actual_value=f"{declared_total:.2f}",
                discrepancy=f"{diff_total:+.2f}",
                message=(
                    f"Invoice {data.invoice_number} total mismatch on page {data.page_number}: "
                    f"sum of line subtotals is {expected_total:.2f}, "
                    f"but declared_total is {declared_total:.2f} (diff {diff_total:+.2f})."
                ),
            )
        )

    return findings


def _audit_bank_statement(
    data: BankStatementSchema,
    tolerance: Decimal,
    strict_tax_id_format: bool,
) -> list[AuditFinding]:
    """Run ledger reconciliation and account holder CNPJ checks on a bank statement."""
    findings: list[AuditFinding] = []

    cnpj_ok, cnpj_reason = validate_cnpj(data.account_cnpj, strict_format=strict_tax_id_format)
    if not cnpj_ok:
        findings.append(
            AuditFinding(
                rule_code="INVALID_ACCOUNT_CNPJ",
                severity="HIGH",
                page_number=data.page_number,
                field_path="extracted_data.account_cnpj",
                expected_value="Valid 14-digit Modulo-11 CNPJ",
                actual_value=data.account_cnpj,
                message=f"Account holder CNPJ check failed on page {data.page_number}: {cnpj_reason}",
            )
        )

    opening = to_currency_decimal(data.opening_balance)
    tx_sum = sum((to_currency_decimal(tx.amount) for tx in data.transactions), Decimal("0.00"))
    expected_closing = to_currency_decimal(opening + tx_sum)
    declared_closing = to_currency_decimal(data.declared_closing_balance)

    diff_closing = declared_closing - expected_closing
    if abs(diff_closing) > tolerance:
        findings.append(
            AuditFinding(
                rule_code="STATEMENT_BALANCE_MISMATCH",
                severity="CRITICAL",
                page_number=data.page_number,
                field_path="extracted_data.declared_closing_balance",
                expected_value=f"{expected_closing:.2f}",
                actual_value=f"{declared_closing:.2f}",
                discrepancy=f"{diff_closing:+.2f}",
                message=(
                    f"Bank statement reconciliation mismatch on page {data.page_number}: "
                    f"opening ({opening:.2f}) + net transactions ({tx_sum:+.2f}) = {expected_closing:.2f}, "
                    f"but declared closing balance is {declared_closing:.2f} (diff {diff_closing:+.2f})."
                ),
            )
        )

    return findings


def _audit_scanned_receipt(
    data: ScannedReceiptSchema,
    strict_tax_id_format: bool,
) -> list[AuditFinding]:
    """Run payer CNPJ and payee CPF check-digit validation on a scanned receipt."""
    findings: list[AuditFinding] = []

    payer_ok, payer_reason = validate_cnpj(data.payer_cnpj, strict_format=strict_tax_id_format)
    if not payer_ok:
        findings.append(
            AuditFinding(
                rule_code="INVALID_PAYER_CNPJ",
                severity="HIGH",
                page_number=data.page_number,
                field_path="extracted_data.payer_cnpj",
                expected_value="Valid 14-digit Modulo-11 CNPJ",
                actual_value=data.payer_cnpj,
                message=f"Payer CNPJ check failed on page {data.page_number}: {payer_reason}",
            )
        )

    payee_ok, payee_reason = validate_cpf(data.payee_cpf, strict_format=strict_tax_id_format)
    if not payee_ok:
        findings.append(
            AuditFinding(
                rule_code="INVALID_PAYEE_CPF",
                severity="HIGH",
                page_number=data.page_number,
                field_path="extracted_data.payee_cpf",
                expected_value="Valid 11-digit Modulo-11 CPF",
                actual_value=data.payee_cpf,
                message=f"Payee CPF check failed on page {data.page_number}: {payee_reason}",
            )
        )

    return findings


def audit_document(
    envelope: ExtractedDocumentEnvelope,
    tolerance: float = 0.01,
    strict_tax_id_format: bool = False,
) -> DocumentAuditReport:
    """Audit an extracted document envelope using 100% deterministic financial rules."""
    if not 0.0 <= tolerance <= 1.0:
        raise ValueError(f"tolerance must be between 0.0 and 1.0, got {tolerance}")

    tolerance_dec = to_currency_decimal(tolerance)
    payload = envelope.extracted_data

    if isinstance(payload, ServiceInvoiceSchema):
        findings = _audit_service_invoice(payload, tolerance_dec, strict_tax_id_format)
    elif isinstance(payload, BankStatementSchema):
        findings = _audit_bank_statement(payload, tolerance_dec, strict_tax_id_format)
    elif isinstance(payload, ScannedReceiptSchema):
        findings = _audit_scanned_receipt(payload, strict_tax_id_format)
    else:
        raise TypeError(f"Unsupported extracted_data payload type: {type(payload).__name__}")

    status: Literal["PASS", "FAIL"] = "FAIL" if findings else "PASS"
    logger.debug(
        f"[DEBUG] Audited {envelope.source_filename}: status={status}, findings={len(findings)}"
    )

    return DocumentAuditReport(
        doc_id=envelope.doc_id,
        source_filename=envelope.source_filename,
        doc_type=envelope.doc_type,
        status=status,
        finding_count=len(findings),
        findings=findings,
    )