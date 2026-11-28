from decimal import Decimal
import pytest
from src.auditor.auditor import DocumentAuditReport, audit_document
from src.auditor.run_audit import compute_benchmark_metrics
from src.auditor.validators import to_currency_decimal, validate_cnpj, validate_cpf
from src.extraction.schemas import (
    BankStatementSchema,
    BankTransactionItem,
    ExtractedDocumentEnvelope,
    InvoiceLineItem,
    ScannedReceiptSchema,
    ServiceInvoiceSchema,
)


def test_to_currency_decimal_precision() -> None:
    """Ensure float inaccuracies are eliminated via ROUND_HALF_UP Decimal quantization."""
    val_a = to_currency_decimal(0.1)
    val_b = to_currency_decimal(0.2)
    assert val_a + val_b == Decimal("0.30")
    assert to_currency_decimal("1250.555") == Decimal("1250.56")


def test_validate_cnpj_modulo11() -> None:
    """Verify valid and invalid Brazilian CNPJs using Modulo-11 check digits."""
    ok_valid, _ = validate_cnpj("11.222.333/0001-81")
    assert ok_valid is True

    ok_invalid_digit, msg = validate_cnpj("61.849.593/1034-99")
    assert ok_invalid_digit is False
    assert "first check digit" in msg

    ok_repeated, _ = validate_cnpj("11.111.111/1111-11")
    assert ok_repeated is False


def test_validate_cpf_modulo11() -> None:
    """Verify valid and invalid Brazilian CPFs using Modulo-11 check digits."""
    ok_valid, _ = validate_cpf("529.982.247-25")
    assert ok_valid is True

    ok_invalid, msg = validate_cpf("529.982.247-20")
    assert ok_invalid is False
    assert "second check digit" in msg


def test_audit_service_invoice_pass_and_total_mismatch() -> None:
    """Confirm deterministic detection of invoice total discrepancies."""
    valid_invoice = ServiceInvoiceSchema(
        invoice_number="NFS-2026001",
        issue_date="2026-11-01",
        issuer_name="Alpha Tech Ltda",
        issuer_cnpj="11.222.333/0001-81",
        recipient_name="Beta Corp S.A.",
        recipient_cnpj="11.222.333/0001-81",
        items=[
            InvoiceLineItem(
                description="Data Pipeline Engineering",
                quantity=2,
                unit_price=1500.00,
                subtotal=3000.00,
                page_number=1,
            ),
            InvoiceLineItem(
                description="OCR Validation Module",
                quantity=1,
                unit_price=731.98,
                subtotal=731.98,
                page_number=1,
            ),
        ],
        declared_total=3731.98,
        page_number=1,
    )
    pass_envelope = ExtractedDocumentEnvelope(
        doc_id="invoice_ok",
        source_filename="invoice_ok.pdf",
        doc_type="service_invoice",
        model_used="gemini-3.8-flash",
        extracted_data=valid_invoice,
    )
    pass_report = audit_document(pass_envelope)
    assert pass_report.status == "PASS"
    assert pass_report.finding_count == 0

    tampered_invoice = valid_invoice.model_copy(update={"declared_total": 3981.98})
    fail_envelope = pass_envelope.model_copy(update={"extracted_data": tampered_invoice})
    fail_report = audit_document(fail_envelope)
    assert fail_report.status == "FAIL"
    assert fail_report.finding_count == 1
    assert fail_report.findings[0].rule_code == "INVOICE_TOTAL_MISMATCH"
    assert fail_report.findings[0].discrepancy == "+250.00"


def test_audit_bank_statement_reconciliation() -> None:
    """Confirm bank statement ledger reconciliation detects closing balance mismatches."""
    statement = BankStatementSchema(
        bank_name="Banco Exemplo S.A.",
        account_holder="Gamma Comércio Ltda",
        account_cnpj="11.222.333/0001-81",
        agency="0001",
        account_number="12345-6",
        opening_balance=20239.24,
        declared_closing_balance=16529.00,
        transactions=[
            BankTransactionItem(
                date="2026-11-05",
                description="Pagamento Fornecedor",
                amount=-3299.74,
                page_number=1,
            )
        ],
        page_number=1,
    )
    envelope = ExtractedDocumentEnvelope(
        doc_id="statement_fail",
        source_filename="statement_fail.pdf",
        doc_type="bank_statement",
        model_used="gemini-3.6-flash",
        extracted_data=statement,
    )
    report = audit_document(envelope)
    assert report.status == "FAIL"
    assert report.findings[0].rule_code == "STATEMENT_BALANCE_MISMATCH"
    assert report.findings[0].expected_value == "16939.50"
    assert report.findings[0].discrepancy == "-410.50"


def test_audit_scanned_receipt_invalid_cpf() -> None:
    """Confirm scanned receipt audit flags corrupted payee CPFs."""
    receipt = ScannedReceiptSchema(
        receipt_number="REC-9001",
        issue_date="2026-11-10",
        payer_name="Delta Serviços Ltda",
        payer_cnpj="11.222.333/0001-81",
        payee_name="João da Silva",
        payee_cpf="529.982.247-00",
        service_description="Consultoria Técnica",
        declared_total=850.00,
        page_number=1,
    )
    envelope = ExtractedDocumentEnvelope(
        doc_id="receipt_fail",
        source_filename="receipt_fail.pdf",
        doc_type="scanned_receipt",
        model_used="gemini-3.8-flash",
        extracted_data=receipt,
    )
    report = audit_document(envelope)
    assert report.status == "FAIL"
    assert report.findings[0].rule_code == "INVALID_PAYEE_CPF"


def test_compute_benchmark_metrics() -> None:
    """Verify Precision, Recall, and F1-Score calculation against ground truth labels."""
    reports = [
        DocumentAuditReport(
            doc_id="doc_1",
            source_filename="doc_1.pdf",
            doc_type="service_invoice",
            status="FAIL",
            finding_count=1,
            findings=[],
        ),
        DocumentAuditReport(
            doc_id="doc_2",
            source_filename="doc_2.pdf",
            doc_type="service_invoice",
            status="PASS",
            finding_count=0,
            findings=[],
        ),
    ]
    labels = {"doc_1": True, "doc_2": False}
    metrics = compute_benchmark_metrics(reports, labels)
    assert metrics.true_positives == 1
    assert metrics.true_negatives == 1
    assert metrics.false_positives == 0
    assert metrics.false_negatives == 0
    assert metrics.precision == pytest.approx(1.0)
    assert metrics.recall == pytest.approx(1.0)
    assert metrics.f1_score == pytest.approx(1.0)