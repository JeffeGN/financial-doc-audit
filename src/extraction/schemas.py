from typing import Literal
from pydantic import BaseModel, Field


class InvoiceLineItem(BaseModel):
    """Schema representing a single billed service line item inside an invoice."""

    description: str = Field(description="Description of the service provided.")
    quantity: int = Field(ge=1, description="Quantity of service units billed.")
    unit_price: float = Field(ge=0.0, description="Unit price in BRL as a decimal number.")
    subtotal: float = Field(ge=0.0, description="Line item subtotal in BRL as a decimal number.")
    page_number: int = Field(ge=1, description="1-based page number within this specific document.")


class ServiceInvoiceSchema(BaseModel):
    """Structured extraction schema for Brazilian service invoices (NFS-e)."""

    doc_type: Literal["service_invoice"] = "service_invoice"
    invoice_number: str = Field(description="Invoice identifier number (e.g., NFS-2026001).")
    issue_date: str = Field(description="Issue date normalized to ISO format YYYY-MM-DD.")
    issuer_name: str = Field(description="Legal corporate name of the service provider.")
    issuer_cnpj: str = Field(description="Provider CNPJ exactly as written in the document.")
    recipient_name: str = Field(description="Legal corporate name of the service recipient.")
    recipient_cnpj: str = Field(description="Recipient CNPJ exactly as written in the document.")
    items: list[InvoiceLineItem] = Field(description="List of all billed service items.")
    declared_total: float = Field(
        description="Final total amount declared on the invoice in BRL as a decimal number."
    )
    page_number: int = Field(
        ge=1, description="1-based page number of the invoice total within this document."
    )


class BankTransactionItem(BaseModel):
    """Schema representing a single ledger entry in a bank statement."""

    date: str = Field(description="Transaction date normalized to ISO format YYYY-MM-DD.")
    description: str = Field(description="Transaction history or counterparty description.")
    amount: float = Field(
        description=(
            "Signed monetary value in BRL. Convert parenthesized amounts such as "
            "(R$ 410,50) or negative signs into negative floats like -410.50."
        )
    )
    page_number: int = Field(ge=1, description="1-based page number within this specific document.")


class BankStatementSchema(BaseModel):
    """Structured extraction schema for corporate bank account statements."""

    doc_type: Literal["bank_statement"] = "bank_statement"
    bank_name: str = Field(description="Name of the financial institution.")
    account_holder: str = Field(description="Corporate name of the account holder.")
    account_cnpj: str = Field(description="Account holder CNPJ exactly as written.")
    agency: str = Field(description="Bank branch/agency code.")
    account_number: str = Field(description="Checking account number with check digit.")
    opening_balance: float = Field(description="Opening balance in BRL as a decimal number.")
    declared_closing_balance: float = Field(
        description="Final closing balance declared at the end of the statement in BRL."
    )
    transactions: list[BankTransactionItem] = Field(
        description="Chronological list of all statement transactions."
    )
    page_number: int = Field(
        ge=1, description="1-based page number of the closing balance within this document."
    )


class ScannedReceiptSchema(BaseModel):
    """Structured extraction schema for rasterized/scanned payment receipts."""

    doc_type: Literal["scanned_receipt"] = "scanned_receipt"
    receipt_number: str = Field(description="Receipt identifier code (e.g., REC-9001).")
    issue_date: str = Field(description="Issue date normalized to ISO format YYYY-MM-DD.")
    payer_name: str = Field(description="Corporate name of the payer.")
    payer_cnpj: str = Field(description="Payer CNPJ exactly as written.")
    payee_name: str = Field(description="Full name of the individual payee.")
    payee_cpf: str = Field(description="Payee CPF exactly as written.")
    service_description: str = Field(description="Description of the service paid for.")
    declared_total: float = Field(description="Total amount received in BRL as a decimal number.")
    page_number: int = Field(
        ge=1, description="1-based page number where the receipt appears within this document."
    )


class BatchInvoiceItem(BaseModel):
    """Labeled invoice extraction item inside a multi-document batch."""

    source_filename: str = Field(description="Exact PDF filename label provided before this file.")
    extracted_data: ServiceInvoiceSchema


class BatchServiceInvoiceResponse(BaseModel):
    """Batch response containing extracted data for multiple service invoices."""

    documents: list[BatchInvoiceItem]


class BatchStatementItem(BaseModel):
    """Labeled bank statement extraction item inside a multi-document batch."""

    source_filename: str = Field(description="Exact PDF filename label provided before this file.")
    extracted_data: BankStatementSchema


class BatchBankStatementResponse(BaseModel):
    """Batch response containing extracted data for multiple bank statements."""

    documents: list[BatchStatementItem]


class BatchReceiptItem(BaseModel):
    """Labeled scanned receipt extraction item inside a multi-document batch."""

    source_filename: str = Field(description="Exact PDF filename label provided before this file.")
    extracted_data: ScannedReceiptSchema


class BatchScannedReceiptResponse(BaseModel):
    """Batch response containing extracted data for multiple scanned receipts."""

    documents: list[BatchReceiptItem]


class ExtractedDocumentEnvelope(BaseModel):
    """Unified output envelope wrapping extracted payload and audit metadata."""

    doc_id: str = Field(description="Document identifier matching the PDF stem.")
    source_filename: str = Field(description="Original PDF filename.")
    doc_type: Literal["service_invoice", "bank_statement", "scanned_receipt"]
    model_used: str = Field(description="Gemini model identifier used for extraction.")
    extracted_data: ServiceInvoiceSchema | BankStatementSchema | ScannedReceiptSchema