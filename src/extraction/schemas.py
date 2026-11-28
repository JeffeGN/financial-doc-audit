from typing import Literal
from pydantic import BaseModel, Field

DocumentFamily = Literal["service_invoice", "bank_statement", "scanned_receipt"]


class InvoiceLineItem(BaseModel):
    """Single billed service line inside a service invoice."""

    description: str = Field(description="Service description as printed on the invoice.")
    quantity: int = Field(ge=1, description="Billed quantity.")
    unit_price: float = Field(description="Unit price in BRL.")
    subtotal: float = Field(description="Declared line subtotal in BRL.")
    page_number: int = Field(ge=1, description="1-based page number where this item appears.")


class ServiceInvoiceSchema(BaseModel):
    """Structured representation of a Brazilian service invoice (NFS-e)."""

    invoice_number: str = Field(description="Official invoice number.")
    issue_date: str = Field(description="Normalized issue date in YYYY-MM-DD format.")
    issuer_name: str = Field(description="Service provider corporate name.")
    issuer_cnpj: str = Field(description="Service provider CNPJ exactly as printed.")
    recipient_name: str = Field(description="Client corporate name.")
    recipient_cnpj: str = Field(description="Client CNPJ exactly as printed.")
    items: list[InvoiceLineItem] = Field(description="All billed line items.")
    declared_total: float = Field(description="Declared total invoice amount in BRL.")
    page_number: int = Field(ge=1, description="1-based page number of the invoice total.")


class BankTransactionItem(BaseModel):
    """Single debit or credit ledger entry inside a corporate bank statement."""

    date: str = Field(description="Transaction date in YYYY-MM-DD format.")
    description: str = Field(description="Transaction description.")
    amount: float = Field(description="Signed amount in BRL (negative for debits, positive for credits).")
    page_number: int = Field(ge=1, description="1-based page number where this entry appears.")


class BankStatementSchema(BaseModel):
    """Structured representation of a corporate bank account statement."""

    bank_name: str = Field(description="Issuing bank name.")
    account_holder: str = Field(description="Account holder corporate name.")
    account_cnpj: str = Field(description="Account holder CNPJ exactly as printed.")
    agency: str = Field(description="Bank branch code.")
    account_number: str = Field(description="Bank account number.")
    opening_balance: float = Field(description="Opening balance in BRL.")
    declared_closing_balance: float = Field(description="Declared closing balance in BRL.")
    transactions: list[BankTransactionItem] = Field(description="All ledger entries in order.")
    page_number: int = Field(ge=1, description="1-based page number of the closing balance.")


class ScannedReceiptSchema(BaseModel):
    """Structured representation of a scanned payment receipt."""

    receipt_number: str = Field(description="Receipt identifier.")
    issue_date: str = Field(description="Payment date in YYYY-MM-DD format.")
    payer_name: str = Field(description="Payer corporate name.")
    payer_cnpj: str = Field(description="Payer CNPJ exactly as printed.")
    payee_name: str = Field(description="Payee full name.")
    payee_cpf: str = Field(description="Payee CPF exactly as printed.")
    service_description: str = Field(description="Description of the paid service.")
    declared_total: float = Field(description="Declared payment amount in BRL.")
    page_number: int = Field(ge=1, description="1-based page number of the receipt.")


class BatchServiceInvoiceItem(BaseModel):
    source_filename: str
    extracted_data: ServiceInvoiceSchema


class BatchServiceInvoiceResponse(BaseModel):
    documents: list[BatchServiceInvoiceItem]


class BatchBankStatementItem(BaseModel):
    source_filename: str
    extracted_data: BankStatementSchema


class BatchBankStatementResponse(BaseModel):
    documents: list[BatchBankStatementItem]


class BatchScannedReceiptItem(BaseModel):
    source_filename: str
    extracted_data: ScannedReceiptSchema


class BatchScannedReceiptResponse(BaseModel):
    documents: list[BatchScannedReceiptItem]


class MixedBatchDocumentItem(BaseModel):
    """Single extracted document inside a multi-family batch response."""

    source_filename: str = Field(
        description="Exact PDF filename from the '--- DOCUMENT FILE: <filename> ---' header."
    )
    doc_type: DocumentFamily = Field(
        description="Document category matching filename prefix and visual layout."
    )
    extracted_data: ServiceInvoiceSchema | BankStatementSchema | ScannedReceiptSchema = Field(
        description="Structured fields extracted for this specific document."
    )


class BatchMixedDocumentResponse(BaseModel):
    """Batch response containing extracted records across mixed document families."""

    documents: list[MixedBatchDocumentItem] = Field(
        description="Extracted structured payload for every attached PDF in the batch."
    )


class ExtractedDocumentEnvelope(BaseModel):
    """Persisted JSON envelope wrapping extracted structured data with lineage metadata."""

    doc_id: str
    source_filename: str
    doc_type: DocumentFamily
    model_used: str
    extracted_data: ServiceInvoiceSchema | BankStatementSchema | ScannedReceiptSchema