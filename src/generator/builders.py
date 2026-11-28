import random
from datetime import timedelta
from decimal import Decimal, ROUND_HALF_UP
from typing import Any
from faker import Faker


def _quantize(value: Decimal) -> Decimal:
    """Round monetary values to two decimal places using standard financial rounding."""
    return value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def _generate_invalid_cnpj() -> str:
    """Generate a structurally formatted 14-digit CNPJ with invalid check digits."""
    base = "".join(str(random.randint(0, 9)) for _ in range(12))
    return f"{base[:2]}.{base[2:5]}.{base[5:8]}/{base[8:12]}-99"


def build_synthetic_dataset(seed: int = 42) -> list[dict[str, Any]]:
    """Build metadata and ground truth payloads for 18 synthetic financial documents."""
    random.seed(seed)
    fake = Faker("pt_BR")
    fake.seed_instance(seed)

    documents: list[dict[str, Any]] = []

    # Group A: 8 Service Invoices (3 layout styles, 2 math anomalies, 1 invalid CNPJ)
    for idx in range(1, 9):
        has_math_anomaly = idx in (4, 7)
        has_invalid_cnpj = idx == 6
        layout_variant = ((idx - 1) % 3) + 1

        items = []
        calculated_total = Decimal("0.00")
        for _ in range(random.randint(2, 4)):
            qty = random.randint(1, 5)
            unit_price = _quantize(Decimal(str(random.uniform(180.0, 1450.0))))
            subtotal = _quantize(unit_price * qty)
            calculated_total += subtotal
            items.append(
                {
                    "description": fake.bs().capitalize(),
                    "quantity": qty,
                    "unit_price": float(unit_price),
                    "subtotal": float(subtotal),
                }
            )

        declared_total = (
            _quantize(calculated_total + Decimal("250.00"))
            if has_math_anomaly
            else calculated_total
        )

        issue_date = fake.date_between(start_date="-6m", end_date="today")
        documents.append(
            {
                "doc_id": f"invoice_{idx:02d}",
                "filename": f"invoice_{idx:02d}.pdf",
                "doc_type": "service_invoice",
                "layout_variant": layout_variant,
                "is_scanned": False,
                "expected_audit_pass": not (has_math_anomaly or has_invalid_cnpj),
                "injected_anomalies": [
                    a
                    for a, flag in [
                        ("LINE_ITEMS_SUM_MISMATCH", has_math_anomaly),
                        ("INVALID_CNPJ_CHECK_DIGIT", has_invalid_cnpj),
                    ]
                    if flag
                ],
                "payload": {
                    "invoice_number": f"NFS-{2026000 + idx}",
                    "issue_date": issue_date.strftime("%d/%m/%Y")
                    if layout_variant != 2
                    else issue_date.strftime("%Y-%m-%d"),
                    "issuer_name": fake.company(),
                    "issuer_cnpj": _generate_invalid_cnpj()
                    if has_invalid_cnpj
                    else fake.cnpj(),
                    "recipient_name": fake.company(),
                    "recipient_cnpj": fake.cnpj(),
                    "items": items,
                    "calculated_total": float(calculated_total),
                    "declared_total": float(declared_total),
                },
            }
        )

    # Group B: 6 Corporate Bank Statements (2 bank layouts, 1 balance mismatch)
    for idx in range(1, 7):
        has_balance_anomaly = idx == 5
        layout_variant = ((idx - 1) % 2) + 1
        opening_balance = _quantize(Decimal(str(random.uniform(5000.0, 25000.0))))
        running_balance = opening_balance
        start_date = fake.date_between(start_date="-4m", end_date="-1m")

        transactions = []
        for t_idx in range(random.randint(5, 8)):
            is_credit = random.choice([True, False, False])
            amount = _quantize(Decimal(str(random.uniform(120.0, 3200.0))))
            signed_amount = amount if is_credit else -amount
            running_balance = _quantize(running_balance + signed_amount)
            tx_date = start_date + timedelta(days=t_idx * 3)
            transactions.append(
                {
                    "date": tx_date.strftime("%d/%m/%Y"),
                    "description": f"{'TED RECEBIDA' if is_credit else 'PAGTO FORNECEDOR'} - {fake.company()}",
                    "amount": float(signed_amount),
                    "use_parentheses_negative": (not is_credit) and (t_idx % 2 == 1),
                }
            )

        declared_closing = (
            _quantize(running_balance - Decimal("410.50"))
            if has_balance_anomaly
            else running_balance
        )

        documents.append(
            {
                "doc_id": f"statement_{idx:02d}",
                "filename": f"statement_{idx:02d}.pdf",
                "doc_type": "bank_statement",
                "layout_variant": layout_variant,
                "is_scanned": False,
                "expected_audit_pass": not has_balance_anomaly,
                "injected_anomalies": ["CLOSING_BALANCE_MISMATCH"]
                if has_balance_anomaly
                else [],
                "payload": {
                    "bank_name": "Banco Horizonte S.A."
                    if layout_variant == 1
                    else "Banco Meridian Corporativo",
                    "account_holder": fake.company(),
                    "account_cnpj": fake.cnpj(),
                    "agency": f"{random.randint(1000, 9999)}",
                    "account_number": f"{random.randint(10000, 99999)}-{random.randint(0, 9)}",
                    "opening_balance": float(opening_balance),
                    "calculated_closing_balance": float(running_balance),
                    "declared_closing_balance": float(declared_closing),
                    "transactions": transactions,
                },
            }
        )

    # Group C: 4 Scanned Receipts with visual noise and tilt (image-based PDFs)
    for idx in range(1, 5):
        amount = _quantize(Decimal(str(random.uniform(85.0, 980.0))))
        receipt_date = fake.date_between(start_date="-3m", end_date="today")
        documents.append(
            {
                "doc_id": f"receipt_scan_{idx:02d}",
                "filename": f"receipt_scan_{idx:02d}.pdf",
                "doc_type": "scanned_receipt",
                "layout_variant": 1,
                "is_scanned": True,
                "expected_audit_pass": True,
                "injected_anomalies": [],
                "payload": {
                    "receipt_number": f"REC-{9000 + idx}",
                    "issue_date": receipt_date.strftime("%d/%m/%Y"),
                    "payer_name": fake.company(),
                    "payer_cnpj": fake.cnpj(),
                    "payee_name": fake.name(),
                    "payee_cpf": fake.cpf(),
                    "service_description": f"Consultoria tecnica - {fake.bs()}",
                    "declared_total": float(amount),
                },
            }
        )

    return documents