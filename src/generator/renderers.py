import random
from pathlib import Path
from typing import Any
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas


def _fmt_brl(value: float) -> str:
    """Format a float into Brazilian Real currency string."""
    formatted = f"{abs(value):,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")
    return f"-R$ {formatted}" if value < 0 else f"R$ {formatted}"


def render_service_invoice(doc: dict[str, Any], output_path: Path) -> None:
    """Render a synthetic service invoice PDF with layout variations."""
    payload = doc["payload"]
    variant = doc["layout_variant"]
    c = canvas.Canvas(str(output_path), pagesize=A4)
    width, height = A4

    header_color = (
        colors.HexColor("#1B365D")
        if variant == 1
        else colors.HexColor("#2C3E50")
        if variant == 2
        else colors.HexColor("#0F4C5C")
    )
    c.setFillColor(header_color)
    c.rect(40, height - 95, width - 80, 55, fill=1, stroke=0)

    c.setFillColor(colors.white)
    c.setFont("Helvetica-Bold", 14)
    title_map = {
        1: "NOTA FISCAL DE SERVICOS ELETRONICA (NFS-e)",
        2: "DOCUMENTO AUXILIAR DE PRESTACAO DE SERVICOS",
        3: "FATURA COMERCIAL E RECIBO DE SERVICOS",
    }
    c.drawString(55, height - 65, title_map[variant])
    c.setFont("Helvetica", 10)
    c.drawString(55, height - 82, f"Numero: {payload['invoice_number']}  |  Emissao: {payload['issue_date']}")

    c.setFillColor(colors.black)
    y = height - 130
    c.setFont("Helvetica-Bold", 10)
    c.drawString(45, y, "PRESTADOR DE SERVICOS:")
    c.setFont("Helvetica", 10)
    c.drawString(45, y - 15, f"Razao Social: {payload['issuer_name']}")
    c.drawString(45, y - 30, f"CNPJ: {payload['issuer_cnpj']}")

    y -= 60
    c.setFont("Helvetica-Bold", 10)
    c.drawString(45, y, "TOMADOR DE SERVICOS:")
    c.setFont("Helvetica", 10)
    c.drawString(45, y - 15, f"Razao Social: {payload['recipient_name']}")
    c.drawString(45, y - 30, f"CNPJ: {payload['recipient_cnpj']}")

    y -= 65
    c.setStrokeColor(colors.grey)
    c.line(45, y + 12, width - 45, y + 12)
    c.setFont("Helvetica-Bold", 9)
    c.drawString(45, y, "DESCRICAO DO SERVICO")
    c.drawString(320, y, "QTD")
    c.drawString(370, y, "VLR UNIT.")
    c.drawString(465, y, "SUBTOTAL")
    c.line(45, y - 5, width - 45, y - 5)

    y -= 22
    c.setFont("Helvetica", 9)
    for item in payload["items"]:
        c.drawString(45, y, item["description"][:48])
        c.drawString(325, y, str(item["quantity"]))
        c.drawString(370, y, _fmt_brl(item["unit_price"]))
        c.drawString(465, y, _fmt_brl(item["subtotal"]))
        y -= 18

    y -= 20
    c.line(45, y + 10, width - 45, y + 10)
    total_label = {1: "VALOR LIQUIDO DA NOTA:", 2: "TOTAL A PAGAR:", 3: "VLR. FINAL DECLARADO:"}[variant]
    c.setFont("Helvetica-Bold", 11)
    c.drawString(290, y - 8, f"{total_label} {_fmt_brl(payload['declared_total'])}")
    c.save()


def render_bank_statement(doc: dict[str, Any], output_path: Path) -> None:
    """Render a synthetic corporate bank statement PDF."""
    payload = doc["payload"]
    c = canvas.Canvas(str(output_path), pagesize=A4)
    width, height = A4

    c.setFont("Helvetica-Bold", 14)
    c.drawString(45, height - 55, payload["bank_name"])
    c.setFont("Helvetica", 10)
    c.drawString(45, height - 72, "EXTRATO DE CONTA CORRENTE EMPRESARIAL")
    c.drawString(
        45,
        height - 92,
        f"Titular: {payload['account_holder']} | CNPJ: {payload['account_cnpj']}",
    )
    c.drawString(
        45,
        height - 107,
        f"Agencia: {payload['agency']} | Conta: {payload['account_number']}",
    )

    y = height - 140
    c.setFont("Helvetica-Bold", 10)
    c.drawString(45, y, f"SALDO ANTERIOR: {_fmt_brl(payload['opening_balance'])}")

    y -= 30
    c.setFont("Helvetica-Bold", 9)
    c.drawString(45, y, "DATA")
    c.drawString(115, y, "HISTORICO / LANCAMENTO")
    c.drawString(455, y, "VALOR (R$)")
    c.line(45, y - 5, width - 45, y - 5)

    y -= 20
    c.setFont("Helvetica", 9)
    for tx in payload["transactions"]:
        amt = tx["amount"]
        if amt < 0 and tx["use_parentheses_negative"]:
            amt_str = f"({_fmt_brl(abs(amt))})"
        else:
            amt_str = _fmt_brl(amt)

        c.drawString(45, y, tx["date"])
        c.drawString(115, y, tx["description"][:55])
        c.drawString(455, y, amt_str)
        y -= 18

    y -= 20
    c.line(45, y + 10, width - 45, y + 10)
    c.setFont("Helvetica-Bold", 11)
    c.drawString(45, y - 8, f"SALDO FINAL DECLARADO: {_fmt_brl(payload['declared_closing_balance'])}")
    c.save()


def render_scanned_receipt(doc: dict[str, Any], output_path: Path) -> None:
    """Render a noisy, tilted raster image receipt and export as an image-only PDF."""
    payload = doc["payload"]
    img_width, img_height = 1240, 1754
    img = Image.new("RGB", (img_width, img_height), color=(246, 244, 238))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=24)
    title_font = ImageFont.load_default(size=32)

    draw.rectangle([70, 70, img_width - 70, 920], outline=(60, 60, 60), width=3)
    draw.text((110, 110), f"RECIBO DE PAGAMENTO - {payload['receipt_number']}", fill=(25, 25, 25), font=title_font)
    draw.line([(110, 165), (img_width - 110, 165)], fill=(80, 80, 80), width=2)

    lines = [
        f"Data de Emissao: {payload['issue_date']}",
        f"Pagador: {payload['payer_name']}",
        f"CNPJ Pagador: {payload['payer_cnpj']}",
        f"Beneficiario: {payload['payee_name']}",
        f"CPF Beneficiario: {payload['payee_cpf']}",
        f"Referente a: {payload['service_description']}",
        "",
        f"VALOR TOTAL RECEBIDO: {_fmt_brl(payload['declared_total'])}",
    ]

    y = 210
    for line in lines:
        draw.text((110, y), line, fill=(30, 30, 30), font=font)
        y += 55

    # Simulate scanner speckle noise and slight page tilt
    rng = random.Random(hash(doc["doc_id"]))
    for _ in range(3500):
        nx = rng.randint(0, img_width - 1)
        ny = rng.randint(0, img_height - 1)
        shade = rng.randint(150, 220)
        img.putpixel((nx, ny), (shade, shade, shade))

    tilted = img.rotate(
        angle=rng.uniform(-1.4, 1.4),
        resample=Image.Resampling.BICUBIC,
        expand=False,
        fillcolor=(238, 236, 230),
    )
    blurred = tilted.filter(ImageFilter.GaussianBlur(radius=0.6))
    blurred.save(str(output_path), format="PDF", resolution=150.0)