import re
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP

CNPJ_FORMATTED_PATTERN = re.compile(r"^\d{2}\.\d{3}\.\d{3}/\d{4}-\d{2}$")
CPF_FORMATTED_PATTERN = re.compile(r"^\d{3}\.\d{3}\.\d{3}-\d{2}$")


def to_currency_decimal(
    value: float | int | str | Decimal,
    decimal_places: int = 2,
) -> Decimal:
    """Convert a numeric or string monetary value into a quantized Decimal using ROUND_HALF_UP."""
    if not 0 <= decimal_places <= 6:
        raise ValueError(f"decimal_places must be between 0 and 6, got {decimal_places}")

    try:
        raw_decimal = value if isinstance(value, Decimal) else Decimal(str(value))
    except InvalidOperation as exc:
        raise ValueError(f"Invalid monetary value for Decimal conversion: {value!r}") from exc

    quantizer = Decimal("1") if decimal_places == 0 else Decimal(f"1.{'0' * decimal_places}")
    return raw_decimal.quantize(quantizer, rounding=ROUND_HALF_UP)


def validate_cnpj(
    cnpj_raw: str,
    strict_format: bool = False,
) -> tuple[bool, str]:
    """Validate a Brazilian CNPJ using official Modulo-11 check digits."""
    cleaned = cnpj_raw.strip()
    if strict_format and not CNPJ_FORMATTED_PATTERN.match(cleaned):
        return False, f"CNPJ '{cleaned}' does not match strict mask XX.XXX.XXX/XXXX-XX."

    digits = re.sub(r"\D", "", cleaned)
    if len(digits) != 14:
        return False, f"CNPJ '{cleaned}' must contain 14 digits, found {len(digits)}."

    if len(set(digits)) == 1:
        return False, f"CNPJ '{cleaned}' cannot consist of identical repeated digits."

    weights_first = (5, 4, 3, 2, 9, 8, 7, 6, 5, 4, 3, 2)
    weights_second = (6, 5, 4, 3, 2, 9, 8, 7, 6, 5, 4, 3, 2)

    sum_first = sum(int(d) * w for d, w in zip(digits[:12], weights_first))
    rem_first = sum_first % 11
    expected_d1 = 0 if rem_first < 2 else 11 - rem_first

    if int(digits[12]) != expected_d1:
        return (
            False,
            f"CNPJ '{cleaned}' failed first check digit (expected {expected_d1}, got {digits[12]}).",
        )

    sum_second = sum(int(d) * w for d, w in zip(digits[:13], weights_second))
    rem_second = sum_second % 11
    expected_d2 = 0 if rem_second < 2 else 11 - rem_second

    if int(digits[13]) != expected_d2:
        return (
            False,
            f"CNPJ '{cleaned}' failed second check digit (expected {expected_d2}, got {digits[13]}).",
        )

    return True, "Valid CNPJ check digits."


def validate_cpf(
    cpf_raw: str,
    strict_format: bool = False,
) -> tuple[bool, str]:
    """Validate a Brazilian CPF using official Modulo-11 check digits."""
    cleaned = cpf_raw.strip()
    if strict_format and not CPF_FORMATTED_PATTERN.match(cleaned):
        return False, f"CPF '{cleaned}' does not match strict mask XXX.XXX.XXX-XX."

    digits = re.sub(r"\D", "", cleaned)
    if len(digits) != 11:
        return False, f"CPF '{cleaned}' must contain 11 digits, found {len(digits)}."

    if len(set(digits)) == 1:
        return False, f"CPF '{cleaned}' cannot consist of identical repeated digits."

    sum_first = sum(int(d) * w for d, w in zip(digits[:9], range(10, 1, -1)))
    rem_first = (sum_first * 10) % 11
    expected_d1 = 0 if rem_first == 10 else rem_first

    if int(digits[9]) != expected_d1:
        return (
            False,
            f"CPF '{cleaned}' failed first check digit (expected {expected_d1}, got {digits[9]}).",
        )

    sum_second = sum(int(d) * w for d, w in zip(digits[:10], range(11, 1, -1)))
    rem_second = (sum_second * 10) % 11
    expected_d2 = 0 if rem_second == 10 else rem_second

    if int(digits[10]) != expected_d2:
        return (
            False,
            f"CPF '{cleaned}' failed second check digit (expected {expected_d2}, got {digits[10]}).",
        )

    return True, "Valid CPF check digits."