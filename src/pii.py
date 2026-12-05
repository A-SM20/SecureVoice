"""Deterministic PII detection and redaction with mathematical checksums."""

import re

# Verhoeff tables for 12-digit Aadhaar checksum validation
_VERHOEFF_D = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 2, 3, 4, 0, 6, 7, 8, 9, 5),
    (2, 3, 4, 0, 1, 7, 8, 9, 5, 6),
    (3, 4, 0, 1, 2, 8, 9, 5, 6, 7),
    (4, 0, 1, 2, 3, 9, 5, 6, 7, 8),
    (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
    (6, 5, 9, 8, 7, 1, 0, 4, 3, 2),
    (7, 6, 5, 9, 8, 2, 1, 0, 4, 3),
    (8, 7, 6, 5, 9, 3, 2, 1, 0, 4),
    (9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
)
_VERHOEFF_P = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 5, 7, 6, 2, 8, 3, 0, 9, 4),
    (5, 8, 0, 3, 7, 9, 6, 1, 4, 2),
    (8, 9, 1, 6, 0, 4, 3, 5, 2, 7),
    (9, 4, 5, 3, 1, 2, 6, 8, 7, 0),
    (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
    (2, 7, 9, 3, 8, 0, 6, 4, 1, 5),
    (7, 0, 4, 6, 9, 1, 3, 2, 5, 8),
)


def luhn_valid(digits: str) -> bool:
    """Return True if a 13-19 digit string passes the Luhn checksum."""
    if not digits.isdigit() or not (13 <= len(digits) <= 19):
        return False
    total = 0
    reverse_digits = digits[::-1]
    for idx, ch in enumerate(reverse_digits):
        val = int(ch)
        if idx % 2 == 1:
            val *= 2
            if val > 9:
                val -= 9
        total += val
    return total % 10 == 0


def verhoeff_valid(digits: str) -> bool:
    """Return True if a 12-digit string passes the Verhoeff checksum (Aadhaar)."""
    if not digits.isdigit() or len(digits) != 12 or digits[0] in ("0", "1"):
        return False
    c = 0
    for idx, ch in enumerate(reversed(digits)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[idx % 8][int(ch)]]
    return c == 0


_CARD_RE = re.compile(r"\b(?:\d[ -]?){13,19}\b")
_AADHAAR_RE = re.compile(r"\b[2-9]\d{3}[ -]?\d{4}[ -]?\d{4}\b")
_PAN_RE = re.compile(r"(?i)\b[A-Z]{5}[0-9]{4}[A-Z]\b")
_OTP_RE = re.compile(
    r"(?i)\b(?:otp|pin|cvv|passcode|verification code)\s*(?:number\s*)?(?:is|:|=)?\s*(\d{3,6})\b"
)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"(?<!\d)(?:\+91[-\s]?)?[6-9]\d{4}[-\s]?\d{5}(?!\d)")


def detect_and_redact_pii(text: str) -> tuple[str, list[str]]:
    """Detect and redact sensitive PII from text using deterministic validators."""
    if not text:
        return text, []

    found: list[str] = []
    redacted = text

    def _replace_card(match: re.Match[str]) -> str:
        digits = re.sub(r"[ -]", "", match.group(0))
        if luhn_valid(digits):
            found.append("CARD")
            return "[REDACTED_CARD]"
        return match.group(0)

    def _replace_aadhaar(match: re.Match[str]) -> str:
        digits = re.sub(r"[ -]", "", match.group(0))
        if verhoeff_valid(digits):
            found.append("AADHAAR")
            return "[REDACTED_AADHAAR]"
        return match.group(0)

    redacted = _CARD_RE.sub(_replace_card, redacted)
    redacted = _AADHAAR_RE.sub(_replace_aadhaar, redacted)

    if _PAN_RE.search(redacted):
        found.append("PAN")
        redacted = _PAN_RE.sub("[REDACTED_PAN]", redacted)

    if _OTP_RE.search(redacted):
        found.append("OTP_PIN")
        redacted = _OTP_RE.sub("[REDACTED_SECRET]", redacted)

    if _EMAIL_RE.search(redacted):
        found.append("EMAIL")
        redacted = _EMAIL_RE.sub("[REDACTED_EMAIL]", redacted)

    if _PHONE_RE.search(redacted):
        found.append("PHONE")
        redacted = _PHONE_RE.sub("[REDACTED_PHONE]", redacted)

    return redacted, sorted(set(found))
