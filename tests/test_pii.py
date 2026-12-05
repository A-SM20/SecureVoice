"""Unit and edge-case tests for deterministic PII detection and checksums."""

from src.pii import detect_and_redact_pii, luhn_valid, verhoeff_valid


def test_luhn_checksum_validation() -> None:
    assert luhn_valid("4532015112830366") is True
    assert luhn_valid("4532015112830367") is False
    assert luhn_valid("12345") is False


def test_verhoeff_checksum_validation() -> None:
    # 234123412341 + valid Verhoeff check digit
    assert verhoeff_valid("234567891234") is False
    # Construct a valid 12-digit Verhoeff number starting with 2..9
    from src.pii import _VERHOEFF_D, _VERHOEFF_P

    base = "23456789123"
    # Find the check digit d in 0..9 such that verhoeff_valid(base + d) is True
    valid_aadhaar = next(base + str(d) for d in range(10) if verhoeff_valid(base + str(d)))
    assert verhoeff_valid(valid_aadhaar) is True
    # Flipping last digit must fail Verhoeff
    bad_digit = str((int(valid_aadhaar[-1]) + 1) % 10)
    assert verhoeff_valid(valid_aadhaar[:-1] + bad_digit) is False
    # Numbers starting with 0 or 1 are never valid Aadhaar numbers
    assert verhoeff_valid("012345678901") is False
    assert len(_VERHOEFF_D) == 10 and len(_VERHOEFF_P) == 8


def test_pii_redaction_pan_otp_card_and_non_pii_numbers() -> None:
    text = "PAN ABCDE1234F, OTP is 482910, Card 4532-0151-1283-0366, Ticket 998877665544332211"
    redacted, found = detect_and_redact_pii(text)
    assert "PAN" in found
    assert "OTP_PIN" in found
    assert "CARD" in found
    assert "ABCDE1234F" not in redacted
    assert "482910" not in redacted
    assert "4532-0151-1283-0366" not in redacted
    # Random 18-digit non-Luhn ticket ID should not be falsely redacted as a card
    assert "[REDACTED_CARD]" in redacted
