"""Unit tests for format-aware Indian plate normalization before evaluation."""

from __future__ import annotations

import pytest

from anpr.indian_plate_norm import normalize


@pytest.mark.parametrize(
    ("ocr_text", "expected"),
    [
        # State/UT: 0 -> O in state/series letter slots, O -> 0 in RTO/number slots
        ("K0 01 AB 1234", "KO01AB1234"),
        ("KA O1 AB 1234", "KA01AB1234"),
        ("KA 01 A8 123O", "KA01AB1230"),
        ("DL 5C 0987", "DL5C0987"),
        # State/UT: 5 -> S in letter slots, S -> 5 in digit slots
        ("5A 01 AB 1234", "SA01AB1234"),
        ("KA 51 AB 1234", "KA51AB1234"),
        ("KA 01 5B 1234", "KA01SB1234"),
        ("KA 01 AB 123S", "KA01AB1235"),
        ("KA 01 S 1234", "KA01S1234"),
    ],
)
def test_state_ut_zero_o_and_five_s_normalization(ocr_text: str, expected: str) -> None:
    assert normalize(ocr_text) == expected


@pytest.mark.parametrize(
    ("ocr_text", "expected"),
    [
        # Bharat (BH): 2 digits + BH + 4 digits + 1-2 letters
        ("22 BH 1234 A0", "22BH1234AO"),
        ("22 BH 1234 OO", "22BH1234OO"),
        ("O2 BH 1234 AA", "02BH1234AA"),
        ("22 BH O234 AA", "22BH0234AA"),
        # Bharat (BH): 5/S in digit vs letter slots
        ("22 BH 123S AA", "22BH1235AA"),
        ("22 BH 5234 AA", "22BH5234AA"),
        ("22 BH 1234 5A", "22BH1234SA"),
        ("22 BH 1234 AS", "22BH1234AS"),
    ],
)
def test_bharat_zero_o_and_five_s_normalization(ocr_text: str, expected: str) -> None:
    assert normalize(ocr_text) == expected


@pytest.mark.parametrize(
    ("ocr_text", "expected"),
    [
        # Diplomatic: 1-3 digits + CD/CC/UN + 1-4 digits
        ("O19 CD O45", "019CD045"),
        ("19 CC 12O", "19CC120"),
        ("1O1 UN 005", "101UN005"),
        # Diplomatic: 5/S in numeric slots
        ("S19 CD 45", "519CD45"),
        ("19 CC S2", "19CC52"),
        ("101 UN 5S", "101UN55"),
    ],
)
def test_diplomatic_zero_o_and_five_s_normalization(
    ocr_text: str, expected: str
) -> None:
    assert normalize(ocr_text) == expected


@pytest.mark.parametrize(
    ("ocr_text", "expected"),
    [
        # Vintage (VA): 2 state letters + VA + 1-2 series letters + 1-4 digits
        ("K0 VA AB 1234", "KOVAAB1234"),
        ("KA VA O1 1234", "KAVAOI1234"),
        ("KA VA AB O05O", "KAVAAB0050"),
        # Vintage (VA): 5/S in letter vs digit slots
        ("5A VA AB 1234", "SAVAAB1234"),
        ("KA VA 5B 1234", "KAVASB1234"),
        ("KA VA AB S23S", "KAVAAB5235"),
    ],
)
def test_vintage_zero_o_and_five_s_normalization(ocr_text: str, expected: str) -> None:
    assert normalize(ocr_text) == expected


@pytest.mark.parametrize(
    ("ocr_text", "expected"),
    [
        # Defence: optional arrow/artifact + 2 year digits + 1 base letter + 5-6 serial digits + 1 class letter
        ("↑ O5 B 123456 A", "05B123456A"),
        ("21 B 12345O O", "21B123450O"),
        ("↑ 21 B O23456 A", "21B023456A"),
        # Defence: 5/S in year/serial digit slots vs base/class letter slots
        ("↑ S1 B 123456 A", "51B123456A"),
        ("21 S 123456 A", "21S123456A"),
        ("21 B 1234S6 A", "21B123456A"),
        ("21 B 123456 5", "21B123456S"),
    ],
)
def test_defence_zero_o_and_five_s_normalization(ocr_text: str, expected: str) -> None:
    assert normalize(ocr_text) == expected


@pytest.mark.parametrize(
    ("ocr_text", "expected"),
    [
        ("", ""),
        ("   ---  ", ""),
        ("TEMP 05/2026", "TEMP052026"),
    ],
)
def test_empty_and_unmatched_fallback(ocr_text: str, expected: str) -> None:
    assert normalize(ocr_text) == expected
