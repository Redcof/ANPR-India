import re
from typing import ClassVar


class IndianPlateNormalizer:
    """
    Normalizes and validates Indian vehicle license plates by fixing common OCR
    character-to-digit and digit-to-character confusions across 3 formats.
    """

    # Constant Regex Patterns
    STANDARD_REGEX: ClassVar[re.Pattern[str]] = re.compile(
        r"^[A-Z]{2}[0-9]{1,2}[A-Z]{1,3}[0-9]{4}$"
    )
    BH_SERIES_REGEX: ClassVar[re.Pattern[str]] = re.compile(
        r"^[0-9]{2}BH[0-9]{4}[A-Z]{1,2}$"
    )
    DIPLOMATIC_REGEX: ClassVar[re.Pattern[str]] = re.compile(
        r"^[0-9]{1,3}(?:CD|CC|UN)[0-9]{1,4}$"
    )
    # List of 28 States and 8 Union Territories codes
    VALID_STATE_CODES: ClassVar[frozenset[str]] = frozenset(
        {
            "AN",
            "AP",
            "AR",
            "AS",
            "BR",
            "CG",
            "CH",
            "DD",
            "DL",
            "DN",
            "GA",
            "GJ",
            "HP",
            "HR",
            "JH",
            "JK",
            "KA",
            "KL",
            "LA",
            "LD",
            "MH",
            "ML",
            "MN",
            "MP",
            "MZ",
            "NL",
            "OD",
            "OR",
            "PB",
            "PY",
            "RJ",
            "SK",
            "TN",
            "TR",
            "TS",
            "UK",
            "UP",
            "WB",
        }
    )

    # Mapping dictionaries for OCR correction
    DICT_CHAR_TO_INT: ClassVar[dict[str, str]] = {
        "O": "0",
        "I": "1",
        "J": "3",
        "A": "4",
        "G": "6",
        "S": "5",
    }

    DICT_INT_TO_CHAR: ClassVar[dict[str, str]] = {
        "0": "O",
        "1": "I",
        "3": "J",
        "4": "A",
        "6": "G",
        "5": "S",
    }

    def normalize(self, raw_plate: str) -> str | None:
        """
        Cleans, corrects OCR errors, and validates a raw plate string.
        Returns the normalized string if valid, or None if invalid.
        """
        if not raw_plate:
            return None

        # 1. Clean whitespace, hyphens, and non-alphanumeric noise
        cleaned = re.sub(r"[^A-Z0-9]", "", raw_plate.upper())

        # 2. Try matching against the 3 use-cases in order of likelihood
        for handler in (
            self._try_bh_series,
            self._try_diplomatic,
            self._try_standard,
        ):
            result = handler(cleaned)
            if result:
                return result

        return None

    def _to_letters(self, text: str) -> str:
        """Converts digits in an expected-letter zone to equivalent letters."""
        return "".join(self.DICT_INT_TO_CHAR.get(ch, ch) for ch in text)

    def _to_digits(self, text: str) -> str:
        """Converts letters in an expected-digit zone to equivalent digits."""
        return "".join(self.DICT_CHAR_TO_INT.get(ch, ch) for ch in text)

    def _try_bh_series(self, plate: str) -> str | None:
        """Use-Case 1: Bharat Series (e.g., 22BH1234AB -> 9 or 10 chars)"""
        if len(plate) not in (9, 10):
            return None

        # Positional structure: [2 digits] + [2 letters 'BH'] + [4 digits] + [1-2 letters]
        part1_year = self._to_digits(plate[0:2])
        part2_bh = self._to_letters(plate[2:4])
        part3_num = self._to_digits(plate[4:8])
        part4_series = self._to_letters(plate[8:])

        candidate = f"{part1_year}{part2_bh}{part3_num}{part4_series}"
        return candidate if self.BH_SERIES_REGEX.match(candidate) else None

    def _try_diplomatic(self, plate: str) -> str | None:
        """Use-Case 2: Diplomatic / UN Series (e.g., 77CD1234)"""
        # Look for CD, CC, or UN (accounting for OCR misreads like 0 -> D isn't in map, but C/U/N are letters)
        match = re.search(r"(CD|CC|UN)", plate)
        if not match:
            return None

        idx_start, idx_end = match.span()
        country_code = self._to_digits(plate[:idx_start])
        code_type = plate[idx_start:idx_end]
        vehicle_num = self._to_digits(plate[idx_end:])

        candidate = f"{country_code}{code_type}{vehicle_num}"
        return candidate if self.DIPLOMATIC_REGEX.match(candidate) else None

    def _try_standard(self, plate: str) -> str | None:
        """Use-Case 3: Standard State/UT Plate (e.g., KA01AB1234, DL1C1234)"""
        state = self._to_letters(plate[:2])
        if state not in self.VALID_STATE_CODES:
            return None
        if not (8 <= len(plate) <= 11):
            return None

        # First 2 chars are always State code (letters), last 4 are always digits
        state = self._to_letters(plate[:2])
        unique_num = self._to_digits(plate[-4:])
        middle = plate[2:-4]  # Contains RTO code (1-2 digits) + Series (1-3 letters)

        # Try splitting middle into [1-2 digits] and [1-3 letters]
        for rto_len in (2, 1):
            if len(middle) > rto_len:
                rto = self._to_digits(middle[:rto_len])
                series = self._to_letters(middle[rto_len:])
                candidate = f"{state}{rto}{series}{unique_num}"
                if self.STANDARD_REGEX.match(candidate):
                    return candidate

        return None


# --- Example Usage ---
if __name__ == "__main__":
    normalizer = IndianPlateNormalizer()

    test_plates = [
        "KA O1 AB 1234",  # 'O' instead of '0' in RTO -> KA01AB1234
        "MH-12-4B-I23S",  # '4' in series, 'I' & 'S' in digits -> MH12AB1235
        "22 BH I234 4B",  # BH series with OCR errors -> 22BH1234AB
        "77-CD-I2O",  # Diplomatic plate with OCR errors -> 77CD120
        "DL 1 C 9999",  # Single-digit Delhi RTO -> DL1C9999
        "INVALID123",  # Invalid format -> None
    ]

    for raw in test_plates:
        print(f"{raw:<16} -> {normalizer.normalize(raw)}")
