import pytest

from anpr.indian_plate_norm import IndianPlateNormalizer


@pytest.fixture
def normalizer() -> IndianPlateNormalizer:
    return IndianPlateNormalizer()


class TestStandardPlates:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            # Clean standard plates
            ("KA01AB1234", "KA01AB1234"),
            ("DL1C1234", "DL1C1234"),
            ("MH12ABC9999", "MH12ABC9999"),
            # Whitespace, lowercase, and punctuation noise
            ("ka-01-ab-1234", "KA01AB1234"),
            ("  tn 09  bz  4321 ", "TN09BZ4321"),
            ("KA.05.MJ.1010", "KA05MJ1010"),
            # OCR char-to-int fixes in numeric slots (RTO & last 4 digits)
            ("KAO1AB1234", "KA01AB1234"),  # O -> 0 in RTO
            ("KA0IAB1234", "KA01AB1234"),  # I -> 1 in RTO
            ("KA01ABI234", "KA01AB1234"),  # I -> 1 in last 4
            ("KA01ABJAGS", "KA01AB3465"),  # J->3, A->4, G->6, S->5 in last 4
            ("KA01ABOOOO", "KA01AB0000"),  # O -> 0 in last 4
            # OCR int-to-char fixes in letter slots (State & series)
            ("K401AB1234", "KA01AB1234"),  # 4 -> A in state
            ("0D01AB1234", "OD01AB1234"),  # 0 -> O in state
            ("KA014B1234", "KA01AB1234"),  # 4 -> A in series
            ("KA01011234", "KA01OI1234"),  # 0 -> O, 1 -> I in series
            ("KA013651234", "KA01JGS1234"),  # 3->J, 6->G, 5->S in 3-letter series
        ],
    )
    def test_valid_and_ocr_corrected_standard(
        self, normalizer: IndianPlateNormalizer, raw: str, expected: str
    ) -> None:
        assert normalizer.normalize(raw) == expected


class TestBHSeriesPlates:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            # Clean BH series (1-letter and 2-letter series)
            ("22BH1234AB", "22BH1234AB"),
            ("23BH9876A", "23BH9876A"),
            ("24-BH-0001-ZZ", "24BH0001ZZ"),
            # OCR fixes on BH plates
            ("22BHI234AB", "22BH1234AB"),  # I -> 1 in number
            ("22BH12344B", "22BH1234AB"),  # 4 -> A in trailing series
            ("22BHJAGS5B", "22BH3465SB"),  # JAGS -> 3465 in number, 5 -> S in series
            ("2IBH1234AB", "21BH1234AB"),  # I -> 1 in year
        ],
    )
    def test_valid_and_ocr_corrected_bh(
        self, normalizer: IndianPlateNormalizer, raw: str, expected: str
    ) -> None:
        assert normalizer.normalize(raw) == expected


class TestDiplomaticPlates:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            # Clean diplomatic formats (CD, CC, UN)
            ("77CD1234", "77CD1234"),
            ("123CC1", "123CC1"),
            ("5UN99", "5UN99"),
            ("77-CD-12", "77CD12"),
            # OCR fixes in country code & vehicle number
            ("77CDI2O", "77CD120"),  # I -> 1, O -> 0
            ("I2UN34", "12UN34"),  # I -> 1 in country code
            ("O9CC45", "09CC45"),  # O -> 0 in country code
        ],
    )
    def test_valid_and_ocr_corrected_diplomatic(
        self, normalizer: IndianPlateNormalizer, raw: str, expected: str
    ) -> None:
        assert normalizer.normalize(raw) == expected


class TestInvalidInputs:
    @pytest.mark.parametrize(
        "invalid_raw",
        [
            "",
            "   ",
            "---",
            "12345",  # Too short
            "KA01AB12345678",  # Too long
            "INVALIDPLATE",  # No valid structure
            "KA01AB123Z",  # 'Z' has no digit mapping in last 4 digits
            "Z101AB1234",  # 'Z' has no digit mapping in state code
            "22XY1234AB",  # Not BH and starts with 2 unmappable digits ('2' not in DICT_INT_TO_CHAR)
        ],
    )
    def test_invalid_plates_return_none(
        self, normalizer: IndianPlateNormalizer, invalid_raw: str
    ) -> None:
        assert normalizer.normalize(invalid_raw) is None
