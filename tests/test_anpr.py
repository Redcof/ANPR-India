"""Small unit tests for ANPR parsing and metrics."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from anpr.dataset import DatasetRecord, parse_annotation, split_records
from anpr.evaluation import character_accuracy, intersection_over_union, normalize_plate
from anpr.fiftyone_bridge import add_prediction_results


class DatasetTests(unittest.TestCase):
    def test_parse_valid_pascal_voc_annotation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image = root / "sample.jpg"
            image.touch()
            xml = root / "sample.xml"
            xml.write_text(
                """
                <annotation><filename>sample.jpg</filename>
                <object><name>MH12AB1234</name><bndbox>
                <xmin>10</xmin><ymin>20</ymin><xmax>110</xmax><ymax>50</ymax>
                </bndbox></object></annotation>
                """,
                encoding="utf-8",
            )
            record = parse_annotation(xml)
            self.assertIsNotNone(record)
            assert record is not None
            self.assertEqual(record.plate_text, "MH12AB1234")
            self.assertEqual(record.width, 100)

    def test_iou(self) -> None:
        first = (0, 0, 10, 10)
        second = (5, 5, 15, 15)
        self.assertAlmostEqual(intersection_over_union(first, second), 25 / 175)

    def test_split_records_keeps_plate_identities_together(self) -> None:
        records = [
            DatasetRecord(Path(f"{index}.jpg"), plate, 0, 0, 10, 5)
            for index, plate in enumerate(["AA111", "AA111", "BB222", "CC333", "DD444"])
        ]

        splits = split_records(records, seed=7)

        self.assertEqual(sum(map(len, splits.values())), len(records))
        for plate in {record.plate_text for record in records}:
            containing_splits = [
                split_name
                for split_name, split in splits.items()
                if any(record.plate_text == plate for record in split)
            ]
            self.assertEqual(len(containing_splits), 1)


class EvaluationTests(unittest.TestCase):
    def test_normalization(self) -> None:
        self.assertEqual(normalize_plate(" mh-12 ab 1234 "), "MH12AB1234")

    def test_character_accuracy(self) -> None:
        self.assertAlmostEqual(
            character_accuracy("MH12AB1234", "MH12AB1235"),
            9 / 10,
        )

    def test_fiftyone_bridge_load_is_optional(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            predictions = Path(directory) / "predictions.json"
            predictions.write_text("[]", encoding="utf-8")
            with (
                patch.dict("sys.modules", {"fiftyone": None}),
                self.assertRaisesRegex(RuntimeError, "FiftyOne"),
            ):
                add_prediction_results("india_anpr", predictions)


if __name__ == "__main__":
    unittest.main()
