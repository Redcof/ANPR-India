"""Small unit tests for ANPR parsing and metrics."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from anpr.dataset import DatasetRecord, parse_annotation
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
            try:
                add_prediction_results("india_anpr", predictions)
            except RuntimeError as exc:
                self.assertIn("FiftyOne", str(exc))
            except ModuleNotFoundError:
                pass


if __name__ == "__main__":
    unittest.main()
