"""Reusable ANPR evaluation metrics."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from math import ceil, floor, isfinite
from numbers import Real
from pathlib import Path

from tqdm.auto import tqdm

from .dataset import DatasetRecord, classify_layout


def normalize_plate(text: str) -> str:
    """Normalize OCR text for alphanumeric, case-insensitive comparison."""
    return re.sub(r"[^A-Z0-9]", "", text.upper())


def intersection_over_union(
    box_a: tuple[float, float, float, float],
    box_b: tuple[float, float, float, float],
) -> float:
    """Calculate intersection-over-union for two Pascal-style boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    intersection = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - intersection
    return intersection / union if union else 0.0


def character_accuracy(expected: str, predicted: str) -> float:
    """Return average normalized position agreement for plate OCR."""
    expected_normalized = normalize_plate(expected)
    predicted_normalized = normalize_plate(predicted)
    if not expected_normalized:
        return 1.0 if not predicted_normalized else 0.0
    correct = sum(
        left == right for left, right in zip(expected_normalized, predicted_normalized)
    )
    return correct / max(len(expected_normalized), len(predicted_normalized))


def character_error_rate(expected: str, predicted: str) -> float:
    """Return normalized Levenshtein edits per ground-truth character."""
    expected_normalized = normalize_plate(expected)
    predicted_normalized = normalize_plate(predicted)
    if not expected_normalized:
        return 0.0 if not predicted_normalized else 1.0

    return _edit_distance(expected_normalized, predicted_normalized) / len(
        expected_normalized
    )


def _edit_distance(expected: str, predicted: str) -> int:
    """Return Levenshtein distance between already-normalized strings."""
    previous_row = list(range(len(predicted) + 1))
    for row_index, expected_character in enumerate(expected, start=1):
        current_row = [row_index]
        for column_index, predicted_character in enumerate(predicted, start=1):
            substitution_cost = int(expected_character != predicted_character)
            current_row.append(
                min(
                    current_row[-1] + 1,
                    previous_row[column_index] + 1,
                    previous_row[column_index - 1] + substitution_cost,
                )
            )
        previous_row = current_row

    return previous_row[-1]


def _prediction_box(
    prediction: Mapping[str, object],
) -> tuple[float, float, float, float] | None:
    box = prediction.get("box")
    if not isinstance(box, Sequence) or isinstance(box, (str, bytes)) or len(box) != 4:
        return None

    try:
        coordinates = tuple(float(value) for value in box)
    except (TypeError, ValueError, OverflowError):
        return None
    if not all(isfinite(value) for value in coordinates):
        return None
    x1, y1, x2, y2 = coordinates
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def _prediction_text(prediction: Mapping[str, object]) -> str:
    value = prediction.get("text")
    return "" if value is None else str(value)


def _prediction_confidence(prediction: Mapping[str, object]) -> float:
    value = prediction.get("detection_score", prediction.get("confidence", 0.0))
    if isinstance(value, Real) and not isinstance(value, bool) and isfinite(value):
        return float(value)
    return 0.0


def _prediction_group(
    prediction: Mapping[str, object],
    data_root: Path,
    aliases: Mapping[str, set[str]],
) -> tuple[str | None, bool]:
    image = prediction.get("image")
    if not isinstance(image, (str, Path)) or not str(image):
        return None, False

    source_path = Path(str(image).replace("\\", "/"))
    candidates = []
    if source_path.is_absolute():
        candidates.append(str(source_path.resolve()))
    else:
        candidates.extend(
            (
                str((data_root / source_path).resolve()),
                str((Path.cwd() / source_path).resolve()),
                source_path.as_posix(),
                source_path.name,
            )
        )

    ambiguous = False
    for candidate in candidates:
        matches = aliases.get(candidate, set())
        if len(matches) == 1:
            return next(iter(matches)), ambiguous
        ambiguous |= len(matches) > 1
    return None, ambiguous


def _percentile(values: Sequence[float], percentile: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentile / 100
    lower = floor(position)
    upper = ceil(position)
    fraction = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def evaluate_predictions(
    records: Sequence[DatasetRecord],
    predictions: Sequence[Mapping[str, object]],
    data_dir: Path,
    iou_threshold: float = 0.5,
) -> dict[str, object]:
    """Evaluate OCR outputs against all ground-truth plate records."""
    if not 0.0 <= iou_threshold <= 1.0:
        raise ValueError("IoU threshold must be between 0 and 1")

    data_root = data_dir.resolve()
    records_by_image: dict[str, list[tuple[int, DatasetRecord]]] = defaultdict(list)
    aliases: dict[str, set[str]] = defaultdict(set)
    for index, record in enumerate(
        tqdm(records, desc="Indexing test labels", unit="plate")
    ):
        image_key = str(record.image_path.resolve())
        records_by_image[image_key].append((index, record))
        aliases[image_key].add(image_key)
        try:
            aliases[record.image_path.resolve().relative_to(data_root).as_posix()].add(
                image_key
            )
        except ValueError:
            pass
        aliases[record.image_path.name].add(image_key)

    predictions_by_image: dict[str, list[int]] = defaultdict(list)
    ambiguous_prediction_paths = 0
    latency_samples: dict[str, list[float]] = defaultdict(list)
    for index, prediction in enumerate(
        tqdm(predictions, desc="Indexing predictions", unit="prediction")
    ):
        image_key, ambiguous = _prediction_group(prediction, data_root, aliases)
        ambiguous_prediction_paths += int(ambiguous)
        if image_key is not None:
            predictions_by_image[image_key].append(index)
        for field in ("preprocess_ms", "detector_ms", "ocr_ms", "total_ms"):
            value = prediction.get(field)
            if (
                isinstance(value, Real)
                and not isinstance(value, bool)
                and isfinite(value)
                and value >= 0
            ):
                latency_samples[field].append(float(value))

    matched_predictions: dict[int, int] = {}
    used_predictions: set[int] = set()
    for image_key, image_records in tqdm(
        records_by_image.items(),
        total=len(records_by_image),
        desc="Matching predictions",
        unit="image",
    ):
        image_predictions = predictions_by_image.get(image_key, [])
        box_candidates = []
        for record_index, record in image_records:
            ground_truth_box = (
                float(record.xmin),
                float(record.ymin),
                float(record.xmax),
                float(record.ymax),
            )
            for prediction_index in image_predictions:
                prediction = predictions[prediction_index]
                predicted_box = _prediction_box(prediction)
                if predicted_box is None:
                    continue
                overlap = intersection_over_union(ground_truth_box, predicted_box)
                if overlap >= iou_threshold:
                    box_candidates.append(
                        (
                            overlap,
                            _prediction_confidence(prediction),
                            record_index,
                            prediction_index,
                        )
                    )

        matched_records: set[int] = set()
        for _, _, record_index, prediction_index in sorted(
            box_candidates,
            key=lambda candidate: (
                -candidate[0],
                -candidate[1],
                candidate[2],
                candidate[3],
            ),
        ):
            if (
                record_index not in matched_records
                and prediction_index not in used_predictions
            ):
                matched_predictions[record_index] = prediction_index
                matched_records.add(record_index)
                used_predictions.add(prediction_index)

        text_candidates = []
        for record_index, record in image_records:
            if record_index in matched_records:
                continue
            for prediction_index in image_predictions:
                if prediction_index in used_predictions:
                    continue
                prediction = predictions[prediction_index]
                if _prediction_box(prediction) is not None:
                    continue
                text_candidates.append(
                    (
                        character_accuracy(
                            record.plate_text,
                            _prediction_text(prediction),
                        ),
                        record_index,
                        prediction_index,
                    )
                )

        for _, record_index, prediction_index in sorted(
            text_candidates,
            key=lambda candidate: (-candidate[0], candidate[1], candidate[2]),
        ):
            if (
                record_index not in matched_records
                and prediction_index not in used_predictions
            ):
                matched_predictions[record_index] = prediction_index
                matched_records.add(record_index)
                used_predictions.add(prediction_index)

    totals = {
        "exact": 0,
        "raw_exact": 0,
        "character_accuracy": 0.0,
        "edit_distance": 0,
        "ground_truth_characters": 0,
        "no_reads": 0,
        "validated_exact": 0,
        "validated_count": 0,
    }
    per_layout: dict[str, dict[str, int | float]] = {}
    layout_counts: dict[str, int] = defaultdict(int)

    for record_index, record in enumerate(
        tqdm(records, desc="Scoring predictions", unit="plate")
    ):
        prediction_index = matched_predictions.get(record_index)
        prediction = (
            predictions[prediction_index] if prediction_index is not None else {}
        )
        text = _prediction_text(prediction)
        raw_value = prediction.get("raw_text", text)
        raw_text = "" if raw_value is None else str(raw_value)
        normalized_exact = normalize_plate(record.plate_text) == normalize_plate(text)
        raw_exact = record.plate_text == raw_text
        is_no_read = not normalize_plate(text)
        edit_distance = _edit_distance(
            normalize_plate(record.plate_text),
            normalize_plate(text),
        )
        char_score = character_accuracy(record.plate_text, text)
        layout = classify_layout(record)

        totals["exact"] += int(normalized_exact)
        totals["raw_exact"] += int(raw_exact)
        totals["character_accuracy"] += char_score
        totals["edit_distance"] += edit_distance
        totals["ground_truth_characters"] += len(normalize_plate(record.plate_text))
        totals["no_reads"] += int(prediction_index is not None and is_no_read)

        layout_stats = per_layout.setdefault(
            layout,
            {
                "count": 0,
                "exact": 0,
                "raw_exact": 0,
                "character_accuracy": 0.0,
                "edit_distance": 0,
                "ground_truth_characters": 0,
                "validated_exact": 0,
                "validated_count": 0,
            },
        )
        layout_stats["count"] += 1
        layout_stats["exact"] += int(normalized_exact)
        layout_stats["raw_exact"] += int(raw_exact)
        layout_stats["character_accuracy"] += char_score
        layout_stats["edit_distance"] += edit_distance
        layout_stats["ground_truth_characters"] += len(
            normalize_plate(record.plate_text)
        )
        layout_counts[layout] += 1

        if prediction_index is not None:
            prediction = predictions[prediction_index]
            validated_value = prediction.get(
                "validated_text",
                prediction.get("postprocessed_text"),
            )
            if validated_value is not None:
                validated_text = str(validated_value)
                totals["validated_count"] += 1
                totals["validated_exact"] += int(
                    normalize_plate(record.plate_text)
                    == normalize_plate(validated_text)
                )
                layout_stats["validated_count"] += 1
                layout_stats["validated_exact"] += int(
                    normalize_plate(record.plate_text)
                    == normalize_plate(validated_text)
                )

    total_samples = len(records)
    matched_count = len(matched_predictions)
    missed_detections = total_samples - matched_count
    unmatched_predictions = len(predictions) - len(used_predictions)
    latency_summary: dict[str, dict[str, float | int]] = {}
    for field, values in latency_samples.items():
        latency_summary[field] = {
            "count": len(values),
            "mean": sum(values) / len(values),
            "p50": _percentile(values, 50),
            "p95": _percentile(values, 95),
            "p99": _percentile(values, 99),
        }

    total_latency = latency_summary.get("total_ms")
    throughput_fps = (
        1000.0 / total_latency["mean"]
        if total_latency and total_latency["mean"] > 0
        else None
    )
    per_layout_metrics: dict[str, dict[str, float | int]] = {}
    for layout, stats in per_layout.items():
        layout_count = int(stats["count"])
        layout_characters = int(stats["ground_truth_characters"])
        metric_values: dict[str, float | int] = {
            "count": layout_count,
            "exact_match_accuracy": int(stats["exact"]) / layout_count,
            "raw_exact_match_accuracy": int(stats["raw_exact"]) / layout_count,
            "mean_character_accuracy": float(stats["character_accuracy"])
            / layout_count,
            "character_error_rate": int(stats["edit_distance"]) / layout_characters
            if layout_characters
            else 0.0,
        }
        validated_count = int(stats["validated_count"])
        if validated_count:
            metric_values["validated_exact_match_accuracy"] = (
                int(stats["validated_exact"]) / validated_count
            )
        per_layout_metrics[layout] = metric_values

    report: dict[str, object] = {
        "count": total_samples,
        "total_test_samples": total_samples,
        "total_test_images": len(records_by_image),
        "evaluated_predictions": matched_count,
        "ocr_reads": matched_count - int(totals["no_reads"]),
        "missed_detections": missed_detections,
        "no_reads": int(totals["no_reads"]),
        "missed_or_no_read_count": missed_detections + int(totals["no_reads"]),
        "unmatched_predictions": unmatched_predictions,
        "false_positive_count": unmatched_predictions,
        "ambiguous_prediction_paths": ambiguous_prediction_paths,
        "exact_match_accuracy": int(totals["exact"]) / total_samples
        if total_samples
        else 0.0,
        "raw_exact_match_accuracy": int(totals["raw_exact"]) / total_samples
        if total_samples
        else 0.0,
        "mean_character_accuracy": float(totals["character_accuracy"]) / total_samples
        if total_samples
        else 0.0,
        "character_error_rate": int(totals["edit_distance"])
        / int(totals["ground_truth_characters"])
        if totals["ground_truth_characters"]
        else 0.0,
        "layout_counts": dict(layout_counts),
        "per_layout_metrics": per_layout_metrics,
        "matching_method": (
            "box_iou_with_text_fallback"
            if any(
                _prediction_box(prediction) is not None for prediction in predictions
            )
            and any(_prediction_box(prediction) is None for prediction in predictions)
            else "box_iou"
            if any(
                _prediction_box(prediction) is not None for prediction in predictions
            )
            else "best_text_similarity"
        ),
    }
    if totals["validated_count"]:
        report["validated_text_count"] = int(totals["validated_count"])
        report["validated_exact_match_accuracy"] = int(totals["validated_exact"]) / int(
            totals["validated_count"]
        )
    if latency_summary:
        report["latency_ms"] = latency_summary
        report["latency_sample_unit"] = "per_prediction"
        if throughput_fps is not None:
            report["throughput_fps"] = throughput_fps

    return report
