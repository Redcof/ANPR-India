"""Reusable ANPR evaluation metrics."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from math import ceil, floor, isclose, isfinite
from numbers import Real
from pathlib import Path

from tqdm.auto import tqdm

from .dataset import DatasetRecord, classify_layout


def normalize_plate(text: str) -> str:
    """Normalize OCR text for alphanumeric, case-insensitive comparison."""
    return re.sub(r"[^A-Z0-9]", "", text.upper())


def parse_prediction_payload(
    payload: object,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    """Read current metadata-wrapped predictions and legacy prediction lists."""
    if isinstance(payload, list):
        prediction_items = payload
        metadata: object = {}
    elif isinstance(payload, Mapping):
        prediction_items = payload.get("predictions")
        metadata = payload.get("metadata", {})
    else:
        raise TypeError("Predictions JSON must be a list or metadata object")

    if not isinstance(prediction_items, list) or any(
        not isinstance(item, Mapping) for item in prediction_items
    ):
        raise ValueError("Predictions must contain a list of prediction objects")
    if not isinstance(metadata, Mapping):
        raise TypeError("Prediction metadata must be an object")

    return (
        [dict(item) for item in prediction_items],
        dict(metadata),
    )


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
    """Return sequence-aligned character similarity for plate OCR."""
    expected_normalized = normalize_plate(expected)
    predicted_normalized = normalize_plate(predicted)
    denominator = max(len(expected_normalized), len(predicted_normalized))
    if not denominator:
        return 1.0
    return 1.0 - _edit_distance(expected_normalized, predicted_normalized) / denominator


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


def _summarize_latency(values: Sequence[float]) -> dict[str, float | int]:
    return {
        "count": len(values),
        "mean": sum(values) / len(values),
        "p50": _percentile(values, 50),
        "p95": _percentile(values, 95),
        "p99": _percentile(values, 99),
    }


def _maximum_weight_assignment(
    scores: Sequence[Sequence[float | None]],
) -> list[tuple[int, int]]:
    """Maximize valid match count first, then total score, using Hungarian."""
    row_count = len(scores)
    if not row_count:
        return []
    column_count = len(scores[0])
    if not column_count:
        return []
    if any(len(row) != column_count for row in scores):
        raise ValueError("Assignment score rows must have the same number of columns")

    cardinality_bonus = min(row_count, column_count) + 1
    total_columns = column_count + row_count
    row_potential = [0.0] * (row_count + 1)
    column_potential = [0.0] * (total_columns + 1)
    column_owner = [0] * (total_columns + 1)
    previous_column = [0] * (total_columns + 1)

    def cost(row: int, column: int) -> float:
        if column >= column_count:
            return 0.0
        score = scores[row][column]
        return -(cardinality_bonus + score) if score is not None else 1.0

    for row in range(1, row_count + 1):
        column_owner[0] = row
        current_column = 0
        minimum_costs = [float("inf")] * (total_columns + 1)
        used_columns = [False] * (total_columns + 1)
        while True:
            used_columns[current_column] = True
            current_row = column_owner[current_column]
            delta = float("inf")
            next_column = 0
            for column in range(1, total_columns + 1):
                if used_columns[column]:
                    continue
                reduced_cost = (
                    cost(current_row - 1, column - 1)
                    - row_potential[current_row]
                    - column_potential[column]
                )
                if reduced_cost < minimum_costs[column]:
                    minimum_costs[column] = reduced_cost
                    previous_column[column] = current_column
                if minimum_costs[column] < delta:
                    delta = minimum_costs[column]
                    next_column = column
            for column in range(total_columns + 1):
                if used_columns[column]:
                    row_potential[column_owner[column]] += delta
                    column_potential[column] -= delta
                else:
                    minimum_costs[column] -= delta
            current_column = next_column
            if column_owner[current_column] == 0:
                break

        while current_column:
            next_column = previous_column[current_column]
            column_owner[current_column] = column_owner[next_column]
            current_column = next_column

    assignments = []
    for column in range(1, column_count + 1):
        row = column_owner[column]
        if row and scores[row - 1][column - 1] is not None:
            assignments.append((row - 1, column - 1))
    return assignments


def _frame_key(
    prediction: Mapping[str, object],
    prediction_index: int,
    data_root: Path,
    image_key: str | None,
) -> str:
    if image_key is not None:
        return image_key
    image = prediction.get("image")
    if isinstance(image, (str, Path)) and str(image):
        source_path = Path(str(image).replace("\\", "/"))
        path = source_path if source_path.is_absolute() else data_root / source_path
        return str(path.resolve())
    return f"unidentified-prediction-{prediction_index}"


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
    frame_latency_samples: dict[str, float] = {}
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
        frame_total_ms = prediction.get("frame_total_ms")
        if (
            isinstance(frame_total_ms, Real)
            and not isinstance(frame_total_ms, bool)
            and isfinite(frame_total_ms)
            and frame_total_ms >= 0
        ):
            key = _frame_key(prediction, index, data_root, image_key)
            frame_value = float(frame_total_ms)
            previous_value = frame_latency_samples.get(key)
            if previous_value is not None and not isclose(
                previous_value,
                frame_value,
                rel_tol=1e-6,
                abs_tol=1e-6,
            ):
                raise ValueError(f"Conflicting frame_total_ms values for image {key}")
            frame_latency_samples[key] = frame_value

    matched_predictions: dict[int, int] = {}
    used_predictions: set[int] = set()
    for image_key, image_records in tqdm(
        records_by_image.items(),
        total=len(records_by_image),
        desc="Matching predictions",
        unit="image",
    ):
        image_predictions = predictions_by_image.get(image_key, [])
        box_scores: list[list[float | None]] = []
        for record_index, record in image_records:
            ground_truth_box = (
                float(record.xmin),
                float(record.ymin),
                float(record.xmax),
                float(record.ymax),
            )
            row_scores = []
            for prediction_index in image_predictions:
                prediction = predictions[prediction_index]
                predicted_box = _prediction_box(prediction)
                if predicted_box is None:
                    row_scores.append(None)
                    continue
                overlap = intersection_over_union(ground_truth_box, predicted_box)
                row_scores.append(overlap if overlap >= iou_threshold else None)
            box_scores.append(row_scores)

        matched_records: set[int] = set()
        for local_record_index, local_prediction_index in _maximum_weight_assignment(
            box_scores
        ):
            record_index = image_records[local_record_index][0]
            prediction_index = image_predictions[local_prediction_index]
            matched_predictions[record_index] = prediction_index
            matched_records.add(record_index)
            used_predictions.add(prediction_index)

        text_records = [
            (record_index, record)
            for record_index, record in image_records
            if record_index not in matched_records
        ]
        text_predictions = [
            prediction_index
            for prediction_index in image_predictions
            if prediction_index not in used_predictions
            and _prediction_box(predictions[prediction_index]) is None
        ]
        text_scores = [
            [
                character_accuracy(
                    record.plate_text,
                    _prediction_text(predictions[index]),
                )
                for index in text_predictions
            ]
            for _, record in text_records
        ]
        for local_record_index, local_prediction_index in _maximum_weight_assignment(
            text_scores
        ):
            record_index = text_records[local_record_index][0]
            prediction_index = text_predictions[local_prediction_index]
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
        raw_exact = normalize_plate(record.plate_text) == normalize_plate(raw_text)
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
    latency_summary = {
        field: _summarize_latency(values) for field, values in latency_samples.items()
    }
    frame_latency_summary = (
        _summarize_latency(list(frame_latency_samples.values()))
        if frame_latency_samples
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
        report["latency_sample_unit"] = "per_prediction_or_crop"
        total_latency = latency_summary.get("total_ms")
        if total_latency and total_latency["mean"] > 0:
            report["throughput_predictions_per_second"] = 1000.0 / total_latency["mean"]
    if frame_latency_summary:
        report["frame_latency_ms"] = frame_latency_summary
        report["frame_latency_sample_unit"] = "unique_image"
        if frame_latency_summary["mean"] > 0:
            report["throughput_fps"] = 1000.0 / frame_latency_summary["mean"]

    return report
