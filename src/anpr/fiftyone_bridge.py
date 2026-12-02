"""Optional FiftyOne integration for ANPR data analysis."""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable
from pathlib import Path

from PIL import Image
from tqdm.auto import tqdm

from .dataset import DatasetRecord, classify_layout
from .evaluation import character_accuracy, normalize_plate

logger = logging.getLogger(__name__)


def create_dataset(
    records: Iterable[DatasetRecord],
    splits: dict[str, list[DatasetRecord]],
    dataset_name: str = "india_anpr",
    replace_existing: bool = False,
) -> tuple[object, dict[str, int]]:
    """Create a persistent dataset, reusing it unless replacement is requested."""
    try:
        import fiftyone as fo
    except ImportError as exc:
        raise RuntimeError(
            "FiftyOne is not installed. Run pip install -r requirements.txt"
        ) from exc

    split_by_image: dict[str, str] = {}
    for split_name, split_records in splits.items():
        for record in split_records:
            split_by_image[str(record.image_path.resolve())] = split_name

    dataset_exists = fo.dataset_exists(dataset_name)
    if dataset_exists and not replace_existing:
        dataset = fo.load_dataset(dataset_name)
        record_counts = {
            split_name: len(dataset.match_tags(split_name))
            for split_name in ("train", "val", "test")
        }
        return dataset, record_counts

    if dataset_exists:
        fo.delete_dataset(dataset_name)
    dataset = fo.Dataset(dataset_name)
    dataset.persistent = True

    samples = []
    record_counts = {"train": 0, "val": 0, "test": 0}
    for record in tqdm(records, desc="Building FiftyOne samples", unit="image"):
        resolved = str(record.image_path.resolve())
        if not record.image_path.is_file():
            continue

        split_name = split_by_image.get(resolved, "unknown")
        with Image.open(record.image_path) as image:
            image_width, image_height = image.size

        layout = classify_layout(record)
        detections = fo.Detections(
            detections=[
                fo.Detection(
                    label="license_plate",
                    bounding_box=[
                        record.xmin / image_width,
                        record.ymin / image_height,
                        record.width / image_width,
                        record.height / image_height,
                    ],
                    plate_text=record.plate_text,
                    layout=layout,
                )
            ]
        )
        samples.append(
            fo.Sample(
                filepath=resolved,
                tags=[split_name, layout],
                split=split_name,
                plate_text=record.plate_text,
                normalized_plate_text=normalize_plate(record.plate_text),
                layout=layout,
                box_width_pixels=record.width,
                box_height_pixels=record.height,
                box_area_pixels=record.width * record.height,
                aspect_ratio=record.aspect_ratio,
                ground_truth=detections,
            )
        )
        if split_name in record_counts:
            record_counts[split_name] += 1

    dataset.add_samples(samples)
    dataset.compute_metadata()
    dataset.save()
    return dataset, record_counts


def add_prediction_results(
    dataset_name: str,
    predictions_path: Path,
) -> dict[str, float | int]:
    """Attach OCR predictions and hard-case tags to a FiftyOne dataset."""
    try:
        import fiftyone as fo
    except ImportError as exc:
        raise RuntimeError(
            "FiftyOne is not installed. Run pip install -r requirements.txt"
        ) from exc

    dataset = fo.load_dataset(dataset_name)
    predictions = json.loads(predictions_path.read_text(encoding="utf-8"))
    predictions_by_file: dict[str, list[dict]] = {}
    for prediction in tqdm(
        predictions,
        desc="Indexing predictions",
        unit="prediction",
    ):
        file_name = Path(str(prediction["image"])).name
        predictions_by_file.setdefault(file_name, []).append(prediction)

    exact_count = 0
    character_scores: list[float] = []
    hard_case_ids: list[str] = []

    for sample in tqdm(
        dataset,
        total=len(dataset),
        desc="Analyzing FiftyOne samples",
        unit="image",
    ):
        expected = str(sample.get_field("plate_text"))
        prediction_items = predictions_by_file.get(
            Path(sample.filepath).name,
            [],
        )
        best_prediction = max(
            prediction_items,
            key=lambda prediction: character_accuracy(
                expected,
                "" if prediction.get("text") is None else str(prediction["text"]),
            ),
            default=None,
        )
        detections = []
        text = (
            ""
            if best_prediction is None or best_prediction.get("text") is None
            else str(best_prediction["text"])
        )
        confidence = (
            float(best_prediction.get("confidence", 0.0))
            if best_prediction is not None
            else 0.0
        )
        layout = (
            str(best_prediction.get("layout", sample.layout))
            if best_prediction is not None
            else str(sample.layout)
        )
        score = character_accuracy(expected, text) if best_prediction else 0.0
        is_exact = bool(
            best_prediction and normalize_plate(expected) == normalize_plate(text)
        )
        character_scores.append(score)
        exact_count += int(is_exact)
        sample["ocr_text"] = text
        sample["ocr_confidence"] = confidence
        sample["ocr_exact_match"] = is_exact
        sample["character_accuracy"] = score
        sample[layout + "_ocr_match"] = is_exact

        for prediction in prediction_items:
            box = prediction.get("box")
            if box is not None:
                prediction_text = (
                    "" if prediction.get("text") is None else str(prediction["text"])
                )
                prediction_confidence = float(prediction.get("confidence", 0.0))
                x1, y1, x2, y2 = map(float, box)
                width = sample.metadata.width
                height = sample.metadata.height
                detections.append(
                    fo.Detection(
                        label="license_plate",
                        bounding_box=[
                            max(0.0, x1 / width),
                            max(0.0, y1 / height),
                            max(0.0, (x2 - x1) / width),
                            max(0.0, (y2 - y1) / height),
                        ],
                        confidence=float(
                            prediction.get("detection_score", prediction_confidence)
                        ),
                        ocr_text=prediction_text,
                        ocr_confidence=prediction_confidence,
                    )
                )

        if detections:
            sample["predictions"] = fo.Detections(detections=detections)

        hard = not prediction_items or confidence < 0.5 or not is_exact
        if hard:
            sample.tags.append("hard_case")
            if not prediction_items:
                sample.tags.append("missing_prediction")
            elif confidence < 0.5:
                sample.tags.append("low_confidence")
            if prediction_items and not is_exact:
                sample.tags.append("ocr_error")
            hard_case_ids.append(sample.id)
        sample.save()

    hard_view = dataset.select(hard_case_ids)
    dataset.save_view(f"{dataset_name}_hard_cases", hard_view)
    dataset.save()

    count = len(character_scores)
    return {
        "exact_match_accuracy": exact_count / count if count else 0.0,
        "mean_character_accuracy": (sum(character_scores) / count if count else 0.0),
        "hard_case_count": len(hard_case_ids),
    }


def summarize(dataset_name: str) -> dict[str, int]:
    """Report FiftyOne split and layout counts."""
    try:
        import fiftyone as fo
    except ImportError as exc:
        raise RuntimeError(
            "FiftyOne is not installed. Run pip install -r requirements.txt"
        ) from exc

    dataset = fo.load_dataset(dataset_name)
    return {
        "total": len(dataset),
        "train": len(dataset.match_tags("train")),
        "val": len(dataset.match_tags("val")),
        "test": len(dataset.match_tags("test")),
        "hard_cases": len(dataset.match_tags("hard_case")),
    }


def launch_app(dataset_name: str) -> None:
    """Launch the FiftyOne App for interactive hard-case analysis."""
    try:
        import fiftyone as fo
    except ImportError as exc:
        raise RuntimeError(
            "FiftyOne is not installed. Run pip install -r requirements.txt"
        ) from exc
    logger.info("Loading dataset: %s", dataset_name)
    dataset = fo.load_dataset(dataset_name)
    logger.info("Launching FiftyOne App")
    session = fo.launch_app(dataset, port=8090)
    logger.info("FiftyOne App session URL: %s", session.url)
    session.wait(-1)
