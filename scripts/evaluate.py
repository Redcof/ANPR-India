"""Evaluate normalized OCR accuracy against source plate strings."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from tqdm.auto import tqdm

from anpr.dataset import load_split_manifests
from anpr.evaluation import character_accuracy, normalize_plate


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument(
        "--manifest-dir",
        type=Path,
        default=Path("datasets/manifests"),
    )
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--output", type=Path, default=Path("reports/evaluation.json"))
    parser.add_argument(
        "--fiftyone-dataset",
        default=None,
        help="Optional FiftyOne dataset name to attach predictions",
    )
    args = parser.parse_args()

    if args.predictions is None:
        raise SystemExit("--predictions is required")

    predictions = json.loads(args.predictions.read_text(encoding="utf-8"))
    test_records = load_split_manifests(
        args.manifest_dir,
        args.data_dir,
    )["test"]
    expected_by_image = {}
    for record in tqdm(
        test_records,
        desc="Indexing test labels",
        unit="image",
    ):
        expected_by_image.setdefault(record.image_path.name, []).append(
            record.plate_text
        )

    exact = 0
    character_scores = []
    layout_results = Counter()
    for prediction in tqdm(
        predictions,
        desc="Evaluating predictions",
        unit="prediction",
    ):
        image_name = Path(prediction["image"]).name
        expected_values = expected_by_image.get(image_name, [])
        predicted = prediction["text"]
        if not expected_values:
            continue
        expected = expected_values[0]
        exact += normalize_plate(expected) == normalize_plate(predicted)
        character_scores.append(character_accuracy(expected, predicted))
        layout_results[prediction.get("layout", "unknown")] += 1

    count = len(character_scores)
    report = {
        "count": count,
        "exact_match_accuracy": exact / count if count else 0.0,
        "mean_character_accuracy": sum(character_scores) / count if count else 0.0,
        "layout_counts": dict(layout_results),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.fiftyone_dataset:
        from anpr.fiftyone_bridge import add_prediction_results

        fiftyone_metrics = add_prediction_results(
            args.fiftyone_dataset,
            args.predictions,
        )
        report["fiftyone"] = fiftyone_metrics
        args.output.write_text(
            json.dumps(report, indent=2) + "\n",
            encoding="utf-8",
        )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
