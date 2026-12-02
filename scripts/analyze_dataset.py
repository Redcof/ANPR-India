"""Generate a data-analysis report from Pascal VOC annotations."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from anpr.dataset import classify_layout, load_dataset


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument(
        "--output", type=Path, default=Path("reports/dataset_analysis.json")
    )
    args = parser.parse_args()

    records = load_dataset(args.data_dir)
    layouts = Counter(classify_layout(record) for record in records)
    texts = Counter(record.plate_text for record in records)
    report = {
        "annotation_count": len(records),
        "unique_plate_strings": len(texts),
        "duplicate_plate_strings": sum(count > 1 for count in texts.values()),
        "layout_proxy": dict(layouts),
        "most_common_plates": texts.most_common(20),
        "minimum_box_area": min(record.width * record.height for record in records)
        if records
        else 0,
        "maximum_box_area": max(record.width * record.height for record in records)
        if records
        else 0,
        "limitations": [
            "No vehicle bounding boxes are present.",
            "Plate layout is inferred by bbox aspect ratio; it is not an annotation.",
            "Several plate strings contain OCR-like noise and should be cleaned.",
        ],
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
