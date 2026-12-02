"""Convert Pascal VOC plate boxes to YOLO format and group files."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from PIL import Image
from tqdm.auto import tqdm

from anpr.dataset import DatasetRecord, load_split_manifests
from anpr.logging_config import configure_logging

logger = logging.getLogger(__name__)


def export_split(
    output_dir: Path,
    name: str,
    records: list[DatasetRecord],
    data_dir: Path,
) -> None:
    """Write YOLO labels alongside the analysis-created image symlinks."""
    image_dir = output_dir / "images" / name
    label_dir = output_dir / "labels" / name
    label_dir.mkdir(parents=True, exist_ok=True)

    for record in tqdm(records, desc=f"Exporting {name}", unit="image"):
        relative_path = record.image_path.resolve().relative_to(data_dir.resolve())
        image_link = image_dir / relative_path
        if not image_link.is_symlink():
            raise FileNotFoundError(
                f"Missing analysis-created image symlink: {image_link}. "
                "Run scripts/analyze_dataset.py first."
            )
        if image_link.resolve() != record.image_path.resolve():
            raise ValueError(f"Image symlink points to the wrong source: {image_link}")

        if record.image_width and record.image_height:
            width, height = record.image_width, record.image_height
        else:
            with Image.open(image_link) as image:
                width, height = image.size

        center_x = ((record.xmin + record.xmax) / 2) / width
        center_y = ((record.ymin + record.ymax) / 2) / height
        box_width = record.width / width
        box_height = record.height / height
        label_path = (label_dir / relative_path).with_suffix(".txt")
        label_path.parent.mkdir(parents=True, exist_ok=True)
        with label_path.open("w", encoding="utf-8") as label_file:
            label_file.write(
                f"0 {center_x:.6f} {center_y:.6f} {box_width:.6f} {box_height:.6f}\n"
            )


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument(
        "--manifest-dir",
        type=Path,
        default=Path("datasets/manifests"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output root (defaults to dataset for manifest export, './datasets' for FiftyOne)",
    )
    parser.add_argument(
        "--fiftyone-dataset",
        default=None,
        help="Export splits from this FiftyOne dataset instead of file parsing",
    )
    args = parser.parse_args()

    if args.fiftyone_dataset:
        try:
            import fiftyone as fo
        except ImportError as exc:
            raise SystemExit(
                "FiftyOne is not installed. Run pip install -r requirements.txt"
            ) from exc

        output_dir = args.output_dir or Path("datasets")
        dataset = fo.load_dataset(args.fiftyone_dataset)
        dataset.export(
            export_dir=str(output_dir),
            dataset_type=fo.types.YOLOv5Dataset,
            label_field="ground_truth",
            split_field="split",
            classes=["license_plate"],
        )
        logger.info(
            "Exported FiftyOne dataset '%s' to %s",
            args.fiftyone_dataset,
            output_dir,
        )
        return

    output_dir = args.output_dir or Path("datasets")
    splits = load_split_manifests(args.manifest_dir, args.data_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, split_records_list in splits.items():
        export_split(output_dir, name, split_records_list, args.data_dir)
    data_yaml = {
        "path": str(output_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {0: "license_plate"},
    }
    (output_dir / "data.yaml").write_text(
        json.dumps(data_yaml, indent=2) + "\n",
        encoding="utf-8",
    )
    logger.info(
        "YOLO export complete; split counts: %s",
        {name: len(values) for name, values in splits.items()},
    )


if __name__ == "__main__":
    main()
