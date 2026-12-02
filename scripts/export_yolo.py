"""Convert Pascal VOC plate boxes to YOLO format and group files."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from PIL import Image
from tqdm.auto import tqdm

from anpr.dataset import load_split_manifests


def export_split(
    output_dir: Path,
    name: str,
    records: list,
    data_dir: Path,
) -> None:
    """Copy images and write YOLO labels for one split."""
    image_dir = output_dir / "images" / name
    label_dir = output_dir / "labels" / name
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)

    for record in tqdm(records, desc=f"Exporting {name}", unit="image"):
        with Image.open(record.image_path) as image:
            width, height = image.size
        relative_path = record.image_path.resolve().relative_to(data_dir.resolve())
        destination = image_dir / relative_path
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.exists():
            shutil.copy2(record.image_path, destination)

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
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument(
        "--manifest-dir",
        type=Path,
        default=Path("datasets/manifests"),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("datasets/yolo"))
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

        dataset = fo.load_dataset(args.fiftyone_dataset)
        dataset.export(
            export_dir=str(args.output_dir),
            dataset_type=fo.types.YOLOv5Dataset,
            label_field="ground_truth",
            split_field="split",
            classes=["license_plate"],
        )
        print(
            f"Exported FiftyOne dataset '{args.fiftyone_dataset}' to {args.output_dir}"
        )
        return

    splits = load_split_manifests(args.manifest_dir, args.data_dir)
    for name, split_records_list in splits.items():
        export_split(args.output_dir, name, split_records_list, args.data_dir)
    print({name: len(values) for name, values in splits.items()})


if __name__ == "__main__":
    main()
