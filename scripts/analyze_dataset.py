"""Generate a data-analysis report from Pascal VOC annotations."""

from __future__ import annotations

import argparse
import json
import logging
from collections import Counter
from pathlib import Path

from tqdm.auto import tqdm

from anpr.dataset import (
    MANIFEST_SCHEMA_VERSION,
    SPLIT_NAMES,
    classify_layout,
    create_dataset_symlinks,
    deduplicate_records,
    load_dataset,
    load_split_manifests,
    split_records,
    write_duplicate_manifest,
    write_split_manifests,
)
from anpr.logging_config import configure_logging

logger = logging.getLogger(__name__)


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument(
        "--output", type=Path, default=Path("reports/dataset_analysis.json")
    )
    parser.add_argument(
        "--manifest-dir",
        type=Path,
        default=Path("datasets/manifests"),
    )
    parser.add_argument(
        "--symlink-dir",
        type=Path,
        default=Path("datasets/images"),
        help="Directory for per-split absolute symlinks to source images and XML",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Reparse, deduplicate, and regenerate existing split manifests",
    )
    args = parser.parse_args()

    manifest_paths = [
        args.manifest_dir / f"{split_name}.csv" for split_name in SPLIT_NAMES
    ]
    existing_manifests = [path.is_file() for path in manifest_paths]
    metadata_path = args.manifest_dir / "metadata.json"
    manifest_metadata = (
        json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata_path.is_file()
        else {}
    )
    if not args.force and all(existing_manifests):
        if manifest_metadata.get("schema_version") != MANIFEST_SCHEMA_VERSION:
            raise SystemExit(
                f"Manifests in {args.manifest_dir} lack required source paths or "
                "metadata; rerun with --force once to regenerate them."
            )
        splits = load_split_manifests(args.manifest_dir, args.data_dir)
        duplicates_removed_count = manifest_metadata.get("duplicate_images_removed", 0)
        logger.info("Using cached split manifests from %s", args.manifest_dir)
    else:
        if not args.force and any(existing_manifests):
            raise SystemExit(
                f"Incomplete split manifests in {args.manifest_dir}; "
                "rerun with --force to rebuild them."
            )

        records, duplicates = deduplicate_records(load_dataset(args.data_dir))
        splits = split_records(records, seed=args.seed)
        split_counts = write_split_manifests(
            splits,
            args.data_dir,
            args.manifest_dir,
        )
        manifest_metadata = {
            "schema_version": MANIFEST_SCHEMA_VERSION,
            "split_seed": args.seed,
            "duplicate_images_removed": len(duplicates),
            "duplicate_annotation_conflicts": dict(
                Counter(duplicate.reason for duplicate in duplicates)
            ),
            "split_counts": split_counts,
        }
        write_duplicate_manifest(
            duplicates,
            args.data_dir,
            args.manifest_dir,
        )
        duplicates_removed_count = len(duplicates)
        metadata_path = args.manifest_dir / "metadata.json"
        metadata_path.write_text(
            json.dumps(manifest_metadata, indent=2) + "\n",
            encoding="utf-8",
        )

    links_created = create_dataset_symlinks(
        splits,
        args.data_dir,
        args.symlink_dir,
        force=args.force,
    )
    logger.info(
        "Created %d absolute symlinks under %s (images and source XMLs)",
        links_created,
        args.symlink_dir,
    )

    records = [record for split_name in SPLIT_NAMES for record in splits[split_name]]
    layouts = Counter()
    texts = Counter()
    box_areas = []
    for record in tqdm(records, desc="Analyzing annotations", unit="image"):
        layouts[classify_layout(record)] += 1
        texts[record.plate_text] += 1
        box_areas.append(record.width * record.height)

    report = {
        "annotation_count": len(records) + duplicates_removed_count,
        "unique_images": len(records),
        "duplicate_images_removed": manifest_metadata.get("duplicate_images_removed"),
        "duplicate_annotation_conflicts": manifest_metadata.get(
            "duplicate_annotation_conflicts",
            {},
        ),
        "split_counts": {name: len(splits[name]) for name in SPLIT_NAMES},
        "manifest_dir": str(args.manifest_dir),
        "unique_plate_strings": len(texts),
        "duplicate_plate_strings": sum(count > 1 for count in texts.values()),
        "layout_proxy": dict(layouts),
        "most_common_plates": texts.most_common(100),
        "minimum_box_area": min(box_areas) if box_areas else 0,
        "maximum_box_area": max(box_areas) if box_areas else 0,
        "limitations": [
            "No vehicle bounding boxes are present.",
            "Plate layout is inferred by bbox aspect ratio; it is not an annotation.",
            "Several plate strings contain OCR-like noise and should be cleaned.",
        ],
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    logger.info("Dataset analysis report:\n%s", json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
