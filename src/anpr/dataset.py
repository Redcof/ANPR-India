"""Dataset parsing and analysis helpers for the ANPR package."""

from __future__ import annotations

import csv
import hashlib
import os
from platform import platform
import random
import shutil
import xml.etree.ElementTree as ET
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from tqdm.auto import tqdm

SPLIT_NAMES = ("train", "val", "test")
MANIFEST_SCHEMA_VERSION = 2
MANIFEST_FIELDS = (
    "image_path",
    "plate_text",
    "xmin",
    "ymin",
    "xmax",
    "ymax",
    "annotation_path",
    "image_width",
    "image_height",
)
DUPLICATE_FIELDS = (
    "duplicate_image_path",
    "retained_image_path",
    "reason",
)


@dataclass(frozen=True)
class DatasetRecord:
    """A single plate annotation."""

    image_path: Path
    plate_text: str
    xmin: int
    ymin: int
    xmax: int
    ymax: int
    annotation_path: Path | None = None
    image_width: int | None = None
    image_height: int | None = None

    @property
    def width(self) -> int:
        """Return annotation width in pixels."""
        return self.xmax - self.xmin

    @property
    def height(self) -> int:
        """Return annotation height in pixels."""
        return self.ymax - self.ymin

    @property
    def aspect_ratio(self) -> float:
        """Return width-to-height ratio."""
        return self.width / max(self.height, 1)


@dataclass(frozen=True)
class DuplicateImage:
    """An image excluded because identical content was already retained."""

    duplicate_path: Path
    retained_path: Path
    reason: str


def parse_annotation(xml_path: Path) -> DatasetRecord | None:
    """Parse a Pascal VOC XML file and resolve its image path."""
    root = ET.parse(xml_path).getroot()
    filename = root.findtext("./filename")
    if not filename:
        return None

    image_path = xml_path.with_name(filename)
    if not image_path.exists():
        alternate = xml_path.parent / Path(filename).name
        if alternate.exists():
            image_path = alternate
        else:
            return None

    objects = root.findall("./object")
    if not objects:
        return None

    plate_text = objects[0].findtext("name", "").strip()
    box = objects[0].find("bndbox")
    if box is None:
        return None

    try:
        xmin = int(float(box.findtext("xmin", "0")))
        ymin = int(float(box.findtext("ymin", "0")))
        xmax = int(float(box.findtext("xmax", "0")))
        ymax = int(float(box.findtext("ymax", "0")))
    except ValueError:
        return None

    if xmax <= xmin or ymax <= ymin:
        return None

    def positive_dimension(name: str) -> int | None:
        try:
            value = int(root.findtext(f"./size/{name}", ""))
        except ValueError:
            return None
        return value if value > 0 else None

    return DatasetRecord(
        image_path,
        plate_text,
        xmin,
        ymin,
        xmax,
        ymax,
        annotation_path=xml_path,
        image_width=positive_dimension("width"),
        image_height=positive_dimension("height"),
    )


def load_dataset(data_dir: Path) -> list[DatasetRecord]:
    """Load all resolvable plate annotations below a directory."""
    records = []
    for xml_path in tqdm(
        sorted(data_dir.rglob("*.xml")),
        desc="Loading annotations",
        unit="xml",
    ):
        record = parse_annotation(xml_path)
        if record is not None and record.image_path.is_file():
            records.append(record)
    return records


def deduplicate_records(
    records: Iterable[DatasetRecord],
) -> tuple[list[DatasetRecord], list[DuplicateImage]]:
    """Keep one record per image content and report annotation conflicts."""
    unique_records = []
    records_by_path: dict[Path, DatasetRecord] = {}
    records_by_digest: dict[str, DatasetRecord] = {}
    duplicates = []

    for record in tqdm(records, desc="Deduplicating images", unit="image"):
        image_path = record.image_path.resolve()
        existing = records_by_path.get(image_path)
        if existing is not None:
            duplicates.append(
                DuplicateImage(
                    record.image_path,
                    existing.image_path,
                    _duplicate_reason(existing, record),
                )
            )
            continue

        digest = _image_digest(image_path)
        existing = records_by_digest.get(digest)
        if existing is not None:
            duplicates.append(
                DuplicateImage(
                    record.image_path,
                    existing.image_path,
                    _duplicate_reason(existing, record),
                )
            )
            records_by_path[image_path] = existing
            continue

        records_by_path[image_path] = record
        records_by_digest[digest] = record
        unique_records.append(record)

    return unique_records, duplicates


def _duplicate_reason(
    retained: DatasetRecord,
    duplicate: DatasetRecord,
) -> str:
    """Describe annotation differences between byte-identical images."""
    same_plate = retained.plate_text == duplicate.plate_text
    same_box = (
        retained.xmin,
        retained.ymin,
        retained.xmax,
        retained.ymax,
    ) == (
        duplicate.xmin,
        duplicate.ymin,
        duplicate.xmax,
        duplicate.ymax,
    )
    if same_plate and same_box:
        return "identical_annotation"
    if not same_plate and not same_box:
        return "plate_text_and_bounding_box_conflict"
    return "bounding_box_differs" if same_plate else "plate_text_conflict"


def _image_digest(image_path: Path) -> str:
    """Hash an image incrementally to avoid loading it into memory."""
    digest = hashlib.sha256()
    with image_path.open("rb") as image_file:
        for chunk in iter(lambda: image_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_split_manifests(
    splits: dict[str, list[DatasetRecord]],
    data_dir: Path,
    manifest_dir: Path,
) -> dict[str, int]:
    """Write unique split CSV files with image paths relative to data_dir."""
    data_root = data_dir.resolve()
    manifest_dir.mkdir(parents=True, exist_ok=True)
    counts = {}
    all_paths: set[str] = set()

    for split_name in SPLIT_NAMES:
        records = splits.get(split_name, [])
        manifest_path = manifest_dir / f"{split_name}.csv"
        with manifest_path.open("w", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=MANIFEST_FIELDS)
            writer.writeheader()
            for record in tqdm(
                records,
                desc=f"Writing {split_name} manifest",
                unit="image",
            ):
                image_path = record.image_path.resolve()
                try:
                    relative_path = image_path.relative_to(data_root).as_posix()
                except ValueError as exc:
                    raise ValueError(
                        f"Image path is outside data directory: {image_path}"
                    ) from exc
                if record.annotation_path is None:
                    raise ValueError(
                        f"Annotation path is missing for image: {image_path}"
                    )
                annotation_path = record.annotation_path.resolve()
                try:
                    relative_annotation_path = annotation_path.relative_to(
                        data_root
                    ).as_posix()
                except ValueError as exc:
                    raise ValueError(
                        f"Annotation path is outside data directory: {annotation_path}"
                    ) from exc
                if not annotation_path.is_file():
                    raise FileNotFoundError(
                        f"Annotation file does not exist: {annotation_path}"
                    )

                if relative_path in all_paths:
                    raise ValueError(
                        f"Image appears more than once in split manifests: "
                        f"{relative_path}"
                    )
                all_paths.add(relative_path)
                writer.writerow(
                    {
                        "image_path": relative_path,
                        "plate_text": record.plate_text,
                        "xmin": record.xmin,
                        "ymin": record.ymin,
                        "xmax": record.xmax,
                        "ymax": record.ymax,
                        "annotation_path": relative_annotation_path,
                        "image_width": record.image_width or "",
                        "image_height": record.image_height or "",
                    }
                )
        counts[split_name] = len(records)

    return counts


def write_duplicate_manifest(
    duplicates: Iterable[DuplicateImage],
    data_dir: Path,
    manifest_dir: Path,
) -> None:
    """Write duplicate and annotation-conflict details for review."""
    data_root = data_dir.resolve()
    duplicate_path = manifest_dir / "duplicates.csv"
    with duplicate_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=DUPLICATE_FIELDS)
        writer.writeheader()
        for duplicate in tqdm(
            duplicates,
            desc="Writing duplicate review",
            unit="image",
        ):
            writer.writerow(
                {
                    "duplicate_image_path": duplicate.duplicate_path.resolve()
                    .relative_to(data_root)
                    .as_posix(),
                    "retained_image_path": duplicate.retained_path.resolve()
                    .relative_to(data_root)
                    .as_posix(),
                    "reason": duplicate.reason,
                }
            )


def load_split_manifests(
    manifest_dir: Path,
    data_dir: Path,
) -> dict[str, list[DatasetRecord]]:
    """Load cached split CSVs without parsing or cleaning source XML files."""
    missing = [
        manifest_dir / f"{split_name}.csv"
        for split_name in SPLIT_NAMES
        if not (manifest_dir / f"{split_name}.csv").is_file()
    ]
    if missing:
        paths = ", ".join(str(path) for path in missing)
        raise FileNotFoundError(
            f"Missing split manifest(s): {paths}. Run scripts/analyze_dataset.py first."
        )

    data_root = data_dir.resolve()
    splits: dict[str, list[DatasetRecord]] = {}
    seen_paths: set[Path] = set()
    for split_name in SPLIT_NAMES:
        split_records = []
        manifest_path = manifest_dir / f"{split_name}.csv"
        with manifest_path.open(newline="", encoding="utf-8") as csv_file:
            reader = csv.DictReader(csv_file)
            if reader.fieldnames is None or not set(MANIFEST_FIELDS).issubset(
                reader.fieldnames
            ):
                raise ValueError(f"Invalid manifest header: {manifest_path}")

            for row in tqdm(
                reader,
                desc=f"Reading {split_name} manifest",
                unit="image",
            ):
                relative_path = Path(row["image_path"])
                if relative_path.is_absolute():
                    raise ValueError(
                        f"Manifest image path must be relative: {relative_path}"
                    )

                image_path = (data_root / relative_path).resolve()
                try:
                    image_path.relative_to(data_root)
                except ValueError as exc:
                    raise ValueError(
                        f"Manifest image path escapes data directory: {relative_path}"
                    ) from exc
                if not image_path.is_file():
                    raise FileNotFoundError(
                        f"Manifest image does not exist: {image_path}"
                    )
                annotation_relative_path = Path(row["annotation_path"])
                if annotation_relative_path.is_absolute():
                    raise ValueError(
                        "Manifest annotation path must be relative: "
                        f"{annotation_relative_path}"
                    )
                annotation_path = (data_root / annotation_relative_path).resolve()
                try:
                    annotation_path.relative_to(data_root)
                except ValueError as exc:
                    raise ValueError(
                        "Manifest annotation path escapes data directory: "
                        f"{annotation_relative_path}"
                    ) from exc
                if not annotation_path.is_file():
                    raise FileNotFoundError(
                        f"Manifest annotation does not exist: {annotation_path}"
                    )
                if image_path in seen_paths:
                    raise ValueError(
                        f"Image appears more than once in split manifests: "
                        f"{relative_path}"
                    )
                seen_paths.add(image_path)

                try:
                    record = DatasetRecord(
                        image_path=image_path,
                        plate_text=row["plate_text"],
                        xmin=int(row["xmin"]),
                        ymin=int(row["ymin"]),
                        xmax=int(row["xmax"]),
                        ymax=int(row["ymax"]),
                        annotation_path=annotation_path,
                        image_width=int(row["image_width"])
                        if row["image_width"]
                        else None,
                        image_height=int(row["image_height"])
                        if row["image_height"]
                        else None,
                    )
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        f"Invalid annotation row in {manifest_path}: {row}"
                    ) from exc
                split_records.append(record)
        splits[split_name] = split_records

    return splits


def create_dataset_symlinks(
    splits: dict[str, list[DatasetRecord]],
    data_dir: Path,
    image_root: Path,
    *,
    force: bool = False,
) -> int:
    """Create absolute image and XML symlinks under each split directory."""
    data_root = data_dir.resolve()
    link_root = image_root.resolve()
    desired_by_split: dict[str, dict[Path, Path]] = {}

    for split_name in SPLIT_NAMES:
        desired: dict[Path, Path] = {}
        for record in splits.get(split_name, []):
            if record.annotation_path is None:
                raise ValueError(
                    "Manifest is missing annotation paths; rerun analysis with "
                    "--force to regenerate it."
                )
            for source_path in (record.image_path, record.annotation_path):
                source = source_path.resolve()
                if not source.is_file():
                    raise FileNotFoundError(f"Dataset source does not exist: {source}")
                try:
                    relative_path = source.relative_to(data_root)
                except ValueError as exc:
                    raise ValueError(
                        f"Dataset source is outside data directory: {source}"
                    ) from exc
                destination = link_root / split_name / relative_path
                existing_target = desired.get(destination)
                if existing_target is not None and existing_target != source:
                    raise ValueError(f"Conflicting symlink destinations: {destination}")
                desired[destination] = source
        desired_by_split[split_name] = desired

    if force:
        for split_name in SPLIT_NAMES:
            split_root = link_root / split_name
            if not split_root.exists():
                continue
            desired = desired_by_split[split_name]
            for destination in tqdm(
                split_root.rglob("*"),
                desc=f"Checking {split_name} symlinks",
                unit="path",
            ):
                if not destination.is_symlink():
                    continue
                target = destination.resolve(strict=False)
                try:
                    target.relative_to(data_root)
                except ValueError:
                    continue
                if desired.get(destination) != target:
                    destination.unlink()

    created = 0
    for split_name in SPLIT_NAMES:
        for destination, target in tqdm(
            desired_by_split[split_name].items(),
            desc=f"Linking {split_name} images/XML",
            unit="link",
        ):
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.is_symlink():
                if destination.resolve(strict=False) == target:
                    continue
                raise FileExistsError(
                    f"Symlink destination points elsewhere: {destination}; "
                    "rerun analysis with --force to rebuild links."
                )
            if destination.exists():
                raise FileExistsError(
                    f"Refusing to replace non-symlink dataset file: {destination}"
                )
            # create symlink
            if os.name == "nt":
                # for windows create file
                shutil.copy2(target, destination)
            else:
                # for linux/mac/unix create symlink
                destination.symlink_to(target)
            created += 1

    return created


def classify_layout(record: DatasetRecord) -> str:
    """Classify plates as one- or two-line using box geometry.

    This is a weak proxy because the source annotations do not mark layout
    explicitly. A human-labelled layout field should replace this heuristic.
    """
    return "one_line" if record.aspect_ratio >= 2.0 else "two_line"


def split_records(
    records: list[DatasetRecord],
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, list[DatasetRecord]]:
    """Split records by image to prevent the same identity spanning splits."""
    grouped: dict[str, list[DatasetRecord]] = {}
    for record in tqdm(records, desc="Grouping plates", unit="image"):
        grouped.setdefault(record.plate_text, []).append(record)

    groups = list(grouped.values())
    random.Random(seed).shuffle(groups)
    train_end = int(len(groups) * train_ratio)
    val_end = train_end + int(len(groups) * val_ratio)
    split_records = {"train": [], "val": [], "test": []}
    for index, group in enumerate(tqdm(groups, desc="Assigning splits", unit="plate")):
        split_name = (
            "train" if index < train_end else "val" if index < val_end else "test"
        )
        split_records[split_name].extend(group)
    return split_records
