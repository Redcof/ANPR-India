"""Dataset parsing and analysis helpers for the ANPR package."""

from __future__ import annotations

import random
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

from tqdm.auto import tqdm


@dataclass(frozen=True)
class DatasetRecord:
    """A single plate annotation."""

    image_path: Path
    plate_text: str
    xmin: int
    ymin: int
    xmax: int
    ymax: int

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
    return DatasetRecord(image_path, plate_text, xmin, ymin, xmax, ymax)


def load_dataset(data_dir: Path) -> list[DatasetRecord]:
    """Load all resolvable plate annotations below a directory."""
    records = []
    for xml_path in tqdm(
        data_dir.rglob("*.xml"),
        desc="Loading annotations",
        unit="xml",
    ):
        record = parse_annotation(xml_path)
        if record is not None and record.image_path.is_file():
            records.append(record)
    return records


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
