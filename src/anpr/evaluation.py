"""Reusable ANPR evaluation metrics."""

from __future__ import annotations

import re


def normalize_plate(text: str) -> str:
    """Normalize OCR text for alphanumeric, case-insensitive comparison."""
    return re.sub(r"[^A-Z0-9]", "", text.upper())


def intersection_over_union(
    box_a: tuple[int, int, int, int],
    box_b: tuple[int, int, int, int],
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
        left == right
        for left, right in zip(expected_normalized, predicted_normalized)
    )
    return correct / max(len(expected_normalized), len(predicted_normalized))
