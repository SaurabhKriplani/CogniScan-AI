"""Unit tests for Phase 3 layout reconstruction & optional OpenCV preprocessing."""

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import layout  # noqa: E402
import preprocessing  # noqa: E402


def test_relative_height_grouping():
    # High-res boxes where top-edge difference is 24px (> legacy 15px) but same visual row
    boxes = [
        {"text": "MRP", "x": 10, "y": 100, "x2": 100, "y2": 160, "height": 60},
        {"text": "INR", "x": 120, "y": 124, "x2": 190, "y2": 160, "height": 36},
        {"text": "45.00", "x": 210, "y": 102, "x2": 320, "y2": 160, "height": 58},
    ]
    legacy_lines = layout.group_into_lines(boxes, mode="legacy")
    rel_lines = layout.group_into_lines(boxes, mode="relative")
    # Legacy splits "INR" onto a separate line because |100 - 124| = 24 > 15
    assert len(legacy_lines) == 2
    # Relative keeps all three on the same line using median height
    assert rel_lines == ["MRP INR 45.00"]


def test_multicolumn_reading_order():
    # Header across top + 2 side-by-side columns + footer across bottom
    boxes = [
        # Full-width header
        {"text": "PRODUCT HEADER", "x": 50, "y": 10, "x2": 750, "y2": 40, "height": 30},
        # Left column (x: 50..250)
        {"text": "NET QTY: 100g", "x": 50, "y": 100, "x2": 250, "y2": 126, "height": 26},
        {"text": "MRP: INR 20", "x": 50, "y": 140, "x2": 250, "y2": 166, "height": 26},
        # Right column (x: 500..750) — huge horizontal gutter of 250px
        {"text": "INGREDIENTS:", "x": 500, "y": 100, "x2": 720, "y2": 126, "height": 26},
        {"text": "Wheat, Sugar", "x": 500, "y": 140, "x2": 720, "y2": 166, "height": 26},
        # Footer
        {"text": "COUNTRY OF ORIGIN: INDIA", "x": 50, "y": 240, "x2": 500, "y2": 268, "height": 28},
    ]
    lines = layout.group_into_lines(boxes, mode="multicolumn")
    assert lines == [
        "PRODUCT HEADER",
        "NET QTY: 100g",
        "MRP: INR 20",
        "INGREDIENTS:",
        "Wheat, Sugar",
        "COUNTRY OF ORIGIN: INDIA",
    ], f"Unexpected order: {lines}"


def test_preprocessing_steps_contract_and_effects():
    # Synthetic canvas with white text-like bars rotated by +6 degrees
    base = np.full((300, 600, 3), 255, dtype=np.uint8)
    for y in (80, 130, 180, 230):
        cv2.rectangle(base, (60, y), (540, y + 14), (20, 20, 20), -1)

    rot = cv2.getRotationMatrix2D((300, 150), 6.0, 1.0)
    skewed = cv2.warpAffine(base, rot, (600, 300), borderValue=(255, 255, 255))

    for name, fn in preprocessing.AVAILABLE_STEPS.items():
        out = fn(skewed)
        assert isinstance(out, np.ndarray), f"{name} did not return ndarray"
        assert out.dtype == np.uint8, f"{name} dtype != uint8"
        assert out.ndim == 3 and out.shape[2] == 3, f"{name} shape not RGB: {out.shape}"

    # Verify upscale enlarges small image (< 1000 min_side)
    small = np.full((200, 400, 3), 128, dtype=np.uint8)
    up = preprocessing.upscale(small)
    assert up.shape[0] > small.shape[0] and up.shape[1] > small.shape[1]

    # Verify upscale leaves large image unchanged
    large = np.full((1200, 1600, 3), 128, dtype=np.uint8)
    same = preprocessing.upscale(large)
    assert same.shape == large.shape

    # Verify parse_step_names rejects unknown steps
    assert preprocessing.parse_step_names("") == []
    assert preprocessing.parse_step_names("deskew, upscale") == ["deskew", "upscale"]
    try:
        preprocessing.parse_step_names("unknown_step")
        raise AssertionError("Should reject unknown step")
    except ValueError:
        pass


if __name__ == "__main__":
    test_relative_height_grouping()
    test_multicolumn_reading_order()
    test_preprocessing_steps_contract_and_effects()
    print("PHASE3_TESTS_OK")
