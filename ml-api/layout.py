"""
Spatial OCR line grouping and multi-column reading-order reconstruction (Phase 3).

Supports three modes so eval.py can compare them directly:
- "legacy"      : original fixed y_threshold=15 top-edge grouping (single column)
- "relative"    : vertical-center grouping relative to median box height (single column)
- "multicolumn" : recursive X-Y cut band/column ordering + median-height line grouping
"""

from __future__ import annotations

import statistics
from typing import Any, Dict, List, Optional, Tuple


def _box_geometry(item: Dict[str, Any]) -> Tuple[float, float, float, float, float, float]:
    """Return (x1, y1, x2, y2, cy, height) with safe fallback for legacy dicts."""
    x1 = float(item.get("x", 0))
    y1 = float(item.get("y", 0))
    if "x2" in item and "y2" in item:
        x2 = float(item["x2"])
        y2 = float(item["y2"])
    else:
        w = float(item.get("w", 0))
        h = float(item.get("h", item.get("height", 20)))
        x2 = x1 + w
        y2 = y1 + h
    height = max(1.0, y2 - y1)
    cy = (y1 + y2) / 2.0
    return x1, y1, x2, y2, cy, height


def compute_median_height(ocr_data: List[Dict[str, Any]], default: float = 15.0) -> float:
    heights = [_box_geometry(item)[5] for item in ocr_data if item.get("y2") is not None or item.get("height") is not None]
    if not heights:
        return default
    return max(1.0, float(statistics.median(heights)))


def group_lines_legacy(ocr_data: List[Dict[str, Any]], y_threshold: float = 15.0) -> List[str]:
    """Original fixed-pixel top-edge line grouper."""
    lines: List[Dict[str, Any]] = []
    for item in ocr_data:
        y = item["y"]
        placed = False
        for line in lines:
            if abs(line["y"] - y) <= y_threshold:
                line["words"].append(item)
                line["words"].sort(key=lambda w: w["x"])
                placed = True
                break
        if not placed:
            lines.append({"y": y, "words": [item]})

    lines.sort(key=lambda line: line["y"])
    return [" ".join(word["text"] for word in line["words"]) for line in lines]


def group_lines_relative(
    ocr_data: List[Dict[str, Any]],
    height_ratio: float = 0.55,
    median_h: Optional[float] = None,
) -> List[str]:
    """Group boxes into lines using vertical center distance relative to median box height."""
    if not ocr_data:
        return []
    med_h = median_h if median_h is not None else compute_median_height(ocr_data)
    y_threshold = max(6.0, height_ratio * med_h)

    enriched = sorted(
        [(item, *_box_geometry(item)) for item in ocr_data],
        key=lambda t: (t[5], t[1]),  # sort by cy, then x1
    )

    lines: List[Dict[str, Any]] = []
    for entry in enriched:
        item, x1, _y1, _x2, _y2, cy, _h = entry
        placed = False
        for line in lines:
            if abs(line["cy"] - cy) <= y_threshold:
                line["words"].append((x1, item))
                line["cys"].append(cy)
                line["cy"] = statistics.mean(line["cys"])
                placed = True
                break
        if not placed:
            lines.append({"cy": cy, "cys": [cy], "words": [(x1, item)]})

    lines.sort(key=lambda line: line["cy"])
    result = []
    for line in lines:
        line["words"].sort(key=lambda pair: pair[0])
        result.append(" ".join(item["text"] for _, item in line["words"]))
    return result


def _find_largest_gap(
    intervals: List[Tuple[float, float]],
    min_gap: float,
) -> Optional[float]:
    """Find split midpoint inside the widest empty interval >= min_gap."""
    if len(intervals) < 2:
        return None
    sorted_iv = sorted(intervals, key=lambda iv: iv[0])
    cur_end = sorted_iv[0][1]
    best_gap = min_gap
    best_split: Optional[float] = None

    for start, end in sorted_iv[1:]:
        gap = start - cur_end
        if gap >= best_gap:
            best_gap = gap
            best_split = (cur_end + start) / 2.0
        if end > cur_end:
            cur_end = end

    return best_split


def _split_regions_xy(
    items: List[Dict[str, Any]],
    median_h: float,
    row_gap_ratio: float = 0.75,
    col_gap_ratio: float = 2.2,
    depth: int = 0,
    max_depth: int = 8,
) -> List[List[Dict[str, Any]]]:
    """Recursively partition OCR boxes into reading-order regions (top-down, left-right)."""
    if len(items) <= 1 or depth >= max_depth:
        return [items] if items else []

    geoms = [_box_geometry(it) for it in items]

    # 1. Horizontal cut first (separates full-width headers/footers from multi-column bodies)
    y_intervals = [(g[1], g[3]) for g in geoms]
    y_split = _find_largest_gap(y_intervals, min_gap=max(8.0, row_gap_ratio * median_h))
    if y_split is not None:
        top = [it for it, g in zip(items, geoms) if g[4] < y_split]
        bottom = [it for it, g in zip(items, geoms) if g[4] >= y_split]
        if top and bottom:
            return (
                _split_regions_xy(top, median_h, row_gap_ratio, col_gap_ratio, depth + 1, max_depth)
                + _split_regions_xy(bottom, median_h, row_gap_ratio, col_gap_ratio, depth + 1, max_depth)
            )

    # 2. Vertical column cut (requires >= 2 boxes on each side to avoid splitting 2 words in a single line)
    x_intervals = [(g[0], g[2]) for g in geoms]
    x_split = _find_largest_gap(x_intervals, min_gap=max(20.0, col_gap_ratio * median_h))
    if x_split is not None:
        left = [it for it, g in zip(items, geoms) if (g[0] + g[2]) / 2.0 < x_split]
        right = [it for it, g in zip(items, geoms) if (g[0] + g[2]) / 2.0 >= x_split]
        if len(left) >= 2 and len(right) >= 2:
            # Verify vertical alignment looks column-like (multiple rows or stacked boxes)
            left_lines = group_lines_relative(left, median_h=median_h)
            right_lines = group_lines_relative(right, median_h=median_h)
            if len(left_lines) >= 2 or len(right_lines) >= 2:
                return (
                    _split_regions_xy(left, median_h, row_gap_ratio, col_gap_ratio, depth + 1, max_depth)
                    + _split_regions_xy(right, median_h, row_gap_ratio, col_gap_ratio, depth + 1, max_depth)
                )

    return [items]


def group_lines_multicolumn(
    ocr_data: List[Dict[str, Any]],
    height_ratio: float = 0.55,
    row_gap_ratio: float = 0.75,
    col_gap_ratio: float = 2.2,
) -> List[str]:
    """Reconstruct reading order across full-width bands and side-by-side columns."""
    if not ocr_data:
        return []
    median_h = compute_median_height(ocr_data)
    regions = _split_regions_xy(
        ocr_data,
        median_h=median_h,
        row_gap_ratio=row_gap_ratio,
        col_gap_ratio=col_gap_ratio,
    )
    lines: List[str] = []
    for region in regions:
        lines.extend(group_lines_relative(region, height_ratio=height_ratio, median_h=median_h))
    return lines


def group_into_lines(
    ocr_data: List[Dict[str, Any]],
    mode: str = "multicolumn",
    y_threshold: float = 15.0,
) -> List[str]:
    if mode == "legacy":
        return group_lines_legacy(ocr_data, y_threshold=y_threshold)
    if mode == "relative":
        return group_lines_relative(ocr_data)
    if mode == "multicolumn":
        return group_lines_multicolumn(ocr_data)
    raise ValueError(f"Unknown layout mode '{mode}'. Use 'legacy', 'relative', or 'multicolumn'.")
