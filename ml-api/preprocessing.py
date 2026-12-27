"""
Optional OpenCV preprocessing steps for CogniScan AI (Phase 3).

All steps accept and return RGB uint8 numpy arrays (H, W, 3) and are strictly
opt-in via OCR_PREPROCESSING_STEPS env var or eval.py --preprocess / --ablate.
Nothing is enabled by default until benchmarked with eval.py on real labels.
"""

from __future__ import annotations

import logging
from typing import Callable, Dict, List, Optional, Sequence

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def _ensure_rgb_uint8(image: np.ndarray) -> np.ndarray:
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
    return image


def deskew(image: np.ndarray, min_angle: float = 0.5, max_angle: float = 15.0) -> np.ndarray:
    """Correct small page/label skew using the dominant minimum-area text angle."""
    rgb = _ensure_rgb_uint8(image)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    # Use adaptive edges/foreground so both light-on-dark and dark-on-light work
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    if np.mean(thresh) > 127:
        thresh = cv2.bitwise_not(thresh)

    # Dilate horizontally to join characters into text lines
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 5))
    dilated = cv2.dilate(thresh, kernel, iterations=1)

    coords = np.column_stack(np.where(dilated > 0))
    if len(coords) < 50:
        return rgb

    # minAreaRect expects (x, y) order
    pts = np.column_stack([coords[:, 1], coords[:, 0]]).astype(np.float32)
    rect = cv2.minAreaRect(pts)
    angle = rect[-1]

    # Normalize angle into [-45, 45]
    if angle < -45.0:
        angle = 90.0 + angle
    elif angle > 45.0:
        angle = angle - 90.0

    if abs(angle) < min_angle or abs(angle) > max_angle:
        return rgb

    h, w = rgb.shape[:2]
    center = (w / 2.0, h / 2.0)
    rot_mat = cv2.getRotationMatrix2D(center, angle, 1.0)
    cos = abs(rot_mat[0, 0])
    sin = abs(rot_mat[0, 1])
    new_w = int(h * sin + w * cos)
    new_h = int(h * cos + w * sin)
    rot_mat[0, 2] += new_w / 2.0 - center[0]
    rot_mat[1, 2] += new_h / 2.0 - center[1]

    return cv2.warpAffine(
        rgb,
        rot_mat,
        (new_w, new_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )


def _order_quad_points(pts: np.ndarray) -> np.ndarray:
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1)
    rect[0] = pts[np.argmin(s)]      # top-left
    rect[2] = pts[np.argmax(s)]      # bottom-right
    rect[1] = pts[np.argmin(diff)]   # top-right
    rect[3] = pts[np.argmax(diff)]   # bottom-left
    return rect


def perspective_correction(image: np.ndarray, min_area_ratio: float = 0.35) -> np.ndarray:
    """Detect a dominant 4-corner label/document boundary and rectify perspective."""
    rgb = _ensure_rgb_uint8(image)
    h, w = rgb.shape[:2]
    img_area = float(h * w)

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    edges = cv2.dilate(edges, kernel, iterations=2)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return rgb

    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    target_quad = None

    for contour in contours[:5]:
        area = cv2.contourArea(contour)
        if area < img_area * min_area_ratio or area > img_area * 0.98:
            continue
        peri = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.02 * peri, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            target_quad = approx.reshape(4, 2).astype(np.float32)
            break

    if target_quad is None:
        return rgb

    rect = _order_quad_points(target_quad)
    tl, tr, br, bl = rect

    width_a = np.linalg.norm(br - bl)
    width_b = np.linalg.norm(tr - tl)
    max_w = int(max(width_a, width_b))

    height_a = np.linalg.norm(tr - br)
    height_b = np.linalg.norm(tl - bl)
    max_h = int(max(height_a, height_b))

    if max_w < 50 or max_h < 50:
        return rgb

    dst = np.array(
        [[0, 0], [max_w - 1, 0], [max_w - 1, max_h - 1], [0, max_h - 1]],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(rect, dst)
    return cv2.warpPerspective(rgb, matrix, (max_w, max_h), flags=cv2.INTER_CUBIC)


def upscale(image: np.ndarray, min_side: int = 1000, max_scale: float = 2.0) -> np.ndarray:
    """Bicubic-upscale low-resolution labels so small text stays readable."""
    rgb = _ensure_rgb_uint8(image)
    h, w = rgb.shape[:2]
    shortest = min(h, w)
    if shortest <= 0 or shortest >= min_side:
        return rgb

    scale = min(max_scale, min_side / float(shortest))
    if scale <= 1.05:
        return rgb

    new_w = int(round(w * scale))
    new_h = int(round(h * scale))
    return cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_CUBIC)


def glare_reduction(image: np.ndarray) -> np.ndarray:
    """Reduce localized glossy glare using LAB luminance CLAHE and highlight inpainting."""
    rgb = _ensure_rgb_uint8(image)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)

    # Suppress tiny clipped specular highlights (avoid wiping large white label areas)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    bright_low_sat = ((hsv[:, :, 2] >= 245) & (hsv[:, :, 1] <= 30)).astype(np.uint8) * 255
    glare_ratio = float(np.count_nonzero(bright_low_sat)) / bright_low_sat.size
    if 0.0 < glare_ratio < 0.08:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.dilate(bright_low_sat, kernel, iterations=1)
        rgb = cv2.inpaint(rgb, mask, inpaintRadius=3, flags=cv2.INPAINT_TELEA)
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_ch)
    merged = cv2.merge([l_eq, a_ch, b_ch])
    return cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)


def thresholding(image: np.ndarray, block_size: int = 21, c_val: int = 10) -> np.ndarray:
    """Apply adaptive Gaussian thresholding and return a 3-channel RGB array."""
    rgb = _ensure_rgb_uint8(image)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    if block_size % 2 == 0:
        block_size += 1
    binary = cv2.adaptiveThreshold(
        blur,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        block_size,
        c_val,
    )
    return cv2.cvtColor(binary, cv2.COLOR_GRAY2RGB)


AVAILABLE_STEPS: Dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "deskew": deskew,
    "perspective": perspective_correction,
    "upscale": upscale,
    "glare": glare_reduction,
    "threshold": thresholding,
}


def parse_step_names(raw: Optional[str]) -> List[str]:
    if not raw:
        return []
    steps = []
    for part in raw.split(","):
        name = part.strip().lower()
        if not name or name == "none":
            continue
        if name not in AVAILABLE_STEPS:
            raise ValueError(
                f"Unknown preprocessing step '{name}'. "
                f"Available steps: {', '.join(AVAILABLE_STEPS.keys())}"
            )
        steps.append(name)
    return steps


def apply_preprocessing(image: np.ndarray, steps: Sequence[str] = ()) -> np.ndarray:
    out = _ensure_rgb_uint8(image)
    for name in steps:
        fn = AVAILABLE_STEPS.get(name)
        if fn is None:
            raise ValueError(f"Unknown preprocessing step '{name}'.")
        logger.debug("Applying OpenCV preprocessing step: %s", name)
        out = fn(out)
    return out
