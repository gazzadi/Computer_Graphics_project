"""Foreground mask utilities: region, boundary contour, and bbox.

A mask is a bool array (H, W) where True marks the foreground region to clone.
Contours are returned as an ordered list of (x, y) = (col, row) polygon
vertices, counter-clockwise in image coordinates.
"""

from __future__ import annotations

import numpy as np
from skimage import measure


def region_pixels(mask: np.ndarray) -> np.ndarray:
    """Return (N, 2) array of (row, col) indices of foreground pixels."""
    rows, cols = np.nonzero(mask)
    return np.stack([rows, cols], axis=1)


def bbox(mask: np.ndarray) -> tuple[int, int, int, int]:
    """Return (r0, c0, r1, c1) bounding box of the foreground, end-exclusive."""
    rows, cols = np.nonzero(mask)
    if rows.size == 0:
        raise ValueError("mask is empty")
    return int(rows.min()), int(cols.min()), int(rows.max()) + 1, int(cols.max()) + 1


def boundary_contour(mask: np.ndarray) -> np.ndarray:
    """Extract the outer boundary of the largest foreground component.

    Returns an (M, 2) float array of (x, y) = (col, row) polygon vertices,
    ordered counter-clockwise, in pixel-center coordinates.
    """
    padded = np.pad(mask.astype(np.uint8), 1, mode="constant")
    contours = measure.find_contours(padded, 0.5)
    if not contours:
        raise ValueError("no contour found in mask")
    # find_contours returns (row, col) points already ordered along the contour
    main = max(contours, key=len)
    # undo padding and flip to (x, y)
    rows = main[:, 0] - 1.0
    cols = main[:, 1] - 1.0
    pts = np.stack([cols, rows], axis=1)
    return _ensure_ccw(pts)


def _ensure_ccw(pts: np.ndarray) -> np.ndarray:
    """Ensure polygon orientation is counter-clockwise (signed area > 0)."""
    x, y = pts[:, 0], pts[:, 1]
    area = 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)
    return pts if area >= 0 else pts[::-1].copy()


def signed_area(pts: np.ndarray) -> float:
    """Signed area of a polygon given as (M, 2) ordered vertices."""
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
