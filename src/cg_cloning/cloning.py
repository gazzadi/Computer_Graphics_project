"""Mean-Value seamless image cloning (Farbman et al. 2010).

Given a source image and a target image, and the same mask (shape) placed at
different locations in each, clone the masked patch seamlessly into the target.

Algorithm (paper Alg. 1, eq. 7-8):
    diff_i = f*(p_i) - g(p_i)      at boundary vertices p_i
    r(x)   = sum_i lambda_i(x) diff_i
    f(x)   = g(x) + r(x)
"""

from __future__ import annotations

import numpy as np

from .mask import boundary_contour
from .mvc import mean_value_coordinates


def _sample_bilinear(image: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Bilinear sample ``image`` (H, W, C) at continuous (x, y) points.

    Pixel centers sit at integer + 0.5, so the array index for a continuous
    point is (x - 0.5, y - 0.5). Returns (N, C) float array.
    """
    h, w = image.shape[:2]
    fx = pts[:, 0] - 0.5
    fy = pts[:, 1] - 0.5
    x0 = np.floor(fx).astype(int)
    y0 = np.floor(fy).astype(int)
    wx = (fx - x0).reshape(-1, 1)
    wy = (fy - y0).reshape(-1, 1)
    x0c = np.clip(x0, 0, w - 1)
    x1c = np.clip(x0 + 1, 0, w - 1)
    y0c = np.clip(y0, 0, h - 1)
    y1c = np.clip(y0 + 1, 0, h - 1)
    top = image[y0c, x0c] * (1 - wx) + image[y0c, x1c] * wx
    bot = image[y1c, x0c] * (1 - wx) + image[y1c, x1c] * wx
    return top * (1 - wy) + bot * wy


def _boundary_values(image: np.ndarray, contour: np.ndarray) -> np.ndarray:
    """Sample ``image`` (H, W, C) at contour vertices (x, y) via bilinear.

    Returns (m, C) array.
    """
    return _sample_bilinear(image, contour)
def clone_patch(
    source: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
    src_offset: tuple[int, int],
    tgt_offset: tuple[int, int],
) -> np.ndarray:
    """Seamlessly clone a masked patch from ``source`` into ``target``.

    Parameters
    ----------
    source, target : (H, W, 3) float arrays in [0, 1].
    mask : (h, w) bool mask of the patch (True = foreground).
    src_offset : (row, col) top-left location of the patch in ``source``.
    tgt_offset : (row, col) top-left location of the patch in ``target``.

    Returns a copy of ``target`` with the cloned patch blended in.
    """
    h, w = mask.shape
    sr, sc = src_offset
    tr, tc = tgt_offset

    # Patch-view coordinates of the mask in the source and target canvases
    # (pixel centers at +0.5 to stay consistent with the continuous model).
    # Pixel centers are at index + 0.5, and the contour from find_contours is
    # already in that same index space (pixel k spans [k, k+1], center k+0.5).
    rows, cols = np.nonzero(mask)
    local = np.stack([cols + 0.5, rows + 0.5], axis=1)

    # Contour in local patch coordinates (same geometry for source and target).
    contour = boundary_contour(mask)  # (m, 2) as (x, y), CCW

    # Boundary values in source and target at corresponding vertices.
    # Placing the patch at integer offset shifts index-space coords by that offset.
    src_contour = contour + np.array([sc, sr])
    tgt_contour = contour + np.array([tc, tr])
    g_b = _boundary_values(source, src_contour)
    f_b = _boundary_values(target, tgt_contour)
    diff = f_b - g_b  # (m, C)

    # Mean-value coordinates of every interior pixel w.r.t. the contour.
    lam = mean_value_coordinates(contour, local)  # (n, m)

    # Membrane r(x) = sum_i lambda_i(x) diff_i ; f(x) = g(x) + r(x)
    membrane = lam @ diff  # (n, C)

    srows, scols = rows + sr, cols + sc
    trows, tcols = rows + tr, cols + tc

    patch_g = source[srows, scols]
    patch_f = patch_g + membrane

    out = target.copy()
    out[trows, tcols] = patch_f
    return out

