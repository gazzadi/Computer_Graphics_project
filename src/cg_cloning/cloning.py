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

from .mask import boundary_contour, feather_mask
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


def _membrane(
    source: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
    src_offset: tuple[int, int],
    tgt_offset: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute the cloned patch values and their pixel locations in ``target``.

    Returns ``(patch_f, trows, tcols)`` where ``patch_f`` is (n, C) and
    ``trows``/``tcols`` are the (n,) target indices of the cloned pixels.
    """
    sr, sc = src_offset
    tr, tc = tgt_offset

    rows, cols = np.nonzero(mask)
    local = np.stack([cols + 0.5, rows + 0.5], axis=1)
    contour = boundary_contour(mask)

    src_contour = contour + np.array([sc, sr])
    tgt_contour = contour + np.array([tc, tr])
    diff = _boundary_values(target, tgt_contour) - _boundary_values(source, src_contour)

    lam = mean_value_coordinates(contour, local)
    membrane = lam @ diff

    patch_f = source[rows + sr, cols + sc] + membrane
    return patch_f, rows + tr, cols + tc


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
    patch_f, trows, tcols = _membrane(source, target, mask, src_offset, tgt_offset)
    out = target.copy()
    out[trows, tcols] = patch_f
    return out


def blend_clone(
    source: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
    src_offset: tuple[int, int],
    tgt_offset: tuple[int, int],
    feather: float = 4.0,
) -> np.ndarray:
    """Clone a patch and composite it with a feathered alpha matte.

    Same math as :func:`clone_patch`, but the interior result is blended into
    the target with a soft matte (``feather`` pixels inward from the boundary),
    removing any residual seam at the mask edge.

    Returns a copy of ``target`` with the patch blended in.
    """
    patch_f, trows, tcols = _membrane(source, target, mask, src_offset, tgt_offset)
    rows, cols = np.nonzero(mask)
    alpha = feather_mask(mask, feather)[rows, cols].reshape(-1, 1)

    out = target.copy()
    base = out[trows, tcols]
    out[trows, tcols] = base * (1.0 - alpha) + patch_f * alpha
    return out