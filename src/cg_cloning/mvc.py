"""Mean Value Coordinates (Floater 2003).

Given a closed counter-clockwise polygon boundary with vertices p_0..p_{m-1},
compute the mean value coordinates of query points x:

    w_i       = (tan(alpha_{i-1}/2) + tan(alpha_i/2)) / ||p_i - x||
    lambda_i  = w_i / sum_j w_j

where alpha_i = angle(p_i, x, p_{i+1}).
"""

from __future__ import annotations

import numpy as np


def _weights(poly: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Unnormalised mean value weights for query points against a polygon.

    poly: (m, 2) ordered CCW polygon vertices.
    pts:  (n, 2) query points.
    Returns w of shape (n, m).
    """
    # Vectors from each query point to each vertex: (n, m, 2)
    v = poly[None, :, :] - pts[:, None, :]
    r = np.linalg.norm(v, axis=2)  # (n, m)
    r = np.where(r < 1e-12, 1e-12, r)

    # tan(alpha_i / 2) = sin(alpha_i) / (1 + cos(alpha_i))
    # for alpha_i = angle(p_i, x, p_{i+1}) between a (to p_i) and b (to p_{i+1}).
    a = v
    b = np.roll(v, -1, axis=1)
    cross = a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
    dot = np.sum(a * b, axis=2)
    denom = r * np.roll(r, -1, axis=1) + dot
    denom = np.where(np.abs(denom) < 1e-12, 1e-12, denom)
    t = cross / denom  # (n, m)

    # w_i uses tan(alpha_{i-1}/2) + tan(alpha_i/2)
    w = (np.roll(t, 1, axis=1) + t) / r
    return w


def mean_value_coordinates(poly: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Normalised mean value coordinates.

    poly: (m, 2) ordered CCW polygon vertices.
    pts:  (n, 2) query points.
    Returns lambda of shape (n, m); rows sum to 1.
    """
    w = _weights(poly, pts)
    s = w.sum(axis=1, keepdims=True)
    s = np.where(np.abs(s) < 1e-12, 1e-12, s)
    return w / s

