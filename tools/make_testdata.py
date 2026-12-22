"""Generate synthetic test cases for the seamless image cloning pipeline.

Writes each case as ``data/testcases/<name>/{source,target,mask}.png`` and a
small ``manifest.json`` describing the cases. Deterministic (fixed seeds).
Run:  python tools/make_testdata.py
"""

from __future__ import annotations

import json
import os

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "testcases")

H, W = 256, 320


def _grid():
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    return yy, xx


def _save(path: str, arr) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if arr.ndim == 2:
        Image.fromarray((np.clip(arr, 0, 1) * 255 + 0.5).astype(np.uint8), mode="L").save(path)
    else:
        Image.fromarray((np.clip(arr, 0, 1) * 255 + 0.5).astype(np.uint8), mode="RGB").save(path)


def _circle_mask(cy: float, cx: float, rad: float) -> np.ndarray:
    yy, xx = _grid()
    d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    return (d < rad).astype(np.float32)


def _rect_mask(r0: int, c0: int, r1: int, c1: int) -> np.ndarray:
    m = np.zeros((H, W), np.float32)
    m[r0:r1, c0:c1] = 1.0
    return m


def _blob_mask() -> np.ndarray:
    # Non-convex (kidney-like) shape: union of two discs + a connecting bar.
    yy, xx = _grid()
    d1 = np.sqrt((xx - 140) ** 2 + (yy - 110) ** 2) < 42
    d2 = np.sqrt((xx - 190) ** 2 + (yy - 150) ** 2) < 34
    bar = (yy > 110) & (yy < 155) & (xx > 140) & (xx < 190)
    return (d1 | d2 | bar).astype(np.float32)


def _case_gradient():
    """Warm target vs cool source, circle patch: tests illumination adaptation."""
    yy, xx = _grid()
    target = np.zeros((H, W, 3), np.float32)
    target[..., 0] = 0.85 + 0.10 * (xx / W)
    target[..., 1] = 0.55 + 0.20 * (yy / H)
    target[..., 2] = 0.35 + 0.25 * (xx / W)
    target[..., 0] += 0.03 * np.sin(xx / 6.0)
    target[..., 1] += 0.03 * np.sin(yy / 7.0)

    source = np.zeros((H, W, 3), np.float32)
    source[..., 0] = 0.25 + 0.10 * (xx / W)
    source[..., 1] = 0.35 + 0.10 * (yy / H)
    source[..., 2] = 0.80 + 0.10 * (yy / H)
    d = np.sqrt((xx - 90) ** 2 + (yy - 120) ** 2)
    source[d < 45] = np.array([0.95, 0.90, 0.35], np.float32)
    source[..., 0] += 0.04 * np.sin(xx / 5.0)

    mask = _circle_mask(100.0, 220.0, 40.0)
    return np.clip(source, 0, 1), np.clip(target, 0, 1), mask


def _case_texture():
    """Textured source and target with same hue: tests texture transfer."""
    yy, xx = _grid()
    rgb = 0.5 + 0.18 * np.sin(xx / 8.0) * np.cos(yy / 9.0)
    target = np.stack([rgb + 0.10, rgb + 0.05, 0.90 - rgb], axis=-1).astype(np.float32)

    rgb2 = 0.5 + 0.20 * np.sin((xx + 40) / 5.0) * np.cos((yy - 20) / 6.0)
    source = np.stack([rgb2 + 0.10, rgb2 + 0.05, 0.90 - rgb2], axis=-1).astype(np.float32)

    mask = _rect_mask(70, 160, 190, 280)
    return np.clip(source, 0, 1), np.clip(target, 0, 1), mask


def _case_concave():
    """Concave (kidney) patch: stresses the MVC membrane (paper limit case)."""
    yy, xx = _grid()
    target = np.zeros((H, W, 3), np.float32)
    target[..., 0] = 0.30 + 0.50 * (xx / W)
    target[..., 1] = 0.40 + 0.30 * (yy / H)
    target[..., 2] = 0.70

    source = np.zeros((H, W, 3), np.float32)
    source[..., 0] = 0.85
    source[..., 1] = 0.25 + 0.50 * (yy / H)
    source[..., 2] = 0.20 + 0.40 * (xx / W)

    mask = _blob_mask()
    return np.clip(source, 0, 1), np.clip(target, 0, 1), mask


def _case_identity():
    """source == target: cloning must leave the target unchanged."""
    yy, xx = _grid()
    img = np.zeros((H, W, 3), np.float32)
    img[..., 0] = 0.2 + 0.6 * (xx / W)
    img[..., 1] = 0.2 + 0.6 * (yy / H)
    img[..., 2] = 0.5
    img = np.clip(img, 0, 1)
    mask = _circle_mask(128.0, 160.0, 50.0)
    return img.copy(), img.copy(), mask


def _case_small():
    """Tiny patch (8px radius) to check numerical robustness at the boundary."""
    yy, xx = _grid()
    target = np.zeros((H, W, 3), np.float32)
    target[..., 0] = 0.6
    target[..., 1] = 0.3 + 0.4 * (yy / H)
    target[..., 2] = 0.2 + 0.3 * (xx / W)

    source = np.zeros((H, W, 3), np.float32)
    source[..., 0] = 0.9
    source[..., 1] = 0.85
    source[..., 2] = 0.2

    mask = _circle_mask(60.0, 80.0, 8.0)
    return np.clip(source, 0, 1), np.clip(target, 0, 1), mask


CASES = {
    "gradient": _case_gradient,
    "texture": _case_texture,
    "concave": _case_concave,
    "identity": _case_identity,
    "small": _case_small,
}


def main() -> int:
    manifest = {}
    for name, fn in CASES.items():
        source, target, mask = fn()
        base = os.path.join(DATA, name)
        _save(os.path.join(base, "source.png"), source)
        _save(os.path.join(base, "target.png"), target)
        _save(os.path.join(base, "mask.png"), mask)
        rows, cols = np.nonzero(mask > 0.5)
        manifest[name] = {
            "mask_pixels": int(rows.size),
            "bbox": [int(rows.min()), int(cols.min()), int(rows.max()) + 1, int(cols.max()) + 1],
        }
        print(f"wrote testcase '{name}': {rows.size} mask px, bbox {manifest[name]['bbox']}")

    with open(os.path.join(DATA, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print("wrote manifest.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())