"""Generate synthetic test cases for the seamless image cloning pipeline.

Writes each case as ``data/testcases/<name>/{source,target,mask}.png`` and a
``manifest.json`` describing the cases. Deterministic (fixed seeds).

Groups follow docs/08_testplan.md section A:
  * quality  - seamless quality (A.1)
  * geometry - contour geometry / numeric stress (A.2)
  * perf     - performance benchmarks, measured not PASS/FAIL (A.3)

Run:  python tools/make_testdata.py [--only a,b,c]
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
from PIL import Image
from scipy import ndimage
from skimage.morphology import closing, disk

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "testcases")

H, W = 256, 320


def _grid(h: int = H, w: int = W):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    return yy, xx


def _save(path: str, arr) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if arr.ndim == 2:
        Image.fromarray((np.clip(arr, 0, 1) * 255 + 0.5).astype(np.uint8), mode="L").save(path)
    else:
        Image.fromarray((np.clip(arr, 0, 1) * 255 + 0.5).astype(np.uint8), mode="RGB").save(path)


def _circle_mask(cy: float, cx: float, rad: float, h: int = H, w: int = W) -> np.ndarray:
    yy, xx = _grid(h, w)
    d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    return (d < rad).astype(np.float32)


def _rect_mask(r0: int, c0: int, r1: int, c1: int, h: int = H, w: int = W) -> np.ndarray:
    m = np.zeros((h, w), np.float32)
    m[r0:r1, c0:c1] = 1.0
    return m


def _blob_mask() -> np.ndarray:
    # Non-convex (kidney-like) shape: union of two discs + a connecting bar.
    yy, xx = _grid()
    d1 = np.sqrt((xx - 140) ** 2 + (yy - 110) ** 2) < 42
    d2 = np.sqrt((xx - 190) ** 2 + (yy - 150) ** 2) < 34
    bar = (yy > 110) & (yy < 155) & (xx > 140) & (xx < 190)
    return (d1 | d2 | bar).astype(np.float32)


def _fine_texture(yy, xx, base=0.5, amp=0.12):
    """High-frequency texture usable as a target background field."""
    t = base + amp * np.sin(xx / 3.1) * np.cos(yy / 3.7)
    t += 0.4 * amp * np.sin((xx + yy) / 2.3)
    return t.astype(np.float32)


# ---------------------------------------------------------------------------
# Existing cases (first batch)
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# Quality (A.1)
# ---------------------------------------------------------------------------


def _case_flat_on_texture():
    """Flat source colour vs textured target: texture must survive."""
    yy, xx = _grid()
    tex = _fine_texture(yy, xx, base=0.5, amp=0.14)
    target = np.stack([tex + 0.15, tex + 0.05, 0.95 - tex], axis=-1).astype(np.float32)
    source = np.full((H, W, 3), 0.55, np.float32)
    source[..., 1] = 0.50
    source[..., 2] = 0.35
    mask = _circle_mask(110.0, 150.0, 40.0)
    return np.clip(source, 0, 1), np.clip(target, 0, 1), mask


def _case_src_eq_tgt_shift():
    """target = source shifted: diff ~ constant -> membrane ~ constant."""
    yy, xx = _grid()
    src = np.zeros((H, W, 3), np.float32)
    src[..., 0] = 0.30 + 0.45 * (xx / W)
    src[..., 1] = 0.25 + 0.40 * (yy / H)
    src[..., 2] = 0.60 - 0.25 * (xx / W)
    src = np.clip(src, 0, 1)
    target = np.roll(src, shift=(18, 26), axis=(0, 1))
    mask = _circle_mask(120.0, 170.0, 36.0)
    return src, target, mask


def _case_illum_extreme():
    """Extreme illumination mismatch: no clipping/halo at the seam."""
    source = np.full((H, W, 3), 0.08, np.float32)
    source[..., 1] = 0.05
    source[..., 2] = 0.03
    target = np.full((H, W, 3), 0.90, np.float32)
    target[..., 1] = 0.92
    target[..., 2] = 0.95
    mask = _circle_mask(128.0, 160.0, 38.0)
    return np.clip(source, 0, 1), np.clip(target, 0, 1), mask


def _case_hue_jump():
    """Sharp hue change source (red) vs target (cyan): smooth transition."""
    source = np.zeros((H, W, 3), np.float32)
    source[..., 0] = 0.90
    source[..., 1] = 0.10
    source[..., 2] = 0.10
    target = np.zeros((H, W, 3), np.float32)
    target[..., 0] = 0.10
    target[..., 1] = 0.80
    target[..., 2] = 0.85
    mask = _circle_mask(120.0, 170.0, 42.0)
    return source, target, mask


def _case_gradient_mask_edge_pair():
    """Same pair, rectangular vs circular mask: quantify shape dependence."""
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

    rect = _rect_mask(80, 120, 180, 220)
    circ = _circle_mask(130.0, 170.0, 45.0)
    return np.clip(source, 0, 1), np.clip(target, 0, 1), rect, circ


def _case_checker_target():
    """Checkerboard target: high-frequency pattern must survive the patch."""
    yy, xx = _grid()
    checker = (((xx // 8).astype(int) + (yy // 8).astype(int)) % 2).astype(np.float32)
    target = np.stack([0.85 - 0.7 * checker] * 3, axis=-1).astype(np.float32)
    target[..., 0] += 0.05 * (xx / W)
    target[..., 2] += 0.05 * (yy / H)
    source = np.full((H, W, 3), 0.5, np.float32)
    source[..., 0] = 0.7
    source[..., 1] = 0.3
    source[..., 2] = 0.3
    mask = _circle_mask(128.0, 160.0, 36.0)
    return np.clip(source, 0, 1), np.clip(target, 0, 1), mask


# ---------------------------------------------------------------------------
# Geometry (A.2)
# ---------------------------------------------------------------------------


def _case_jagged_mask():
    """Sprayed mask: many contour vertices, numeric stability."""
    yy, xx = _grid()
    target = np.zeros((H, W, 3), np.float32)
    target[..., 0] = 0.4 + 0.4 * (xx / W)
    target[..., 1] = 0.5
    target[..., 2] = 0.3 + 0.3 * (yy / H)
    source = np.zeros((H, W, 3), np.float32)
    source[..., 0] = 0.85
    source[..., 1] = 0.25 + 0.4 * (yy / H)
    source[..., 2] = 0.5

    base = _circle_mask(128.0, 160.0, 44.0) > 0.5
    rng = np.random.default_rng(7)
    noise = np.zeros((H, W), bool)
    noise[80:180, 110:210] = rng.random((100, 100)) > 0.55

    m = closing(base | noise, disk(3))
    return np.clip(source, 0, 1), np.clip(target, 0, 1), m.astype(np.float32)


def _case_hollow_mask():
    """Ring (foreground with a hole): boundary_contour keeps longest contour."""
    yy, xx = _grid()
    target = np.zeros((H, W, 3), np.float32)
    target[..., 0] = 0.5 + 0.3 * (xx / W)
    target[..., 1] = 0.45 + 0.3 * (yy / H)
    target[..., 2] = 0.7
    source = np.full((H, W, 3), 0.6, np.float32)
    source[..., 0] = 0.9
    source[..., 2] = 0.2

    d = np.sqrt((xx - 160) ** 2 + (yy - 128) ** 2)
    ring = (d < 55) & (d > 22)
    return np.clip(source, 0, 1), np.clip(target, 0, 1), ring.astype(np.float32)


def _case_thin_strip():
    """Narrow strip: acute corners, sampling aliasing."""
    yy, xx = _grid()
    target = np.zeros((H, W, 3), np.float32)
    target[..., 0] = 0.35 + 0.5 * (xx / W)
    target[..., 1] = 0.45 + 0.3 * (yy / H)
    target[..., 2] = 0.6
    source = np.zeros((H, W, 3), np.float32)
    source[..., 0] = 0.9
    source[..., 1] = 0.8
    source[..., 2] = 0.15
    mask = np.zeros((H, W), np.float32)
    mask[125:131, 60:260] = 1.0
    return np.clip(source, 0, 1), np.clip(target, 0, 1), mask


def _case_disjoint_mask():
    """Two separated blobs: boundary_contour uses the largest only."""
    yy, xx = _grid()
    target = np.zeros((H, W, 3), np.float32)
    target[..., 0] = 0.4 + 0.4 * (xx / W)
    target[..., 1] = 0.6
    target[..., 2] = 0.3 + 0.3 * (yy / H)
    source = np.full((H, W, 3), 0.5, np.float32)
    source[..., 0] = 0.85
    source[..., 1] = 0.2
    source[..., 2] = 0.55

    d1 = np.sqrt((xx - 110) ** 2 + (yy - 128) ** 2) < 34
    d2 = np.sqrt((xx - 235) ** 2 + (yy - 128) ** 2) < 20
    return np.clip(source, 0, 1), np.clip(target, 0, 1), (d1 | d2).astype(np.float32)


def _case_tiny_mask():
    """3x3 mask: numerical robustness (no NaN, r clamped)."""
    yy, xx = _grid()
    target = np.zeros((H, W, 3), np.float32)
    target[..., 0] = 0.5
    target[..., 1] = 0.4 + 0.3 * (yy / H)
    target[..., 2] = 0.6
    source = np.full((H, W, 3), 0.75, np.float32)
    source[..., 1] = 0.25
    source[..., 2] = 0.5
    mask = _rect_mask(128, 158, 131, 161)
    return np.clip(source, 0, 1), np.clip(target, 0, 1), mask


def _case_mask_at_border():
    """Mask touching image border: bilinear clamp at offset 0."""
    yy, xx = _grid()
    target = np.zeros((H, W, 3), np.float32)
    target[..., 0] = 0.4 + 0.5 * (xx / W)
    target[..., 1] = 0.5 + 0.2 * (yy / H)
    target[..., 2] = 0.35
    source = np.zeros((H, W, 3), np.float32)
    source[..., 0] = 0.85
    source[..., 1] = 0.8
    source[..., 2] = 0.2
    mask = _rect_mask(0, 0, 60, 80)
    return np.clip(source, 0, 1), np.clip(target, 0, 1), mask


# ---------------------------------------------------------------------------
# Perf (A.3) - measured, not PASS/FAIL
# ---------------------------------------------------------------------------


def _case_large_mask():
    """Circle radius ~120 px (~45k px): timing + memory of lam."""
    h, w = 400, 400
    yy, xx = _grid(h, w)
    target = np.zeros((h, w, 3), np.float32)
    target[..., 0] = 0.4 + 0.4 * (xx / w)
    target[..., 1] = 0.5
    target[..., 2] = 0.3 + 0.3 * (yy / h)
    source = np.full((h, w, 3), 0.6, np.float32)
    source[..., 0] = 0.85
    source[..., 2] = 0.25
    mask = _circle_mask(200.0, 200.0, 120.0, h, w)
    return np.clip(source, 0, 1), np.clip(target, 0, 1), mask


def _case_large_contour():
    """Very jagged mask: large contour, heavy MVC."""
    h, w = 400, 400
    yy, xx = _grid(h, w)
    target = np.zeros((h, w, 3), np.float32)
    target[..., 0] = 0.5
    target[..., 1] = 0.4 + 0.3 * (yy / h)
    target[..., 2] = 0.35 + 0.3 * (xx / w)
    source = np.full((h, w, 3), 0.55, np.float32)
    source[..., 0] = 0.9
    source[..., 2] = 0.3

    rng = np.random.default_rng(11)
    base = _circle_mask(200.0, 200.0, 90.0, h, w) > 0.5
    noise = np.zeros((h, w), bool)
    m = closing(base | noise, disk(4))
    return np.clip(source, 0, 1), np.clip(target, 0, 1), m.astype(np.float32)


def _case_bench_matrix():
    """Marker for the n x m matrix benchmark (matrix built in run_tests)."""
    return _case_small()


CASES = {
    "gradient": (_case_gradient, "quality"),
    "texture": (_case_texture, "quality"),
    "concave": (_case_concave, "quality"),
    "identity": (_case_identity, "quality"),
    "small": (_case_small, "quality"),
    "flat_on_texture": (_case_flat_on_texture, "quality"),
    "src_eq_tgt_shift": (_case_src_eq_tgt_shift, "quality"),
    "illum_extreme": (_case_illum_extreme, "quality"),
    "hue_jump": (_case_hue_jump, "quality"),
    "checker_target": (_case_checker_target, "quality"),
    "jagged_mask": (_case_jagged_mask, "geometry"),
    "hollow_mask": (_case_hollow_mask, "geometry"),
    "thin_strip": (_case_thin_strip, "geometry"),
    "disjoint_mask": (_case_disjoint_mask, "geometry"),
    "tiny_mask": (_case_tiny_mask, "geometry"),
    "mask_at_border": (_case_mask_at_border, "geometry"),
    "large_mask": (_case_large_mask, "perf"),
    "large_contour": (_case_large_contour, "perf"),
    "bench_matrix": (_case_bench_matrix, "perf"),
}

# Cases whose builder returns two masks -> written as <name>_rect / <name>_circ.
DUAL_MASK_CASES = {"gradient_mask_edge": _case_gradient_mask_edge_pair}


def _write_case(name: str, source, target, mask, kind: str, manifest: dict) -> None:
    base = os.path.join(DATA, name)
    _save(os.path.join(base, "source.png"), source)
    _save(os.path.join(base, "target.png"), target)
    _save(os.path.join(base, "mask.png"), mask)
    rows, cols = np.nonzero(mask > 0.5)
    manifest[name] = {
        "kind": kind,
        "mask_pixels": int(rows.size),
        "bbox": [
            int(rows.min()),
            int(cols.min()),
            int(rows.max()) + 1,
            int(cols.max()) + 1,
        ],
    }
    print(f"wrote testcase '{name}': {rows.size} mask px, "
          f"bbox {manifest[name]['bbox']} [{kind}]")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", default="", help="comma-separated case names")
    args = parser.parse_args()
    only = [s.strip() for s in args.only.split(",") if s.strip()]
    names = only if only else list(CASES) + list(DUAL_MASK_CASES)

    manifest_path = os.path.join(DATA, "manifest.json")
    manifest = {}
    if os.path.isfile(manifest_path):
        try:
            with open(manifest_path, "r", encoding="utf-8") as f:
                manifest = json.load(f)
        except (OSError, json.JSONDecodeError):
            manifest = {}

    for name in names:
        if name in DUAL_MASK_CASES:
            source, target, m1, m2 = DUAL_MASK_CASES[name]()
            _write_case(name + "_rect", source, target, m1, "quality", manifest)
            _write_case(name + "_circ", source, target, m2, "quality", manifest)
        elif name in CASES:
            builder, kind = CASES[name]
            source, target, mask = builder()
            _write_case(name, source, target, mask, kind, manifest)
        else:
            print(f"unknown case '{name}', skipping")

    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print("wrote manifest.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())