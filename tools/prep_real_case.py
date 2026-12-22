"""Prepare a real-photo test case for the MVC cloning suite.

Given a source photo, a target photo and an optional mask (or a mask mode),
this crops/resizes both to a common size, writes
``data/testcases/real_<slug>/{source,target,mask}.png`` and prints the
acceptance checklist from docs/08_testplan.md (B.4).

Mask modes:
  * rect:   rectangular patch given by --region (r0,c0,r1,c1) in target pixels
  * ellipse: ellipse inside --region
  * color:  segment the target against its border colour (poor backgrounds)
  * file:   use an existing mask image (resized to target size if needed)

Run:  python tools/prep_real_case.py --slug bird_sky \
        --source in/bird.png --target in/sky.png --mode ellipse --region 100,120,300,320
"""

from __future__ import annotations

import argparse
import os
import shutil

import numpy as np
from PIL import Image
from scipy import ndimage
from skimage import measure
from skimage.morphology import binary_closing, binary_opening, disk

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "testcases")


def _load_rgb(path: str) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0


def _save_rgb(path: str, arr: np.ndarray) -> None:
    out = (np.clip(arr, 0, 1) * 255.0 + 0.5).astype(np.uint8)
    Image.fromarray(out, mode="RGB").save(path)


def _save_mask(path: str, mask: np.ndarray) -> None:
    out = (np.clip(mask.astype(np.float32), 0, 1) * 255.0 + 0.5).astype(np.uint8)
    Image.fromarray(out, mode="L").save(path)


def _fit_same(source: np.ndarray, target: np.ndarray,
              size: int) -> tuple[np.ndarray, np.ndarray]:
    """Resize both images to at most ``size`` on the long side, target first."""
    th, tw = target.shape[:2]
    scale = size / max(th, tw)
    h, w = int(round(th * scale)), int(round(tw * scale))
    t2 = np.asarray(Image.fromarray((target * 255).astype(np.uint8)).resize((w, h)),
                    dtype=np.float32) / 255.0
    s2 = np.asarray(Image.fromarray((source * 255).astype(np.uint8)).resize((w, h)),
                    dtype=np.float32) / 255.0
    return s2, t2


def _color_mask(target: np.ndarray, tol: float) -> np.ndarray:
    """Foreground = pixels far from the mean border colour (poor background)."""
    border = np.concatenate([
        target[0, :], target[-1, :], target[:, 0], target[:, -1]], axis=0)
    ref = border.mean(axis=0)
    dist = np.linalg.norm(target - ref, axis=-1)
    m = dist > tol
    m = binary_closing(m, disk(3))
    m = binary_opening(m, disk(2))
    return m


def _region_mask(shape, region, mode: str) -> np.ndarray:
    h, w = shape
    if region is None:
        region = (h // 4, w // 4, 3 * h // 4, 3 * w // 4)
    r0, c0, r1, c1 = region
    m = np.zeros((h, w), bool)
    if mode == "rect":
        m[r0:r1, c0:c1] = True
    else:
        yy, xx = np.mgrid[0:h, 0:w]
        cy, cx = (r0 + r1) / 2.0, (c0 + c1) / 2.0
        ry, rx = (r1 - r0) / 2.0, (c1 - c0) / 2.0
        m[((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 <= 1.0] = True
    return m


def _largest_component(mask: np.ndarray) -> np.ndarray:
    lab, n = measure.label(mask, connectivity=2), None
    n = lab.max()
    if n <= 1:
        return mask
    sizes = np.bincount(lab.ravel())[1:]
    return lab == (1 + int(np.argmax(sizes)))


def _clean(mask: np.ndarray) -> np.ndarray:
    m = binary_closing(mask, disk(2))
    m = binary_opening(m, disk(1))
    return _largest_component(m)


def _margin(mask: np.ndarray) -> int:
    rows, cols = np.nonzero(mask)
    if rows.size == 0:
        return 0
    h, w = mask.shape
    return int(min(rows.min(), cols.min(), h - 1 - rows.max(), w - 1 - cols.max()))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--slug", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--target", required=True)
    ap.add_argument("--mask", default="", help="existing mask image (mode=file)")
    ap.add_argument("--mode", default="ellipse",
                    choices=["ellipse", "rect", "color", "file"])
    ap.add_argument("--region", default="", help="r0,c0,r1,c1 in target pixels")
    ap.add_argument("--size", type=int, default=640)
    ap.add_argument("--tol", type=float, default=0.18,
                    help="colour distance threshold for mode=color")
    args = ap.parse_args()

    src = _load_rgb(args.source)
    tgt = _load_rgb(args.target)
    src, tgt = _fit_same(src, tgt, args.size)
    h, w = tgt.shape[:2]

    region = tuple(int(x) for x in args.region.split(",")) if args.region else None
    if args.mode == "file":
        m = np.asarray(Image.open(args.mask).convert("L").resize((w, h)),
                       dtype=np.float32) > 127
    elif args.mode == "color":
        m = _color_mask(tgt, args.tol)
    else:
        m = _region_mask((h, w), region, args.mode)
    m = _clean(m)

    out = os.path.join(DATA, "real_" + args.slug)
    os.makedirs(out, exist_ok=True)
    _save_rgb(os.path.join(out, "source.png"), src)
    _save_rgb(os.path.join(out, "target.png"), tgt)
    _save_mask(os.path.join(out, "mask.png"), m.astype(np.float32))

    rows, cols = np.nonzero(m)
    print(f"wrote {out}")
    print(f"  source/target shape: {src.shape} (mask {m.shape})")
    print(f"  mask pixels: {rows.size} ({100.0 * rows.size / (h * w):.1f}%)")
    print(f"  border margin: {_margin(m)} px (need >= 4)")
    print(f"  components: {measure.label(m).max()}")
    print(f"  mask.shape == target.shape[:2]: {m.shape == tgt.shape[:2]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
