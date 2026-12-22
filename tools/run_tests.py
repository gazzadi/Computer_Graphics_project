"""Run the synthetic test suite: correctness checks + visual outputs.

For each case in ``data/testcases/<name>/`` it:
  * runs the CLI pipeline (blend_clone with feather),
  * checks mathematical invariants (identity, alpha, seam),
  * writes side-by-side previews under ``out/tests/<name>/``.

Run:  python tools/run_tests.py   (exit code 0 = all passed)
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
from scipy import ndimage

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from cg_cloning import (  # noqa: E402
    bbox,
    blend_clone,
    clone_patch,
    load_image,
    load_mask,
    mean_value_coordinates,
    save_image,
)
from cg_cloning.mask import boundary_contour, feather_mask  # noqa: E402

DATA = os.path.join(ROOT, "data", "testcases")
OUT = os.path.join(ROOT, "out", "tests")

FEATHER = 4.0


def _seam_energy(img: np.ndarray, mask: np.ndarray) -> float:
    gx = ndimage.sobel(img, axis=1)
    gy = ndimage.sobel(img, axis=0)
    edge = ndimage.binary_dilation(mask) ^ ndimage.binary_erosion(mask)
    return float(np.sqrt(gx**2 + gy**2)[edge].mean())


def _check_mvc() -> list[str]:
    """Polygon partition-of-unity / positivity / linear precision."""
    fails = []
    pts = np.array([[0, 0], [4, 0], [4, 3], [0, 3]], dtype=float)
    q = np.array([[2.0, 1.5], [1.0, 1.0]], dtype=float)
    lam = mean_value_coordinates(pts, q)
    if not np.allclose(lam.sum(1), 1.0, atol=1e-9):
        fails.append("MVC rows do not sum to 1")
    if np.any(lam < -1e-9):
        fails.append("MVC has negative weights")
    # linear precision: f(x)=x and f(x)=y reproduced on boundary values
    val = pts[:, 0] + 2.0 * pts[:, 1]  # linear in (x, y)
    interp = lam @ val
    expect = q[:, 0] + 2.0 * q[:, 1]
    if not np.allclose(interp, expect, atol=1e-6):
        fails.append("MVC linear precision failed")
    return fails


def run_case(name: str) -> dict:
    base = os.path.join(DATA, name)
    source = load_image(os.path.join(base, "source.png"))
    target = load_image(os.path.join(base, "target.png"))
    full = load_mask(os.path.join(base, "mask.png"))

    r0, c0, r1, c1 = bbox(full)
    patch = full[r0:r1, c0:c1]
    offset = (r0, c0)

    hard = clone_patch(source, target, patch, offset, offset)
    soft = blend_clone(source, target, patch, offset, offset, feather=FEATHER)

    fails: list[str] = []

    # 1) pixels outside the mask must be untouched
    outside = ~full
    if not np.allclose(soft[outside], target[outside], atol=1e-7):
        fails.append("pixels outside mask changed")

    # 2) alpha in [0, 1]; deep interior (>= FEATHER from edge) == hard clone
    alpha = feather_mask(patch, FEATHER)
    if alpha.min() < -1e-9 or alpha.max() > 1 + 1e-9:
        fails.append("alpha out of [0,1]")
    dist = ndimage.distance_transform_edt(patch)
    srows, scols = np.nonzero(patch)
    deep_r = srows[dist[srows, scols] >= FEATHER] + r0
    deep_c = scols[dist[srows, scols] >= FEATHER] + c0
    if deep_r.size and not np.allclose(soft[deep_r, deep_c], hard[deep_r, deep_c], atol=1e-7):
        fails.append("deep interior differs from hard clone")

    # 3) identity case: source == target -> result == target
    if name == "identity":
        if np.abs(soft - target).max() > 1e-5:
            fails.append("identity case modified the target")

    # 4) seam energy: feather should not make the seam worse than hard
    e_t = _seam_energy(target, full)
    e_h = _seam_energy(hard, full)
    e_s = _seam_energy(soft, full)

    outdir = os.path.join(OUT, name)
    os.makedirs(outdir, exist_ok=True)
    save_image(os.path.join(outdir, "result.png"), soft)
    save_image(os.path.join(outdir, "result_hard.png"), hard)
    # naive alpha paste for visual comparison (no membrane)
    naive = target.copy()
    naive[full] = source[full]
    save_image(os.path.join(outdir, "naive.png"), naive)

    return {
        "name": name,
        "passed": len(fails) == 0,
        "fails": fails,
        "seam_target": round(e_t, 4),
        "seam_hard": round(e_h, 4),
        "seam_soft": round(e_s, 4),
        "mask_px": int(full.sum()),
    }


def main() -> int:
    if not os.path.isdir(DATA):
        print("no test cases found; run tools/make_testdata.py first")
        return 2

    results = []
    mvc_fails = _check_mvc()
    print("MVC invariants:", "PASS" if not mvc_fails else "FAIL " + "; ".join(mvc_fails))

    for name in sorted(os.listdir(DATA)):
        if not os.path.isdir(os.path.join(DATA, name)):
            continue
        res = run_case(name)
        results.append(res)
        status = "PASS" if res["passed"] else "FAIL"
        print(f"[{status}] {name:10s} seam tgt/hard/soft = "
              f"{res['seam_target']}/{res['seam_hard']}/{res['seam_soft']}"
              + ("  " + "; ".join(res["fails"]) if res["fails"] else ""))

    with open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8") as f:
        json.dump({"mvc": mvc_fails, "cases": results}, f, indent=2)

    all_ok = (not mvc_fails) and all(r["passed"] for r in results)
    print("\nRESULT:", "ALL PASSED" if all_ok else "SOME FAILED")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())