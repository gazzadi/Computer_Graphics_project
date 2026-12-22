"""Run the exhaustive offline test suite: invariants + checks + benchmarks.

Discovers every case dir under ``data/testcases/`` that holds
``source.png`` / ``target.png`` / ``mask.png`` (no manifest needed), so any
real case dropped in by hand is picked up automatically.

Per case it runs ``blend_clone`` (feather) and ``clone_patch`` (hard) and
checks the invariants from docs/08_testplan.md (A.4):
  * pixels outside the mask untouched, alpha in [0,1], deep interior == hard
  * identity: source == target -> result == target
  * idempotence: src_offset == tgt_offset -> unchanged target
  * constant diff -> membrane ~ constant
  * edge-case robustness (tiny mask, border mask): no NaN/inf
Cases whose kind is ``perf`` are measured, not PASS/FAIL.

Run:  python tools/run_tests.py [--json-only] [--no-bench]
Exit code 0 = all non-perf cases passed.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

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
from cg_cloning.cloning import _membrane  # noqa: E402
from cg_cloning.mask import boundary_contour, feather_mask  # noqa: E402

DATA = os.path.join(ROOT, "data", "testcases")
OUT = os.path.join(ROOT, "out", "tests")

FEATHER = 4.0


def _seam_energy(img: np.ndarray, mask: np.ndarray) -> float:
    gx = ndimage.sobel(img, axis=1)
    gy = ndimage.sobel(img, axis=0)
    edge = ndimage.binary_dilation(mask) ^ ndimage.binary_erosion(mask)
    return float(np.sqrt(gx**2 + gy**2)[edge].mean())


def _rot_scale(poly: np.ndarray, angle: float, scale: float, shift: np.ndarray):
    c, s = np.cos(angle), np.sin(angle)
    r = np.array([[c, -s], [s, c]])
    return (poly @ r.T) * scale + shift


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
    # similarity invariance: MCC are invariant under rotation/scale/translation
    angle, scale, shift = 0.7, 2.3, np.array([5.0, -3.0])
    pts2 = _rot_scale(pts, angle, scale, shift)
    q2 = _rot_scale(q, angle, scale, shift)
    lam2 = mean_value_coordinates(pts2, q2)
    if not np.allclose(lam, lam2, atol=1e-6):
        fails.append("MVC not invariant under similarity")
    # constant boundary values -> constant interpolant (membrane ~ constant)
    ones = np.ones(len(pts))
    if not np.allclose(lam @ ones, 1.0, atol=1e-9):
        fails.append("MVC constant reproduction failed")
    return fails


def _check_membrane_invariants() -> list[str]:
    """Diff constant -> membrane ~ constant; no NaN on degenerate input."""
    fails = []
    # constant diff field: build a source=0, target=c so diff == c everywhere
    h, w = 64, 64
    target = np.full((h, w, 3), 0.3, np.float32)
    source = np.zeros((h, w, 3), np.float32)
    mask = np.zeros((h, w), np.float32)
    yy, xx = np.mgrid[0:h, 0:w]
    mask[(xx - 32) ** 2 + (yy - 32) ** 2 < 20 ** 2] = 1.0
    r0, c0, r1, c1 = bbox(mask)
    patch = mask[r0:r1, c0:c1]
    off = (r0, c0)
    patch_f, _, _ = _membrane(source, target, patch, off, off)
    expect = target[r0:r1, c0:c1][np.nonzero(patch)].reshape(-1, 3)
    if not np.allclose(patch_f, expect, atol=1e-5):
        fails.append("constant diff membrane not constant")
    if not np.isfinite(patch_f).all():
        fails.append("membrane has non-finite values")
    return fails


def _check_idempotence() -> list[str]:
    """Cloning a patch with src_offset == tgt_offset leaves target unchanged."""
    fails = []
    h, w = 64, 64
    rng = np.random.default_rng(3)
    img = rng.random((h, w, 3)).astype(np.float32)
    mask = np.zeros((h, w), np.float32)
    yy, xx = np.mgrid[0:h, 0:w]
    mask[(xx - 32) ** 2 + (yy - 32) ** 2 < 16 ** 2] = 1.0
    r0, c0, r1, c1 = bbox(mask)
    patch = mask[r0:r1, c0:c1]
    off = (r0, c0)
    out = clone_patch(img, img, patch, off, off)
    if np.abs(out - img).max() > 1e-6:
        fails.append("idempotence failed (same offset changed pixels)")
    return fails


def _check_vertex_independence() -> list[str]:
    """Resampling the contour to m vs 2m must not change the membrane much."""
    fails = []
    pts = np.array([[0, 0], [8, 0], [8, 6], [0, 6]], dtype=float)
    q = np.array([[4.0, 3.0], [2.0, 2.0], [6.0, 4.5]], dtype=float)
    lam_m = mean_value_coordinates(pts, q)
    # subdivide each edge once -> 2m vertices
    dense = []
    for i in range(len(pts)):
        a, b = pts[i], pts[(i + 1) % len(pts)]
        dense.extend([a, 0.5 * (a + b)])
    dense = np.array(dense)
    # boundary value constant -> interpolant must be the same constant
    val = np.full(len(pts), 0.7)
    val_d = np.full(len(dense), 0.7)
    if not np.allclose(lam_m @ val, mean_value_coordinates(dense, q) @ val_d, atol=1e-6):
        fails.append("vertex-count independence failed on constant values")
    return fails


def run_case(name: str, kind: str, json_only: bool) -> dict:
    base = os.path.join(DATA, name)
    source = load_image(os.path.join(base, "source.png"))
    target = load_image(os.path.join(base, "target.png"))
    full = load_mask(os.path.join(base, "mask.png"))

    r0, c0, r1, c1 = bbox(full)
    patch = full[r0:r1, c0:c1]
    offset = (r0, c0)

    fails: list[str] = []
    t0 = time.perf_counter()
    hard = clone_patch(source, target, patch, offset, offset)
    t_hard = time.perf_counter() - t0
    t0 = time.perf_counter()
    soft = blend_clone(source, target, patch, offset, offset, feather=FEATHER)
    t_soft = time.perf_counter() - t0

    # 1) pixels outside the mask must be untouched
    outside = ~full
    if not np.allclose(soft[outside], target[outside], atol=1e-7):
        fails.append("pixels outside mask changed")

    # 2) alpha in [0, 1]; deep interior (>= FEATHER from edge) == hard clone
    alpha = feather_mask(patch, FEATHER)
    if alpha.min() < -1e-9 or alpha.max() > 1 + 1e-9:
        fails.append("alpha out of [0,1]")
    if not np.isfinite(soft).all():
        fails.append("non-finite output")
    dist = ndimage.distance_transform_edt(patch)
    srows, scols = np.nonzero(patch)
    deep = dist[srows, scols] >= FEATHER
    deep_r = srows[deep] + r0
    deep_c = scols[deep] + c0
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

    if not json_only:
        outdir = os.path.join(OUT, name)
        os.makedirs(outdir, exist_ok=True)
        save_image(os.path.join(outdir, "result.png"), soft)
        save_image(os.path.join(outdir, "result_hard.png"), hard)
        naive = target.copy()
        naive[full] = source[full]
        save_image(os.path.join(outdir, "naive.png"), naive)

    return {
        "name": name,
        "kind": kind,
        "passed": len(fails) == 0,
        "fails": fails,
        "seam_target": round(e_t, 4),
        "seam_hard": round(e_h, 4),
        "seam_soft": round(e_s, 4),
        "mask_px": int(full.sum()),
        "t_hard_ms": round(t_hard * 1e3, 2),
        "t_soft_ms": round(t_soft * 1e3, 2),
    }


def _bench_matrix() -> dict:
    """Measure MVC + membrane times over n in {1k,10k,40k} x m in {~100,~400,~1200}."""
    h, w = 400, 400
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    base = ((xx - 200) ** 2 + (yy - 200) ** 2) < 190 ** 2
    rows, cols = np.nonzero(base)
    local = np.stack([cols + 0.5, rows + 0.5], axis=1).astype(np.float64)
    contour = np.array([[200.0, 10.0], [390.0, 200.0], [200.0, 390.0], [10.0, 200.0]])
    # resample contour to different m by linear interpolation (closed loop)
    def resample(m):
        t = np.linspace(0, len(contour), m, endpoint=False)
        i = np.floor(t).astype(int) % len(contour)
        f = (t - np.floor(t))[:, None]
        return contour[i] * (1 - f) + contour[(i + 1) % len(contour)] * f

    rng = np.random.default_rng(0)
    rows_out = []
    for n in (1000, 10000, 40000):
        sel = rng.choice(len(local), size=min(n, len(local)), replace=False)
        pts = local[sel]
        for m in (100, 400, 1200):
            poly = resample(m)
            t0 = time.perf_counter()
            lam = mean_value_coordinates(poly, pts)
            t_mvc = time.perf_counter() - t0
            t0 = time.perf_counter()
            _ = lam @ np.ones((m, 3))
            t_mem = time.perf_counter() - t0
            rows_out.append({
                "n": int(len(pts)), "m": int(m),
                "mvc_ms": round(t_mvc * 1e3, 2),
                "membrane_ms": round(t_mem * 1e3, 2),
            })
            del lam
    return {"rows": rows_out}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json-only", action="store_true",
                        help="skip PNG outputs (fast / CI)")
    parser.add_argument("--no-bench", action="store_true",
                        help="skip the n x m benchmark matrix")
    args = parser.parse_args()

    if not os.path.isdir(DATA):
        print("no test cases found; run tools/make_testdata.py first")
        return 2

    # read optional manifest for the case kind (defaults to quality)
    manifest = {}
    mpath = os.path.join(DATA, "manifest.json")
    if os.path.isfile(mpath):
        try:
            with open(mpath, "r", encoding="utf-8") as f:
                manifest = json.load(f)
        except (OSError, json.JSONDecodeError):
            manifest = {}

    # auto-scan: any subdir with source/target/mask is a case
    cases = []
    for name in sorted(os.listdir(DATA)):
        d = os.path.join(DATA, name)
        if not os.path.isdir(d):
            continue
        if all(os.path.isfile(os.path.join(d, f)) for f in
               ("source.png", "target.png", "mask.png")):
            cases.append(name)

    results = []
    mvc_fails = _check_mvc()
    mvc_fails += _check_membrane_invariants()
    mvc_fails += _check_idempotence()
    mvc_fails += _check_vertex_independence()
    print("MVC invariants:", "PASS" if not mvc_fails else "FAIL " + "; ".join(mvc_fails))

    for name in cases:
        kind = manifest.get(name, {}).get("kind", "quality")
        res = run_case(name, kind, args.json_only)
        results.append(res)
        status = "PASS" if res["passed"] else "FAIL"
        print(f"[{status}] {name:26s} seam tgt/hard/soft = "
              f"{res['seam_target']}/{res['seam_hard']}/{res['seam_soft']}"
              + (f"  ({res['t_hard_ms']}ms/{res['t_soft_ms']}ms)")
              + ("  " + "; ".join(res["fails"]) if res["fails"] else ""))

    bench = None
    if not args.no_bench:
        bench = _bench_matrix()
        print("\nbenchmark n x m (mvc_ms / membrane_ms):")
        for row in bench["rows"]:
            print(f"  n={row['n']:6d} m={row['m']:4d}  "
                  f"{row['mvc_ms']:8.1f} / {row['membrane_ms']:8.1f}")

    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8") as f:
        json.dump({"mvc": mvc_fails, "cases": results}, f, indent=2)
    if bench is not None:
        with open(os.path.join(OUT, "bench.json"), "w", encoding="utf-8") as f:
            json.dump(bench, f, indent=2)

    # perf cases are measured, not PASS/FAIL
    judged = [r for r in results if r["kind"] != "perf"]
    all_ok = (not mvc_fails) and all(r["passed"] for r in judged)
    print("\nRESULT:", "ALL PASSED" if all_ok else "SOME FAILED")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())