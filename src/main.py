"""Command-line entry point for seamless image cloning (Mean Value Coordinates).

Example
-------
    python src/main.py --source data/source.png --target data/target.png \\
        --mask data/mask.png --out out/result.png
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from cg_cloning import blend_clone, bbox, load_image, load_mask, save_image


def _parse_offset(value: str) -> tuple[int, int]:
    """Parse an ``row,col`` offset string into a (row, col) tuple."""
    parts = value.replace(" ", "").split(",")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("offset must be 'row,col'")
    return int(parts[0]), int(parts[1])


def _mask_patch(mask: np.ndarray) -> tuple[np.ndarray, tuple[int, int]]:
    """Crop ``mask`` to its bbox, returning the patch and the (row, col) origin."""
    r0, c0, r1, c1 = bbox(mask)
    return mask[r0:r1, c0:c1], (r0, c0)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="source image (patch donor)")
    parser.add_argument("--target", required=True, help="target image (patch recipient)")
    parser.add_argument("--mask", required=True, help="foreground mask (same shape as target)")
    parser.add_argument("--out", required=True, help="output image path")
    parser.add_argument(
        "--src-offset",
        type=_parse_offset,
        default=None,
        help="(row,col) top-left of the patch in the source; defaults to the mask bbox",
    )
    parser.add_argument(
        "--tgt-offset",
        type=_parse_offset,
        default=None,
        help="(row,col) top-left of the patch in the target; defaults to the mask bbox",
    )
    parser.add_argument(
        "--feather",
        type=float,
        default=4.0,
        help="edge feather width in pixels (<= 0 disables feathering)",
    )
    parser.add_argument(
        "--linear",
        action="store_true",
        help="blend in linear light (decode sRGB, encode back on save)",
    )
    args = parser.parse_args(argv)

    source = load_image(args.source, linear=args.linear)
    target = load_image(args.target, linear=args.linear)
    full_mask = load_mask(args.mask)

    if full_mask.shape != target.shape[:2]:
        raise SystemExit(
            f"mask shape {full_mask.shape} does not match target shape {target.shape[:2]}"
        )

    patch_mask, (br, bc) = _mask_patch(full_mask)

    tgt_offset = args.tgt_offset if args.tgt_offset is not None else (br, bc)
    src_offset = args.src_offset if args.src_offset is not None else (br, bc)

    result = blend_clone(
        source,
        target,
        patch_mask,
        src_offset,
        tgt_offset,
        feather=args.feather,
    )

    save_image(args.out, result, gamma=args.linear)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
