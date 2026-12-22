"""Image IO and colour-space helpers.

All images are handled as float32 arrays in [0, 1] with shape (H, W, 3) for
colour and (H, W) for masks. Arrays follow the row-major (row, col) = (y, x)
convention used by NumPy / PIL.
"""

from __future__ import annotations

import numpy as np
from PIL import Image


def load_image(path: str, linear: bool = False) -> np.ndarray:
    """Load an image as float32 RGB in [0, 1].

    If ``linear`` is True the sRGB values are decoded to linear light.
    """
    img = Image.open(path).convert("RGB")
    arr = np.asarray(img, dtype=np.float32) / 255.0
    if linear:
        arr = srgb_to_linear(arr)
    return arr


def save_image(path: str, image: np.ndarray, gamma: bool = True) -> None:
    """Save a float RGB image in [0, 1] to disk as 8-bit PNG.

    If ``gamma`` is True the image is assumed linear and encoded to sRGB.
    """
    arr = np.clip(image, 0.0, 1.0)
    if gamma:
        arr = linear_to_srgb(arr)
    out = (arr * 255.0 + 0.5).astype(np.uint8)
    Image.fromarray(out, mode="RGB").save(path)


def load_mask(path: str, threshold: float = 0.5) -> np.ndarray:
    """Load a mask as bool (H, W).

    Any non-black pixel above ``threshold`` (on the 0..1 grayscale) is True.
    """
    img = Image.open(path).convert("L")
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return arr > threshold


def srgb_to_linear(c: np.ndarray) -> np.ndarray:
    """Decode sRGB to linear light (gamma 2.2 approximation)."""
    return np.power(np.clip(c, 0.0, 1.0), 2.2)


def linear_to_srgb(c: np.ndarray) -> np.ndarray:
    """Encode linear light to sRGB (gamma 2.2 approximation)."""
    return np.power(np.clip(c, 0.0, 1.0), 1.0 / 2.2)
