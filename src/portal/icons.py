"""
Brand icon generator for the DCCP Employee Portal PWA.

Generates crisp, anti-aliased PNG icons in memory using NumPy + Python's
standard-library `zlib` and `struct` modules. Generating icons in code avoids
committing binary `.png` files (which `.gitignore` excludes repository-wide to
prevent accidental face-photo commits) while guaranteeing every clone serves
spec-compliant 192x192, 512x512, maskable, and Apple touch PNG icons.
"""

from functools import lru_cache
import struct
import zlib

import numpy as np

# Matches --brand (#2563eb) and --brand-hover (#1d4ed8) in portal.css
BRAND_RGB = (37, 99, 235)
BRAND_DARK_RGB = (29, 78, 216)
WHITE_RGB = (255, 255, 255)


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def _encode_rgba_png(rgba: np.ndarray) -> bytes:
    height, width, channels = rgba.shape
    if channels != 4:
        raise ValueError("Expected HxWx4 RGBA uint8 array.")
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    # Prepend filter byte 0 (None) to each scanline
    filtered = np.concatenate(
        [np.zeros((height, 1), dtype=np.uint8), rgba.reshape(height, width * 4)],
        axis=1,
    )
    compressed = zlib.compress(filtered.tobytes(), level=9)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", compressed)
        + _png_chunk(b"IEND", b"")
    )


def _segment_distance(px: np.ndarray, py: np.ndarray, x1: float, y1: float, x2: float, y2: float) -> np.ndarray:
    """Euclidean distance from each pixel (px, py) to line segment (x1, y1)-(x2, y2)."""
    dx, dy = x2 - x1, y2 - y1
    denom = dx * dx + dy * dy
    if denom == 0.0:
        return np.hypot(px - x1, py - y1)
    t = np.clip(((px - x1) * dx + (py - y1) * dy) / denom, 0.0, 1.0)
    return np.hypot(px - (x1 + t * dx), py - (y1 + t * dy))


@lru_cache(maxsize=8)
def render_portal_icon_png(size: int, maskable: bool = False) -> bytes:
    """
    Renders a `size x size` PNG icon for the DCCP Employee Portal.

    - `maskable=False`: rounded-square badge with 1px anti-aliased edges and
      transparent outer corners (standard Android/Desktop 'any' icon).
    - `maskable=True`: full-bleed opaque background with the central emblem
      inset inside the 80% maskable safe zone (also ideal for iOS touch icons).
    """
    if size < 16 or size > 1024:
        raise ValueError(f"Unsupported icon size: {size}")

    coords = (np.arange(size, dtype=np.float32) + 0.5) / float(size)
    py, px = np.meshgrid(coords, coords, indexing="ij")
    aa = 1.2 / float(size)

    # Subtle vertical gradient from BRAND_RGB (top) to BRAND_DARK_RGB (bottom)
    grad = np.clip(py, 0.0, 1.0)[..., None]
    bg_rgb = (1.0 - grad) * np.array(BRAND_RGB, dtype=np.float32) + grad * np.array(BRAND_DARK_RGB, dtype=np.float32)

    if maskable:
        bg_alpha = np.ones((size, size), dtype=np.float32)
        scale = 0.72  # keeps emblem comfortably inside the 80% maskable safe circle
    else:
        # Rounded rectangle signed distance field
        half = 0.46
        radius = 0.21
        qx = np.abs(px - 0.5) - (half - radius)
        qy = np.abs(py - 0.5) - (half - radius)
        dist_bg = np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0)) + np.minimum(np.maximum(qx, qy), 0.0) - radius
        bg_alpha = np.clip(0.5 - dist_bg / aa, 0.0, 1.0)
        scale = 0.90

    # Transform pixel coordinates into emblem space centered at (0.5, 0.5)
    ex = (px - 0.5) / scale + 0.5
    ey = (py - 0.5) / scale + 0.5
    eaa = aa / scale

    # Soft translucent ring around the checkmark emblem
    ring_dist = np.abs(np.hypot(ex - 0.5, ey - 0.5) - 0.31) - 0.028
    ring_alpha = np.clip(0.5 - ring_dist / eaa, 0.0, 1.0) * 0.24

    # Crisp bold checkmark (two rounded segments)
    stroke = 0.052
    d1 = _segment_distance(ex, ey, 0.34, 0.52, 0.455, 0.635) - stroke
    d2 = _segment_distance(ex, ey, 0.455, 0.635, 0.675, 0.385) - stroke
    check_alpha = np.clip(0.5 - np.minimum(d1, d2) / eaa, 0.0, 1.0)

    fg_alpha = np.clip(ring_alpha + check_alpha, 0.0, 1.0)[..., None]
    white = np.array(WHITE_RGB, dtype=np.float32)
    rgb = bg_rgb * (1.0 - fg_alpha) + white * fg_alpha

    rgba = np.empty((size, size, 4), dtype=np.uint8)
    rgba[..., :3] = np.clip(np.rint(rgb), 0, 255).astype(np.uint8)
    rgba[..., 3] = np.clip(np.rint(bg_alpha * 255.0), 0, 255).astype(np.uint8)
    return _encode_rgba_png(rgba)
