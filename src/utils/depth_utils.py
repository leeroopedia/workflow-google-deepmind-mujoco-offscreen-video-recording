"""Utilities for processing depth buffer data.

Provides functions for converting raw depth values to grayscale images
and compositing depth thumbnails into RGB frames.
"""

import numpy as np


def depth_to_grayscale(depth: np.ndarray) -> np.ndarray:
    """Convert a normalized depth buffer to a grayscale image.

    Depth values from MuJoCo are in [0, 1] where 0 is the near plane and
    1 is the far plane. This inverts and scales to 8-bit grayscale so
    nearer objects appear brighter.

    Args:
        depth: Depth array of shape (H, W) with values in [0, 1].

    Returns:
        Grayscale image of shape (H, W) with dtype uint8.
    """
    grayscale = ((1.0 - depth) * 255.0).clip(0, 255).astype(np.uint8)
    return grayscale


def composite_depth_thumbnail(
    rgb: np.ndarray,
    depth: np.ndarray,
    subsample: int = 3,
) -> np.ndarray:
    """Composite a subsampled depth thumbnail into the bottom-left of an RGB image.

    Creates a small grayscale depth visualization and places it in the
    lower-left corner of the RGB frame. This matches the behavior of the
    MuJoCo ``record`` sample.

    Args:
        rgb: RGB image of shape (H, W, 3) dtype uint8.
        depth: Depth array of shape (H, W) dtype float32.
        subsample: Factor by which to subsample the depth image.

    Returns:
        Modified RGB image with depth thumbnail composited in.
    """
    rgb = rgb.copy()
    h, w = depth.shape
    gray = depth_to_grayscale(depth)

    thumb_h = h // subsample
    thumb_w = w // subsample
    thumbnail = gray[::subsample, ::subsample][:thumb_h, :thumb_w]

    # Place in bottom-left corner
    rgb[h - thumb_h : h, :thumb_w, 0] = thumbnail
    rgb[h - thumb_h : h, :thumb_w, 1] = thumbnail
    rgb[h - thumb_h : h, :thumb_w, 2] = thumbnail

    return rgb
