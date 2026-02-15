"""Utility functions for frame processing and I/O."""

from src.utils.frame_writer import FrameWriter
from src.utils.depth_utils import depth_to_grayscale, composite_depth_thumbnail

__all__ = ["FrameWriter", "depth_to_grayscale", "composite_depth_thumbnail"]
