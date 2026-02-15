"""Frame writer for saving captured frames to disk.

Supports writing individual PNG frames to a directory, or collecting
frames in memory for batch video encoding.
"""

import logging
from pathlib import Path
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


class FrameWriter:
    """Writes rendered frames to disk as PNG images or raw RGB data.

    Supports two output modes:
    - **directory**: Saves each frame as a numbered PNG file.
    - **raw**: Writes raw RGB bytes to a single binary file (for ffmpeg).

    Args:
        output_path: Output directory (for PNGs) or file path (for raw).
        mode: Output mode, either ``"png"`` or ``"raw"``.
    """

    def __init__(self, output_path: str, mode: str = "png") -> None:
        if mode not in ("png", "raw"):
            raise ValueError(f"Unsupported mode '{mode}'. Use 'png' or 'raw'.")

        self.output_path = Path(output_path)
        self.mode = mode
        self._frame_count = 0
        self._raw_file = None

        if self.mode == "png":
            self.output_path.mkdir(parents=True, exist_ok=True)
            logger.info("Frame writer initialized: PNG mode -> %s", self.output_path)
        else:
            self.output_path.parent.mkdir(parents=True, exist_ok=True)
            self._raw_file = open(self.output_path, "wb")
            logger.info("Frame writer initialized: raw mode -> %s", self.output_path)

    @property
    def frame_count(self) -> int:
        """Number of frames written so far."""
        return self._frame_count

    def write_frame(self, rgb: np.ndarray) -> None:
        """Write a single RGB frame.

        Args:
            rgb: RGB image array of shape (H, W, 3) with dtype uint8.
        """
        if self.mode == "png":
            self._write_png(rgb)
        else:
            self._write_raw(rgb)
        self._frame_count += 1

    def _write_png(self, rgb: np.ndarray) -> None:
        """Write frame as a PNG file."""
        try:
            from PIL import Image
        except ImportError:
            raise ImportError(
                "Pillow is required for PNG output. Install with: pip install Pillow"
            )
        frame_path = self.output_path / f"frame_{self._frame_count:06d}.png"
        Image.fromarray(rgb).save(frame_path)

    def _write_raw(self, rgb: np.ndarray) -> None:
        """Write frame as raw RGB bytes."""
        if self._raw_file is None:
            raise RuntimeError("Raw file is not open")
        self._raw_file.write(rgb.tobytes())

    def close(self) -> None:
        """Close any open file handles."""
        if self._raw_file is not None:
            self._raw_file.close()
            self._raw_file = None
        logger.info("Frame writer closed: %d frames written", self._frame_count)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False
