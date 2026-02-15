"""Offscreen renderer for headless MuJoCo frame capture.

Uses the MuJoCo Python bindings' built-in offscreen rendering support to
capture RGB and depth images without requiring a display or window system.
"""

import logging
from typing import Optional, Tuple

import mujoco
import numpy as np

logger = logging.getLogger(__name__)


class OffscreenRenderer:
    """Manages offscreen OpenGL rendering for MuJoCo simulations.

    Initializes an offscreen rendering context and provides methods to
    render the current simulation state to RGB and depth numpy arrays.

    Args:
        model: Compiled MuJoCo model.
        width: Render width in pixels.
        height: Render height in pixels.
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        width: int = 800,
        height: int = 600,
    ) -> None:
        self.model = model
        self.width = width
        self.height = height

        self._scene = mujoco.MjvScene(model, maxgeom=2000)
        self._camera = mujoco.MjvCamera()
        self._option = mujoco.MjvOption()

        # Use default free camera framing
        mujoco.mjv_defaultFreeCamera(model, self._camera)

        # Create offscreen rendering context
        self._context = mujoco.MjrContext(
            model, mujoco.mjtFontScale.mjFONTSCALE_150
        )

        # Query the actual offscreen buffer dimensions
        self._viewport = mujoco.MjrRect(0, 0, width, height)

        logger.info(
            "Offscreen renderer initialized: %dx%d", self.width, self.height
        )

    @property
    def camera(self) -> mujoco.MjvCamera:
        """Access the camera for external configuration."""
        return self._camera

    @camera.setter
    def camera(self, cam: mujoco.MjvCamera) -> None:
        self._camera = cam

    @property
    def option(self) -> mujoco.MjvOption:
        """Access the visualization options for external configuration."""
        return self._option

    def render(
        self,
        data: mujoco.MjData,
        depth: bool = False,
        overlay_text: Optional[str] = None,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Render the current simulation state to pixel arrays.

        Updates the abstract scene from the current simulation state,
        renders to the offscreen framebuffer, and reads back the pixels.

        Args:
            data: Current simulation data.
            depth: If True, also capture the depth buffer.
            overlay_text: Optional text to overlay in the top-left corner.

        Returns:
            Tuple of (rgb_array, depth_array). ``depth_array`` is None if
            ``depth=False``. RGB has shape (H, W, 3) dtype uint8. Depth
            has shape (H, W) dtype float32 with values in [0, 1].
        """
        # Update the abstract scene
        mujoco.mjv_updateScene(
            self.model,
            data,
            self._option,
            None,  # no perturbation
            self._camera,
            mujoco.mjtCatBit.mjCAT_ALL,
            self._scene,
        )

        # Render scene to offscreen buffer
        mujoco.mjr_render(self._viewport, self._scene, self._context)

        # Add text overlay if requested
        if overlay_text:
            mujoco.mjr_overlay(
                mujoco.mjtFont.mjFONT_NORMAL,
                mujoco.mjtGridPos.mjGRID_TOPLEFT,
                self._viewport,
                overlay_text,
                "",
                self._context,
            )

        # Read back pixels
        rgb = np.empty((self.height, self.width, 3), dtype=np.uint8)
        depth_buf = None

        if depth:
            depth_buf = np.empty((self.height, self.width), dtype=np.float32)
            mujoco.mjr_readPixels(rgb, depth_buf, self._viewport, self._context)
        else:
            mujoco.mjr_readPixels(rgb, None, self._viewport, self._context)

        # MuJoCo renders with origin at bottom-left; flip vertically
        rgb = np.flipud(rgb)
        if depth_buf is not None:
            depth_buf = np.flipud(depth_buf)

        return rgb, depth_buf

    def close(self) -> None:
        """Free rendering resources."""
        if self._context is not None:
            self._context.free()
            self._context = None
        if self._scene is not None:
            self._scene.free()
            self._scene = None
        logger.info("Offscreen renderer closed")

    def __del__(self) -> None:
        self.close()
