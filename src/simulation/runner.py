"""Simulation runner that advances physics and triggers frame capture.

Encapsulates the main simulation loop, stepping the physics engine and
yielding control at frame-capture boundaries based on the target FPS.
"""

import logging
from typing import Optional

import mujoco

logger = logging.getLogger(__name__)


class SimulationRunner:
    """Runs a MuJoCo simulation for a specified duration, yielding at frame boundaries.

    The runner advances the simulation using ``mj_step`` and determines when
    a new frame should be captured based on the target frames-per-second.

    Args:
        model: Compiled MuJoCo model.
        data: Initialized simulation data.
        duration: Total simulation duration in seconds.
        fps: Target frames per second for capture.
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        duration: float = 10.0,
        fps: float = 30.0,
    ) -> None:
        self.model = model
        self.data = data
        self.duration = duration
        self.fps = fps
        self._frame_interval = 1.0 / fps
        self._last_frame_time: float = 0.0
        self._frame_count: int = 0

    @property
    def frame_count(self) -> int:
        """Number of frames captured so far."""
        return self._frame_count

    def run(self):
        """Generator that yields at each frame-capture point.

        Advances the simulation and yields ``(frame_index, sim_time)`` each
        time a new frame should be rendered and captured.

        Yields:
            Tuple of (frame_index, simulation_time) at each capture point.
        """
        logger.info(
            "Starting simulation: duration=%.1fs, fps=%.0f, timestep=%.4fs",
            self.duration,
            self.fps,
            self.model.opt.timestep,
        )

        self._last_frame_time = 0.0
        self._frame_count = 0

        while self.data.time < self.duration:
            elapsed = self.data.time - self._last_frame_time
            is_first = self._last_frame_time == 0.0 and self._frame_count == 0

            if elapsed > self._frame_interval or is_first:
                yield self._frame_count, self.data.time
                self._last_frame_time = self.data.time
                self._frame_count += 1

            mujoco.mj_step(self.model, self.data)

        logger.info(
            "Simulation complete: %d frames captured over %.2fs",
            self._frame_count,
            self.data.time,
        )
