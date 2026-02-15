"""Model loading utilities for MuJoCo simulations.

Handles loading MJCF XML and MJB binary model files, allocating simulation
data, and running an initial forward pass to populate all derived fields.
"""

import logging
from pathlib import Path
from typing import Tuple

import mujoco

logger = logging.getLogger(__name__)


def load_model(model_path: str) -> Tuple[mujoco.MjModel, mujoco.MjData]:
    """Load a MuJoCo model and initialize simulation data.

    Supports both MJCF XML (.xml) and MJB binary (.mjb) model formats.
    After loading, allocates simulation data and runs a forward pass to
    ensure all derived quantities are populated.

    Args:
        model_path: Path to the model file (.xml or .mjb).

    Returns:
        Tuple of (model, data) ready for simulation.

    Raises:
        FileNotFoundError: If the model file does not exist.
        ValueError: If the model file format is not recognized.
        RuntimeError: If model loading fails.
    """
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    suffix = path.suffix.lower()
    logger.info("Loading model from %s", model_path)

    if suffix == ".xml":
        model = mujoco.MjModel.from_xml_path(str(path))
    elif suffix == ".mjb":
        model = mujoco.MjModel.from_binary_path(str(path))
    else:
        raise ValueError(
            f"Unrecognized model format '{suffix}'. Expected .xml or .mjb"
        )

    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    logger.info(
        "Model loaded: %d bodies, %d joints, %d actuators, timestep=%.4fs",
        model.nbody,
        model.njnt,
        model.nu,
        model.opt.timestep,
    )
    return model, data
