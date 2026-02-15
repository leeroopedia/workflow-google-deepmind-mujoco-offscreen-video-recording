#!/usr/bin/env python3
"""Batch-record multiple simulations with different configurations.

Reads a YAML config file that specifies multiple recording jobs and
executes them sequentially. Useful for generating datasets or recording
multiple camera angles.

Usage:
    python scripts/batch_record.py --config config/batch_example.yaml
    python scripts/batch_record.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.simulation.loader import load_model
from src.simulation.runner import SimulationRunner
from src.rendering.offscreen_renderer import OffscreenRenderer
from src.utils.frame_writer import FrameWriter
from src.utils.depth_utils import composite_depth_thumbnail

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def run_job(job: dict, job_index: int) -> None:
    """Execute a single recording job from the batch config.

    Args:
        job: Dictionary with recording parameters.
        job_index: Index of this job in the batch.
    """
    model_path = job["model"]
    duration = job.get("duration", 10.0)
    fps = job.get("fps", 30.0)
    width = job.get("width", 800)
    height = job.get("height", 600)
    output = job.get("output", f"output/batch_{job_index:03d}")
    fmt = job.get("format", "png")
    capture_depth = job.get("depth", False)
    add_timestamp = job.get("timestamp", False)

    logger.info("Job %d: model=%s, output=%s", job_index, model_path, output)

    model, data = load_model(model_path)
    renderer = OffscreenRenderer(model, width=width, height=height)
    runner = SimulationRunner(model, data, duration=duration, fps=fps)

    with FrameWriter(output, mode=fmt) as writer:
        for frame_idx, sim_time in runner.run():
            overlay = f"Time = {sim_time:.3f}" if add_timestamp else None
            rgb, depth_buf = renderer.render(
                data, depth=capture_depth, overlay_text=overlay
            )
            if capture_depth and depth_buf is not None:
                rgb = composite_depth_thumbnail(rgb, depth_buf)
            writer.write_frame(rgb)

    renderer.close()
    logger.info("Job %d complete: %d frames", job_index, runner.frame_count)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        required=True,
        help="Path to batch configuration YAML file",
    )
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.exists():
        logger.error("Config file not found: %s", config_path)
        return 1

    with open(config_path) as f:
        config = yaml.safe_load(f)

    jobs = config.get("jobs", [])
    if not jobs:
        logger.error("No jobs found in config file")
        return 1

    logger.info("Starting batch recording: %d jobs", len(jobs))

    for i, job in enumerate(jobs):
        run_job(job, i)

    logger.info("All %d jobs complete", len(jobs))
    return 0


if __name__ == "__main__":
    sys.exit(main())
