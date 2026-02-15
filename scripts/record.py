#!/usr/bin/env python3
"""Record offscreen video from a MuJoCo simulation.

Runs a headless MuJoCo simulation and captures RGB frames (with optional
depth) as PNG images or raw pixel data.

Usage:
    python scripts/record.py --model model.xml --duration 5 --fps 30 --output frames/
    python scripts/record.py --model model.xml --output raw_video.rgb --format raw
    python scripts/record.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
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


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--model",
        required=True,
        help="Path to MuJoCo model file (.xml or .mjb)",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=10.0,
        help="Simulation duration in seconds (default: 10.0)",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=30.0,
        help="Frames per second for capture (default: 30.0)",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=800,
        help="Render width in pixels (default: 800)",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=600,
        help="Render height in pixels (default: 600)",
    )
    parser.add_argument(
        "--output",
        default="output/frames",
        help="Output path: directory for PNG mode, file for raw mode (default: output/frames)",
    )
    parser.add_argument(
        "--format",
        choices=["png", "raw"],
        default="png",
        help="Output format (default: png)",
    )
    parser.add_argument(
        "--depth",
        action="store_true",
        default=False,
        help="Capture depth and composite thumbnail into RGB frames",
    )
    parser.add_argument(
        "--timestamp",
        action="store_true",
        default=False,
        help="Overlay simulation timestamp on frames",
    )

    args = parser.parse_args()

    # Step 1 & 2: Load model and initialize simulation
    model, data = load_model(args.model)

    # Step 2 (cont): Initialize offscreen renderer
    renderer = OffscreenRenderer(model, width=args.width, height=args.height)

    # Step 3: Configure simulation runner
    runner = SimulationRunner(model, data, duration=args.duration, fps=args.fps)

    # Step 4: Run simulation and capture frames
    logger.info(
        "Recording: %dx%d @ %.0f fps, duration=%.1fs, format=%s, depth=%s",
        args.width,
        args.height,
        args.fps,
        args.duration,
        args.format,
        args.depth,
    )

    with FrameWriter(args.output, mode=args.format) as writer:
        for frame_idx, sim_time in runner.run():
            overlay = f"Time = {sim_time:.3f}" if args.timestamp else None
            rgb, depth_buf = renderer.render(data, depth=args.depth, overlay_text=overlay)

            if args.depth and depth_buf is not None:
                rgb = composite_depth_thumbnail(rgb, depth_buf)

            writer.write_frame(rgb)

            if frame_idx % 10 == 0:
                logger.info("Frame %d / sim_time=%.3f", frame_idx, sim_time)

    # Step 5: Cleanup
    renderer.close()

    logger.info("Recording complete: %d frames written to %s", runner.frame_count, args.output)

    # Print ffmpeg hint for raw format
    if args.format == "raw":
        logger.info(
            "Convert to video with: ffmpeg -f rawvideo -pixel_format rgb24 "
            "-video_size %dx%d -framerate %.0f -i %s output.mp4",
            args.width,
            args.height,
            args.fps,
            args.output,
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
