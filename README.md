# MuJoCo Offscreen Video Recording

> Capture RGB and depth image sequences from headless MuJoCo simulations for video recording, dataset generation, and vision-based robotics research.

## Overview

### What is this?

A Python toolkit for running MuJoCo physics simulations without a display and recording the rendered output as image sequences. It takes a MuJoCo model file, simulates it for a specified duration, and captures frames at a target FPS — all without requiring a monitor, GPU display server, or window system.

### Why use this?

Generating visual data from physics simulations typically requires a display server and manual screen capture. On headless compute servers (cloud VMs, HPC clusters, CI pipelines), this is either impossible or requires complex virtual display setup. This workflow handles offscreen rendering natively, producing clean frame sequences directly from the simulation.

### When to use this?

- You need simulation footage on a headless server with no display
- You are generating image datasets for training vision-based ML models
- You want reproducible, scripted video captures of simulation behavior
- You need both RGB and depth data from simulated scenes
- You are batch-rendering across multiple models or camera configurations

**Example use cases:**

- Recording demonstration videos of robotic manipulation tasks
- Generating synthetic RGB-D training data for object detection
- Creating visual documentation of simulation experiments
- Batch-rendering multiple camera viewpoints for multi-view reconstruction

---

## Quick Start

### Prerequisites

- Python 3.10+
- A working OpenGL implementation (EGL for headless GPU, OSMesa for software rendering, or GLFW)
- For PNG output: Pillow
- For video conversion: ffmpeg (optional, for post-processing raw output)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-google-deepmind-mujoco-offscreen-video-recording.git
cd workflow-google-deepmind-mujoco-offscreen-video-recording
pip install -r requirements.txt
```

### Basic Usage

```bash
# Record 5 seconds of the example pendulum model at 30 FPS as PNG frames
python scripts/record.py --model examples/pendulum.xml --duration 5 --fps 30 --output output/frames

# Record with depth thumbnail and timestamp overlay
python scripts/record.py --model examples/pendulum.xml --duration 5 --depth --timestamp --output output/frames_depth

# Record as raw RGB for ffmpeg conversion
python scripts/record.py --model examples/pendulum.xml --duration 5 --format raw --output output/video.rgb
```

---

## Project Structure

```
workflow-google-deepmind-mujoco-offscreen-video-recording/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   ├── default.yaml              # Default recording parameters
│   └── batch_example.yaml        # Example batch recording config
├── examples/
│   └── pendulum.xml              # Sample MuJoCo model for testing
├── scripts/
│   ├── record.py                 # Main recording entry point
│   └── batch_record.py           # Batch recording from YAML config
└── src/
    ├── __init__.py
    ├── rendering/
    │   ├── __init__.py
    │   └── offscreen_renderer.py # Offscreen OpenGL rendering
    ├── simulation/
    │   ├── __init__.py
    │   ├── loader.py             # Model loading and initialization
    │   └── runner.py             # Simulation loop with frame pacing
    └── utils/
        ├── __init__.py
        ├── depth_utils.py        # Depth buffer processing
        └── frame_writer.py       # Frame output (PNG or raw)
```

**Why this structure?** The code is organized by responsibility: `simulation/` handles physics (loading models, stepping), `rendering/` handles offscreen pixel capture, and `utils/` provides I/O and image processing. Scripts in `scripts/` serve as entry points that compose these components. This separation makes it straightforward to swap renderers, add new output formats, or integrate the capture pipeline into larger systems.

---

## Configuration

### CLI Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--model` | Path to MuJoCo model file (.xml or .mjb) | *required* |
| `--duration` | Simulation duration in seconds | `10.0` |
| `--fps` | Frames per second for capture | `30.0` |
| `--width` | Render width in pixels | `800` |
| `--height` | Render height in pixels | `600` |
| `--output` | Output path (directory for PNG, file for raw) | `output/frames` |
| `--format` | Output format: `png` or `raw` | `png` |
| `--depth` | Capture depth and composite thumbnail | `false` |
| `--timestamp` | Overlay simulation time on frames | `false` |

### YAML Configuration

For batch recording, define jobs in a YAML file:

```yaml
jobs:
  - model: path/to/model.xml
    duration: 5.0
    fps: 30.0
    width: 640
    height: 480
    output: output/run_01
    format: png
    depth: true
```

Run with:

```bash
python scripts/batch_record.py --config config/batch_example.yaml
```

---

## Detailed Usage

### Step-by-Step Guide

1. **Prepare a model**: Place your MJCF XML or MJB binary model file in a known location. The included `examples/pendulum.xml` works for testing.

2. **Run the recording**:
   ```bash
   python scripts/record.py --model examples/pendulum.xml --duration 5 --fps 30 --output output/frames
   ```

3. **Check the output**: PNG frames are saved as `frame_000000.png`, `frame_000001.png`, etc. in the output directory.

4. **Convert to video** (optional):
   ```bash
   # From PNG frames
   ffmpeg -framerate 30 -i output/frames/frame_%06d.png -c:v libx264 -pix_fmt yuv420p output/video.mp4

   # From raw RGB
   ffmpeg -f rawvideo -pixel_format rgb24 -video_size 800x600 -framerate 30 -i output/video.rgb -c:v libx264 -pix_fmt yuv420p output/video.mp4
   ```

### Depth Capture

Pass `--depth` to capture the depth buffer and composite a subsampled grayscale depth thumbnail into the bottom-left corner of each RGB frame. Nearer objects appear brighter.

```bash
python scripts/record.py --model examples/pendulum.xml --depth --output output/depth_frames
```

### Using Your Own Models

Any valid MJCF XML or MJB binary model works:

```bash
python scripts/record.py --model /path/to/your/robot.xml --duration 20 --fps 60 --width 1920 --height 1080
```

### Headless Server Setup

On a headless Linux server with a GPU, ensure EGL is available:

```bash
# Check for EGL support
python -c "import mujoco; print('MuJoCo version:', mujoco.__version__)"

# If using software rendering (no GPU), set the environment variable:
export MUJOCO_GL=osmesa
python scripts/record.py --model examples/pendulum.xml --output output/frames
```

Common environment variables for backend selection:

| Variable | Value | Description |
|----------|-------|-------------|
| `MUJOCO_GL` | `egl` | Hardware-accelerated headless (Linux + GPU) |
| `MUJOCO_GL` | `osmesa` | Software rendering (no GPU required) |
| `MUJOCO_GL` | `glfw` | Hidden window fallback (needs display server) |

---

## References

- [MuJoCo Repository](https://github.com/google-deepmind/mujoco) — Source physics engine
- [MuJoCo Documentation](https://mujoco.readthedocs.io) — Official documentation
- [MuJoCo Visualization Guide](https://mujoco.readthedocs.io/en/stable/programming/visualization.html) — Rendering pipeline details
- [sample/record.cc](https://github.com/google-deepmind/mujoco/blob/main/sample/record.cc) — Original C implementation this workflow is based on

---

## License

Apache License 2.0 — see the [MuJoCo license](https://github.com/google-deepmind/mujoco/blob/main/LICENSE) for the underlying engine.
