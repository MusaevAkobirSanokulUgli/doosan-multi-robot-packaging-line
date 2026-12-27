# Multi-Robot Bottle Packaging Line

A complete packaging cell in simulation: one Doosan M1013 supplies empty boxes, a second packs mixed standing and fallen bottles, and a third loads full boxes onto a pallet carried by a mobile robot.

[![Demo](media/demo.gif)](https://cdn.jsdelivr.net/gh/MusaevAkobirSanokulUgli/doosan-multi-robot-packaging-line@main/videos/Factory_highlights.mp4)

**[Watch the full video](https://cdn.jsdelivr.net/gh/MusaevAkobirSanokulUgli/doosan-multi-robot-packaging-line@main/videos/Factory_highlights.mp4)** · [Full camera and telemetry recording, and the live Isaac Sim vision panel](https://github.com/MusaevAkobirSanokulUgli/doosan-multi-robot-packaging-line/releases/tag/v1.0)

![Isaac Sim](https://img.shields.io/badge/Isaac_Sim-4.5-76B900) ![Python](https://img.shields.io/badge/Python-3-3776AB) ![Validation](https://img.shields.io/badge/validation-simulation-555)

## The problem

Individual robot skills are easier than a line. Three arms share space, two conveyors must stop and start in the right order, and every handover needs proof that the previous step really finished.

## How it works

```mermaid
flowchart LR
    S0["R1: unstack empty box"] --> S1
    S1["C2: index conveyor"] --> S2
    S2["R2: detect and pack 10 bottles"] --> S3
    S3["Box verification"] --> S4
    S4["R3: load pallet"] --> S5
    S5["Final audit"]
```

## Engineering highlights

- **Coordinated sequencing.** A virtual PLC interlocks three robots and two belts, and shared zones are entered one robot at a time.
- **Three vision tasks.** Box height and position at the stack, bottle pose at the wrist, and pallet alignment at the loading station.
- **Mixed-pose packing.** Standing and fallen bottles are grasped differently and end upright in a 2 × 5 layout.
- **Verified handovers.** A box moves on only after all ten bottles are standing and the arm has retracted.

## Results

| Metric | Result |
|---|---|
| Bottles packed upright | 20 / 20 |
| Boxes loaded on the pallet | 2 / 2 |
| Max bottle vision error | 1.36 mm |
| Max slot error at packing | 2.36 mm |
| Simulated cycle time | 480 s |
| Offline tests | 36 / 36 |

All figures come from the logs in the `results` folder.

## Scope and limitations

One recorded full run (seed 42). The box-lifting heads are modeled with a magnetic force law, while bottles are held by physical jaw contact. Simulator state also serves as virtual encoders and as the quality check. The mobile robot stays docked, and no real PLC or robot was connected.

## Running it

**Offline checks (any laptop, no GPU or Isaac Sim)**

```bash
python3.12 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements-offline.txt usd-core==26.11
python code/replay.py --seed 42
python code/test_factory.py
python code/check_scene.py
```

**Full simulation** needs Ubuntu 22.04, an NVIDIA RTX GPU, Isaac Sim 4.5 standalone and FFmpeg. NumPy, SciPy, OpenCV (with `aruco`) and Pillow must be available in the Isaac Python environment. Developed on an RTX A6000.

```bash
export ISAAC_SIM_ROOT=/path/to/isaac-sim-standalone-4.5.0-linux-x86_64
bash RUN_DEMO.sh --seed 42 --boxes 2 --record
bash RUN_DEMO.sh --boxes 1 --randomize --record   # one box, new layout
```

`code/check_videos.py` and `code/highlights.py` expect the full-length recordings in `videos/`; those are attached to the release to keep the repository small.

## Repository guide

| Path | Contents |
|---|---|
| `code/demo.py` | Line sequence and robot tasks |
| `code/vision.py` | Wrist camera: bottle pose and calibration |
| `code/geometry.py, code/cell.py` | Kinematics, motion, physics |
| `code/test_factory.py` | Offline test suite |
| `isaac_sim/` | Start, box-filled and completed USD scenes |
| `results/seed_42/` | Frames, events and metrics |

## Third-party components

Robot geometry comes from the official [Doosan Robotics repository](https://github.com/DoosanRobotics/doosan-robot2) under BSD-3-Clause (`isaac_sim/DOOSAN_LICENSE.txt`).

## Author

**Akobir Musaev**, Physical AI and robotics developer. [More projects on GitHub](https://github.com/MusaevAkobirSanokulUgli)
