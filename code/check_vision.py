"""Cross-check the live Isaac Sim panel samples against this take's controller log."""

from pathlib import Path
import json
import numpy as np
from plc import require
from replay import verify_slots
from vision_index import verify

DATA = Path(__file__).resolve().parents[1] / "results" / "vision_run"


def check(folder=DATA):
    def read(file):
        return json.loads((folder / file).read_text())

    log = read("events.json")
    panel = read("vision_panel.json")
    metrics = read("metrics.json")
    chapters = read("chapters.json")
    verify(chapters, log)
    require(all(x["event"] != "FAULT" for x in log), "Run failed")
    require(len(metrics["final"]) == metrics["boxes"] == 2, "Incomplete pallet")
    samples = panel["samples"]
    require(samples[0]["result"] == metrics["calibration"], "Board mismatch")
    require(np.all(np.diff([s["sim_s"] for s in samples]) >= 0), "Sensor time reversed")
    fixed = [x for x in samples if x["kind"] == "pads"]
    readings = [x for x in log if x["event"] == "RGBD"]
    require(len(fixed) == len(readings) == 6, "Missing overhead camera data")
    for s, r in zip(fixed, readings):
        require(
            abs(s["sim_s"] - r["t"]) < 0.001
            and all(v == r[k] for k, v in s["result"].items()),
            "Wrong pad data",
        )
    for box in metrics["final"]:
        verify_slots(box["slots"])
        require(box["error_mm"] < 8, "Unexpected dock position")
    require(len(metrics["cycles"]) == metrics["filled"] == 20, "Incomplete load")
    for k, row in enumerate(metrics["cycles"], 1):
        frames = [
            s
            for s in samples
            if s["bottle"] == k and s["kind"] == "wrist" and s["result"]["stable"]
        ]
        require(
            [x["result"]["stable"] for x in frames] == [1, 2, 3, 4, 5], "Frame counter"
        )
        journal = [e for e in log if e["event"] == "FIVE_FRAMES" and e["slot"] == k]
        require(
            len(journal) == 1
            and journal[0]["frames"] == [s["result"]["hit"] for s in frames],
            "Wrong measurement sequence",
        )
        last = frames[-1]
        require(
            abs(last["sim_s"] - journal[0]["t"]) < 0.001
            and last["result"]["hit"]["pose"] == row["pose"],
            "Wrong label or time",
        )
        require(
            np.allclose(
                last["tcp_mm"], [*row["grasp_xy_mm"], row["grasp_z_mm"]], atol=1e-5
            ),
            "Command and reticle disagree",
        )
        uv = np.asarray(last["tcp_uv"])
        require(np.all(uv >= 0) and np.all(uv < [800, 600]), "Target off image")
    return dict(
        picks=metrics["filled"],
        confirmed_frames=5 * metrics["filled"],
        boxes=metrics["boxes"],
        overhead_scans=len(fixed),
        chapters=len(chapters),
        display_updates=panel["refreshes"],
        calibration_rms_mm=metrics["calibration"]["rms_3d_mm"],
        max_vision_xy_mm=max(r["xy_vision_mm"] for r in metrics["cycles"]),
        max_slot_error_mm=max(
            p["xy_error_mm"] for b in metrics["final"] for p in b["slots"]
        ),
    )


if __name__ == "__main__":
    print(json.dumps(check(), indent=2))
