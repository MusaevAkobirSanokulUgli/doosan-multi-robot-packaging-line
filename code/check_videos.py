"""Read each MP4 through EOF and check sampled image content and timing."""

from pathlib import Path
import json, subprocess, argparse
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def verify(path, expected_rate, seconds=None):
    # Validate the entire H.264 stream including packets between inspected frames.
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-xerror",
            "-threads",
            "4",
            "-i",
            str(path),
            "-map",
            "0:v:0",
            "-f",
            "null",
            "-",
        ],
        check=True,
    )
    v = cv2.VideoCapture(str(path))
    try:
        fps = v.get(cv2.CAP_PROP_FPS)
        count = int(v.get(cv2.CAP_PROP_FRAME_COUNT))
        if not v.isOpened() or count == 0 or abs(fps - expected_rate) > 0.1:
            raise ValueError(f"Unexpected stream in {path.name}")
        if seconds is not None and abs(count / fps - seconds) > 0.15:
            raise ValueError(f"Duration mismatch in {path.name}")
        samples = []
        for j in np.linspace(0, count - 1, 15, dtype=int):
            v.set(cv2.CAP_PROP_POS_FRAMES, int(j))
            ok, frame = v.read()
            if not ok or frame.std() < 8:
                raise ValueError(f"Missing or blank frame {j} in {path.name}")
            samples.append(cv2.resize(frame, (160, 96), interpolation=cv2.INTER_AREA))
        diffs = [cv2.absdiff(a, b).mean() for a, b in zip(samples, samples[1:])]
        if sum(d > 0.9 for d in diffs) < 5:
            raise ValueError(f"Little visual change in {path.name}")
        return dict(
            file=path.name,
            size=list(frame.shape[:2][::-1]),
            fps=round(fps, 3),
            frames=count,
            seconds=round(count / fps, 3),
            samples=len(samples),
            decoded=True,
        )
    finally:
        v.release()


def check(seed):
    data = ROOT / "results" / f"seed_{seed}"
    videos = ROOT / "videos"
    events = json.loads((data / "events.json").read_text())
    metrics = json.loads((data / "metrics.json").read_text())
    chapters = json.loads((data / "chapters.json").read_text())
    start = next(r["t"] for r in events if r["event"] == "CALIBRATED")
    length = (metrics["sim_s"] - start) / 3
    highlights = sum(c["source_out_s"] - c["source_in_s"] for c in chapters)
    return [
        verify(videos / f"Packaging_seed{seed}.mp4", 18, length),
        verify(videos / "Factory_highlights.mp4", 18, highlights),
        verify(videos / "IsaacSim_window.mp4", 12),
        verify(
            videos / "IsaacSim_Vision.mp4",
            12,
            json.loads((ROOT / "results/vision_run/chapters.json").read_text())[-1][
                "end_s"
            ],
        ),
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    print(json.dumps(check(parser.parse_args().seed), indent=2))
