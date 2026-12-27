"""Find the native Kit panel transitions in a 1560 x 930 X11 recording.

Only metadata is added to the delivered MP4. No detection overlay is added here.
To index another take, pass its window recording, events.json and output MP4.
"""

import argparse
from pathlib import Path
import json
import tempfile
import subprocess
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
TITLES = [
    "ChArUco board",
    "Empty case",
    "Scanning belt",
    "Upright bottle",
    "Fallen bottle",
    "Loaded case",
    "Far pallet bay",
    "Near pallet bay",
]


def templates():
    font = ImageFont.truetype(FONT, 30)
    out = {}
    for title in TITLES:
        im = Image.new("L", (300, 36), 22)
        ImageDraw.Draw(im).text((1, 1), title, font=font, anchor="lt", fill=245)
        out[title] = np.asarray(im)
    return out


def identify(frame, patterns):
    region = cv2.cvtColor(frame[78:124, 1100:1410], cv2.COLOR_BGR2GRAY)
    score, label = max(
        (float(cv2.matchTemplate(region, t, cv2.TM_CCOEFF_NORMED).max()), label)
        for label, t in patterns.items()
    )
    return label if score > 0.72 else None


def transitions(path):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps != 12 or cap.get(3) != 1560 or cap.get(4) != 930:
        raise ValueError("Expected the 1560 x 930, 12 fps Isaac Sim window")
    patterns = templates()
    segments = []
    frame = 0
    while cap.grab():
        if frame % 3 == 0:
            ok, bgr = cap.retrieve()
            if not ok:
                raise IOError("Video decode failed")
            title = identify(bgr, patterns)
            if title:
                if not segments or title != segments[-1]["panel"]:
                    segments.append(dict(panel=title, start_s=frame / fps, hits=0))
                segments[-1]["hits"] += 1
                # A candidate can leave and re-enter the detector during infeed.
                # Only count a pick when the projected TCP legend is actually visible.
                if title.endswith("bottle"):
                    b, g, r = bgr[499:516, 1407:1425].transpose(2, 0, 1)
                    if np.count_nonzero((r > 175) & (b > 140) & (g < 155)) > 30:
                        segments[-1]["confirmed"] = True
        frame += 1
    cap.release()
    return [
        item
        for item in segments
        if not item["panel"].endswith("bottle") or item.get("confirmed")
    ], frame / fps


def verify(segments, events):
    target = ["ChArUco board"]
    for ev in events:
        if ev["event"] == "RGBD":
            target.append(
                {
                    "stack": "Empty case",
                    "out": "Loaded case",
                    "bay0": "Far pallet bay",
                    "bay1": "Near pallet bay",
                }[ev["site"]]
            )
        if ev["event"] == "MEASURED":
            target.append(ev["pose"].capitalize() + " bottle")
    meaningful = [s["panel"] for s in segments if s["panel"] != "Scanning belt"]
    if meaningful != target:
        raise ValueError(
            f"Screen and robot event order differ: {meaningful} vs {target}"
        )


def mark(segments, seconds):
    lot = 0
    slot = 0
    chapters = []
    for item in segments:
        name = item["panel"]
        if name == "Scanning belt":
            continue
        if name == "ChArUco board":
            label = "ChArUco · Kamerani kalibrlash"
        elif name == "Empty case":
            lot += 1
            slot = 0
            label = f"R1 · {lot}-qutini olish"
        elif name == "Loaded case":
            label = f"R3 · {lot}-qutini aniqlash"
        elif name.endswith("bay"):
            label = f"R3 · AMR palletiga yuklash ({lot})"
        else:
            slot += 1
            pose = "Tik butilka" if name == "Upright bottle" else "Yotgan butilka"
            label = f"R2 · {lot}.{slot:02d} · {pose}"
        chapters.append(dict(title=label, start_s=item["start_s"], panel=name))
    chapters[0]["start_s"] = 0
    for i, c in enumerate(chapters):
        c["end_s"] = chapters[i + 1]["start_s"] if i + 1 < len(chapters) else seconds
    return chapters


def add_chapters(source, output, chapters):
    if source.resolve() == output.resolve():
        raise ValueError("Choose a separate output path")
    metadata = ";FFMETADATA1\n"
    for c in chapters:
        metadata += f"[CHAPTER]\nTIMEBASE=1/1000\nSTART={round(c['start_s'] * 1000)}\nEND={round(c['end_s'] * 1000)}\ntitle={c['title']}\n"
    with tempfile.TemporaryDirectory() as tmp:
        data = Path(tmp) / "sections.txt"
        data.write_text(metadata, encoding="utf-8")
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-nostdin",
                "-v",
                "error",
                "-i",
                str(source),
                "-f",
                "ffmetadata",
                "-i",
                str(data),
                "-map",
                "0:v:0",
                "-map_chapters",
                "1",
                "-c:v",
                "copy",
                "-movflags",
                "+faststart",
                str(output),
            ],
            check=True,
        )


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    for k in ("source", "events", "output", "index"):
        args.add_argument(k, type=Path)
    p = args.parse_args()
    segments, seconds = transitions(p.source)
    print(segments, flush=True)
    verify(segments, json.loads(p.events.read_text()))
    chapters = mark(segments, seconds)
    add_chapters(p.source, p.output, chapters)
    p.index.write_text(json.dumps(chapters, ensure_ascii=False, indent=2) + "\n")
