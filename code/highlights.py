"""Make a short, chronological edit of the recorded run. The continuous source stays intact."""

from pathlib import Path
import json, subprocess, argparse, cv2
from geometry import ROOT


def create(seed=42):
    data = ROOT / "results" / f"seed_{seed}"
    log = json.loads((data / "events.json").read_text())
    metrics = json.loads((data / "metrics.json").read_text())
    source = ROOT / "videos" / f"Packaging_seed{seed}.mp4"
    dest = source.with_name("Factory_highlights.mp4")

    def when(lot, name, slot=None):
        return next(
            x["t"]
            for x in log
            if x["lot"] == lot
            and x["event"] == name
            and (slot is None or x["slot"] == slot)
        )

    zero = when(1, "CALIBRATED")
    count = metrics["boxes"]
    index = cv2.VideoCapture(str(source))
    fps = index.get(cv2.CAP_PROP_FPS)
    n = int(index.get(cv2.CAP_PROP_FRAME_COUNT))
    index.release()
    if fps != 18 or abs(n / 6 - (metrics["sim_s"] - zero)) > 0.2:
        raise ValueError("Unexpected source timing")
    # Each segment begins and ends on a captured frame. No interpolated moves.
    pieces = [
        ("Bo‘sh quti va birinchi ikki butilka", zero, when(1, "PLACED", 2) + 0.12),
        (
            "Birinchi qutini to‘ldirish va yuklash",
            when(1, "CONTACT", 10) - 1.0,
            when(1, "DOCKED") + 0.65,
        ),
    ]
    if count == 2:
        pieces.extend(
            [
                ("Keyingi bo‘sh quti", when(2, "CLAIM_EMPTY"), when(2, "BOX_STOPPED")),
                (
                    "Ikkinchi quti va AMR palleti",
                    when(2, "LIFT", 20) - 1,
                    metrics["sim_s"],
                ),
            ]
        )
    sections = []
    filters = []
    cursor = 0
    for i, (title, begin, end) in enumerate(pieces):
        a = max(0, round((begin - zero) * 6))
        b = min(n, round((end - zero) * 6))
        if b <= a:
            raise ValueError("Empty segment")
        sections.append(
            dict(
                title=title,
                sim_start_s=round(begin, 4),
                sim_end_s=round(end, 4),
                source_in_s=round(a / fps, 3),
                source_out_s=round(b / fps, 3),
                highlight_in_s=round(cursor / fps, 3),
            )
        )
        cursor += b - a
        filters.append(
            f"[0:v]trim=start_frame={a}:end_frame={b},setpts=PTS-STARTPTS[v{i}]"
        )
    chain = (
        "".join(f"[v{i}]" for i in range(len(pieces)))
        + f"concat=n={len(pieces)}:v=1:a=0[cut]"
    )
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(source),
            "-filter_complex",
            ";".join(filters + [chain]),
            "-map",
            "[cut]",
            "-an",
            "-r",
            str(int(fps)),
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "18",
            "-threads",
            "5",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(dest),
        ],
        check=True,
    )
    (data / "chapters.json").write_text(
        json.dumps(sections, ensure_ascii=False, indent=2) + "\n"
    )
    print(dest.name, round(cursor / fps, 2), "seconds")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    create(parser.parse_args().seed)
