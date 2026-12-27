"""Synchronous render capture, encoded at 3x simulation time. No synthetic robot poses."""

from geometry import ROOT, SLOTS
from PIL import Image, ImageDraw, ImageFont
from functools import lru_cache
import numpy as np
import subprocess, cv2


@lru_cache(None)
def font(n, b=False):
    return ImageFont.truetype(
        "/usr/share/fonts/truetype/dejavu/DejaVuSans" + ("-Bold" if b else "") + ".ttf",
        n,
    )


BG = "#091621"
PANEL = "#102537"
INK = "#F1F6FC"
MINT = "#5DE0C0"
MUTED = "#A4BBCD"
GOLD = "#FFC975"


class Monitor:
    def __init__(self, s):
        self.s = s
        self.frame = 0
        self.last = None
        self.keys = set()
        self.filename = (
            ROOT / "videos" / f"Packaging_seed{s.out.name.split('_')[-1]}.mp4"
        )
        self.proc = subprocess.Popen(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                "1440x864",
                "-r",
                "18",
                "-i",
                "-",
                "-an",
                "-c:v",
                "libx264",
                "-threads",
                "5",
                "-crf",
                "17",
                "-preset",
                "veryfast",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(self.filename),
            ],
            stdin=subprocess.PIPE,
        )
        s.o.point(s.o.detail, [0.78, -0.582, 0.940], [0.78, -0.570, 0.10])

    def __call__(self, w):
        self.frame += 1
        if self.frame % 40:
            return
        s = self.s
        o = s.o
        a = s.zone
        i = w.index % 10
        ph = s.phase
        n = s.ctrl.count
        hit = s.hit if a == "R2" else None
        mode = a
        if a == "R2":
            if ph in ["Grip", "Proof lift"]:
                mode = "grip"
            elif ph in ["Release", "Verified"]:
                mode = "box"
            elif ph == "Infeed":
                mode = "feed"
        if a == "R3" and ph in ["Lower", "Retract", "Pallet check"]:
            mode = "pallet"
        if mode != self.last:
            cameras = {
                "R1": ([0.75, -2.72, 1.34], [-0.55, -0.99, 0.21]),
                "R2": ([1.92, -1.93, 1.39], [0.61, -0.24, 0.27]),
                "R3": ([0.61, -2.96, 1.58], [2.08, -1.11, 0.26]),
                "C2": ([0.795, -3.68, 2.21], [0.785, -0.58, 0.1]),
                "pallet": ([1.07, -2.74, 0.92], [1.98, -1.53, 0.05]),
                "End": ([1.16, -2.70, 0.84], [1.97, -1.55, 0.015]),
                "box": ([1.22, -1.19, 0.762], [0.79, -0.57, 0.105]),
                "feed": ([0.245, -0.55, 0.50], [1.30, 0.048, 0.069]),
            }
            if mode == "grip":
                x, y = np.array(hit["xy_mm"]) / 1000
                cameras["grip"] = ([x + 0.27, y - 0.34, 0.267], [x, y, 0.091])
            o.point(
                o.view, *cameras.get(mode, ([3.1, -5.48, 3.19], [0.77, -0.76, 0.10]))
            )
            self.last = mode
            o.render(5)
        o.render(1)
        img = Image.new("RGB", (1440, 864), BG)
        dr = ImageDraw.Draw(img)

        def label(x, y, t, size=18, col=INK, bold=False, right=False):
            dr.text(
                (x, y),
                str(t),
                font=font(size, bold),
                fill=col,
                anchor="rt" if right else "lt",
            )

        label(
            22,
            14,
            "23     /     DOOSAN M1013             •             THREE-ROBOT PACKAGING LINE",
            15,
            MINT,
            True,
        )
        title = {
            "R1": "01    Empty box supply",
            "R2": "02    Mixed bottle packing",
            "R3": "03    AMR pallet loading",
            "C2": "Box conveyor",
            "End": "Pallet ready",
        }.get(a, "Line calibration")
        label(20, 41, title, 31, INK, True)
        label(975, 44, f"{w.step / 240:06.1f} s    /    3×", 20, MUTED, False, True)
        label(1000, 16, f"BOX   {s.lot + 1:02}    /    BOTTLES", 16, MUTED, True)
        label(1419, 12, f"{n:02} / 10", 28, MINT, True, True)
        for j in range(10):
            x = 1000 + 42 * j
            dr.rounded_rectangle(
                (x, 53, x + 37, 66),
                3,
                MINT if j < n else GOLD if j == i and a == "R2" else PANEL,
            )
        img.paste(Image.fromarray(o.main()), (20, 89))
        dr.rectangle((1000, 89, 1419, 808), fill=PANEL)
        caption = "FILL STATION"
        square = False
        if a in ["R1", "R3"] and s.casescan is not None:
            raw = s.casescan
            square = True
            caption = "RGB-D   /   " + s.site.upper() + "   /   LAST SCAN"
        elif a == "R2" and ph in ["Approach", "Grip", "Proof lift", "Lift"]:
            raw = s.frozen.copy()
            u, v, b = np.rint(hit["uv"]).astype(int)
            if hit["pose"] == "upright":
                cv2.circle(
                    raw, tuple(v), int(np.linalg.norm(u - b) / 2), (255, 203, 70), 4
                )
            else:
                cv2.arrowedLine(
                    raw,
                    tuple(u),
                    tuple(b),
                    (255, 203, 70),
                    4,
                    cv2.LINE_AA,
                    tipLength=0.10,
                )
            cv2.circle(raw, s.grasp_uv, 14, (34, 251, 191), 4)
            caption = "WRIST   /   LAST MEASUREMENT"
        elif a in ["Start", "R2"] and ph in [
            "Calibration",
            "Infeed",
            "Braking",
            "Measure",
        ]:
            raw = o.cam.get_rgba()[:, :, :3]
            caption = "WRIST   /   RGB-D"
        elif a == "End":
            raw = o.eyes[1].get_rgba()[:, :, :3]
            square = True
            caption = "AMR   /   OVERHEAD"
        else:
            raw = o.detail.get_rgba()[:, :, :3]
        img.paste(
            Image.fromarray(np.ascontiguousarray(raw)).resize(
                (315 if square else 420, 315), Image.Resampling.LANCZOS
            ),
            (1052 if square else 1000, 89),
        )
        dr.rectangle((1000, 404, 1419, 440), fill="#19374B")
        label(1017, 415, caption, 15, MINT, True)
        label(1018, 461, ph, 25, INK, True)
        if a == "R2":
            rows = [
                ("Bottle input", hit["pose"].title() if hit else "Scanning"),
                (
                    "Grasp",
                    ("Side  /  132 mm" if hit["pose"] == "upright" else "Top  /  32 mm")
                    if hit
                    else "—",
                ),
                ("Jaw contact", ["Open", "Left", "Right", "Both"][w.touch]),
            ]
        else:
            rows = [
                ("Control", s.ctrl.owner or "Standby"),
                ("Lifting head", "Engaged" if w.line_system.active else "Released"),
                (
                    "Vision",
                    s.site.upper()
                    if s.casescan is not None and a in ["R1", "R3"]
                    else "—",
                ),
            ]
        rows += [
            ("Bottle belt", f"{abs(float(w.motor.Get()[0])) * 8470:.0f} mm/s"),
            ("Box belt", f"{w.line_system.speed * 1000:.0f} mm/s"),
            ("AMR bays", f"{len(s.ctrl.occupied)} / 2"),
            ("PLC state", s.ctrl.state),
        ]
        for k, (key, value) in enumerate(rows):
            y = 518 + k * 40
            dr.line((1018, y - 11, 1399, y - 11), fill="#294154")
            label(1018, y, key, 17, MUTED)
            label(1398, y, value, 18, MINT if k in [2, 5, 6] else INK, True, True)
        label(
            22,
            828,
            "ISAAC SIM 4.5     /     PHYSX 240 Hz     /     RTX A6000",
            15,
            MUTED,
            True,
        )
        label(
            1418,
            827,
            f"{len(s.results):02} BOTTLES      /      {len(s.ctrl.occupied)} BOXES ON PALLET",
            16,
            MINT,
            True,
            True,
        )
        key = (s.lot, a, ph, i if a == "R2" else getattr(s, "site", ""))
        if key not in self.keys and (
            (a == "R2" and i in (0, 1, 9) and ph in ("Infeed", "Grip", "Release"))
            or (
                a != "R2"
                and ph
                in (
                    "Vision",
                    "Transfer",
                    "Pallet check",
                    "AMR loaded",
                    "Full case",
                    "Calibration",
                    "Empty case",
                )
            )
        ):
            img.save(
                ROOT
                / "documentation/images"
                / ("_".join(map(str, key)).replace(" ", "_") + ".jpg"),
                quality=94,
            )
            self.keys.add(key)
        self.proc.stdin.write(img.tobytes())

    def close(self):
        self.proc.stdin.close()
        if self.proc.wait():
            raise RuntimeError("Video encoding failed")
