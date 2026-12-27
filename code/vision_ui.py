"""Live vision diagnostics, drawn in Kit BEFORE native window capture.

Nothing here writes a motor command or synthesizes a detection. The large
image is the frame consumed by the controller, kept while the wrist moves.
"""

from PIL import Image, ImageDraw
import numpy as np
import cv2, json
from monitor import font
from vision import segment, REF_MM

BG = "#091822"
CARD = "#122937"
WHITE = "#f2f7fa"
LIGHT = "#acc1d0"
MINT = "#62f2cb"
GOLD = "#ffc86b"
BLUE = "#6ac7ff"
TEAL = (52, 255, 194)
YEL = (255, 203, 60)


def text(d, x, y, value, size=18, c=WHITE, b=False, right=False):
    d.text(
        (x, y), str(value), fill=c, font=font(size, b), anchor="rt" if right else "lt"
    )


def cross(rgb, p, r=13):
    p = tuple(np.rint(p).astype(int))
    for col, w in [((3, 20, 30), 6), (YEL, 3)]:
        cv2.drawMarker(rgb, p, col, cv2.MARKER_CROSS, 2 * r, w, cv2.LINE_AA)
        cv2.circle(rgb, p, r + 3, col, w, cv2.LINE_AA)


def contour(rgb, mask, c):
    items, _ = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    for item in items:
        if cv2.contourArea(item) > 180:
            cv2.drawContours(rgb, [item], 0, c, 4, cv2.LINE_AA)


def wrist(rgb, hit):
    body, _ = segment(rgb)
    annotated = rgb.copy()
    contour(annotated, body, TEAL)
    if hit:
        a, mid, b = np.rint(hit["uv"]).astype(int)
        if hit["pose"] == "fallen":
            cv2.arrowedLine(
                annotated, tuple(a), tuple(b), YEL, 4, cv2.LINE_AA, tipLength=0.095
            )
        else:
            cv2.circle(
                annotated,
                tuple(mid),
                int(np.linalg.norm(a - b) / 2),
                YEL,
                4,
                cv2.LINE_AA,
            )
        cross(annotated, mid)
    return annotated


def datum(rgb, hit):
    out = rgb.copy()
    pts = np.array(hit["pixels"], np.int32)
    cv2.polylines(out, [pts[[0, 1, 3, 2]]], True, TEAL, 2, cv2.LINE_AA)
    for point in pts:
        cv2.circle(out, tuple(point), 9, (5, 34, 42), 4, cv2.LINE_AA)
        cv2.circle(out, tuple(point), 9, TEAL, 2, cv2.LINE_AA)
    x, y = np.rint(pts.mean(0)).astype(int)
    cross(out, (x, y), 10)
    y = int(np.clip(y, 126, 594))
    return out[y - 126 : y + 126, x - 168 : x + 168]


def board(rgb):
    a = rgb.copy()
    b = cv2.aruco.CharucoBoard(
        (9, 7), 0.025, 0.018, cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_100)
    )
    points, ids, *_ = cv2.aruco.CharucoDetector(b).detectBoard(
        cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    )
    if ids is not None:
        for p, i in zip(points[:, 0], ids.ravel()):
            cv2.circle(
                a,
                tuple(np.rint(p).astype(int)),
                5,
                YEL if i % 4 == 1 else TEAL,
                -1,
                cv2.LINE_AA,
            )
    return a


def resize(src, w, h):
    return Image.fromarray(
        cv2.resize(
            src,
            (w, h),
            interpolation=cv2.INTER_AREA if w < src.shape[1] else cv2.INTER_LINEAR,
        )
    )


def depth_rgb(depth, lo, hi):
    # Z in metres along the optical axis. Clipped range, invalid pixels black.
    v = np.isfinite(depth) & (depth > 0)
    unit = np.where(v, np.clip((hi - depth) / (hi - lo), 0.0, 1.0), 0.0)
    im = cv2.applyColorMap((unit * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    im[~v] = 0
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


class VisionUI:
    def __init__(self, s, rgb, d):
        from kit_panels import panels

        self.side, self.strip = panels()
        self.samples = []
        self.ticks = 0
        self.prev = None
        a = s.cal.audit
        self.set_frame(
            s,
            "ChArUco board",
            board(rgb),
            [
                ("Corners used", str(a["fit"])),
                ("Check points", str(a["held_out"])),
                ("3D RMS", f"{a['rms_3d_mm']:.3f} mm"),
                ("Max error", f"{a['max_3d_mm']:.3f} mm"),
            ],
            "Fit points",
            "Check points",
            "board",
            a,
        )
        self.update(s)

    def set_frame(self, s, title, img, rows, key1, key2, kind, details):
        self.img = resize(img, 432, 324)
        self.title, self.rows, self.keys = title, rows, (key1, key2)
        self.acq = s.w.step / 240
        self.kind = kind
        self.prev = None
        self.samples.append(
            dict(
                sim_s=self.acq,
                lot=s.lot + 1,
                bottle=s.w.index + 1 if s.zone == "R2" else None,
                kind=kind,
                result=details,
            )
        )

    def sample(self, s, rgb, d, hit, k):
        title = "Scanning belt"
        rows = [
            ("Bottle position", "Searching"),
            ("Stop request", "Waiting"),
            ("Stable frames", "0 / 5"),
            ("Pick command", "Blocked"),
        ]
        if hit:
            up = hit["pose"] == "upright"
            x, y = hit["xy_mm"]
            title = "Upright bottle" if up else "Fallen bottle"
            rows = [
                ("Centre XY", f"{x:.1f}   {y:.1f} mm"),
                (
                    "Offset vs datum",
                    f"{x - REF_MM[0]:+.1f}   {y - REF_MM[1]:+.1f} mm",
                ),
                (
                    "Cap height" if up else "Yaw to cap",
                    f"{hit['cap_z_mm']:.1f} mm" if up else f"{hit['yaw_deg']:.1f}°",
                ),
                ("Stable frames", f"{k} / 5"),
            ]
        self.set_frame(
            s,
            title,
            wrist(rgb, hit),
            rows,
            "Body mask",
            "Centre / axis",
            "wrist",
            dict(hit=hit, stable=k),
        )

    def command(self, s, grasp_xyz):
        """Use the projected pick command generated from the five-frame median."""
        rendered = wrist(s.frozen, s.hit)
        pt = tuple(map(int, s.grasp_uv))
        for col, w in [((22, 12, 30), 9), ((255, 92, 197), 5)]:
            cv2.drawMarker(rendered, pt, col, cv2.MARKER_DIAMOND, 43, w, cv2.LINE_AA)
        self.img = resize(rendered, 432, 324)
        self.keys = ("Body mask", "Centre / axis", "Grip TCP")
        self.samples[-1]["tcp_mm"] = grasp_xyz.tolist()
        self.samples[-1]["tcp_uv"] = list(pt)
        self.prev = None

    def target(self, s, site, rgb, d, hit):
        x, y, z = np.array(hit["xyz_m"]) * 1000
        title = {
            "stack": "Empty case",
            "out": "Loaded case",
            "bay0": "Far pallet bay",
            "bay1": "Near pallet bay",
        }[site]
        self.set_frame(
            s,
            title,
            datum(rgb, hit),
            [
                ("Centre XY", f"{x:.1f}   {y:.1f} mm"),
                ("Base Z", f"{z:.1f} mm"),
                ("Depth", f"{hit['depth_m']:.3f} m"),
                ("Pattern error", f"{hit['max_residual_mm']:.2f} mm"),
            ],
            "Four markers",
            "Target",
            "pads",
            hit,
        )

    def draw_side(self, s):
        a = Image.new("RGB", (472, 896), BG)
        d = ImageDraw.Draw(a)
        text(d, 20, 20, "23    /    MACHINE VISION", 16, MINT, True)
        text(d, 452, 20, "ISAAC SIM  4.5", 15, LIGHT, True, True)
        text(d, 20, 57, self.title, 30, WHITE, True)
        text(d, 20, 103, "DECISION FRAME", 15, LIGHT, True)
        text(d, 452, 102, f"SIM  {self.acq:06.2f} s", 16, GOLD, True, True)
        a.paste(self.img, (20, 131))
        for x, c, label in zip([22, 165, 326], [MINT, GOLD, "#ff5cc5"], self.keys):
            d.ellipse((x, 476, x + 10, 486), fill=c)
            text(d, x + 19, 472, label, 16, LIGHT)
        for i, (key, val) in enumerate(self.rows):
            y = 510 + i * 47
            d.line((20, y - 3, 452, y - 3), fill="#264252")
            text(d, 20, y + 11, key, 17, LIGHT)
            text(d, 451, y + 10, val, 18, WHITE, True, True)
        d.rounded_rectangle((17, 705, 455, 878), radius=9, fill=CARD)
        text(d, 34, 722, "ROBOT ACTION", 15, MINT, True)
        text(d, 436, 722, s.ctrl.state, 15, GOLD, True, True)
        text(d, 34, 755, s.phase, 25, WHITE, True)
        action = {
            "R1": "R1   /   Supply",
            "R2": "R2   /   Pack",
            "C2": "C2   /   Index",
            "R3": "R3   /   Load",
            "Start": "R2   /   Setup",
            "End": "Cell   /   Complete",
        }[s.zone]
        text(d, 34, 799, action, 18, LIGHT)
        status = "Inspection"
        if s.zone == "R2":
            status = "Watch belt"
            if s.belt and s.belt.request is not None:
                status = "Stop requested" if not s.belt.settled else "Belt stopped"
            if s.phase not in ("Infeed", "Braking", "Measure") and s.hit:
                status = (
                    "Side grip  ·  132 mm"
                    if s.hit["pose"] == "upright"
                    else "Top grip  ·  32 mm"
                )
        elif s.zone == "C2":
            status = f"{s.w.line_system.speed * 1000:.0f} mm/s"
        elif s.zone == "End":
            status = "Pallet loaded"
        elif s.zone in ("R1", "R3"):
            status = "Head engaged" if s.w.line_system.active else "Head free"
        text(d, 34, 836, status, 19, MINT, True)
        self.side.set(a)

    def update(self, s):
        j = 0 if s.zone == "R1" else 1 if s.zone in ("R3", "End") else None
        cam = s.o.cam if j is None else s.o.eyes[j]
        ann = s.o.depth if j is None else s.o.zmaps[j]
        rgb = cam.get_rgba()[:, :, :3]
        dep = ann.get_data()
        self.ticks += 1
        key = (
            s.zone,
            s.phase,
            s.ctrl.state,
            s.w.line_system.active is not None,
            s.w.line_system.speed,
        )
        if key != self.prev:
            self.draw_side(s)
            self.prev = key
        strip = Image.new("RGB", (1077, 287), BG)
        d = ImageDraw.Draw(strip)
        source = "R2 WRIST" if j is None else ["R1 OVERHEAD", "R3 OVERHEAD"][j]
        lo, hi = (0.03, 0.80) if j is None else (0.90, 1.85)
        text(d, 18, 15, "●  LIVE    /    " + source, 16, MINT, True)
        text(d, 354, 15, "OPTICAL DEPTH", 16, BLUE, True)
        text(d, 675, 16, f"{lo:.2f} – {hi:.2f} m", 15, LIGHT, False, True)
        if j is not None:
            rgb = rgb[90:630]
            dep = dep[90:630]
        strip.paste(resize(rgb, 320, 240), (18, 40))
        strip.paste(resize(depth_rgb(dep, lo, hi), 320, 240), (354, 40))
        text(d, 699, 16, "PACKING LINE", 16, LIGHT, True)
        text(d, 1054, 15, f"{s.w.step / 240:06.1f} s", 17, MINT, True, True)
        n = s.ctrl.count
        text(d, 699, 53, f"Case  {s.lot + 1:02}", 24, WHITE, True)
        text(d, 1054, 54, f"{n:02} / 10", 23, MINT, True, True)
        for k in range(10):
            x = 700 + (4 - k // 2) * 71
            y = 94 + (1 - k % 2) * 40
            picked = k < n
            now = k == n and s.zone == "R2"
            color = MINT if picked else GOLD if now else "#294053"
            d.rounded_rectangle((x, y, x + 62, y + 32), radius=5, fill=color)
            d.text(
                (x + 31, y + 16),
                str(k + 1).zfill(2),
                font=font(16, True),
                anchor="mm",
                fill=BG if picked or now else LIGHT,
            )
        for k, (l, v) in enumerate(
            [
                ("Bottles placed", str(len(s.results))),
                ("Cases on AMR", f"{len(s.ctrl.occupied)} / 2"),
                ("Jaw contact", ["Open", "Left", "Right", "Both"][s.w.touch]),
            ]
        ):
            y = 185 + 32 * k
            text(d, 699, y, l, 17, LIGHT)
            text(
                d,
                1054,
                y,
                v,
                18,
                MINT if k == 2 and s.w.touch == 3 else WHITE,
                True,
                True,
            )
        self.strip.set(strip)

    def close(self):
        from geometry import ROOT

        (ROOT / "results/vision_panel.json").write_text(
            json.dumps(dict(refreshes=self.ticks, samples=self.samples), indent=2)
        )
        self.side.close()
        self.strip.close()
