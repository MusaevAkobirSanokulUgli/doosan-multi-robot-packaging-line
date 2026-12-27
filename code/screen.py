"""Capture only this Isaac Sim process's native X11 application window."""

import os, re, subprocess
import numpy as np
from geometry import ROOT
from isaacsim.core.utils.viewports import set_camera_view


def kit_window():
    # Never fall back to capturing an entire display.
    tree = subprocess.check_output(["xwininfo", "-root", "-tree"], text=True)
    for line in tree.splitlines():
        if "Isaac Sim Python" not in line:
            continue
        match = re.search(r"0x[0-9A-Fa-f]+", line)
        if not match:
            continue
        window = match[0]
        pid = subprocess.check_output(
            ["xprop", "-id", window, "_NET_WM_PID"], text=True
        )
        if pid.strip().endswith("= " + str(os.getpid())):
            return window
    raise RuntimeError(
        "Own Isaac Sim Python X11 window unavailable. No capture started."
    )


class WindowCapture:
    def __init__(self, session):
        self.last = None
        self.update(session)
        session.o.render(10)
        win = kit_window()
        self.file = (
            ROOT
            / "videos"
            / ("IsaacSim_Vision.mp4" if session.panel else "IsaacSim_window.mp4")
        )
        self.p = subprocess.Popen(
            [
                "ffmpeg",
                "-nostdin",
                "-y",
                "-loglevel",
                "error",
                "-f",
                "x11grab",
                "-window_id",
                win,
                "-draw_mouse",
                "0",
                "-framerate",
                "12",
                "-i",
                os.environ["DISPLAY"],
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-threads",
                "4",
                "-crf",
                "19",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(self.file),
            ]
        )
        print("CAPTURE", win, os.getpid(), flush=True)

    def update(self, s):
        mode = s.zone
        if mode == "R2" and s.w.index % 5 in (2, 3):
            mode = "All"
        if mode == self.last:
            return
        self.last = mode
        eye, aim = {
            "R1": ([1.12, -3.29, 1.84], [-0.52, -0.91, 0.26]),
            "R2": ([2.60, -2.82, 2.08], [0.64, -0.21, 0.32]),
            "R3": ([0.28, -3.76, 1.98], [2.04, -1.16, 0.23]),
            "End": ([0.62, -3.23, 1.35], [1.97, -1.46, 0.04]),
            "C2": ([0.80, -4.18, 2.98], [0.80, -0.62, 0.09]),
        }.get(mode, ([3.48, -5.45, 3.23], [0.77, -0.76, 0.10]))
        set_camera_view(np.array(eye), np.array(aim))

    def close(self):
        import signal

        if self.p.poll() is not None:
            raise RuntimeError("Window capture ended prematurely")
        self.p.send_signal(signal.SIGINT)
        if self.p.wait(timeout=45) not in (0, 255) or self.file.stat().st_size < 10000:
            raise RuntimeError("Window encoding did not complete")
