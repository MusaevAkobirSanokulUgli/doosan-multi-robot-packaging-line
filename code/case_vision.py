"""Metric four-pad registration from fixed RGB-D cameras. No USD state inputs."""

import cv2, numpy as np
from geometry import STACK, OUTPUT, LANE, BAYS, HEIGHT, DECK_Z, BELT_Z
from plc import require


def locate(rgb, d, K, site):
    """Return bottom centre, measured in world metres. Cameras look down, +u = +X."""
    require(rgb.shape == (720, 720, 3) and d.shape == (720, 720), "Camera profile")
    r, g, b = rgb.astype(np.int16).transpose(2, 0, 1)
    deck = site.startswith("bay")
    cx = STACK[0] if site == "stack" else OUTPUT
    expected = (
        STACK
        if site == "stack"
        else BAYS[int(site[-1])]
        if deck
        else np.array([OUTPUT, LANE])
    )
    color = (
        ((g - r > 65) & (b - r > 65) & (g > 165) & (b > 185))
        if deck
        else ((r - b > 85) & (g - b > 65) & (r > 180) & (g > 145))
    )
    color &= np.isfinite(d) & (d > 1.12) & (d < 1.76)
    V, U = np.nonzero(color)
    distance = d[V, U]
    pts = np.column_stack(
        [
            cx + (U + 0.5 - K[0, 2]) * distance / K[0, 0],
            -1.07 - (V + 0.5 - K[1, 2]) * distance / K[1, 1],
            1.522 - distance,
        ]
    )
    near = np.all(abs(pts[:, :2] - expected) < [0.285, 0.209], axis=1)
    pts, U, V = pts[near], U[near], V[near]
    require(len(pts) > 120, f"{site} no pad pattern ({len(pts)})")
    corners = []
    pixels = []
    for dx in [-1, 1]:
        for dy in [-1, 1]:
            sel = (dx * (pts[:, 0] - expected[0]) > 0.12) & (
                dy * (pts[:, 1] - expected[1]) > 0.10
            )
            require(sel.sum() > 27, f"{site} occluded quadrant {dx} {dy} {sel.sum()}")
            z = np.median(pts[sel, 2])
            sel &= np.abs(pts[:, 2] - z) < 0.002
            require(25 < sel.sum() < 370, f"{site} pad area {sel.sum()}")
            corners.append(np.median(pts[sel], axis=0))
            pixels.append([int(np.median(U[sel])), int(np.median(V[sel]))])
    p = np.array(corners)
    center = p.mean(0)
    nominal = np.array([(x, y) for x in (-0.205, 0.205) for y in (-0.171, 0.171)])
    delta = float(np.linalg.norm(p[:, :2] - center[:2] - nominal, axis=1).max())
    require(
        delta < 0.006 and np.ptp(p[:, 2]) < 0.003, f"{site} pattern skew {delta} {p}"
    )
    center[2] -= 0.0006 if deck else HEIGHT + 0.0008
    if deck:
        require(abs(center[2] - DECK_Z) < 0.004, "Deck height")
    elif site == "out":
        require(abs(center[2] - BELT_Z) < 0.004, "Exit height")
    else:
        require(-0.164 < center[2] < 0.124, "Stack height")
    return dict(
        site=site,
        xyz_m=center.tolist(),
        pixels=pixels,
        max_residual_mm=delta * 1000,
        depth_m=float(np.median(distance[near])),
    )
