"""Fixed master inspection. Inputs are rectified RGB and registered optical Z in metres."""

from pathlib import Path
import cv2
import numpy as np
from dataclasses import dataclass

ROOT = Path(__file__).resolve().parents[1]
MODEL = np.load(ROOT / "models/bottle_rgb.npz")
REF_MM = np.array(
    [780.0, 30.0]
)  # robot base XY of taught nominal bottle, not the wrist origin


def map_uv(H, uv):
    uv = np.asarray(uv, float).reshape(-1, 2)
    a = np.column_stack((uv, np.ones(len(uv)))) @ H.T
    return a[:, :2] / a[:, 2:]


def datums(rgb):
    r, g, b = rgb.astype(np.int16).transpose(2, 0, 1)
    mask = (r - g > 60) & (b - g > 35) & (r > 135)
    _, _, stats, centers = cv2.connectedComponentsWithStats(mask.astype("uint8"))
    pts = centers[(stats[:, 4] > 100) & (stats[:, 4] < 600)]
    if len(pts) != 4:
        raise ValueError("Four station marks required")
    rows = np.split(pts[pts[:, 1].argsort()], 2)
    return np.vstack([r[r[:, 0].argsort()] for r in rows])


@dataclass
class Calibration:
    H: np.ndarray
    inverse_depth: np.ndarray
    marks: np.ndarray
    hull: np.ndarray
    size: tuple
    audit: dict

    def check(self, rgb):
        if tuple(rgb.shape) != tuple(self.size):
            raise ValueError("Camera profile changed")
        delta = np.linalg.norm(datums(rgb) - self.marks, axis=1).max()
        if delta > 2:
            raise ValueError("Camera moved or marks disturbed")
        return float(delta)

    def save(self, path):
        np.savez(
            path,
            H=self.H,
            inverse_depth=self.inverse_depth,
            marks=self.marks,
            hull=self.hull,
            size=self.size,
        )

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as a:
            return cls(**dict(a), audit={})


def calibrate(rgb, d, center_mm=REF_MM):
    board = cv2.aruco.CharucoBoard(
        (9, 7), 0.025, 0.018, cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_100)
    )
    corners, ids, _, _ = cv2.aruco.CharucoDetector(board).detectBoard(
        cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    )
    if ids is None or len(ids) < 36:
        raise ValueError("Board incomplete")
    uv = corners[:, 0]
    ids = ids.ravel()
    xy = (board.getChessboardCorners()[ids, :2] * 1000 - [112.5, 87.5]) * [
        1,
        -1,
    ] + center_mm
    val = ids % 4 == 1
    H, good = cv2.findHomography(uv[~val], xy[~val], cv2.RANSAC, 1.0)
    if H is None or good.sum() < 28 or val.sum() < 8:
        raise ValueError("Weak coverage")
    errs = np.linalg.norm(map_uv(H, uv[val]) - xy[val], axis=1)
    hull = cv2.convexHull(xy[~val][good.ravel() > 0].astype("float32"))
    if cv2.contourArea(hull) < 19000 or not np.isfinite(errs).all() or errs.max() > 1.2:
        raise ValueError("Board validation failed")
    z = cv2.remap(d, uv[:, 0:1], uv[:, 1:2], cv2.INTER_LINEAR).ravel()
    ok = np.isfinite(z) & (z > 0.18) & (z < 1.2) & (~val)
    if ok.sum() < 25:
        raise ValueError("Invalid board depth")
    # Plane depth obeys 1/Z = a*u+b*v+c for a pinhole RGB-D pair.
    A = np.column_stack([uv, np.ones(len(z))])
    coef = np.linalg.lstsq(A[ok], 1 / z[ok], rcond=None)[0]
    if np.max(np.abs(1 / (A[ok] @ coef) - z[ok])) > 0.003:
        raise ValueError("Depth plane residual")
    return Calibration(
        H,
        coef,
        datums(rgb),
        hull,
        rgb.shape,
        dict(
            fit=int(good.sum()),
            held_out=int(val.sum()),
            max_mm=float(errs.max()),
            rms_mm=float(np.sqrt(np.mean(errs**2))),
        ),
    )


from scipy.optimize import least_squares


def unproject(K, uv, depth):
    return (
        np.column_stack((uv, np.ones(len(uv))))
        @ np.linalg.inv(K).T
        * np.asarray(depth).reshape(-1, 1)
        * 1000
    )


def register(rgb, d, K):
    """Fit a metric 3D transform from board correspondences, not the authored USD pose."""
    c = calibrate(rgb, d)
    board = cv2.aruco.CharucoBoard(
        (9, 7), 0.025, 0.018, cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_100)
    )
    corners, ids, _, _ = cv2.aruco.CharucoDetector(board).detectBoard(
        cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    )
    uv = corners[:, 0]
    ids = ids.ravel()
    xy = (board.getChessboardCorners()[ids, :2] * 1000 - [112.5, 87.5]) * [
        1,
        -1,
    ] + REF_MM
    known = np.column_stack((xy, np.full(len(xy), 229.0)))
    z = cv2.remap(d, uv[:, 0:1], uv[:, 1:2], cv2.INTER_LINEAR).ravel()
    src = unproject(K, uv, z)
    fit = (ids % 4 != 1) & np.isfinite(z) & (z > 0.3) & (z < 0.6)
    a, b = src[fit], known[fit]
    U, _, V = np.linalg.svd((a - a.mean(0)).T @ (b - b.mean(0)))
    R = V.T @ np.diag([1, 1, np.linalg.det(V.T @ U.T)]) @ U.T
    t = b.mean(0) - R @ a.mean(0)
    diff = np.linalg.norm((src @ R.T + t - known)[ids % 4 == 1], axis=1)
    if not np.isfinite(diff).all() or diff.max() > 1.5:
        raise ValueError("3D calibration check")
    c.audit.update(
        rms_3d_mm=float(np.sqrt(np.mean(diff**2))), max_3d_mm=float(diff.max())
    )
    c.K = K
    c.R = R
    c.t = t
    return c


def standing_hits(c, caps, body, d):
    """Find the top disc in metric coordinates, then verify its orange shoulder."""

    def points(mask):
        v, u = np.nonzero(mask & np.isfinite(d) & (d > 0))
        return unproject(c.K, np.column_stack([u, v]), d[v, u]) @ c.R.T + c.t

    count, ids, stats, _ = cv2.connectedComponentsWithStats(caps.astype("uint8"))
    candidates = []
    for label in range(1, count):
        x, y, w, h, n = stats[label]
        if (
            n < 1200
            or n > 8000
            or min(x, y, d.shape[1] - x - w, d.shape[0] - y - h) < 4
        ):
            continue
        cap = points(ids == label)
        top = cap[np.abs(cap[:, 2] - 229) < 2.5]
        if len(top) < 1500:
            continue
        lo, hi = np.percentile(top[:, :2], [0.5, 99.5], axis=0)
        if np.any(np.abs(hi - lo - 36) > 3):
            continue
        center = (lo + hi) / 2
        if not (675 < center[0] < 950 and -90 < center[1] < 150):
            continue
        radius = np.linalg.norm(top[:, :2] - center, axis=1)
        if np.percentile(radius, 98) > 20 or np.std(top[:, 2]) > 0.8:
            continue
        # Reject isolated blue items and tilted bodies. For this SKU the
        # shoulder is a 55 mm disc at base Z = 199.5 mm.
        orange = points(body)
        r = np.linalg.norm(orange[:, :2] - center, axis=1)
        ring = orange[(np.abs(orange[:, 2] - 199.5) < 2.5) & (r > 19) & (r < 28.8)]
        if (
            len(ring) < 360
            or np.linalg.norm(np.mean(ring[:, :2], axis=0) - center) > 11
        ):
            continue
        # Yaw about the axis of a featureless standing bottle is unobservable.
        p = np.array([[*(center + [dx, 0]), 229] for dx in (-18.5, 0, 18.5)])
        uv = (p - c.t) @ c.R @ c.K.T
        candidates.append(
            dict(
                pose="upright",
                xy_mm=center.tolist(),
                yaw_deg=None,
                z_mm=94.0,
                cap_z_mm=float(np.median(top[:, 2])),
                residual_mm=float(np.median(np.abs(top[:, 2] - 229))),
                cap_px=len(top),
                uv=(uv[:, :2] / uv[:, 2:]).tolist(),
            )
        )
    return candidates


def segment(rgb):
    """Exact pixel masks shared by control and the optional Kit visualizer."""
    r, g, b = rgb.transpose(2, 0, 1).astype(np.int16)
    roi = (r > g + 35) & (r > b + 35) & (r > 105)
    w, bias, v, k = [MODEL[key] for key in ("w", "b", "v", "c")]
    X = rgb[roi].astype(np.float32) / 127.5 - 1
    mask = np.zeros(rgb.shape[:2], np.uint8)
    mask[roi] = (np.tanh(X @ w + bias) @ v + k).ravel() > np.log(3)
    caps = (b - r > 40) & (b - g > 13) & (r < 160)
    return mask, caps


def detect(c, rgb, d):
    """Classify a standing or fallen bottle from aligned RGB and optical depth."""
    c.check(rgb)
    if d.shape != rgb.shape[:2]:
        raise ValueError("Depth shape")
    mask, caps = segment(rgb)
    N, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    hits = standing_hits(c, caps, mask.astype(bool), d)
    for i in range(1, N):
        x, y, W, H, count = map(int, stats[i])
        if count < 7000 or min(x, y, d.shape[1] - x - W, d.shape[0] - y - H) < 3:
            continue
        region = (slice(max(0, y - 44), y + H + 44), slice(max(0, x - 44), x + W + 44))

        def cloud(sel):
            j, u = np.nonzero(sel[region])
            j += region[0].start
            u += region[1].start
            q = unproject(c.K, np.column_stack([u, j]), d[j, u]) @ c.R.T + c.t
            return q[
                (q[:, 2] > 10) & (q[:, 2] < 70) & (q[:, 1] > -125) & (q[:, 1] < 185)
            ]

        pts = cloud(labels == i)
        cap = cloud(caps)
        if len(pts) < 8000 or len(cap) < 110:
            continue
        q = pts[:, :2]
        avg = q.mean(0)
        _, eig = np.linalg.eigh(np.cov(q.T))
        axis = eig[:, -1]
        if (np.median(cap[:, :2], axis=0) - avg) @ axis < 0:
            axis = -axis
        coord = (q - avg) @ axis
        mask2 = (abs(coord) < 67) & (pts[:, 2] > 28)
        fit = pts[mask2][::5]
        if len(fit) < 600:
            continue
        a = np.arctan2(axis[1], axis[0])

        # Known radius of the same SKU. A robust surface fit removes perspective bias.
        def loss(pars):
            ang, shift, z = pars
            off = (fit[:, :2] - avg) @ [-np.sin(ang), np.cos(ang)] - shift
            return np.hypot(off, fit[:, 2] - z) - 33.0

        sol = least_squares(loss, [a, 0, 32], loss="soft_l1", f_scale=0.45, max_nfev=16)
        a, shift, z = sol.x
        residual = float(np.median(abs(sol.fun)))
        axis = np.array([np.cos(a), np.sin(a)])
        normal = np.array([-axis[1], axis[0]])
        if residual > 1.2 or abs(z - 32) > 3:
            continue
        mid = avg + shift * normal
        seg = (q - mid) @ axis
        top = seg[(np.abs((q - mid) @ normal) < 22) & (pts[:, 2] > 40)]
        if len(top) < 2000:
            continue
        foot = np.percentile(top, 0.45)
        cen = mid + (foot + 95) * axis
        cap_along = (cap[:, :2] - cen) @ axis
        valid = (abs(cap_along - 128) < 11) & (abs((cap[:, :2] - cen) @ normal) < 20)
        if valid.sum() < 100 or not (
            193 < np.ptp(np.percentile(top, [0.45, 99.5])) < 228
        ):
            continue
        if not (675 < cen[0] < 950 and -104 < cen[1] < 164):
            continue
        p = np.array([[*(cen + axis * l), z] for l in [-95, 0, 128]])
        uv = (p - c.t) @ c.R @ c.K.T
        hits.append(
            dict(
                pose="fallen",
                xy_mm=cen.tolist(),
                yaw_deg=float(np.rad2deg(a) % 360),
                z_mm=float(z),
                residual_mm=residual,
                cap_px=int(valid.sum()),
                uv=(uv[:, :2] / uv[:, 2:]).round(1).tolist(),
            )
        )
    if len(hits) > 1:
        raise ValueError("Ambiguous detection")
    return hits[0] if hits else None
