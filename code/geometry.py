"""Frame convention: T_A_B maps column points from B into A, metres and radians."""

import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as Rot
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[1]


def T(p=(0, 0, 0), R=None):
    t = np.eye(4)
    t[:3, 3] = p
    if R is not None:
        t[:3, :3] = R
    return t


def rot(axis, angle):
    return Rot.from_euler(axis, angle).as_matrix()


def xyz(t):
    return t[:3, 3]


def err(a, b):
    return np.r_[xyz(a) - xyz(b), Rot.from_matrix(a[:3, :3] @ b[:3, :3].T).as_rotvec()]


def inv(t):
    return T(-t[:3, :3].T @ xyz(t), t[:3, :3].T)


def project(t, pts):
    return pts @ t[:3, :3].T + xyz(t)


joints = {}
import xml.etree.ElementTree as ET

XML = ET.parse(ROOT / "isaac_sim/m1013/m1013.xml").find("worldbody")


def vec(e, k, default="0 0 0"):
    return np.fromstring(e.get(k, default), sep=" ")


def matrix(e):
    return Rot.from_quat(np.roll(vec(e, "quat", "1 0 0 0"), -1)).as_matrix()


ARM = []
for i, link in enumerate(XML.iter("body")):
    jj = link.find("joint")
    name = jj.get("name")
    ARM.append(name)
    assert np.array_equal(vec(jj, "axis"), [0, 0, 1])
    joints[name] = [
        i,
        i + 1,
        vec(link, "pos"),
        Rot.from_matrix(matrix(link)).as_quat(),
        [0] * 3,
        [0, 0, 0, 1],
        np.degrees(vec(jj, "range")),
    ]
HAND = ["Jaw_L", "Jaw_R"]
limits = np.radians([joints[n][-1] for n in ARM]).T
frames = {
    n: (T(a, Rot.from_quat(b).as_matrix()), inv(T(c, Rot.from_quat(d).as_matrix())))
    for n, (_, __, a, b, c, d, ___) in joints.items()
}


def joint(n, q):
    a, b = frames[n]
    return a @ T(R=rot("z" if n in ARM else "x", q)) @ b


def fk(q):
    t = np.eye(4)
    for n, v in zip(ARM, q):
        t = t @ joint(n, v)
    return t


def ik(target, initial):
    r = least_squares(
        lambda q: err(fk(q), target),
        initial,
        bounds=limits[:, :6],
        gtol=1e-10,
        max_nfev=100,
    )
    if np.linalg.norm(r.fun) > 0.0001:
        raise ValueError(f"unreachable {xyz(target)}, {r.fun}")
    return r.x


MASTER = T([0.63, 0.03, 0.72], np.diag([1.0, -1.0, -1.0]) @ rot("z", -np.pi / 2))
BOARD = np.array([0.78, 0.03, 0.229])


MOUNT = json.loads((ROOT / "isaac_sim/wrist.json").read_text())


def mount(case):
    dx, dy, pitch = MOUNT["cases_delta_mm_deg"][case]
    return T(
        (np.array(MOUNT["xyz_mm"]) + [dx, dy, 0]) * 0.001,
        rot("x", -np.deg2rad(MOUNT["tilt_toward_dorsum_deg"] + pitch))
        @ rot("z", np.deg2rad(MOUNT["camera_roll_deg"])),
    )


SLOTS = np.array(
    [[x, y] for x in [0.97, 0.875, 0.78, 0.685, 0.59] for y in [-0.648, -0.492]]
)
TCP = 0.158


def grip(center, R):
    return T(np.asarray(center) - R[:, 2] * TCP, R)


def batch(seed):
    rng = np.random.default_rng(seed)
    angles = (rng.permutation(10) * 36 + rng.uniform(-15, 15, 10)) % 360
    # An independent draw selects which member of each pair starts upright.
    # Never pass this scheduling information to the perception pipeline.
    indices = np.random.default_rng(seed + 1).integers(2, size=5)
    for i, a in enumerate(np.deg2rad(angles)):
        # Both extremities and the full cylinder stay on the belt.
        sy = np.sin(a)
        lo = min(-0.095 * sy, 0.095 * sy, 0.135 * sy)
        hi = max(-0.095 * sy, 0.095 * sy, 0.135 * sy)
        margin = 0.033 * abs(np.cos(a)) + 0.016
        standing = i % 2 == indices[i // 2]
        yield (
            [
                1.165 + i * 0.39 + rng.uniform(-0.028, 0.028),
                rng.uniform(-0.052, 0.112)
                if standing
                else rng.uniform(-0.125 + margin - lo, 0.185 - margin - hi),
                0.095 if standing else 0.033,
            ],
            a,
        )


PLACE_R = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], float)


def pick_R(a):
    return rot("z", a) @ MASTER[:3, :3]


LANE = -0.570
FILL = np.array([0.78, LANE])
OFFSETS = SLOTS - FILL
PICKUP = -0.39
OUTPUT = 1.97
STACK = np.array([PICKUP, -1.54])
STACK_Z = -0.160
DECK_Z = -0.110
BELT_Z = -0.019
BAYS = [np.array([OUTPUT, y]) for y in (-1.77, -1.325)]
HEIGHT = 0.094
HEAD = 0.356
BASES = [T([-0.98, -0.965, 0.140]), T([2.56, -1.075, 0.140], rot("z", np.pi))]


def queue(seed, lots):
    for lot in range(lots):
        for p, a in batch(seed + 31 * lot):
            yield [p[0] + 3.90 * lot, p[1], p[2]], a
