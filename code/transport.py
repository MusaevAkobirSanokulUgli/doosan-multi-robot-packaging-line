"""Closed-loop station stops and payload audits. Coordinates use metres."""

from cell import *
from plc import require


def run_belt(w, tote, goal):
    line = w.line_system
    # Simulated encoder axis with a virtual presence sensor at each stop.
    speed = 0.0
    for j in range(1400):
        x = read(tote)[0, 3]
        error = goal - x
        desired = min(
            0.26, np.sqrt(max(0, 2 * 0.43 * (error - 0.00045))), max(0, error * 8)
        )
        speed = float(np.clip(desired, speed - 0.006, speed + 0.005))
        line.drive(speed)
        w.hold(3)
        if j % 160 == 0:
            print("BELT", j, x, goal, speed, flush=True)
        if abs(error) < 0.001 and speed < 0.009:
            break
    line.drive(0)
    w.hold(96)
    p = read(tote)
    print("STOP", xyz(p), p[:3, 0], flush=True)
    require(
        abs(p[0, 3] - goal) < 0.003
        and abs(p[1, 3] - LANE) < 0.004
        and p[0, 0] > 0.99995,
        "Case conveyor position",
    )
    return xyz(p).tolist()


def inspect(w, tote, lot, count):
    t = read(tote)
    rows = []
    for k in range(count):
        b = inv(t) @ read(w.bs[10 * lot + k])
        e = float(np.linalg.norm(xyz(b)[:2] - OFFSETS[k]) * 1000)
        row = dict(
            slot=k + 1,
            xy_error_mm=e,
            upright=float(b[2, 2]),
            xyz_mm=(xyz(b) * 1000).round(3).tolist(),
        )
        require(
            e < 13 and b[2, 2] > 0.995 and abs(b[2, 3] - 0.113) < 0.0025,
            "Payload drift " + str(row),
        )
        rows.append(row)
    return rows
