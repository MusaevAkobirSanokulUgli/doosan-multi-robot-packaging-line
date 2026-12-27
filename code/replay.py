"""Offline replay of the RGB-D and PLC evidence. Does not import Kit."""

from pathlib import Path
import argparse
import json
import numpy as np
from vision import register, detect
from case_vision import locate
from geometry import (
    ROOT,
    BAYS,
    OFFSETS,
    LANE,
    PICKUP,
    OUTPUT,
    FILL,
    STACK,
    STACK_Z,
    HEIGHT,
    DECK_Z,
    BELT_Z,
)
from plc import require


def frame(folder, name):
    with np.load(folder / (name + ".npz"), allow_pickle=False) as f:
        return tuple(f[key] for key in ("rgb", "d", "K") if key in f)


def one(rows, name):
    selected = [r for r in rows if r["event"] == name]
    require(len(selected) == 1, f"{name} missing or duplicated")
    return selected[0]


def delta_angle(a, b):
    return abs((a - b + 180) % 360 - 180)


def verify_slots(data):
    require(len(data) == 10, "Expected 10 slots")
    for i, r in enumerate(data):
        p = np.array(r["xyz_mm"])
        require(
            r["slot"] == i + 1
            and r["upright"] > 0.995
            and abs(p[2] - 113) < 2.5
            and np.linalg.norm(p[:2] - OFFSETS[i] * 1000) < 13,
            f"Load moved at slot {i + 1}",
        )


def replay(folder):
    m = json.loads((folder / "metrics.json").read_text())
    events = json.loads((folder / "events.json").read_text())
    require(not any(r["event"] == "FAULT" for r in events), "Faulted run")
    require(np.all(np.diff([r["t"] for r in events]) >= 0), "Clock reversed")
    lots = m["boxes"]
    require(
        lots in (1, 2)
        and len(m["final"]) == lots
        and m["filled"] == len(m["cycles"]) == 10 * lots,
        "Batch length",
    )
    cal = register(*frame(folder, "board"))
    layout = one(events, "INFEED_LAYOUT")["feed"]
    require(len(layout) == 10 * lots, "Queue length")
    with np.load(folder / "contacts.npz") as clip:
        hz = int(clip["hz"])
        contact = clip["touch"]
    require(
        hz == 240 and abs(len(contact) / hz - m["sim_s"]) < 0.0001,
        "Physics clock length",
    )
    require(np.all(contact <= 3), "Invalid jaw contact bits")
    require(
        len([e for e in events if e["event"] == "DOCKED"]) == lots, "Unexpected load"
    )
    loads = []
    sequence = [
        "CLAIM_EMPTY",
        "EMPTY_CLEAR",
        "BOX_STOPPED",
        "BOX_FULL",
        "EXIT_STOPPED",
        "DOCKED",
    ]
    cycles = [
        "ARM_CLEAR",
        "STOP_REQ",
        "ZERO_SETTLED",
        "FIVE_FRAMES",
        "MEASURED",
        "CONTACT",
        "LIFT",
        "UPRIGHT",
        "LOWER",
        "OPEN",
        "PLACED",
    ]
    for lot in range(lots):
        ev = [r for r in events if r["lot"] == lot + 1]
        ops = [r for r in ev if r["event"] in sequence]
        require([r["event"] for r in ops] == sequence, "PLC order")
        require(
            [r["owner"] for r in ops] == ["R1", "C2", "R2", "C2", "R3", None],
            "Shared zone ownership",
        )
        require(
            [r["state"] for r in ops]
            == ["UNSTACK", "INDEX", "FILL", "OUTFEED", "LOAD", "READY"],
            "State sequence",
        )
        require(
            [r["event"] for r in ev if r["event"] in cycles] == cycles * 10,
            "Bottle event sequence",
        )
        for name in ["BOX_FULL", "DOCKED"]:
            verify_slots(one(ev, name)["slots"])
        final = m["final"][lot]
        verify_slots(final["slots"])
        dest = np.r_[BAYS[lot], DECK_Z]
        require(
            final["bay"] == lot + 1
            and np.linalg.norm(dest - np.array(final["xyz_m"])) < 0.008,
            "Docking error",
        )
        for name, expected in [
            ("EMPTY_CLEAR", [PICKUP, LANE, BELT_Z]),
            ("BOX_STOPPED", [*FILL, BELT_Z]),
            ("EXIT_STOPPED", [OUTPUT, LANE, BELT_Z]),
            ("DOCKED", dest),
        ]:
            event = one(ev, name)
            require(
                np.linalg.norm(np.array(event["center_m"]) - expected) < 0.008,
                f"Station {name}",
            )
            if "max_gap_mm" in event:
                require(
                    0 < event["max_force_N"] < 155 and event["max_gap_mm"] < 12,
                    "Tool load limit",
                )
        eyes = [r for r in ev if r["event"] == "RGBD"]
        require(
            [r["site"] for r in eyes] == ["stack", "out", f"bay{lot}"],
            "Missing overhead registration",
        )
        require(
            ops[0]["t"] <= eyes[0]["t"] < ops[1]["t"]
            and ops[4]["t"] <= eyes[1]["t"] < eyes[2]["t"] < ops[5]["t"],
            "Vision timestamps",
        )
        observed = {}
        for expected, row in zip(
            ([*STACK, STACK_Z + (2 - lot) * HEIGHT], [OUTPUT, LANE, BELT_Z], dest), eyes
        ):
            site = row["site"]
            hit = locate(*frame(folder, f"{lot + 1}_{site}"), site)
            p = np.array(hit["xyz_m"])
            require(
                np.linalg.norm(p - row["xyz_m"]) < 0.001
                and np.linalg.norm(p - expected) < 0.007,
                "Camera mismatch at " + site,
            )
            observed[site] = hit
        summary = []
        for k in range(10):
            i = 10 * lot + k
            r = m["cycles"][i]
            phase = [x for x in ev if x["event"] in cycles and x["slot"] == i + 1]
            require([x["event"] for x in phase] == cycles, "Invalid pick event order")
            e = {x["event"]: x for x in phase}
            require(
                ops[2]["t"] <= e["ARM_CLEAR"]["t"] < e["PLACED"]["t"] <= ops[3]["t"],
                "Box in motion",
            )
            require(
                r["lot"] == lot + 1 and r["bottle"] == i + 1 and r["slot"] == k + 1,
                "Object identity",
            )
            for name in ("CONTACT", "LIFT", "UPRIGHT", "LOWER", "OPEN"):
                j = round(e[name]["t"] * hz)
                require(
                    j >= 48
                    and int(np.sum(contact[j - 48 : j] == 3)) == e[name]["bilateral"],
                    "Contact log mismatch",
                )
            stop = e["ZERO_SETTLED"]
            require(
                e["STOP_REQ"]["t"]
                <= stop["ack_s"]
                <= stop["zero_s"]
                <= e["STOP_REQ"]["t"] + 1.5
                and stop["t"] - stop["zero_s"] >= 0.2999
                and r["stop_count"] == 1,
                "Conveyor not settled",
            )
            fresh = e["FIVE_FRAMES"]["frames"]
            label = "upright" if layout[i]["xyz_m"][2] > 0.07 else "fallen"
            hit = detect(cal, *frame(folder, f"pick_{i + 1:02}"))
            require(hit is not None and len(fresh) == 5, "Lost detection")
            require(
                all(
                    item["pose"] == label
                    for item in [*fresh, hit, r, e["MEASURED"], e["STOP_REQ"]["pose"]]
                ),
                "Wrong pose",
            )
            xy = np.array([x["xy_mm"] for x in fresh])
            deviation = float(np.linalg.norm(np.array(hit["xy_mm"]) - r["pose_mm"]))
            require(
                deviation < 1.5
                and abs(np.median(xy, axis=0) - r["pose_mm"]).max() < 0.001
                and np.ptp(xy, axis=0).max() < 1.5,
                "Centre drift",
            )
            target = np.array(r["pose_mm"])
            if label == "fallen":
                require(
                    delta_angle(hit["yaw_deg"], r["yaw_deg"]) < 1.2, "Direction error"
                )
                a = np.deg2rad(r["yaw_deg"])
                target = target + 38 * np.array([np.cos(a), np.sin(a)])
            else:
                require(
                    r["yaw_deg"] is None and abs(hit["cap_z_mm"] - 229) < 2.5,
                    "Invalid upright cap",
                )
            z = 132 if label == "upright" else 32
            require(
                np.linalg.norm(target - r["grasp_xy_mm"]) < 0.001
                and abs(z - r["grasp_z_mm"]) < 0.001,
                "Grasp offset",
            )
            require(
                np.linalg.norm(np.r_[target, z] - e["CONTACT"]["tcp_mm"]) < 2.5,
                "TCP misses grasp",
            )
            start, end = [round(e[x]["t"] * hz) for x in ("LIFT", "LOWER")]
            ratio = float(np.mean(contact[start:end] == 3))
            require(
                0 < start < end < len(contact)
                and ratio > 0.95
                and abs(ratio - r["transfer_contact_ratio"]) < 1e-8
                and e["CONTACT"]["bilateral"] >= 44
                and e["LIFT"]["bilateral"] >= 44
                and e["LIFT"]["xyz"][2] > (116 if label == "upright" else 54)
                and e["UPRIGHT"]["axis"][2] > 0.985
                and abs(e["LOWER"]["xyz"][2] - 95) < 4
                and e["OPEN"]["bilateral"] == 0,
                "Grip/release failure",
            )
            summary.append(
                dict(
                    bottle=i + 1,
                    pose=label,
                    replay_center_delta_mm=round(deviation, 4),
                    contact_ratio=ratio,
                    slot_error_mm=round(final["slots"][k]["xy_error_mm"], 3),
                )
            )
        require(sum(x["pose"] == "upright" for x in summary) == 5, "Mixed input")
        loads.append(
            dict(
                lot=lot + 1,
                stations=observed,
                box_error_mm=final["error_mm"],
                picks=summary,
            )
        )
    return dict(seed=m["seed"], sim_s=m["sim_s"], verified=m["filled"], boxes=loads)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    print(json.dumps(replay(ROOT / "results" / f"seed_{args.seed}"), indent=2))
