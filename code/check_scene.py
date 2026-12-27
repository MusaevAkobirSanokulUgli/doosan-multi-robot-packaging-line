"""Independent OpenUSD audit of exported physical states (no running Kit required)."""

import argparse
import json
import numpy as np
from pxr import Usd, UsdUtils, UsdGeom, UsdPhysics
from geometry import ROOT, FILL, OFFSETS, STACK, STACK_Z, HEIGHT, BELT_Z, DECK_Z, BAYS
from plc import require


def audit(name):
    path = ROOT / "isaac_sim" / (name + ".usdc")
    stage = Usd.Stage.Open(str(path))
    layers, assets, missing = UsdUtils.ComputeAllDependencies(str(path))
    require(
        not missing and all(str(ROOT / "isaac_sim") in str(a) for a in assets),
        "Unresolved or external dependency",
    )
    require(
        UsdGeom.GetStageMetersPerUnit(stage) == 1
        and UsdGeom.GetStageUpAxis(stage) == "Z",
        "Units or up axis",
    )
    prims = list(stage.Traverse())
    arms = [str(p.GetPath()) for p in prims if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
    cameras = [str(p.GetPath()) for p in prims if p.IsA(UsdGeom.Camera)]
    require(
        set(arms) == {"/World/Doosan", "/World/R1", "/World/R3"} and len(cameras) == 5,
        "Robot or camera count",
    )
    for arm in arms:
        hinges = [
            p
            for p in prims
            if str(p.GetPath()).startswith(arm + "/")
            and p.IsA(UsdPhysics.RevoluteJoint)
        ]
        require(len(hinges) == 6, "Missing arm axes")
        for p in hinges:
            j = UsdPhysics.RevoluteJoint(p)
            require(
                j.GetLowerLimitAttr().Get() < j.GetUpperLimitAttr().Get(),
                "Joint limits",
            )
    require(sum(p.IsA(UsdPhysics.PrismaticJoint) for p in prims) == 2, "Jaw count")
    for p in prims:
        if p.IsA(UsdPhysics.Joint):
            for rel in p.GetRelationships():
                require(
                    all(
                        "Bottle_" not in str(t) and "Tote_" not in str(t)
                        for t in rel.GetTargets()
                    ),
                    "Rigid cargo attachment",
                )
    for key in ["Station/Belt", "Line/CaseBelt"]:
        b = stage.GetPrimAtPath("/World/" + key)
        require(
            b.GetAttribute("physics:kinematicEnabled").Get()
            and b.HasAPI(UsdPhysics.CollisionAPI),
            "Belt physics",
        )

    def pose(key, dynamic=False):
        p = stage.GetPrimAtPath("/World/" + key)
        require(p.IsValid(), key)
        if dynamic:
            require(
                p.HasAPI(UsdPhysics.RigidBodyAPI)
                and not p.GetAttribute("physics:kinematicEnabled").Get(),
                "Rigid body " + key,
            )
        return np.asarray(
            UsdGeom.Xformable(p).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        ).T

    pose("Line/AMR/Chassis")
    for site, x in [("EmptyEye", -0.39), ("LoadEye", 1.97)]:
        require(
            np.linalg.norm(pose(site)[:3, 3] - [x, -1.07, 1.522]) < 0.0001,
            "Overhead extrinsic",
        )
    wrist = np.linalg.inv(pose("Doosan/flange_link")) @ pose(
        "Doosan/flange_link/RGBD/Imager"
    )
    require(
        np.linalg.norm(wrist[:3, 3] - [0, 0.099, 0.054]) < 0.0001, "Wrist extrinsic"
    )
    boxes = [pose(f"Tote_{i:02}", True) for i in range(3)]
    bottles = [
        pose(p.GetName(), True)
        for p in stage.GetPrimAtPath("/World").GetChildren()
        if p.GetName().startswith("Bottle_")
    ]
    require(len(bottles) in (10, 20), "Infeed count")
    bottles = [pose(f"Bottle_{i:02}", True) for i in range(len(bottles))]
    lots = len(bottles) // 10
    loaded = 0 if name == "scene" else 1 if name == "filled" else lots
    error = []
    for i, t in enumerate(boxes):
        expected = np.r_[STACK, STACK_Z + (2 - i) * HEIGHT]
        if i < loaded:
            expected = (
                np.r_[FILL, BELT_Z] if name == "filled" else np.r_[BAYS[i], DECK_Z]
            )
        require(
            np.linalg.norm(t[:3, 3] - expected) < 0.009 and t[2, 2] > 0.995,
            f"Wrong case position {i}",
        )
        for panel in ["Floor", "Entry", "End", "Wall0", "Wall1"]:
            require(
                stage.GetPrimAtPath(f"/World/Tote_{i:02}/{panel}").HasAPI(
                    UsdPhysics.CollisionAPI
                ),
                "Non-colliding case wall",
            )
        if i < loaded:
            for j, slot in enumerate(OFFSETS):
                rel = np.linalg.inv(t) @ bottles[i * 10 + j]
                delta = float(np.linalg.norm(rel[:2, 3] - slot) * 1000)
                require(
                    delta < 13
                    and abs(rel[2, 3] - 0.113) < 0.0025
                    and rel[2, 2] > 0.995,
                    "Bottle displaced",
                )
                error.append(delta)
    for i in range(loaded, lots):
        batch = bottles[10 * i : 10 * i + 10]
        require(
            sum(t[2, 2] > 0.995 for t in batch) == 5
            and sum(abs(t[2, 2]) < 0.05 for t in batch) == 5,
            "Mixed queue",
        )
        for t in batch:
            z = 0.094 if t[2, 2] > 0.995 else 0.032
            require(
                0.43 < t[0, 3] < 8.90
                and -0.125 < t[1, 3] < 0.185
                and abs(t[2, 3] - z) < 0.002,
                "Infeed limits",
            )
    return dict(
        file=path.name,
        prims=len(prims),
        arms=arms,
        cameras=cameras,
        missing=list(missing),
        bottles=len(bottles),
        packed=len(error),
        box_centres_m=[t[:3, 3].round(5).tolist() for t in boxes],
        max_slot_error_mm=max(error, default=None),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=["scene", "filled", "completed"])
    args = p.parse_args()
    print(
        json.dumps(
            [
                audit(key)
                for key in (
                    [args.stage] if args.stage else ["scene", "filled", "completed"]
                )
            ],
            indent=2,
        )
    )
