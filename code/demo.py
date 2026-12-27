import argparse, sys

p = argparse.ArgumentParser()
p.add_argument("--seed", type=int, default=42)
p.add_argument("--record", action="store_true")
p.add_argument("--boxes", type=int, choices=(1, 2), default=2)
p.add_argument(
    "--screen", action="store_true", help="Record the Isaac Sim window via X11"
)
p.add_argument(
    "--randomize",
    action="store_true",
    help="Choose and report a fresh seed instead of the demonstration seed",
)
p.add_argument(
    "--vision-screen",
    action="store_true",
    help="Record live RGB-D analysis panels inside the Isaac Sim window",
)
args = p.parse_args()
if args.vision_screen:
    args.screen = True
if args.randomize:
    import secrets

    args.seed = secrets.randbelow(2**31)
print("RUN seed", args.seed)
sys.argv = sys.argv[:1]
from isaacsim import SimulationApp

app = SimulationApp(
    {
        "headless": not args.screen,
        "hide_ui": not args.screen,
        "window_width": 1560,
        "window_height": 930,
        "anti_aliasing": 0,
        "extra_args": ["--/app/asyncRendering=false"],
    }
)
from optics import *
from vision import *
from plc import Belt, require
from transport import inspect, run_belt
from case_vision import locate
from supervisor import Controller


def audit(w):
    B = read(w.b)
    tcp = project(read(w.f), [0, 0, TCP])
    return dict(
        xyz=(xyz(B) * 1000).round(3).tolist(),
        axis=B[:3, 2].round(5).tolist(),
        tcp_mm=(tcp * 1000).round(3).tolist(),
        bilateral=w.history[-48:].count(3),
        jaw_mm=(w.robot.get_joint_positions()[0, w.ids[-2:]] * 1000).round(2).tolist(),
    )


def export(w, name):
    from pxr import Sdf, UsdUtils

    file = str(ROOT / "isaac_sim" / name)
    w.stage.GetRootLayer().Export(file)
    layer = Sdf.Layer.FindOrOpen(file)
    UsdUtils.ModifyAssetPaths(
        layer, lambda a: "./charuco.png" if a.endswith("charuco.png") else a
    )
    layer.Save()


class Session:
    def __init__(self):
        self.ctrl = Controller()
        self.lot = 0
        self.zone = "Start"
        self.casescan = None
        self.gui = None
        self.panel = None
        self.log = []
        self.results = []
        self.phase = "Calibration"
        self.hit = None
        self.speed = 0
        self.belt = None
        self.video = None
        self.out = ROOT / "results" / f"seed_{args.seed}"
        self.out.mkdir(parents=True, exist_ok=True)

    def event(self, name, **data):
        item = dict(
            t=round(self.w.step * DT, 4),
            lot=self.lot + 1,
            slot=self.w.index + 1,
            event=name,
            **data,
        )
        self.log.append(item)
        print("EV", item)

    def watch(self, w):
        if self.belt and self.belt.settled:
            self.belt.sample(w.step * DT, True, abs(float(w.motor.Get()[0])) * 8470)
        if self.gui:
            self.gui.update(self)
        if self.panel and w.step % 40 == 0:
            self.panel.update(self)
        if self.video:
            self.video(w)
        elif self.gui and w.step % 40 == 0:
            self.o.render(1)

    def handoff(self, cmd, ok=True, **kwargs):
        self.ctrl.step(cmd, ok)
        self.event(cmd, state=self.ctrl.state, owner=self.ctrl.owner, **kwargs)

    def scan(self, j, site):
        self.phase = "Vision"
        self.site = site
        rgb, d, K = self.o.inspect(j)
        key = f"{self.lot + 1}_{site}"
        np.savez_compressed(self.out / (key + ".npz"), rgb=rgb, d=d, K=K)
        hit = locate(rgb, d, K, site)
        if self.panel:
            self.panel.target(self, site, rgb, d, hit)
        self.casescan = rgb.copy()
        for uv in hit["pixels"]:
            cv2.circle(self.casescan, tuple(uv), 10, (38, 255, 113), 2)
        cv2.imwrite(str(self.out / (key + ".jpg")), self.casescan[:, :, ::-1])
        self.event("RGBD", **hit)
        self.w.hold(192)
        return np.array(hit["xyz_m"])

    def phase_set(self, label):
        self.phase = label

    def process(self):
        w = self.w
        line = w.line_system
        tote = line.totes[self.lot]
        self.tote = tote
        self.belt = None
        self.hit = None
        self.casescan = None
        self.zone = "R1"
        self.handoff("CLAIM_EMPTY", line.active is None and line.speed == 0)
        src = self.scan(0, "stack")
        first = line.robots[0].carry(
            tote, src, np.r_[PICKUP, LANE, BELT_Z], False, self.phase_set
        )
        self.handoff("EMPTY_CLEAR", line.active is None, **first)
        self.zone = "C2"
        self.phase = "Empty case"
        p = run_belt(w, tote, FILL[0])
        self.handoff("BOX_STOPPED", line.speed == 0, center_m=p)
        self.zone = "R2"
        for k in range(10):
            w.index = self.lot * 10 + k
            require(
                self.ctrl.owner == "R2" and line.speed == 0 and line.active is None,
                "Fill interlock",
            )
            self.cycle(w.index)
            self.ctrl.placed(k + 1, self.belt.clear)
        rows = inspect(w, tote, self.lot, 10)
        self.handoff("BOX_FULL", len(rows) == 10 and self.belt.clear, slots=rows)
        self.belt = None
        self.zone = "C2"
        self.phase = "Full case"
        self.hit = None
        self.casescan = None
        if self.lot == 0:
            export(w, "filled.usdc")
        w.hold(180)
        p = run_belt(w, tote, OUTPUT)
        self.handoff(
            "EXIT_STOPPED",
            line.speed == 0 and len(inspect(w, tote, self.lot, 10)) == 10,
            center_m=p,
        )
        self.zone = "R3"
        src = self.scan(1, "out")
        dest = self.scan(1, f"bay{self.lot}")
        last = line.robots[1].carry(tote, src, dest, True, self.phase_set)
        rows = inspect(w, tote, self.lot, 10)
        self.handoff(
            "DOCKED", line.active is None and len(rows) == 10, slots=rows, **last
        )
        self.phase = "Pallet check"
        w.hold(240)

    def finish(self):
        audits = []
        for i in range(args.boxes):
            tote = self.w.line_system.totes[i]
            p = read(tote)
            offset = float(np.linalg.norm(p[:2, 3] - BAYS[i]) * 1000)
            require(
                offset < 8 and abs(p[2, 3] - DECK_Z) < 0.003 and p[2, 2] > 0.997,
                "Pallet drift",
            )
            audits.append(
                dict(
                    bay=i + 1,
                    xyz_m=xyz(p).tolist(),
                    error_mm=offset,
                    slots=inspect(self.w, tote, i, 10),
                )
            )
        return audits

    def run(self):
        self.w = w = Cell(args.seed, args.boxes)
        self.o = o = Optics(w, 1)
        w.start()
        o.start()
        try:
            rgb, d = o.shot()
            self.cal = register(rgb, d, o.K)
            self.event(
                "INFEED_LAYOUT",
                seed=args.seed,
                feed=[dict(xyz_m=p, yaw_deg=float(np.rad2deg(a))) for p, a in w.feed],
            )
            self.event("CALIBRATED", **self.cal.audit)
            np.savez_compressed(self.out / "board.npz", rgb=rgb, d=d, K=o.K)
            if args.vision_screen:
                from vision_ui import VisionUI

                self.panel = VisionUI(self, rgb, d)
            if args.screen:
                from screen import WindowCapture

                self.gui = WindowCapture(self)
            if args.record:
                from monitor import Monitor

                self.video = Monitor(self)
            w.hook = self.watch
            w.hold(240)
            for key in ["CalibrationBoard", "Column", "Panel"]:
                UsdGeom.Imageable(
                    w.stage.GetPrimAtPath("/World/" + key)
                ).MakeInvisible()
            o.render(10)
            export(w, "scene.usdc")
            for self.lot in range(args.boxes):
                self.process()
            self.zone = "End"
            self.phase = "AMR loaded"
            w.hold(600)
            final = self.finish()
            export(w, "completed.usdc")
            data = dict(
                seed=args.seed,
                calibration=self.cal.audit,
                sim_s=w.step * DT,
                boxes=len(final),
                filled=10 * len(final),
                cycles=self.results,
                final=final,
            )
            (self.out / "metrics.json").write_text(json.dumps(data, indent=2))
            print(
                "RUN COMPLETE",
                len(final),
                max(row["xy_error_mm"] for r in final for row in r["slots"]),
            )
        except Exception as e:
            self.ctrl.trip()
            w.line_system.drive(0)
            w.motor.Set(Gf.Vec3f(0))
            print(
                "QUEUE",
                w.index,
                [list((xyz(read(b)) * 1000).round(1)) for b in w.bs],
                flush=True,
            )
            cv2.imwrite(str(self.out / "fault.jpg"), o.shot()[0][:, :, ::-1])
            self.event("FAULT", reason=str(e), evidence=audit(w))
            raise
        finally:
            (self.out / "events.json").write_text(json.dumps(self.log, indent=2))
            np.savez_compressed(
                self.out / "contacts.npz", touch=np.array(w.history, np.uint8), hz=240
            )
            if self.gui:
                self.gui.close()
            if self.video:
                self.video.close()
            if self.panel:
                self.panel.close()
            o.close()

    def cycle(self, i):
        w = self.w
        o = self.o
        if self.belt is not None:
            require(self.belt.clear, "Previous cycle did not release conveyor")
        self.belt = plc = Belt()
        self.phase = "Infeed"
        self.hit = None
        speed = 0
        fresh = []
        start = w.step
        self.event("ARM_CLEAR")
        print(
            "QUEUE",
            i,
            [list((xyz(read(b)) * 1000).round(1)) for b in w.bs[i:]],
            flush=True,
        )
        for tick in range(76):
            speed = (
                min(0.14, speed + 0.02) if plc.request is None else max(0, speed - 0.02)
            )
            self.speed = speed
            # PhysX evaluates surface velocity in local coordinates of this scaled cube.
            w.motor.Set(Gf.Vec3f(-speed / 8.47, 0, 0))
            w.hold(24)
            t = w.step * DT
            settled = plc.sample(
                t, plc.request is not None, abs(float(w.motor.Get()[0])) * 8470
            )
            if plc.request is not None and not settled:
                continue
            if plc.request is None and tick % 2 == 0:
                continue
            rgb, d = o.shot()
            shot = detect(self.cal, rgb, d)
            if self.panel:
                self.panel.sample(self, rgb, d, shot, len(fresh) + 1 if settled else 0)
            if plc.request is None:
                if shot and shot["xy_mm"][0] < 865:
                    self.hit = shot
                    stop_pose = shot["pose"]
                    plc.stop(t)
                    self.phase = "Braking"
                    self.event("STOP_REQ", pose=shot)
                continue
            if not fresh:
                self.event("ZERO_SETTLED", ack_s=plc.ack, zero_s=plc.zero)
            self.phase = "Measure"
            require(shot is not None, "Missing stopped bottle")
            self.hit = shot
            fresh.append(shot)
            if len(fresh) == 5:
                break
        require(len(fresh) == 5 and plc.writes == 1, "No stable stop")
        self.frozen = rgb.copy()
        self.event("FIVE_FRAMES", frames=fresh)
        np.savez_compressed(self.out / f"pick_{i + 1:02}.npz", rgb=rgb, d=d)
        xy = np.array([s["xy_mm"] for s in fresh])
        pose = fresh[0]["pose"]
        require(
            all(item["pose"] == stop_pose for item in fresh),
            "Pose changed after stop",
        )
        standing = pose == "upright"
        angles = (
            np.zeros(len(fresh))
            if standing
            else np.unwrap(np.deg2rad([s["yaw_deg"] for s in fresh]))
        )
        require(
            np.ptp(xy, axis=0).max() < 1.5 and np.ptp(angles) < 0.02,
            "Motion after stop",
        )
        x, y = np.median(xy, axis=0) * 0.001
        a = float(np.median(angles))
        require(
            0.675 < x < 0.880 and -0.104 < y < 0.164 and plc.settled, "Outside window"
        )
        # Ground truth is isolated to validation. No object transform enters the robot target.
        truth = read(w.b)
        err_mm = float(np.linalg.norm([x - truth[0, 3], y - truth[1, 3]]) * 1000)
        require(
            (truth[2, 2] > 0.995) if standing else abs(truth[2, 2]) < 0.05,
            "Pose audit mismatch",
        )
        yaw = None if standing else float(np.rad2deg(a) % 360)
        yaw_err = (
            None
            if standing
            else float(
                abs(
                    np.rad2deg(
                        np.angle(
                            np.exp(1j * (a - np.arctan2(truth[1, 2], truth[0, 2])))
                        )
                    )
                )
            )
        )
        self.event(
            "MEASURED",
            xy_mm=[x * 1000, y * 1000],
            pose=pose,
            yaw=yaw,
            error_mm=err_mm,
            yaw_error=yaw_err,
        )
        self.hit = fresh[-1]
        self.phase = "Approach"
        R = PLACE_R if standing else pick_R(a)
        # Grip 38 mm above the centre (toward the cap) so the wrist clears
        # the case rim. Apply that same offset after reorientation.
        center_mm = [x * 1000, y * 1000]
        lift_offset = 0.038
        if not standing:
            x += lift_offset * np.cos(a)
            y += lift_offset * np.sin(a)

        grasp_xyz = np.array([x * 1000, y * 1000, 132 if standing else 32])
        projected = (grasp_xyz - self.cal.t) @ self.cal.R @ self.cal.K.T
        self.grasp_uv = tuple(np.rint(projected[:2] / projected[2]).astype(int))

        if self.panel:
            self.panel.command(self, grasp_xyz)

        def pick(z):
            return grip([x, y, z], R)

        def place(z):
            return grip([*SLOTS[i % 10], z + lift_offset], PLACE_R)

        # A standing bottle cannot pass through the drive above the jaws.
        # Descend clear of the cap, then slide the open fingers in from -X.
        if standing:
            z = 0.094 + lift_offset
            stage = pick(0.365)
            stage[0, 3] -= 0.090
            w.move(ik(stage, [0, 0.4, 1.8, 3, 1, -1]), OPEN, 432)
            stage[2, 3] = z
            w.line(stage, 264)
            w.line(pick(z), 144)
        else:
            z = 0.032
            w.move(ik(pick(0.255), HOME), OPEN, 384)
            w.line(pick(z), 240)
        w.hold(36)
        self.phase = "Grip"
        w.move(w.q[:6], CLOSED, 108)
        w.hold(72)
        close = audit(w)
        self.event("CONTACT", **close)
        require(close["bilateral"] >= 44, "No bilateral grip")
        self.phase = "Proof lift"
        w.line(pick(z + 0.032), 108)
        w.hold(36)
        proof = audit(w)
        self.event("LIFT", **proof)
        require(
            proof["xyz"][2] > (94 if standing else 32) + 22
            and proof["bilateral"] >= 44,
            "Proof lift failed",
        )
        trans = w.step
        self.phase = "Lift"
        w.line(pick(0.407), 300)
        self.phase = "Transfer" if standing else "Reorient"
        q = ik(place(0.415), [0, 0.4, 1.8, 3, 1, -1])
        w.move(q, CLOSED, 576)
        w.hold(36)
        carry = audit(w)
        self.event("UPRIGHT", **carry)
        require(carry["axis"][2] > 0.985 and carry["xyz"][2] > 390, "Transfer failed")
        self.phase = "Lower"
        w.line(place(0.096), 312)
        w.hold(36)
        lower = audit(w)
        self.event("LOWER", **lower)
        ratio = w.history[trans:].count(3) / len(w.history[trans:])
        require(ratio > 0.95 and lower["axis"][2] > 0.985, "Loss during carry")
        require(
            abs(lower["tcp_mm"][2] - 134) < 3.0 and abs(lower["xyz"][2] - 95) < 4.0,
            "Obstructed descent: hold bottle",
        )
        self.phase = "Release"
        w.move(w.q[:6], OPEN, 108)
        w.hold(72)
        self.event("OPEN", **audit(w))
        self.phase = "Retract"
        # Withdraw along tool axis before rising, so fingers clear the neck.
        back = place(0.096)
        back[0, 3] -= 0.084
        w.line(back, 144)
        up = back.copy()
        up[2, 3] = 0.365
        w.line(up, 264)
        w.move(HOME, OPEN, 432)
        w.hold(72)
        require(np.linalg.norm(xyz(read(w.f)) - xyz(MASTER)) < 0.002, "Not at master")
        print("FILL CHECK", xyz(read(self.tote)), flush=True)
        result = inspect(w, self.tote, self.lot, i % 10 + 1)[-1]
        plc.finish(True, True)
        self.results.append(
            dict(
                **result,
                bottle=i + 1,
                lot=self.lot + 1,
                pose_mm=center_mm,
                grasp_xy_mm=[x * 1e3, y * 1e3],
                pose=pose,
                grasp_z_mm=z * 1000,
                yaw_deg=yaw,
                xy_vision_mm=err_mm,
                yaw_error_deg=yaw_err,
                transfer_contact_ratio=ratio,
                proof_z_mm=proof["xyz"][2],
                stop_count=plc.writes,
                elapsed_s=(w.step - start) * DT,
            )
        )
        self.event(
            "PLACED", xy_error_mm=result["xy_error_mm"], upright=result["upright"]
        )
        self.phase = "Verified"
        w.hold(72)


try:
    Session().run()
except Exception:
    import traceback

    traceback.print_exc()
    raise
finally:
    app.close()
