"""Stack, carton line, pallet station and compliant four-point lifting tool."""

from cell import *
from plc import require
from scipy.interpolate import CubicSpline

STEEL = (0.22, 0.29, 0.37)
NAVY = (0.035, 0.065, 0.095)
MINT = (0.01, 0.47, 0.43)
YELLOW = (1.0, 0.74, 0.012)
WHITE = (0.76, 0.81, 0.86)
WOOD = (0.58, 0.35, 0.16)
BLUE = (0.018, 0.215, 0.44)
MASS = 2.15
PADS = [(x, y) for x in (-0.205, 0.205) for y in (-0.171, 0.171)]


class Line:
    def __init__(self, w, m, fixture):
        self.w = w
        self.material = m
        self.active = None
        self.speed = 0.0
        s = w.stage
        self.root = "/World/Line"

        def box(n, p, d, c, solid=False, kind="Cube"):
            return self.part(self.root + "/" + n, p, d, c, solid, kind)

        b = box(
            "CaseBelt",
            [0.79, LANE, BELT_Z - 0.024],
            [3.20, 0.411, 0.048],
            (0.08, 0.115, 0.16),
            True,
        )
        UsdPhysics.RigidBodyAPI.Apply(b).CreateKinematicEnabledAttr(True)
        self.motor = PhysxSchema.PhysxSurfaceVelocityAPI.Apply(
            b
        ).GetSurfaceVelocityAttr()
        self.drive(0)
        for k, sy in enumerate([-1, 1]):
            y = LANE + sy * 0.216
            box(f"Frame{k}", [0.79, y, -0.088], [3.24, 0.022, 0.116], STEEL)
            box(f"Stripe{k}", [0.79, y, -0.065], [3.24, 0.025, 0.013], MINT)
            for j, x in enumerate([-0.72, 0.12, 1.01, 1.69, 2.29]):
                box(f"Leg{k}_{j}", [x, y, -0.466], [0.052, 0.045, 0.684], NAVY)
                box(f"Foot{k}_{j}", [x, y, -0.799], [0.104, 0.091, 0.016], STEEL)
        for j, x in enumerate([-0.81, 2.39]):
            shape(
                s,
                f"{self.root}/Drum_{j}",
                [x, LANE, -0.076],
                [0.110, 0.110, 0.409],
                STEEL,
                "Cylinder",
                rot("x", np.pi / 2),
            )
        for i, x in enumerate([PICKUP, 0.78, OUTPUT]):
            for k, sg in enumerate([-1, 1]):
                box(
                    f"StopMark{i}_{k}",
                    [x, LANE + sg * 0.215, -0.027],
                    [0.03, 0.02, 0.005],
                    YELLOW,
                )
        for i, origin in enumerate(BASES):
            x, y, z = xyz(origin)
            box(f"Plinth{i}", [x, y, -0.337], [0.29, 0.29, 0.934], NAVY, True)
            box(f"PlinthCap{i}", [x, y, 0.13], [0.335, 0.335, 0.020], STEEL, True)
            box(f"PlinthBand{i}", [x, y, 0.074], [0.296, 0.296, 0.044], MINT)
        self.amr(box)
        for i, (x, y) in enumerate([(-0.39, -1.54), (1.97, -1.5475)]):
            z = STACK_Z if i == 0 else DECK_Z
            length = 0.55 if not i else 0.926
            for j in range(3):
                box(
                    f"Pallet{i}_runner{j}",
                    [x + 0.255 * (j - 1), y, z - 0.087],
                    [0.076, length, 0.096],
                    WOOD,
                )
            for j in range(7):
                box(
                    f"Pallet{i}_plank{j}",
                    [x, y + (j - 3) * length / 7, z - 0.021],
                    [0.64, length / 7 - 0.004, 0.042],
                    (0.66, 0.455, 0.244),
                )
            box(
                f"Pallet{i}_support",
                [x, y, z - 0.024],
                [0.642, length, 0.048],
                WOOD,
                True,
            ).GetAttribute("visibility").Set("invisible")
            if not i:
                box("EmptyDock", [x, y, -0.55], [0.69, 0.62, 0.51], STEEL, True)
                box("EmptyBand", [x, y, -0.348], [0.697, 0.627, 0.052], MINT)
        for j, bay in enumerate(BAYS):
            for k, (x, y) in enumerate(PADS):
                box(
                    f"Bay{j}_datum_{k}",
                    [bay[0] + x, bay[1] + y, DECK_Z + 0.0003],
                    [0.033, 0.032, 0.0006],
                    (0.016, 0.82, 0.94),
                )
        self.totes = []
        for i in range(3):
            pos = [*STACK, STACK_Z + (2 - i) * HEIGHT + 0.0002 * (3 - i)]
            if fixture and i == 0:
                pos = [*FILL, BELT_Z + 0.0001]
            self.totes.append(self.case(i, pos))
        self.robots = [PortArm(self, i) for i in range(2)]
        self.decorate(box)

    def decorate(self, box):
        for j, y in enumerate([-2.31, -2.39, 0.74]):
            box(f"Walk_{j}", [1.3, y, -0.804], [6.55, 0.036, 0.002], YELLOW)
        for j, x in enumerate([-1.56, 3.18]):
            box(f"Boundary{j}", [x, -0.80, -0.804], [0.036, 3.115, 0.002], YELLOW)
        for j in range(14):
            box(
                f"DockLine{j}",
                [1.34 + j * 0.10, -2.14, -0.803],
                [0.065, 0.044, 0.002],
                WHITE,
            )
        for j, x in enumerate([-1.40, 2.98]):
            box(f"EyePost{j}", [x, -0.69, 0.415], [0.034, 0.034, 2.44], STEEL)
            cx = [PICKUP, OUTPUT][j]
            box(
                f"EyeRail{j}",
                [(x + cx) / 2, -0.69, 1.625],
                [abs(x - cx) + 0.04, 0.040, 0.038],
                STEEL,
            )
            box(f"EyeArm{j}", [cx, -0.88, 1.625], [0.04, 0.42, 0.04], STEEL)
            box(f"Eye{j}", [cx, -1.07, 1.566], [0.12, 0.085, 0.080], NAVY)
            box(f"EyeTrim{j}", [cx, -1.07, 1.542], [0.123, 0.089, 0.012], MINT)
        for j in range(6):
            box(
                f"BackPost{j}",
                [-1.86 + 1.28 * j, 1.2, -0.026],
                [0.058, 0.058, 1.56],
                STEEL,
            )
        for j, z in enumerate([-0.45, 0.05, 0.72]):
            box(f"Fence{j}", [1.34, 1.2, z], [6.46, 0.045, 0.043], STEEL)

    def amr(self, box):
        x, y = 1.97, -1.5475
        for n, z, w, l, h, c in [
            ("Chassis", -0.56, 0.78, 1.015, 0.278, NAVY),
            ("Shell", -0.44, 0.804, 1.046, 0.164, BLUE),
            ("LidarStrip", -0.452, 0.813, 1.054, 0.034, MINT),
            ("Lift", -0.304, 0.69, 0.89, 0.12, STEEL),
            ("Deck", -0.255, 0.79, 1.02, 0.02, NAVY),
        ]:
            box("AMR/" + n, [x, y, z], [w, l, h], c, True)
        for i, sg in enumerate([-1, 1]):
            for j, t in enumerate([-1, 1]):
                for k, (r, c, off) in enumerate(
                    [(0.218, (0.02, 0.023, 0.028), 0.364), (0.121, STEEL, 0.401)]
                ):
                    shape(
                        self.w.stage,
                        f"{self.root}/AMR/Wheel_{i}{j}{k}",
                        [x + sg * off, y + t * 0.322, -0.696],
                        [r, r, 0.061 if not k else 0.006],
                        c,
                        "Cylinder",
                        rot("y", np.pi / 2),
                    )
                box(
                    f"AMR/Lamp{i}{j}",
                    [x + sg * 0.274, y + t * 0.526, -0.40],
                    [0.117, 0.01, 0.025],
                    (0.10, 0.96, 0.68),
                )
        box("AMR/Scanner", [x, y - 0.533, -0.55], [0.17, 0.037, 0.084], STEEL)
        box("AMR/Glass", [x, y - 0.555, -0.55], [0.14, 0.009, 0.045], NAVY)

    def part(self, name, p, d, c, solid=False, kind="Cube"):
        b = shape(self.w.stage, name, p, d, c, kind)
        if solid:
            UsdPhysics.CollisionAPI.Apply(b)
            PhysxSchema.PhysxCollisionAPI.Apply(b).CreateContactOffsetAttr(0.0007)
            bind(b, self.material)
        return b

    def case(self, i, pos):
        path = f"/World/Tote_{i:02}"
        root = UsdGeom.Xform.Define(self.w.stage, path)
        root.AddTranslateOp().Set(Gf.Vec3d(*map(float, pos)))
        prim = root.GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(prim)
        ph = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
        ph.CreateAngularDampingAttr(6.0)
        ph.CreateSleepThresholdAttr(0.0)
        ph.CreateSolverPositionIterationCountAttr(24)
        a = UsdPhysics.MassAPI.Apply(prim)
        a.CreateMassAttr(MASS)
        a.CreateCenterOfMassAttr(Gf.Vec3f(0, 0, 0.041))
        a.CreateDiagonalInertiaAttr(Gf.Vec3f(0.046, 0.082, 0.108))

        def panel(n, p, d, c=BLUE, solid=True):
            return self.part(path + "/" + n, p, d, c, solid)

        panel("Floor", [0, 0, 0.009], [0.538, 0.366, 0.018], (0.18, 0.32, 0.44))
        for j, k in enumerate([-1, 1]):
            panel(f"Wall{j}", [0, k * 0.173, 0.056], [0.538, 0.020, 0.076])
            panel(f"Lip{j}", [0, k * 0.173, 0.084], [0.54, 0.025, 0.018], MINT, False)
            for a in range(7):
                panel(
                    f"Rib{j}_{a}",
                    [(a - 3) * 0.083, k * 0.184, 0.052],
                    [0.012, 0.006, 0.056],
                    BLUE,
                    False,
                )
        # Low access sill for the horizontal bottle gripper. Three high walls.
        panel("Entry", [-0.260, 0, 0.028], [0.018, 0.326, 0.020])
        panel("End", [0.260, 0, 0.056], [0.018, 0.326, 0.076])
        for j, (x, y) in enumerate(PADS):
            panel(
                f"SteelTarget{j}", [x, y, 0.0944], [0.055, 0.029, 0.0008], YELLOW, False
            )
        for j, (x, y) in enumerate(OFFSETS):
            for k, (dx, dy) in enumerate(
                [(0, 0.039), (0, -0.039), (0.039, 0), (-0.039, 0)]
            ):
                panel(
                    f"Slot{j}_{k}",
                    [x + dx, y + dy, 0.01818],
                    [0.08 if dy else 0.002, 0.08 if dx else 0.002, 0.00036],
                    WHITE,
                    False,
                )
        return self.w.w.scene.add(RigidPrim(path, name=f"tote{i}"))

    def drive(self, speed):
        self.speed = speed
        self.motor.Set(Gf.Vec3f(speed / 3.2, 0, 0))

    def reset(self):
        for robot in self.robots:
            robot.reset()

    def step(self):
        if self.active is not None:
            self.active.track()


class PortArm:
    """Two real six-axis articulations, solving each straight segment in base coordinates."""

    def __init__(self, line, i):
        self.line = line
        self.w = w = line.w
        self.i = i
        self.name = ["R1", "R3"][i]
        base = "/World/" + self.name
        self.origin = BASES[i]
        self.R = self.origin[:3, :3] @ MASTER[:3, :3]
        arm(w.stage, base, self.origin)
        for name in ARM:
            drive = UsdPhysics.DriveAPI(
                w.stage.GetPrimAtPath(base + "/" + name), "angular"
            )
            drive.CreateStiffnessAttr(5400)
            drive.CreateDampingAttr(66)
            drive.CreateMaxForceAttr(1500)
        ph = PhysxSchema.PhysxArticulationAPI.Apply(w.stage.GetPrimAtPath(base))
        ph.CreateSolverPositionIterationCountAttr(24)
        ph.CreateSolverVelocityIterationCountAttr(8)
        ph.CreateEnabledSelfCollisionsAttr(False)
        flange = base + "/flange_link"

        def part(n, p, d, c, kind="Cube"):
            line.part(flange + "/LiftHead/" + n, p, d, c, False, kind)

        part("Coupler", [0, 0, 0.035], [0.09, 0.09, 0.070], NAVY, "Cylinder")
        part("Plate", [0, 0, 0.070], [0.118, 0.12, 0.029], MINT)
        part("Spine", [0, 0, 0.084], [0.057, 0.464, 0.032], STEEL)
        for j, k in enumerate([-1, 1]):
            part(f"Bar{j}", [0, k * 0.205, 0.086], [0.401, 0.043, 0.039], STEEL)
        for j, (x, y) in enumerate(PADS):
            part(f"Stem{j}", [y, x, 0.172], [0.026, 0.036, 0.137], STEEL)
            part(f"Magnet{j}", [y, x, 0.247], [0.028, 0.053, 0.027], NAVY)
            part(f"Line{j}", [y, x, 0.239], [0.029, 0.054, 0.009], MINT)
        self.robot = w.w.scene.add(Articulation(base, name=self.name))
        self.f = XFormPrim(flange, name=self.name + "Flange")
        self.park = np.array([[-0.732, -0.96, 0.405], [2.385, -1.095, 0.402]][i])
        self.q = self.solve(self.park, [0, 0.18, 1.43, 3.14, -1.45, -1.57])

    def solve(self, p, q):
        target = T(np.array(p) + [0, 0, HEAD], self.R)
        return ik(inv(self.origin) @ target, q)

    def reset(self):
        self.ids = np.array([self.robot.dof_names.index(n) for n in ARM])
        self.robot.set_joint_positions(self.q[None, :], joint_indices=self.ids)
        self.robot.set_joint_position_targets(self.q[None, :], joint_indices=self.ids)

    def move(self, target, seconds):
        start = xyz(self.origin @ fk(self.q)) - [0, 0, HEAD]
        knots = [self.q.copy()]
        for u in np.linspace(0, 1, 15)[1:]:
            knots.append(self.solve(start * (1 - u) + np.array(target) * u, knots[-1]))
        curve = CubicSpline(np.linspace(0, 1, len(knots)), knots)
        for t in np.linspace(0, 1, round(seconds * 240) + 1)[1:]:
            self.q = curve(t * t * t * (10 - 15 * t + 6 * t * t))
            self.robot.set_joint_position_targets(
                self.q[None, :], joint_indices=self.ids
            )
            self.w.command(self.w.q)
        self.w.hold(36)

    def tool(self):
        flange = read(self.f)
        return T(project(flange, [0, 0, HEAD]), flange[:3, :3] @ self.R.T)

    def engage(self, tote, full):
        self.case = tote
        self.mass = MASS + 1.15 * int(full)
        self.prev = self.tool()
        obj = read(tote)
        gap = max(
            np.linalg.norm(
                project(obj, np.array([x, y, HEIGHT]))
                - project(self.prev, np.array([x, y, HEIGHT]))
            )
            for x, y in PADS
        )
        print("SEAL", self.name, xyz(self.prev), xyz(obj), gap, flush=True)
        require(
            gap < 0.007 and self.line.active is None, "Lift head outside pad tolerance"
        )
        self.max_gap = gap
        self.max_force = 0.0
        self.line.active = self

    def track(self):
        # The magnet model applies a capped wrench to a dynamic case. Bottles
        # remain separate free rigid bodies supported only by physical contact.
        ref = self.tool()
        obj = read(self.case)
        delta = xyz(ref) - xyz(obj)
        v = self.case.get_velocities()[0]
        dv = (xyz(ref) - xyz(self.prev)) / DT - v[:3]
        self.prev = ref
        angle = Rot.from_matrix(ref[:3, :3] @ obj[:3, :3].T).as_rotvec()
        force = 26000 * delta + 415 * dv + [0, 0, 9.81 * self.mass]
        torque = 680 * angle - 10 * v[3:]
        self.max_gap = max(self.max_gap, float(np.linalg.norm(delta)))
        self.max_force = max(self.max_force, float(np.linalg.norm(force)))
        require(
            self.max_gap < 0.012
            and np.linalg.norm(angle) < 0.075
            and self.max_force < 155,
            f"Magnetic coupling lost {self.max_gap} {angle} {self.max_force} {xyz(obj)} {xyz(ref)}",
        )
        self.case.apply_forces_and_torques_at_pos(
            forces=force[None, :].astype(np.float32),
            torques=torque[None, :].astype(np.float32),
        )

    def carry(self, tote, source, dest, full, phase):
        high = 0.355
        begin = np.r_[source[:2], high]
        phase("Approach")
        self.move(begin, 1.65)
        self.move(source, 1.65)
        self.engage(tote, full)
        phase("Lift")
        self.move(begin, 2.25)
        require(read(tote)[2, 3] > 0.34, "Lift proof failed")
        phase("Transfer")
        self.move(np.r_[dest[:2], high], 3.95)
        phase("Lower")
        self.move(np.array(dest) + [0, 0, 0.001], 2.45)
        self.line.active = None
        self.w.hold(96)
        p = xyz(read(tote))
        print(
            "DELIVERY",
            self.name,
            p,
            "error",
            p - dest,
            "gap",
            self.max_gap,
            "force",
            self.max_force,
            flush=True,
        )
        require(np.linalg.norm(p - dest) < 0.008, "Case off destination")
        phase("Retract")
        self.move(np.r_[dest[:2], high], 1.7)
        self.move(self.park, 1.8)
        return dict(
            max_gap_mm=self.max_gap * 1000,
            max_force_N=self.max_force,
            center_m=p.tolist(),
        )
