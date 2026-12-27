"""M1013 and two independently driven prismatic jaws."""

from geometry import *
import os
from pxr import UsdGeom, UsdPhysics, Gf, PhysxSchema, UsdShade
from isaacsim.core.api import World
from isaacsim.core.prims import Articulation, XFormPrim, RigidPrim
from isaacsim.core.utils.stage import add_reference_to_stage
from isaacsim.core.utils.types import ArticulationAction
from station import arm, factory
import omni.usd
from pxr import UsdLux


DT = 1 / 240
HOME = ik(MASTER, [0, 0.12, 1.32, 3.14, -1.7, 0])


def quat(R):
    return np.roll(Rot.from_matrix(R).as_quat(), 1)


def orient(R):
    return Gf.Quatf(*map(float, quat(R)))


def read(prim):
    pos, q = prim.get_world_poses()
    return T(pos[0], Rot.from_quat(np.roll(q[0], -1)).as_matrix())


def shape(stage, path, p, size, color, kind="Cube", R=None):
    s = getattr(UsdGeom, kind).Define(stage, path)
    if kind == "Cube":
        s.CreateSizeAttr(1.0)
    else:
        s.CreateRadiusAttr(0.5)
        s.CreateHeightAttr(1.0)
    s.AddTranslateOp().Set(Gf.Vec3d(*map(float, p)))
    if R is not None:
        s.AddOrientOp().Set(orient(R))
    s.AddScaleOp().Set(Gf.Vec3f(*map(float, size)))
    s.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    return s.GetPrim()


def friction(stage):
    m = UsdShade.Material.Define(stage, "/World/GripMaterial")
    a = UsdPhysics.MaterialAPI.Apply(m.GetPrim())
    a.CreateStaticFrictionAttr(1.25)
    a.CreateDynamicFrictionAttr(0.95)
    a.CreateRestitutionAttr(0.0)
    return m


def bind(p, m):
    UsdShade.MaterialBindingAPI.Apply(p).Bind(
        m, UsdShade.Tokens.strongerThanDescendants, "physics"
    )


def body_hull(stage, path):
    # Regular 48-sided contact shell. Flat end caps give stable side and base contact.
    n = 48
    ring = [
        (0.033 * np.cos(a), 0.033 * np.sin(a))
        for a in (np.arange(n) + 0.5) * 2 * np.pi / n
    ]
    pts = [(float(x), float(y), z) for z in [-0.095, 0.095] for x, y in ring]
    mesh = UsdGeom.Mesh.Define(stage, path + "/ContactShell")
    mesh.CreatePointsAttr(pts)
    triangles = []
    for k in range(n):
        j = (k + 1) % n
        triangles.extend([k, j, j + n, k, j + n, k + n])
    for k in range(1, n - 1):
        triangles.extend([0, k + 1, k, n, n + k, n + k + 1])
    mesh.CreateFaceVertexIndicesAttr(triangles)
    mesh.CreateFaceVertexCountsAttr([3] * (len(triangles) // 3))
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateVisibilityAttr("invisible")
    UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr(
        "convexHull"
    )
    return mesh.GetPrim()


def bottle(stage, p, m, i, yaw):
    path = f"/World/Bottle_{i:02}"
    root = UsdGeom.Xform.Define(stage, path)
    root.AddTranslateOp().Set(Gf.Vec3d(*map(float, p)))
    root.AddOrientOp().Set(
        orient(rot("z", yaw) @ rot("y", 0 if p[2] > 0.07 else np.pi / 2))
    )
    UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())
    PhysxSchema.PhysxRigidBodyAPI.Apply(root.GetPrim()).CreateAngularDampingAttr(18.0)
    PhysxSchema.PhysxRigidBodyAPI.Apply(root.GetPrim()).CreateSleepThresholdAttr(0.0)
    PhysxSchema.PhysxContactReportAPI.Apply(root.GetPrim()).CreateThresholdAttr().Set(
        0.0
    )

    UsdPhysics.MassAPI.Apply(root.GetPrim()).CreateMassAttr(0.115)
    for name, z, d, h, col in [
        ("Body", 0, 0.066, 0.19, (0.93, 0.105, 0.015)),
        ("Shoulder", 0.1, 0.055, 0.011, (0.93, 0.105, 0.015)),
        ("Neck", 0.113, 0.033, 0.017, (0.93, 0.105, 0.015)),
        ("Cap", 0.128, 0.037, 0.014, (0.035, 0.10, 0.21)),
    ]:
        prim = shape(stage, path + "/" + name, [0, 0, z], [d, d, h], col, "Cylinder")
        if name == "Body":
            prim = body_hull(stage, path)
        UsdPhysics.CollisionAPI.Apply(prim)
        bind(prim, m)
        PhysxSchema.PhysxCollisionAPI.Apply(prim).CreateContactOffsetAttr(0.001)
    return path


from pxr import PhysicsSchemaTools
from omni.physx import get_physx_simulation_interface
from functools import lru_cache

F = "/World/Doosan/flange_link"
OPEN = 0.048
CLOSED = 0.030


@lru_cache(None)
def path(k):
    return str(PhysicsSchemaTools.intToSdfPath(k))


def tool(s, m):
    silver = (0.46, 0.55, 0.63)
    dark = (0.035, 0.055, 0.075)
    teal = (0.01, 0.51, 0.48)

    def part(root, n, p, d, col, solid=False, R=None, kind="Cube"):
        b = shape(s, root + "/" + n, p, d, col, kind, R)
        if solid:
            UsdPhysics.CollisionAPI.Apply(b)
            PhysxSchema.PhysxCollisionAPI.Apply(b).CreateContactOffsetAttr(0.0006)
            bind(b, m)

    part(F, "Adapter", [0, 0, 0.012], [0.079, 0.079, 0.024], silver, kind="Cylinder")
    part(F, "Drive", [0, 0, 0.045], [0.118, 0.059, 0.042], dark, True)
    part(F, "Cover", [0, 0, 0.042], [0.122, 0.062, 0.024], silver)
    part(F, "Track", [0, 0, 0.067], [0.119, 0.052, 0.008], dark)
    part(F, "Signal", [0, 0, 0.043], [0.043, 0.063, 0.008], teal)
    for i, sign in enumerate([1, -1]):
        b = "/World/Doosan/" + ["Left", "Right"][i]
        p = UsdGeom.Xform.Define(s, b).GetPrim()
        rest = fk(np.zeros(6)) @ T([sign * OPEN, 0, TCP])
        UsdGeom.Xformable(p).AddTranslateOp().Set(Gf.Vec3d(*xyz(rest)))
        UsdGeom.Xformable(p).AddOrientOp().Set(orient(rest[:3, :3]))
        UsdPhysics.RigidBodyAPI.Apply(p)
        mass = UsdPhysics.MassAPI.Apply(p)
        mass.CreateMassAttr(0.115)
        mass.CreateCenterOfMassAttr(Gf.Vec3f(sign * 0.006, 0, -0.036))
        mass.CreateDiagonalInertiaAttr(Gf.Vec3f(0.00017, 0.00015, 0.00005))
        j = UsdPhysics.PrismaticJoint.Define(s, "/World/Doosan/" + HAND[i])
        j.CreateBody0Rel().SetTargets([F])
        j.CreateBody1Rel().SetTargets([b])
        j.CreateLocalPos0Attr(Gf.Vec3f(0, 0, TCP))
        j.CreateAxisAttr("X")
        j.CreateLowerLimitAttr(0.021 if sign > 0 else -0.054)
        j.CreateUpperLimitAttr(0.054 if sign > 0 else -0.021)
        dr = UsdPhysics.DriveAPI.Apply(j.GetPrim(), "linear")
        dr.CreateStiffnessAttr(8000.0)
        dr.CreateDampingAttr(56.0)
        dr.CreateMaxForceAttr(36.0)
        dr.CreateTargetPositionAttr(OPEN * sign)
        part(b, "Carriage", [sign * 0.002, 0, -0.082], [0.021, 0.048, 0.018], dark)
        part(b, "Blade", [sign * 0.007, 0, -0.033], [0.009, 0.038, 0.097], silver, True)
        part(b, "Stripe", [sign * 0.0116, 0, -0.049], [0.0006, 0.026, 0.009], teal)
        part(b, "Plate", [sign * 0.006, 0, -0.001], [0.009, 0.052, 0.043], dark)
        # Two tangent faces at +/-24 deg on each jaw centre the cylindrical body.
        for k, side in enumerate([-1, 1]):
            a = np.deg2rad(side * 24)
            part(
                b,
                "Pad" + str(k),
                [sign * (0.0355 * np.cos(a) - 0.033), 0, 0.0355 * np.sin(a)],
                [0.005, 0.052, 0.021],
                (0.04, 0.10, 0.105),
                True,
                rot("y", -sign * a),
            )


class Cell:
    def __init__(self, seed, lots=2, fixture=False):
        self.w = World(
            stage_units_in_meters=1.0,
            physics_dt=DT,
            rendering_dt=1 / 30,
            backend="numpy",
        )
        self.stage = s = omni.usd.get_context().get_stage()
        UsdLux.DomeLight.Define(s, "/World/Sky").CreateIntensityAttr(1350)
        arm(s)
        for name in ARM:
            d = UsdPhysics.DriveAPI.Apply(
                s.GetPrimAtPath("/World/Doosan/" + name), "angular"
            )
            d.CreateStiffnessAttr(4500)
            d.CreateDampingAttr(45)
            d.CreateMaxForceAttr(1700)
        phys = PhysxSchema.PhysxArticulationAPI.Apply(s.GetPrimAtPath("/World/Doosan"))
        phys.CreateSolverPositionIterationCountAttr(32)
        phys.CreateSolverVelocityIterationCountAttr(8)
        phys.CreateEnabledSelfCollisionsAttr(False)
        m = friction(s)
        tool(s, m)
        self.motor = factory(s, shape, bind, m)
        self.robot = self.w.scene.add(Articulation("/World/Doosan", name="m1013"))
        from logistics import Line

        self.line_system = Line(self, m, fixture)
        self.feed = (
            list(queue(seed, lots))
            if not fixture
            else [([*xy, 0.095], 0.0) for xy in SLOTS]
        )
        self.bs = [
            self.w.scene.add(RigidPrim(bottle(s, p, m, i, a), name=f"b{i}"))
            for i, (p, a) in enumerate(self.feed)
        ]
        self.f = XFormPrim(F, name="flange")
        self.hook = None
        self.step = 0
        self.index = 0
        self.touch = 0
        self.history = []
        self.sub = get_physx_simulation_interface().subscribe_contact_report_events(
            self.report
        )

    def report(self, headers, contacts):
        for h in headers:
            a, b = path(h.actor0), path(h.actor1)
            obj = f"/World/Bottle_{self.index:02}"
            if obj not in (a, b):
                continue
            other = b if a == obj else a
            if any(
                contacts[k].separation <= 0.0002
                for k in range(
                    h.contact_data_offset, h.contact_data_offset + h.num_contact_data
                )
            ):
                if other == "/World/Doosan/Left":
                    self.touch |= 1
                if other == "/World/Doosan/Right":
                    self.touch |= 2

    @property
    def b(self):
        return self.bs[self.index]

    def start(self):
        self.w.reset()
        names = self.robot.dof_names
        print("DOF", names)
        self.ids = np.array([names.index(n) for n in ARM + HAND])
        self.q = np.r_[HOME, OPEN, -OPEN]
        self.robot.set_joint_positions(self.q[None, :], joint_indices=self.ids)
        self.line_system.reset()
        self.hold(144)
        print(
            "POSE",
            xyz(read(self.f)),
            xyz(read(self.b)),
            self.robot.get_joint_positions()[0, self.ids],
        )

    def hold(self, n):
        self.move(self.q[:6], self.q[6], n)

    def move(self, arm, gap, n):
        start = self.q.copy()
        goal = np.r_[arm, gap, -gap]
        for k in range(n):
            u = (k + 1) / n
            u = u * u * (3 - 2 * u)
            self.command(start + (goal - start) * u)

    def command(self, q):
        self.q = q
        self.robot.set_joint_position_targets(self.q[None, :], joint_indices=self.ids)
        self.touch = 0
        self.line_system.step()
        self.w.step(render=False)
        self.step += 1
        self.history.append(self.touch)
        if self.hook:
            self.hook(self)

    def line(self, target, n):
        # Cartesian interpolation via evenly spaced IK knots, smooth time law.
        start = fk(self.q[:6])
        assert np.max(abs(start[:3, :3] - target[:3, :3])) < 0.001
        qs = [self.q.copy()]
        for u in np.linspace(0, 1, 9)[1:]:
            pose = T(xyz(start) * (1 - u) + xyz(target) * u, target[:3, :3])
            qs.append(np.r_[ik(pose, qs[-1][:6]), self.q[6:]])
        from scipy.interpolate import CubicSpline

        interp = CubicSpline(np.linspace(0, 1, 9), qs)
        for u in np.linspace(0, 1, n + 1)[1:]:
            self.command(interp(u * u * (3 - 2 * u)))
