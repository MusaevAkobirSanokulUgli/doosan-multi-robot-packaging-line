"""Dorsal wrist camera. These visual dimensions are estimates in metres."""

from geometry import *
from pxr import UsdGeom, UsdShade, Gf, Sdf

SILVER = (0.51, 0.55, 0.59)
GREY = (0.31, 0.36, 0.405)
BLACK = (0.012, 0.017, 0.024)
FLANGE = "/World/Doosan/flange_link"


def bracket(stage, shape, case):
    # Stationary with respect to the flange, never a world-space tracking camera.
    # Reuse the dorsal camera mount. The beam extends along local +Y
    # and the long camera axis runs parallel to the jaw travel.
    p = FLANGE + "/DorsalBracket/"
    a = mount(case)
    x, y, z = xyz(a) - a[:3, 2] * 0.026
    assert abs(x) < 1e-8 and y > 0.06
    shape(stage, p + "Clamp", [0, 0.036, 0.013], [0.041, 0.016, 0.024], GREY)
    shape(
        stage,
        p + "Spar",
        [0, (y + 0.038) / 2, 0.013],
        [0.023, y - 0.038, 0.021],
        SILVER,
    )
    shape(
        stage,
        p + "Seat",
        [0, y, (z + 0.010) / 2],
        [0.046, 0.024, z - 0.010 + 0.006],
        GREY,
    )
    for i, v in enumerate([0.048, y - 0.020]):
        shape(
            stage,
            p + "Screw" + str(i),
            [0, v, 0.024],
            [0.0055, 0.0055, 0.0016],
            BLACK,
            "Cylinder",
        )
    # 91 mm RGB-D housing. The coordinate origin is the centre optical aperture.
    p = FLANGE + "/RGBD/"
    shape(stage, p + "Housing", [0, 0, -0.0145], [0.091, 0.026, 0.026], SILVER)
    shape(stage, p + "Face", [0, 0, -0.0017], [0.088, 0.023, 0.0024], BLACK)
    for i, u in enumerate([-0.034, 0, 0.034]):
        shape(
            stage,
            p + "Bezel" + str(i),
            [u, 0, -0.0006],
            [0.014, 0.014, 0.001],
            GREY,
            "Cylinder",
        )
        shape(
            stage,
            p + "Lens" + str(i),
            [u, 0, -0.00015],
            [0.010, 0.010, 0.0003],
            (0.01, 0.023, 0.052),
            "Cylinder",
        )
    shape(
        stage,
        p + "IR",
        [-0.018, 0, -0.0003],
        [0.007, 0.007, 0.0004],
        (0.05, 0.047, 0.073),
        "Cylinder",
    )
    shape(
        stage,
        p + "Power",
        [0.020, 0.004, -0.0003],
        [0.002, 0.002, 0.0004],
        (0.05, 0.83, 0.32),
        "Cylinder",
    )
