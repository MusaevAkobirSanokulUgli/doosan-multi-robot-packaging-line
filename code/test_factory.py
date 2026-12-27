"""Run with Python outside Isaac Sim. The evidence tests use the supplied 42 run."""

import unittest
from pathlib import Path
import json
import numpy as np
from supervisor import Controller
from geometry import (
    queue,
    ROOT,
    SLOTS,
    BAYS,
    FILL,
    BASES,
    HEAD,
    LANE,
    MASTER,
    STACK,
    STACK_Z,
    HEIGHT,
    OUTPUT,
    PICKUP,
    BELT_Z,
    DECK_Z,
    PLACE_R,
    T,
    inv,
    ik,
    fk,
    grip,
)
from case_vision import locate
from vision import register, detect
from replay import frame, replay, verify_slots
from plc import Belt

DATA = ROOT / "results/seed_42"


def fill(cl, number=10):
    for cmd in ["CLAIM_EMPTY", "EMPTY_CLEAR", "BOX_STOPPED"]:
        cl.step(cmd)
    for i in range(number):
        cl.placed(i + 1, True)


class Sequence(unittest.TestCase):
    def setUp(self):
        self.c = Controller()

    def test_skip_empty(self):
        with self.assertRaises(ValueError):
            self.c.step("BOX_STOPPED")

    def test_premature_load(self):
        fill(self.c)
        with self.assertRaises(ValueError):
            self.c.step("EXIT_STOPPED")

    def test_short_box(self):
        fill(self.c, 9)
        with self.assertRaises(ValueError):
            self.c.step("BOX_FULL")

    def test_no_double_confirmation(self):
        fill(self.c, 1)
        with self.assertRaises(ValueError):
            self.c.placed(1, True)

    def test_no_eleventh_slot(self):
        fill(self.c)
        with self.assertRaises(ValueError):
            self.c.placed(11, True)

    def test_no_release_without_arm_clear(self):
        fill(self.c, 9)
        with self.assertRaises(ValueError):
            self.c.placed(10, False)

    def test_handoff_denied(self):
        self.c.step("CLAIM_EMPTY")
        with self.assertRaises(ValueError):
            self.c.step("EMPTY_CLEAR", False)
        self.assertEqual(self.c.owner, "R1")

    def test_latched_fault(self):
        fill(self.c)
        self.c.trip()
        with self.assertRaises(ValueError):
            self.c.step("BOX_FULL")

    def test_no_overlap(self):
        fill(self.c)
        self.c.step("BOX_FULL")
        with self.assertRaises(ValueError):
            self.c.step("CLAIM_EMPTY")

    def test_full_pallet(self):
        for i in range(2):
            fill(self.c)
            for cmd in ["BOX_FULL", "EXIT_STOPPED", "DOCKED"]:
                self.c.step(cmd)
        self.assertEqual(self.c.occupied, [0, 1])
        with self.assertRaises(ValueError):
            self.c.step("CLAIM_EMPTY")

    def test_stop_once(self):
        belt = Belt()
        belt.stop(0.10)
        belt.stop(0.12)
        self.assertEqual(belt.writes, 1)
        self.assertFalse(belt.sample(0.15, True, 0.0))
        self.assertTrue(belt.sample(0.46, True, 0.0))

    def test_stale_ack(self):
        b = Belt()
        b.stop(0.0)
        with self.assertRaises(ValueError):
            b.sample(1.6, False, 12)

    def test_zero_without_ack_is_not_ready(self):
        b = Belt()
        b.stop(0)
        self.assertFalse(b.sample(0.5, False, 0))
        with self.assertRaises(ValueError):
            b.finish(True, True)

    def test_nonfinite_speed(self):
        b = Belt()
        b.stop(0)
        with self.assertRaises(ValueError):
            b.sample(0.1, True, float("nan"))

    def test_lost_ack(self):
        b = Belt()
        b.stop(0)
        b.sample(0.1, True, 0)
        with self.assertRaises(ValueError):
            b.sample(0.2, False, 0)

    def test_restart(self):
        b = Belt()
        b.stop(0.0)
        b.sample(0.1, True, 0.0)
        with self.assertRaises(ValueError):
            b.sample(0.42, True, 3.0)


class Layout(unittest.TestCase):
    def test_queue(self):
        for seed in range(200):
            poses = list(queue(seed, 2))
            self.assertEqual(len(poses), 20)
            last = 0.43
            for i, (p, a) in enumerate(poses):
                x, y, z = p
                self.assertTrue(x - 0.14 > last and x + 0.14 < 8.9)
                last = x + 0.14
                if z > 0.07:
                    self.assertTrue(-0.125 < y - 0.033 and y + 0.033 < 0.185)
                else:
                    for offset in (-0.095, 0.095, 0.135):
                        yt = y + np.sin(a) * offset
                        self.assertTrue(
                            -0.125 < yt - 0.033 * abs(np.cos(a))
                            and yt + 0.033 * abs(np.cos(a)) < 0.185
                        )
            for start in (0, 10):
                self.assertEqual(
                    sum(p[2] > 0.07 for p, _ in poses[start : start + 10]), 5
                )

    def test_two_rows(self):
        self.assertEqual(len(SLOTS), 10)
        for k, p in enumerate(SLOTS):
            self.assertTrue(np.all(abs(p - FILL) + 0.033 < [0.251, 0.163]))
            for other in SLOTS[:k]:
                self.assertGreater(np.linalg.norm(p - other), 0.066)

    def test_bays(self):
        self.assertGreater(abs(BAYS[1][1] - BAYS[0][1]), 0.366)
        for p in BAYS:
            self.assertLess(abs(p[1] + 1.5475) + 0.183, 0.463)

    def test_case_tool_reach(self):
        for i, origin in enumerate(BASES):
            q = [0, 0.18, 1.43, 3.14, -1.45, -1.57]
            points = (
                [
                    (STACK, STACK_Z + 2 * HEIGHT),
                    (STACK, STACK_Z + HEIGHT),
                    ([PICKUP, LANE], BELT_Z),
                ]
                if i == 0
                else [([OUTPUT, LANE], BELT_Z), (BAYS[0], DECK_Z), (BAYS[1], DECK_Z)]
            )
            for p, z in points:
                for h in (0.355, z):
                    target = inv(origin) @ T(
                        [*p, h + HEAD], origin[:3, :3] @ MASTER[:3, :3]
                    )
                    q = ik(target, q)
                    np.testing.assert_allclose(fk(q), target, atol=0.0001)

    def test_pack_reach(self):
        for xy in SLOTS:
            for h in [0.134, 0.453]:
                target = grip([*xy, h], PLACE_R)
                q = ik(target, [0, 0.4, 1.8, 3, 1, -1])
                np.testing.assert_allclose(fk(q), target, atol=0.0001)


class Sensors(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cal = register(*frame(DATA, "board"))
        cls.rgb, cls.d, cls.K = frame(DATA, "1_stack")

    def test_board(self):
        self.assertLess(self.cal.audit["max_3d_mm"], 1.5)
        self.assertGreater(self.cal.audit["held_out"], 5)

    def test_stack_pose(self):
        hit = locate(self.rgb, self.d, self.K, "stack")
        self.assertLess(
            np.linalg.norm(np.array(hit["xyz_m"]) - [*STACK, STACK_Z + 2 * HEIGHT]),
            0.006,
        )

    def test_missing_corner(self):
        image = self.rgb.copy()
        x, y = locate(image, self.d, self.K, "stack")["pixels"][0]
        image[y - 17 : y + 17, x - 17 : x + 17] = 0
        with self.assertRaises(ValueError):
            locate(image, self.d, self.K, "stack")

    def test_case_no_range(self):
        with self.assertRaises(ValueError):
            locate(self.rgb, np.zeros_like(self.d), self.K, "stack")

    def test_case_camera_shape(self):
        with self.assertRaises(ValueError):
            locate(self.rgb[:-1], self.d, self.K, "stack")

    def test_wrong_height(self):
        with self.assertRaises(ValueError):
            locate(self.rgb, self.d - 0.12, self.K, "stack")

    def test_wrong_pallet(self):
        with self.assertRaises(ValueError):
            locate(self.rgb, self.d, self.K, "bay0")

    def test_mixed(self):
        for i, pose in enumerate(["fallen", "upright"], 1):
            self.assertEqual(
                detect(self.cal, *frame(DATA, f"pick_{i:02}"))["pose"], pose
            )

    def test_missing_cap(self):
        for name in ["pick_01", "pick_02"]:
            rgb, d = frame(DATA, name)
            r, g, b = rgb.astype(int).transpose(2, 0, 1)
            rgb[(b - r > 40) & (b - g > 13) & (r < 160)] = 128
            self.assertIsNone(detect(self.cal, rgb, d))

    def test_bottle_depth_loss(self):
        rgb, d = frame(DATA, "pick_01")
        self.assertIsNone(detect(self.cal, rgb, np.zeros_like(d)))


class RunEvidence(unittest.TestCase):
    def test_replay(self):
        audit = replay(DATA)
        self.assertEqual(audit["verified"], 20)
        self.assertEqual(len(audit["boxes"]), 2)

    def test_bays_distinct(self):
        for i in (0, 1):
            key = f"bay{i}"
            rgb, depth, K = frame(DATA, f"{i + 1}_{key}")
            pos = locate(rgb, depth, K, key)["xyz_m"]
            self.assertLess(np.linalg.norm(pos[:2] - BAYS[i]), 0.007)
        # In the last scan the first target is covered by a loaded case.
        with self.assertRaises(ValueError):
            locate(rgb, depth, K, "bay0")

    def test_tip_detected(self):
        box = json.loads((DATA / "metrics.json").read_text())["final"][0]
        box["slots"][4]["upright"] = 0.0
        with self.assertRaises(ValueError):
            verify_slots(box["slots"])

    def test_missing_bottle(self):
        box = json.loads((DATA / "metrics.json").read_text())["final"][0]
        with self.assertRaises(ValueError):
            verify_slots(box["slots"][:-1])

    def test_second_stack_height(self):
        points = [
            locate(*frame(DATA, f"{k}_stack"), "stack")["xyz_m"][2] for k in (1, 2)
        ]
        self.assertAlmostEqual(points[0] - points[1], HEIGHT, delta=0.003)


if __name__ == "__main__":
    unittest.main(verbosity=2)
