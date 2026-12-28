import math
import unittest
from types import SimpleNamespace as Obj
from unittest.mock import AsyncMock, patch

import numpy as np

from agentvln.backends.go2 import Go2, Trial, sample
from agentvln.contracts import encode
from agentvln.scan import ScanNavigator, ScanRoute, goal_in_odom_6dof, sample_curve, shape_velocity
from agentvln.scan_ros import filter_world_self_points, lidar_pose_from_body

from .test_go2 import state


def stamp(ns):
    return Obj(sec=ns // 10**9, nanosec=ns % 10**9)


def curve(token=1000):
    return Obj(
        request_stamp=stamp(token),
        start_time=stamp(token + 100),
        order=3,
        emergency=False,
        knots=[0.0, 0.0, 0.0, 0.0, 3.0, 3.0, 3.0, 3.0],
        pos_pts=[Obj(x=x, y=y, z=0.3) for x, y in [(0, 0), (0.35, 0.2), (0.65, 0.2), (1, 0)]],
    )


class ScanTests(unittest.IsolatedAsyncioTestCase):
    def test_replacement_and_safety_and_full_ttl(self):
        route = ScanRoute()
        route.begin(1000, 1.0)
        route.receive(curve(), 1.1, 1200)
        pose = (0.0, 0.0, 0.3)
        # Valid at t=3.0s (duration is 3.0s, no artificial 1.5s cap!)
        xyz = route.check(3.0, pose)
        self.assertAlmostEqual(xyz[-1, 0], 1.0)
        # Expired after 4.2s, or off-path at (9, 0, 0.3)
        for now, position in [(1.2, (9.0, 0.0, 0.3)), (4.5, pose)]:
            with self.assertRaises(ValueError):
                route.check(now, position)
        route.begin(2000, 5.0)
        route.receive(curve(), 5.1, 2200)
        self.assertIsNone(route.check(5.2, pose))
        with self.assertRaises(ValueError):
            route.check(6.0, pose)
        msg = curve(2000)
        msg.emergency = True
        route.receive(msg, 6.0, 2200)
        route.receive(curve(2000), 6.0, 2200)
        with self.assertRaisesRegex(ValueError, "emergency"):
            route.check(6.0, pose)

    def test_late_first_plan(self):
        route = ScanRoute()
        route.begin(1000, 1.0)
        route.receive(curve(), 1.81, 1200)
        with self.assertRaisesRegex(ValueError, "timeout"):
            route.check(1.82, (0.0, 0.0, 0.3))

    def test_3d_stair_spline_accepted_and_nan_rejected(self):
        msg = curve()
        msg.pos_pts[-1].z = 0.7  # +0.40 m upstairs climb
        self.assertAlmostEqual(sample_curve(msg)[-1, 2], 0.7)
        route = ScanRoute()
        route.begin(1000, 1.0)
        route.receive(msg, 1.0, 1200)
        xyz = route.check(1.1, (0.0, 0.0, 0.3))
        self.assertAlmostEqual(xyz[-1, 2], 0.7)
        msg.knots[5] = float("nan")
        with self.assertRaises(ValueError):
            sample_curve(msg)

    def test_goal_in_odom_6dof_with_stair_pitch(self):
        # Nose pitched UP by 30 deg (negative pitch around +Y in ROS FLU frame: pitch = -pi/6)
        pitch = -math.pi / 6
        q = (0.0, math.sin(pitch / 2), 0.0, math.cos(pitch / 2))
        # Point 1.0m directly ahead in base_link -> rises by sin(30°)=0.5m in world Z!
        gx, gy, gz = goal_in_odom_6dof((1.0, 2.0, 0.30), q, (1.0, 0.0, 0.0))
        self.assertAlmostEqual(gx, 1.0 + math.cos(math.pi / 6), places=5)
        self.assertAlmostEqual(gy, 2.0, places=5)
        self.assertAlmostEqual(gz, 0.30 + 0.50, places=5)

    def test_lidar_pose_from_body_reflects_pitch(self):
        pitch = -math.pi / 6  # 30 deg nose up
        q = (0.0, math.sin(pitch / 2), 0.0, math.cos(pitch / 2))
        s_pos, _ = lidar_pose_from_body((0.0, 0.0, 0.30), q)
        # Front-mounted L2 (x=+0.28216m) must be ~0.141m higher than base_link when pitched up 30 deg
        self.assertAlmostEqual(s_pos[2], 0.30 + 0.28216 * 0.5, places=4)

    def test_standalone_scan_navigator_and_go2_disables_step(self):
        nav = ScanNavigator()
        self.assertEqual(nav.planner, "scan")
        self.assertEqual(type(nav).__mro__, (ScanNavigator, object))
        # trial.py calls nav.observe(d, now)
        nav.observe({}, 1.0)
        # 3D arrival: base_link at z=0.30 directly above ground goal z=0.00 must count as arrived!
        self.assertTrue(nav._arrived((1.0, 0.0, 0.30), (1.0, 0.0, 0.0)))
        self.assertFalse(nav._arrived((1.0, 0.0, 0.30), (1.5, 0.0, 0.0)))
        # Tight pose-frame interpolation & 0.15s tolerance
        nav.pose_history.append((10.0, (0.0, 0.0, 0.3), (0.0, 0.0, 0.0, 1.0)))
        nav.pose_history.append((10.1, (0.1, 0.0, 0.3), (0.0, 0.0, 0.0, 1.0)))
        matched = nav._pose_at(10.05)
        self.assertIsNotNone(matched)
        self.assertAlmostEqual(matched[1][0], 0.05, places=5)
        self.assertIsNone(nav._pose_at(10.5))
        env = Go2(live=True, planner="scan")
        self.assertNotIn("step", env.capabilities)
        self.assertIn("continue", env.capabilities)
        self.assertIn("goto_pixel", env.capabilities)

    def test_shape_velocity_go2_effective_bounds(self):
        self.assertEqual(shape_velocity(0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
        self.assertEqual(shape_velocity(0.02, 0.0, 0.02), (0.0, 0.0, 0.0))
        self.assertEqual(shape_velocity(0.08, 0.0, 0.0), (0.30, 0.0, 0.0))
        self.assertEqual(shape_velocity(0.10, 0.0, -0.08), (0.30, 0.0, -0.20))
        self.assertEqual(shape_velocity(0.0, 0.0, 0.55), (0.0, 0.0, 0.50))
        with self.assertRaises(ValueError):
            shape_velocity(-0.1, 0.0, 0.0)
        with self.assertRaises(ValueError):
            shape_velocity(0.1, 0.2, 0.0)

    def test_3d_sample_allows_stair_height_in_scan_mode(self):
        depth = np.full((480, 640), 1.2, dtype=np.float32)
        k = {"fx": 600.0, "fy": 600.0, "cx": 320.0, "cy": 240.0}
        args = {"u": 0.5, "v": 0.5}
        self.assertIsNone(sample(depth, k, 0.30, args, ground=True))
        pt = sample(depth, k, 0.30, args, ground=False)
        self.assertIsNotNone(pt)
        self.assertIn("base_z", pt)
        self.assertGreater(pt["height"], 0.1)

    def test_filter_world_self_points(self):
        pose = Obj(position=Obj(x=1.0, y=2.0, z=0.3))
        pts = np.array([[1.1, 2.0, 0.3], [2.5, 2.0, 0.5]], dtype=np.float32)
        filtered = filter_world_self_points(pts, pose)
        np.testing.assert_allclose(filtered, [[2.5, 2.0, 0.5]])

    async def test_planner_mismatch_prevents_arm(self):
        socket = AsyncMock()
        socket.recv.return_value = encode(state(owned=False, busy=False))
        with patch("agentvln.backends.go2.connect", new=AsyncMock(return_value=socket)):
            with self.assertRaises(RuntimeError):
                await Trial("scan").start()
        self.assertEqual(socket.send.await_count, 1)
