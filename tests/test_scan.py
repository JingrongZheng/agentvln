import unittest
from types import SimpleNamespace as Obj
from unittest.mock import AsyncMock, patch

import numpy as np

from agentvln.backends.go2 import Trial
from agentvln.contracts import encode

from .test_go2 import state

try:
    from agentvln.scan import ScanRoute, sample_curve
    from agentvln.scan_ros import cloud_xyz
except ModuleNotFoundError as e:
    if e.name != "scipy":
        raise
    raise unittest.SkipTest("Install .[scan] for SCAN trajectory tests") from e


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
    def test_replacement_and_safety(self):
        route = ScanRoute()
        route.begin(1000, 1)
        route.receive(curve(), 1.1, 1200)
        pose = (0, 0, 0)
        path = route.path(1.2, pose, 0.3)
        self.assertGreater(path[:, 1].max(), 0.13)
        self.assertAlmostEqual(path[-1, 0], 1.0)
        for now, position in [(1.2, (9, 0, 0)), (3, pose)]:
            with self.assertRaises(ValueError):
                route.path(now, position, 0.3)
        route.begin(2000, 3)
        route.receive(curve(), 3.1, 2200)
        self.assertIsNone(route.path(3.2, pose, 0.3))
        with self.assertRaises(ValueError):
            route.path(4, pose, 0.3)
        msg = curve(2000)
        msg.emergency = True
        route.receive(msg, 4, 2200)
        route.receive(curve(2000), 4, 2200)
        with self.assertRaisesRegex(ValueError, "emergency"):
            route.path(4, pose, 0.3)

    def test_late_first_plan(self):
        route = ScanRoute()
        route.begin(1000, 1)
        route.receive(curve(), 1.81, 1200)
        with self.assertRaisesRegex(ValueError, "timeout"):
            route.path(1.82, (0, 0, 0), 0.3)

    def test_bad_spline_and_stairs(self):
        msg = curve()
        msg.pos_pts[-1].z = 0.7
        self.assertAlmostEqual(sample_curve(msg)[-1, 2], 0.7)
        route = ScanRoute()
        route.begin(1000, 1)
        route.receive(msg, 1, 1200)
        with self.assertRaisesRegex(ValueError, "non-level"):
            route.path(1.1, (0, 0, 0), 0.3)
        msg.knots[5] = float("nan")
        with self.assertRaises(ValueError):
            sample_curve(msg)

    def test_cloud_transform(self):
        msg = Obj(
            header=Obj(frame_id="utlidar_lidar"),
            height=1,
            width=2,
            is_bigendian=False,
            fields=[Obj(name=k, offset=i * 4, datatype=7, count=1) for i, k in enumerate("xyz")],
            point_step=12,
            data=np.array([[0, 0, 0], [1, 0, 0]], dtype="<f4").tobytes(),
        )
        pose = Obj(position=Obj(x=2, y=3, z=0.3), orientation=Obj(x=0, y=0, z=1, w=1))
        np.testing.assert_allclose(cloud_xyz(msg, pose, lambda x: x), [[2, 4, 0.3]])

    async def test_planner_mismatch_prevents_arm(self):
        socket = AsyncMock()
        socket.recv.return_value = encode(state(owned=False, busy=False))
        with patch("agentvln.backends.go2.connect", new=AsyncMock(return_value=socket)):
            with self.assertRaises(RuntimeError):
                await Trial("scan").start()
        self.assertEqual(socket.send.await_count, 1)
