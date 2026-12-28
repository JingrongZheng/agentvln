"""Eight-point engineering acceptance suite for the 6-DoF Ego -> Odom -> SCAN async pipeline."""

import math
import sys
import threading
import time
import unittest
from types import SimpleNamespace as Obj
from unittest.mock import AsyncMock, Mock, patch

import numpy as np

from agentvln.backends.go2 import Go2
from agentvln.contracts import Call, Observation, Picture
from agentvln.scan import ScanNavigator
from tests.test_scan import curve, stamp


def _make_nav():
    nav = ScanNavigator()
    node = Mock()
    node.count_publishers.return_value = 1
    clock = node.get_clock.return_value.now.return_value
    clock.to_msg.return_value = stamp(1_000_000)
    clock.nanoseconds = 1_000_200
    pub = node.create_publisher.return_value
    pub.get_subscription_count.return_value = 1
    modules = {
        "scan_planner_msgs.msg": Obj(Bspline=curve, TrackedCommand=Obj),
        "geometry_msgs.msg": Obj(PoseStamped=lambda: Obj(pose=Obj(position=Obj(), orientation=Obj()))),
        "nav_msgs.msg": Obj(Odometry=Obj, Path=lambda: Obj(poses=[], header=Obj())),
        "std_msgs.msg": Obj(Header=Obj),
    }
    guard = threading.Lock()
    with patch.dict(sys.modules, modules):
        nav.attach(node, guard)
        odom_cb, cmd_cb, plan_cb, ready_cb = [c.args[2] for c in node.create_subscription.call_args_list]
    ready_cb(Obj(frame_id="odom", stamp=stamp(1_000_150)))
    return nav, node, pub, modules, odom_cb, cmd_cb, plan_cb, ready_cb


def _push_pose(nav, t_mono, xyz, rpy=(0.0, 0.0, 0.0)):
    r, p, y = rpy
    cr, sr = math.cos(r / 2), math.sin(r / 2)
    cp, sp = math.cos(p / 2), math.sin(p / 2)
    cy, sy = math.cos(y / 2), math.sin(y / 2)
    q = (
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    )
    nav.odom_t = t_mono
    nav.pose_history.append((t_mono, xyz, q))


class AcceptanceTests(unittest.IsolatedAsyncioTestCase):
    def test_1_stationary_3d_pixel_goal(self):
        """[1] Stationary Pixel Goal 3D localization."""
        nav, _, pub, modules, *_ = _make_nav()
        t0 = time.monotonic()
        _push_pose(nav, t0, (1.0, 2.0, 0.30), (0.0, 0.0, 0.0))
        with patch.dict(sys.modules, modules):
            err = nav.submit({"frame": t0, "forward": 1.2, "left": -0.3, "up": -0.30}, t0)
        self.assertEqual(err, "")
        self.assertEqual(nav.goal, [2.2, 1.7, 0.0])

    def test_2_forward_motion_during_inference_preserves_world_goal(self):
        """[2] Moving forward during VLM inference keeps static target world XYZ invariant."""
        nav, _, _, modules, *_ = _make_nav()
        t0 = time.monotonic()
        _push_pose(nav, t0, (0.0, 0.0, 0.30))
        # Robot moves forward +0.6 m while VLM thinks for 2.0 s
        _push_pose(nav, t0 + 2.0, (0.6, 0.0, 0.30))
        nav.sensor_t = t0 + 2.0
        with patch.dict(sys.modules, modules):
            err = nav.submit({"frame": t0, "forward": 1.5, "left": 0.0, "up": -0.30}, t0 + 2.0)
        self.assertEqual(err, "")
        # World target MUST remain X=1.5 (not 0.6 + 1.5 = 2.1!)
        self.assertEqual(nav.goal, [1.5, 0.0, 0.0])

    def test_3_turning_during_inference_preserves_physical_target(self):
        """[3] Turning during VLM inference still maps historical pixel to original physical target."""
        nav, _, _, modules, *_ = _make_nav()
        t0 = time.monotonic()
        # Capture frame at yaw=0 facing +X; robot then turns 90 deg to face +Y during inference
        _push_pose(nav, t0, (0.0, 0.0, 0.30), (0.0, 0.0, 0.0))
        _push_pose(nav, t0 + 0.1, (0.0, 0.0, 0.30), (0.0, 0.0, 0.05))
        _push_pose(nav, t0 + 1.5, (0.0, 0.0, 0.30), (0.0, 0.0, math.pi / 2))
        nav.sensor_t = t0 + 1.5
        with patch.dict(sys.modules, modules):
            err = nav.submit({"frame": t0, "forward": 1.4, "left": 0.0, "up": -0.30}, t0 + 1.5)
        self.assertEqual(err, "")
        # Still maps to (1.4, 0.0, 0.0) along original +X heading!
        self.assertEqual(nav.goal, [1.4, 0.0, 0.0])

    async def test_4_inference_latency_over_1_5s_succeeds(self):
        """[4] Valid SCAN nav request with >1.5s latency (e.g. 3.0s) executes normally."""
        env = Go2(live=True, planner="scan")
        env.depth = np.full((480, 640), 1.2, dtype=np.float32)
        env.k = {"fx": 600.0, "fy": 600.0, "cx": 320.0, "cy": 240.0}
        env.seq = 10
        t_capture = time.monotonic() - 3.0  # 3.0s VLM inference latency
        obs = Observation("go2-1", t_capture, {"x": 0, "y": 0, "yaw": 0}, {}, (Picture("front", b"x"),), {})
        env.obs = obs
        env.trial = Mock(planner="scan")
        env.trial.send = AsyncMock(
            side_effect=[
                {"seq": 10, "resting": False, "action": None, "clear": []},
                {"seq": 11, "action": "nav", "reason": "导航中", "goal": [1.2, 0.0, 0.0]},
            ]
        )
        res = await env.execute(Call("goto_pixel", {"source": "go2-1", "view": "front", "u": 0.5, "v": 0.6}, "c1"), obs)
        self.assertEqual(res.data["status"], "accepted")

    async def test_5_continue_does_not_halt_or_republish(self):
        """[5] `continue` keeps current motion running without halting or republishing."""
        env = Go2(live=True, planner="scan")
        obs = Observation("go2-1", time.monotonic(), {"x": 0, "y": 0, "yaw": 0}, {}, (Picture("front", b"x"),), {})
        env.obs = obs
        env.trial = Mock(planner="scan")
        env.trial.send = AsyncMock(return_value={"action": "nav", "goal": [1.5, 0.0, 0.0], "reason": "导航中"})
        env.halt = AsyncMock()
        res = await env.execute(Call("continue", {}, "c2"), obs)
        self.assertEqual(res.data["status"], "continuing")
        env.halt.assert_not_awaited()
        env.trial.send.assert_awaited_once_with("ping")

    def test_6_new_goal_replaces_old_and_ignores_stale_command(self):
        """[6] New goal replaces old goal; stale TrackedCommand from old token is ignored."""
        nav, node, _, modules, _, cmd_cb, plan_cb, _ = _make_nav()
        t0 = time.monotonic()
        _push_pose(nav, t0, (0.0, 0.0, 0.30))
        nav.sensor_t = t0
        with patch.dict(sys.modules, modules):
            self.assertEqual(nav.submit({"frame": t0, "forward": 1.0, "left": 0.0, "up": -0.30}, t0), "")
            plan_cb(curve(1_000_000))
            # Replace with second goal (new token 2_000_000)
            clock = node.get_clock.return_value.now.return_value
            clock.to_msg.return_value = stamp(2_000_000)
            clock.nanoseconds = 2_000_200
            self.assertEqual(nav.submit({"frame": t0, "forward": 1.5, "left": 0.0, "up": -0.30}, t0 + 0.05), "")
            plan_cb(curve(2_000_000))
            # Stale command from old token 1_000_000 must be ignored
            stale_cmd = Obj(
                request_stamp=stamp(1_000_000),
                start_time=stamp(1_000_100),
                stamp=stamp(2_000_190),
                velocity=Obj(linear=Obj(x=0.25, y=0.0), angular=Obj(z=0.0)),
            )
            cmd_cb(stale_cmd)
            self.assertIsNone(nav.command)

    def test_7_early_arrival_stops_and_waits(self):
        """[7] Robot arriving early at 3D target stops cleanly and waits for next decision."""
        nav, _, _, modules, *_ = _make_nav()
        t0 = time.monotonic()
        _push_pose(nav, t0, (0.0, 0.0, 0.30))
        nav.sensor_t = t0
        with patch.dict(sys.modules, modules):
            self.assertEqual(nav.submit({"frame": t0, "forward": 1.0, "left": 0.0, "up": -0.30}, t0), "")
        # Robot reaches (1.0, 0.0, z_body=0.30) above ground target (1.0, 0.0, 0.0)
        _push_pose(nav, t0 + 0.1, (1.0, 0.0, 0.30))
        nav.sensor_t = t0 + 0.1
        vel, reason = nav.step(t0 + 0.1)
        self.assertIsNone(vel)
        self.assertIn("已到达", reason)

    def test_8_unified_6dof_pipeline_flat_and_stairs(self):
        """[8] Unified 6-DoF transform works identically on flat ground, upstairs, and downstairs."""
        nav, node, _, modules, *_ = _make_nav()
        t0 = time.monotonic()
        # Upstairs: 30 deg nose up (pitch = -pi/6)
        _push_pose(nav, t0, (2.0, 0.0, 1.30), (0.0, -math.pi / 6, 0.0))
        nav.sensor_t = t0
        with patch.dict(sys.modules, modules):
            err_up = nav.submit({"frame": t0, "forward": 1.0, "left": 0.0, "up": 0.0}, t0)
        self.assertEqual(err_up, "")
        self.assertAlmostEqual(nav.goal_3d[2], 1.30 + 0.50, places=3)

        # Downstairs: 25 deg nose down (pitch = +25 deg)
        clock = node.get_clock.return_value.now.return_value
        clock.to_msg.return_value = stamp(3_000_000)
        clock.nanoseconds = 3_000_200
        _push_pose(nav, t0 + 0.1, (2.0, 0.0, -1.00), (0.0, math.radians(25), 0.0))
        nav.sensor_t = t0 + 0.1
        with patch.dict(sys.modules, modules):
            err_dn = nav.submit({"frame": t0 + 0.1, "forward": 1.0, "left": 0.0, "up": 0.0}, t0 + 0.1)
        self.assertEqual(err_dn, "")
        self.assertAlmostEqual(nav.goal_3d[2], -1.00 - math.sin(math.radians(25)), places=3)


if __name__ == "__main__":
    unittest.main()
