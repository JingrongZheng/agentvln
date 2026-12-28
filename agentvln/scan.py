"""SCAN Mode 3 reference provider for the pinned Go2-SkyDive bridge."""

import math
import time

import numpy as np
from scipy.interpolate import BSpline

NS = "/agentvln_scan/"


def nanos(stamp):
    return stamp.sec * 1_000_000_000 + stamp.nanosec


def sample_curve(msg):
    points = np.asarray([(p.x, p.y, p.z) for p in msg.pos_pts], dtype=float)
    knots = np.asarray(msg.knots, dtype=float)
    if (
        msg.order != 3
        or not 4 <= len(points) <= 2048
        or len(knots) != len(points) + 4
        or not np.isfinite(points).all()
        or not np.isfinite(knots).all()
        or (np.diff(knots) < 0).any()
        or not 0 < knots[-4] - knots[3] <= 60
    ):
        raise ValueError("Invalid SCAN spline")
    spline = BSpline(knots, points, 3, extrapolate=False)
    xyz = spline(np.linspace(knots[3], knots[-4], 101))
    spacing = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
    if not np.isfinite(xyz).all() or spacing.max() > 0.18 or spacing.sum() < 0.02:
        raise ValueError("Discontinuous or stationary SCAN spline")
    return xyz


def reference(xyz, pose, height):
    """Follow a bounded forward segment. Never flatten a stair route for MPPI."""
    if not math.isfinite(height):
        raise ValueError("Invalid base height")
    x, y, _ = pose
    distance = np.linalg.norm(xyz[:, :2] - [x, y], axis=1)
    first = int(distance.argmin())
    if distance[first] > 0.25 or abs(xyz[:, 2] - height).max() > 0.08:
        raise ValueError("Off path or non-level trajectory")
    path = xyz[first:, :2]
    delta = np.diff(path, axis=0)
    arc = np.cumsum(np.linalg.norm(delta, axis=1))
    if not len(arc) or arc[-1] < 0.02:
        raise ValueError("No forward reference")
    idx = np.searchsorted(arc, np.linspace(0, min(arc[-1], 2.8), 11)[1:])
    angles = np.arctan2(delta[idx, 1], delta[idx, 0])
    return np.column_stack((path[idx + 1], angles))


class ScanRoute:
    def __init__(self):
        self.token = None
        self.xyz = None
        self.failure = None
        self.last_start = -1

    def begin(self, token, now):
        self.token = token
        self.sent = now
        self.xyz = self.failure = None
        self.last_start = -1

    def receive(self, msg, now, ros_ns):
        if not self.token or nanos(msg.request_stamp) != self.token or self.failure:
            return
        start = nanos(msg.start_time)
        if msg.emergency:
            self.failure = "SCAN emergency stop"
            return
        if self.xyz is None and now - self.sent > 0.8:
            self.failure = "SCAN planning timeout"
            return
        if start <= self.last_start:
            return
        if not self.token <= start <= ros_ns or ros_ns - start > 500_000_000:
            self.failure = "Stale SCAN response"
            return
        try:
            self.xyz = sample_curve(msg)
        except ValueError as exc:
            self.failure = str(exc)
            return
        self.last_start = start
        self.expires = now + min(1.5, msg.knots[-4] - msg.knots[3]) - (ros_ns - start) / 1e9

    def path(self, now, pose, height):
        if self.failure:
            raise ValueError(self.failure)
        if self.xyz is None:
            if now - self.sent > 0.8:
                raise ValueError("SCAN planning timeout")
            return None
        if now >= self.expires:
            raise ValueError("SCAN trajectory expired")
        return reference(self.xyz, pose, height)


def path_message(stamp, points):
    from geometry_msgs.msg import PoseStamped
    from nav_msgs.msg import Path

    path = Path()
    path.header.stamp = stamp
    path.header.frame_id = "odom"
    for x, y, z in points:
        if not all(map(math.isfinite, (x, y, z))):
            raise ValueError("Non-finite route")
        p = PoseStamped()
        p.header = path.header
        p.pose.position.x, p.pose.position.y, p.pose.position.z = map(float, (x, y, z))
        p.pose.orientation.w = 1.0
        path.poses.append(p)
    if not path.poses:
        raise ValueError("Empty route")
    return path


class ScanMixin:
    planner = "scan"

    def attach(self, node, guard):
        from nav_msgs.msg import Path
        from scan_planner_msgs.msg import Bspline, TrackedCommand
        from std_msgs.msg import Header

        if not hasattr(Bspline(), "request_stamp"):
            raise RuntimeError("Rebuild SCAN with the AgentVLN message patch")
        self.node = node
        self.route = ScanRoute()
        self.sensor_t = -math.inf
        self.pub = node.create_publisher(Path, NS + "initial_path", 1)

        def on_plan(msg):
            with guard:
                self.route.receive(msg, time.monotonic(), node.get_clock().now().nanoseconds)

        def on_sensor(msg):
            age = node.get_clock().now().nanoseconds - nanos(msg.stamp)
            if msg.frame_id == "odom" and 0 <= age < 350_000_000:
                with guard:
                    self.sensor_t = time.monotonic() - age / 1e9

        self.command = None

        def on_command(msg):
            with guard:
                if (
                    nanos(msg.request_stamp) == self.route.token
                    and nanos(msg.start_time) == self.route.last_start
                ):
                    self.command = msg

        node.create_subscription(TrackedCommand, NS + "tracked_command", on_command, 1)
        node.create_subscription(Bspline, NS + "planning/bspline", on_plan, 5)
        node.create_subscription(Header, NS + "cloud_ready", on_sensor, 1)

    def submit(self, packet, now):
        if (
            not hasattr(self, "pub")
            or now - self.sensor_t > 0.35
            or self.pub.get_subscription_count() != 1
            or self.node.count_publishers(NS + "initial_path") != 1
        ):
            return "SCAN not ready"
        # The upstream camera validator transforms the source-frame point using
        # pose history and checks ground height, range and the arrival disk.
        stamp = self.node.get_clock().now().to_msg()
        token = nanos(stamp)
        if token <= 0 or token <= (self.route.token or 0):
            return "SCAN clock unavailable"
        error = super().submit(packet, now)
        if error:
            return error
        self.command = None
        self.route.begin(token, now)
        self.scan_z = float(self.d["height"])
        self.path = None
        try:
            # The Go2 BEV uses odom floor z=0. Mode 3 adds grid_map.body_height.
            self.pub.publish(path_message(stamp, [(*self.goal, 0.0)]))
        except Exception:
            self.route.failure = "SCAN publish failed"
            raise
        return ""

    def step(self, now, clear):
        if (
            now - self.sensor_t > 0.35
            or now - self.time > 0.35
            or self.pub.get_subscription_count() != 1
            or self.node.count_publishers(NS + "initial_path") != 1
        ):
            return None, "SCAN sensor or planner unavailable"
        if self.route.failure:
            return None, self.route.failure
        return super().step(now, clear)

    def scan_command(self, now, clear):
        try:
            path = self.route.path(now, self.pose, self.scan_z)
        except ValueError as exc:
            return None, str(exc)
        if path is None:
            return (0.0, 0.0, 0.0), "SCAN planning"
        cmd = self.command
        ros_now = self.node.get_clock().now().nanoseconds
        if self.node.count_publishers(NS + "tracked_command") != 1:
            return None, "SCAN controller unavailable"
        if cmd is None or nanos(cmd.start_time) != self.route.last_start:
            if 0 <= ros_now - self.route.last_start < 150_000_000:
                return (0.0, 0.0, 0.0), "SCAN tracking pending"
            return None, "SCAN controller timeout"
        if not 0 <= ros_now - nanos(cmd.stamp) < 100_000_000:
            return None, "SCAN command expired"
        v = cmd.velocity
        x, y, w = v.linear.x, v.linear.y, v.angular.z
        if x == y == w == 0:
            return (0.0, 0.0, 0.0), "SCAN stationary"
        return self.checked_velocity(x, y, w, clear, math.dist(self.pose[:2], self.goal))


def ScanNavigator():
    from navigation import Navigator

    class ScanBridge(ScanMixin, Navigator):
        pass

    # SCAN consumes odometry directly. Keep the bridge's pose history and validation.
    class PoseHistory:
        ready = False

        def update(self, pose, stamp):
            self.ready = True

    return ScanBridge(factory=lambda: None, estimator=PoseHistory())
