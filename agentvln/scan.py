"""Standalone 3D SCAN-Planner Mode 3 adapter for Go2 (no legacy Navigator or 2D BEV gating)."""

import math
import time
from collections import deque

import numpy as np

NS = "/agentvln_scan/"

# Proven Go2 classicMove effective velocity bounds (see shared/lightnav/CONTROL.md)
VX_ACTIVE = 0.30
VX_DEADBAND = 0.05
WZ_MIN = 0.20
WZ_MAX = 0.50
WZ_DEADBAND = 0.05
MAX_SPLINE_TTL_S = 30.0


def nanos(stamp):
    return stamp.sec * 1_000_000_000 + stamp.nanosec


def quat_to_matrix(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    """Convert unit quaternion (x, y, z, w) to 3x3 rotation matrix (pure NumPy)."""
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if not math.isfinite(n) or n < 1e-9:
        raise ValueError("Invalid quaternion")
    x, y, z, w = qx / n, qy / n, qz / n, qw / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=float,
    )


def _eval_cubic_bspline(knots: np.ndarray, points: np.ndarray, us: np.ndarray) -> np.ndarray:
    """Evaluate a degree-3 B-spline at parameter values `us` using Cox-de Boor (pure NumPy)."""
    n = len(points)
    p = 3
    out = np.empty((len(us), 3), dtype=float)
    for idx, u in enumerate(us):
        if u >= knots[n]:
            k = n - 1
        else:
            k = int(np.searchsorted(knots, u, side="right")) - 1
            k = max(p, min(k, n - 1))
        d = points[k - p : k + 1].copy()
        for r in range(1, p + 1):
            for j in range(p, r - 1, -1):
                denom = knots[j + 1 + k - r] - knots[j + k - p]
                alpha = (u - knots[j + k - p]) / denom if denom > 1e-12 else 0.0
                d[j] = (1.0 - alpha) * d[j - 1] + alpha * d[j]
        out[idx] = d[p]
    return out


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
    xyz = _eval_cubic_bspline(knots, points, np.linspace(knots[3], knots[-4], 101))
    spacing = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
    if not np.isfinite(xyz).all() or spacing.max() > 0.18 or spacing.sum() < 0.02:
        raise ValueError("Discontinuous or stationary SCAN spline")
    return xyz


def validate_curve(xyz: np.ndarray, pose_3d) -> np.ndarray:
    """Validate 3D SCAN trajectory proximity without flat-ground height locks or 2D MPPI resampling."""
    pos = np.asarray(pose_3d[:3], dtype=float)
    if not np.isfinite(pos).all():
        raise ValueError("Invalid 3D pose")
    if len(pose_3d) >= 3:
        dist = np.linalg.norm(xyz - pos, axis=1)
    else:
        dist = np.linalg.norm(xyz[:, :2] - pos[:2], axis=1)
    if float(dist.min()) > 0.40:
        raise ValueError("Off path")
    return xyz


def goal_in_odom_6dof(pose_xyz, quat_xyzw, point_base) -> tuple[float, float, float]:
    """Full 6-DoF transform: W_p = W_t_B + W_R_B(q) @ B_p."""
    t_b = np.asarray(pose_xyz, dtype=float)
    p_b = np.asarray(point_base, dtype=float)
    if not (np.isfinite(t_b).all() and np.isfinite(p_b).all()):
        raise ValueError("Non-finite 6-DoF pose or target")
    rot = quat_to_matrix(*quat_xyzw)
    w_p = t_b + rot @ p_b
    return (float(w_p[0]), float(w_p[1]), float(w_p[2]))


def shape_velocity(vx: float, vy: float, wz: float) -> tuple[float, float, float]:
    """Adapt continuous SCAN closed-loop velocity to Go2 classicMove effective bounds.

    - Forward velocity: 0 or VX_ACTIVE (0.30 m/s) when above VX_DEADBAND.
    - Lateral velocity: always 0.
    - Yaw velocity: 0 or clamped to [WZ_MIN, WZ_MAX] (0.20..0.50 rad/s) when above WZ_DEADBAND.
    - Reverse motion (vx < 0) is rejected as invalid.
    """
    if not all(map(math.isfinite, (vx, vy, wz))):
        raise ValueError("Non-finite SCAN velocity")
    if vx < -1e-4 or abs(vy) > 0.05 or vx > 0.35 or abs(wz) > 0.60:
        raise ValueError("SCAN velocity out of safety bounds")
    out_x = VX_ACTIVE if vx >= VX_DEADBAND else 0.0
    out_w = math.copysign(min(WZ_MAX, max(WZ_MIN, abs(wz))), wz) if abs(wz) >= WZ_DEADBAND else 0.0
    return (out_x, 0.0, out_w)


class ScanRoute:
    def __init__(self):
        self.token = None
        self.xyz = None
        self.failure = None
        self.last_start = -1
        self.sent = 0.0
        self.expires = 0.0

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
        # Use the spline's actual duration (no artificial 1.5s expiry cap).
        duration = min(MAX_SPLINE_TTL_S, float(msg.knots[-4] - msg.knots[3]))
        self.expires = now + duration - (ros_ns - start) / 1e9

    def check(self, now, pose_3d):
        if self.failure:
            raise ValueError(self.failure)
        if self.xyz is None:
            if now - self.sent > 0.8:
                raise ValueError("SCAN planning timeout")
            return None
        if now >= self.expires:
            raise ValueError("SCAN trajectory expired")
        return validate_curve(self.xyz, pose_3d)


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


class ScanNavigator:
    """Standalone 3D SCAN-Planner execution adapter (does not inherit legacy MPPI Navigator)."""

    planner = "scan"
    body_height = 0.30

    def __init__(self):
        self.node = None
        self.route = ScanRoute()
        self.sensor_t = -math.inf
        self.odom_t = -math.inf
        # Store ~20-50s of 6-DoF Point-LIO poses for asynchronous VLM frame binding.
        self.pose_history: deque[tuple[float, tuple[float, float, float], tuple[float, float, float, float]]] = deque(maxlen=1000)
        self.goal = None
        self.goal_3d = None
        self.command = None
        self.pub = None
        self.tracker = None

    def attach(self, node, guard):
        from nav_msgs.msg import Odometry, Path
        from scan_planner_msgs.msg import Bspline, TrackedCommand
        from std_msgs.msg import Header

        if not hasattr(Bspline(), "request_stamp"):
            raise RuntimeError("Rebuild SCAN with the AgentVLN message patch")
        self.node = node
        self.pub = node.create_publisher(Path, NS + "initial_path", 1)

        def on_odom(msg):
            p = msg.pose.pose.position
            q = msg.pose.pose.orientation
            if all(map(math.isfinite, (p.x, p.y, p.z, q.x, q.y, q.z, q.w))):
                now_mono = time.monotonic()
                capture_mono = now_mono
                header = getattr(msg, "header", None)
                if header is not None and getattr(header, "stamp", None) is not None:
                    age_s = (node.get_clock().now().nanoseconds - nanos(header.stamp)) / 1e9
                    if 0.0 <= age_s <= 0.5:
                        capture_mono = now_mono - age_s
                with guard:
                    self.odom_t = capture_mono
                    self.pose_history.append(
                        (
                            capture_mono,
                            (float(p.x), float(p.y), float(p.z)),
                            (float(q.x), float(q.y), float(q.z), float(q.w)),
                        )
                    )

        def on_plan(msg):
            with guard:
                self.route.receive(msg, time.monotonic(), node.get_clock().now().nanoseconds)

        def on_sensor(msg):
            age = node.get_clock().now().nanoseconds - nanos(msg.stamp)
            if msg.frame_id == "odom" and 0 <= age < 350_000_000:
                with guard:
                    self.sensor_t = time.monotonic() - age / 1e9

        def on_command(msg):
            with guard:
                if (
                    nanos(msg.request_stamp) == self.route.token
                    and nanos(msg.start_time) == self.route.last_start
                ):
                    self.command = msg

        node.create_subscription(Odometry, NS + "odom", on_odom, 10)
        node.create_subscription(TrackedCommand, NS + "tracked_command", on_command, 1)
        node.create_subscription(Bspline, NS + "planning/bspline", on_plan, 5)
        node.create_subscription(Header, NS + "cloud_ready", on_sensor, 1)

    def observe(self, d, now):
        """Compatibility hook for trial.py; SCAN uses Point-LIO odom/cloud instead of BEV."""

    def update(self, *args, **kwargs):
        """No-op for legacy BEV grid updates; SCAN consumes Point-LIO directly."""

    def healthy(self, now: float) -> bool:
        return (
            self.pub is not None
            and now - self.sensor_t <= 0.35
            and now - self.odom_t <= 0.35
            and self.pub.get_subscription_count() == 1
            and self.node.count_publishers(NS + "initial_path") == 1
        )

    def current_pose(self) -> dict | None:
        if not self.pose_history:
            return None
        _, (x, y, z), (qx, qy, qz, qw) = self.pose_history[-1]
        yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        return {"x": round(x, 4), "y": round(y, 4), "z": round(z, 4), "yaw": round(yaw, 4)}

    def reset(self):
        self.goal = None
        self.goal_3d = None
        self.command = None
        self.route = ScanRoute()

    def _pose_at(self, frame_t: float | None):
        if not self.pose_history:
            return None
        if frame_t is None:
            return self.pose_history[-1]
        best_idx = min(range(len(self.pose_history)), key=lambda i: abs(self.pose_history[i][0] - frame_t))
        t_best, p_best, q_best = self.pose_history[best_idx]
        if abs(t_best - frame_t) > 0.15:
            return None
        # Linearly interpolate position when straddling frame_t for tighter time alignment.
        other_idx = best_idx - 1 if (frame_t < t_best and best_idx > 0) else (
            best_idx + 1 if (frame_t > t_best and best_idx + 1 < len(self.pose_history)) else None
        )
        if other_idx is not None:
            t_o, p_o, q_o = self.pose_history[other_idx]
            dt = t_o - t_best
            if 1e-6 < abs(dt) <= 0.15:
                alpha = (frame_t - t_best) / dt
                if 0.0 <= alpha <= 1.0:
                    p_interp = tuple(p_best[k] + alpha * (p_o[k] - p_best[k]) for k in range(3))
                    # Shortest-arc normalized quaternion interpolation (NLERP)
                    dot = sum(q_best[k] * q_o[k] for k in range(4))
                    sign = -1.0 if dot < 0.0 else 1.0
                    q_raw = tuple((1.0 - alpha) * q_best[k] + alpha * sign * q_o[k] for k in range(4))
                    q_norm = math.sqrt(sum(v * v for v in q_raw))
                    q_interp = tuple(v / q_norm for v in q_raw) if q_norm > 1e-9 else q_best
                    return (frame_t, p_interp, q_interp)
        return (t_best, p_best, q_best)

    def _arrived(self, pose_xyz, goal_3d) -> bool:
        """Compare base_link pose against ground goal_3d + body_height."""
        xy_dist = math.hypot(pose_xyz[0] - goal_3d[0], pose_xyz[1] - goal_3d[1])
        z_err = abs((pose_xyz[2] - self.body_height) - goal_3d[2])
        return xy_dist <= 0.20 and z_err <= 0.25

    def submit(self, packet, now):
        if (
            self.pub is None
            or now - self.sensor_t > 0.35
            or now - self.odom_t > 0.35
            or self.pub.get_subscription_count() != 1
            or self.node.count_publishers(NS + "initial_path") != 1
        ):
            return "SCAN not ready"
        stamp = self.node.get_clock().now().to_msg()
        token = nanos(stamp)
        if token <= 0 or token <= (self.route.token or 0):
            return "SCAN clock unavailable"
        try:
            forward = float(packet["forward"])
            left = float(packet["left"])
            if "up" in packet:
                base_z = float(packet["up"])
            elif "base_z" in packet:
                base_z = float(packet["base_z"])
            else:
                base_z = float(packet.get("height", 0.0)) - self.body_height
            frame_t = float(packet["frame"]) if "frame" in packet else None
        except (KeyError, TypeError, ValueError):
            return "Invalid 3D target packet"
        if forward <= 0 or not 0.35 <= math.hypot(forward, left) <= 2.8:
            return "Target out of range (0.35..2.8 m)"
        if not -1.8 <= base_z <= 1.8:
            return "Target Z out of range (-1.8..1.8 m)"

        matched = self._pose_at(frame_t)
        if matched is None:
            return "No synchronized 6-DoF pose for frame"
        _, pose_xyz, quat_xyzw = matched

        try:
            goal_3d = goal_in_odom_6dof(pose_xyz, quat_xyzw, (forward, left, base_z))
        except ValueError as exc:
            return str(exc)

        _, cur_xyz, cur_q = self.pose_history[-1]
        if self._arrived(cur_xyz, goal_3d):
            return "目标已到达"
        if packet.get("program"):
            # Recheck a delayed branch relative to the robot now, without moving the target.
            relative = quat_to_matrix(*cur_q).T @ (np.asarray(goal_3d) - cur_xyz)
            if relative[0] <= 0 or not 0.35 <= math.hypot(*relative[:2]) <= 2.8:
                return "Program target no longer in range"
            if not -1.8 <= relative[2] <= 1.8:
                return "Program target height no longer in range"

        self.goal = [round(goal_3d[0], 3), round(goal_3d[1], 3), round(goal_3d[2], 3)]
        self.goal_3d = goal_3d
        self.command = None
        self.route.begin(token, now)
        try:
            self.pub.publish(path_message(stamp, [goal_3d]))
        except Exception:
            self.route.failure = "SCAN publish failed"
            raise
        return ""

    def step(self, now, clear=None):
        if (
            self.pub is None
            or now - self.sensor_t > 0.35
            or now - self.odom_t > 0.35
            or self.pub.get_subscription_count() != 1
            or self.node.count_publishers(NS + "initial_path") != 1
        ):
            return None, "SCAN sensor or planner unavailable"
        if self.route.failure:
            return None, self.route.failure
        if not self.pose_history:
            return None, "Odometry unavailable"
        _, pose_xyz, _ = self.pose_history[-1]
        if self.goal_3d is not None and self._arrived(pose_xyz, self.goal_3d):
            return None, "已到达目标"
        try:
            curve = self.route.check(now, pose_xyz)
        except ValueError as exc:
            return None, str(exc)
        if curve is None:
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
        try:
            vx, vy, wz = shape_velocity(v.linear.x, v.linear.y, v.angular.z)
        except ValueError as exc:
            return None, str(exc)
        if vx == vy == wz == 0.0:
            return (0.0, 0.0, 0.0), "SCAN stationary"
        return (vx, vy, wz), "导航中"
