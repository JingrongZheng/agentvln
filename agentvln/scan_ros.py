"""Sensor adapter (Point-LIO or raw utlidar) and non-actuating path probe for SCAN-Planner."""

import argparse
import json
import math
import time
from collections import deque
from pathlib import Path

import numpy as np

from .scan import NS, nanos, path_message, quat_to_matrix, sample_curve

# Calibrated Go2 base_link -> utlidar_lidar extrinsics (go2_published_cloud_geometry.json)
LIDAR_IN_BASE_T = np.array([0.282160, 0.0, 0.0], dtype=float)
LIDAR_IN_BASE_Q = (0.871312, -0.473081, 0.114618, -0.062233)


def _quat_mul(q1, q2):
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return (
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    )


def lidar_pose_from_body(pos_xyz, quat_xyzw):
    """Compute world sensor_pose (L2 lidar) from body_pose using calibrated Go2 extrinsics."""
    rot = quat_to_matrix(*quat_xyzw)
    sensor_pos = np.asarray(pos_xyz, dtype=float) + rot @ LIDAR_IN_BASE_T
    sensor_q = _quat_mul(quat_xyzw, LIDAR_IN_BASE_Q)
    return tuple(map(float, sensor_pos)), tuple(map(float, sensor_q))


def _extract_xyz_array(msg) -> np.ndarray:
    offsets = {f.name: f.offset for f in msg.fields}
    if not {"x", "y", "z"} <= offsets.keys() or msg.is_bigendian:
        raise ValueError("Unexpected PointCloud2 format")
    n = msg.width * msg.height
    if n < 1:
        raise ValueError("Empty cloud")
    arr = np.frombuffer(msg.data, dtype=np.uint8).reshape(n, msg.point_step)
    ox, oy, oz = offsets["x"], offsets["y"], offsets["z"]
    x = np.ascontiguousarray(arr[:, ox : ox + 4]).view("<f4").ravel()
    y = np.ascontiguousarray(arr[:, oy : oy + 4]).view("<f4").ravel()
    z = np.ascontiguousarray(arr[:, oz : oz + 4]).view("<f4").ravel()
    pts = np.column_stack((x, y, z))
    pts = pts[np.isfinite(pts).all(axis=1)]
    if not len(pts):
        raise ValueError("Empty or invalid cloud")
    return pts


def cloud_xyz(msg, pose, transform):
    from scipy.spatial.transform import Rotation

    if (
        msg.header.frame_id != "utlidar_lidar"
        or msg.height != 1
        or msg.width < 1
        or msg.is_bigendian
        or msg.point_step < 12
        or len(msg.fields) < 3
        or any(
            (f.name, f.offset, f.datatype, f.count) != (k, i * 4, 7, 1)
            for i, (k, f) in enumerate(zip("xyz", msg.fields, strict=False))
        )
    ):
        raise ValueError("Unexpected Go2 point format")
    raw = np.ndarray((msg.width, 3), dtype="<f4", buffer=msg.data, strides=(msg.point_step, 4))
    points = transform(raw[np.isfinite(raw).all(axis=1)])
    points = points[(np.abs(points[:, 0]) > 0.42) | (np.abs(points[:, 1]) > 0.26)]
    p, q = pose.position, pose.orientation
    world = Rotation.from_quat([q.x, q.y, q.z, q.w]).apply(points) + [p.x, p.y, p.z]
    if not len(points) or not np.isfinite(world).all():
        raise ValueError("Empty or invalid cloud")
    return world.astype(np.float32)


def filter_world_self_points(pts: np.ndarray, pose) -> np.ndarray:
    """Remove points inside the Go2 torso bounding box around `pose` in odom frame."""
    p = pose.position
    dx = pts[:, 0] - p.x
    dy = pts[:, 1] - p.y
    dz = pts[:, 2] - p.z
    keep = (dx * dx + dy * dy > 0.42 * 0.42) | (np.abs(dz) > 0.25)
    return pts[keep].astype(np.float32)


def sensors_pointlio(node, odom_topic="/odom", cloud_topic="/cloud_registered"):
    """Relay Point-LIO `/odom` and `/cloud_registered` directly to SCAN-Planner."""
    from nav_msgs.msg import Odometry
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import PointCloud2
    from sensor_msgs_py.point_cloud2 import create_cloud_xyz32
    from std_msgs.msg import Header

    odom_pub = node.create_publisher(Odometry, NS + "odom", 5)
    sensor_pub = node.create_publisher(Odometry, NS + "sensor_odom", 5)
    cloud_pub = node.create_publisher(PointCloud2, NS + "cloud", 1)
    ready_pub = node.create_publisher(Header, NS + "cloud_ready", 1)
    poses = deque(maxlen=64)
    last = -1

    def fresh(stamp):
        return 0 <= node.get_clock().now().nanoseconds - stamp <= 500_000_000

    def on_odom(msg):
        stamp = nanos(msg.header.stamp)
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        # Strictly require calibrated body_odometry.py output (odom -> base_link);
        # never silently rename raw IMU or LiDAR frames.
        if (
            msg.header.frame_id == "odom"
            and msg.child_frame_id == "base_link"
            and all(map(math.isfinite, (p.x, p.y, p.z, q.x, q.y, q.z, q.w)))
            and abs(math.hypot(q.x, q.y, q.z, q.w) - 1.0) < 0.02
            and fresh(stamp)
            and (not poses or stamp > poses[-1][0])
        ):
            poses.append((stamp, msg.pose.pose))
            odom_pub.publish(msg)

            # Publish distinct L2 sensor_pose for SCAN raycasting & local map updates
            s_pos, s_q = lidar_pose_from_body((p.x, p.y, p.z), (q.x, q.y, q.z, q.w))
            s_msg = Odometry()
            s_msg.header = msg.header
            s_msg.child_frame_id = "utlidar_lidar"
            s_msg.pose.pose.position.x, s_msg.pose.pose.position.y, s_msg.pose.pose.position.z = s_pos
            (
                s_msg.pose.pose.orientation.x,
                s_msg.pose.pose.orientation.y,
                s_msg.pose.pose.orientation.z,
                s_msg.pose.pose.orientation.w,
            ) = s_q
            sensor_pub.publish(s_msg)

    def on_cloud(msg):
        nonlocal last
        stamp = nanos(msg.header.stamp)
        if not poses or stamp <= last or not fresh(stamp):
            return
        t, pose = min(poses, key=lambda v: abs(v[0] - stamp))
        if abs(t - stamp) > 150_000_000:
            return
        xyz = filter_world_self_points(_extract_xyz_array(msg), pose)
        if not len(xyz):
            return
        header = Header(stamp=msg.header.stamp, frame_id="odom")
        cloud_pub.publish(create_cloud_xyz32(header, xyz))
        last = stamp
        if cloud_pub.get_subscription_count() and odom_pub.get_subscription_count():
            ready_pub.publish(header)

    node.create_subscription(Odometry, odom_topic, on_odom, qos_profile_sensor_data)
    node.create_subscription(PointCloud2, cloud_topic, on_cloud, qos_profile_sensor_data)


def sensors(node):
    """Legacy raw `/utlidar/robot_odom` + `/utlidar/cloud` adapter."""
    from local_bev import transform_utlidar_to_base
    from nav_msgs.msg import Odometry
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import PointCloud2
    from sensor_msgs_py.point_cloud2 import create_cloud_xyz32
    from std_msgs.msg import Header

    odom = node.create_publisher(Odometry, NS + "odom", 5)
    clouds = node.create_publisher(PointCloud2, NS + "cloud", 1)
    ready = node.create_publisher(Header, NS + "cloud_ready", 1)
    poses = deque(maxlen=64)
    last = -1

    def fresh(stamp):
        return 0 <= node.get_clock().now().nanoseconds - stamp <= 300_000_000

    def body(msg):
        stamp = nanos(msg.header.stamp)
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        v, w = msg.twist.twist.linear, msg.twist.twist.angular
        if (
            msg.header.frame_id == "odom"
            and msg.child_frame_id == "base_link"
            and all(map(math.isfinite, (p.x, p.y, p.z, v.x, v.y, v.z, w.x, w.y, w.z)))
            and abs(math.hypot(q.x, q.y, q.z, q.w) - 1.0) < 0.01
            and fresh(stamp)
            and (not poses or stamp > poses[-1][0])
        ):
            poses.append((stamp, msg.pose.pose))
            odom.publish(msg)

    def cloud(msg):
        nonlocal last
        stamp = nanos(msg.header.stamp)
        if not poses or stamp <= last or not fresh(stamp):
            return
        t, pose = min(poses, key=lambda v: abs(v[0] - stamp))
        if abs(t - stamp) > 100_000_000:
            return
        xyz = cloud_xyz(msg, pose, transform_utlidar_to_base)
        header = Header(stamp=msg.header.stamp, frame_id="odom")
        clouds.publish(create_cloud_xyz32(header, xyz))
        last = stamp
        if clouds.get_subscription_count() and odom.get_subscription_count():
            ready.publish(header)

    node.create_subscription(Odometry, "/utlidar/robot_odom", body, qos_profile_sensor_data)
    node.create_subscription(PointCloud2, "/utlidar/cloud", cloud, qos_profile_sensor_data)


def probe(node, points):
    import rclpy
    from nav_msgs.msg import Path as NavPath
    from scan_planner_msgs.msg import Bspline
    from std_msgs.msg import Header

    pub = node.create_publisher(NavPath, NS + "initial_path", 1)
    frames = []
    replies = []
    node.create_subscription(Header, NS + "cloud_ready", frames.append, 1)
    node.create_subscription(Bspline, NS + "planning/bspline", replies.append, 5)
    deadline = time.monotonic() + 12
    token = None
    while time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=0.1)
        if token is None and len(frames) >= 5 and pub.get_subscription_count() == 1:
            stamp = node.get_clock().now().to_msg()
            if not 0 <= nanos(stamp) - nanos(frames[-1].stamp) < 350_000_000:
                continue
            if node.count_publishers(NS + "initial_path") != 1:
                raise RuntimeError("Probe requires an isolated planner with no live bridge")
            token = nanos(stamp)
            pub.publish(path_message(stamp, points))
        for msg in replies:
            if nanos(msg.request_stamp) == token:
                if msg.emergency:
                    raise RuntimeError("Planner emergency stop")
                return sample_curve(msg)
        replies.clear()
    raise TimeoutError("No matched SCAN trajectory. Check cloud, odom, patch and Mode 3.")


def main():
    import rclpy

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--source",
        choices=["pointlio", "utlidar"],
        default="pointlio",
        help="Odometry & cloud source: Point-LIO (/odom + /cloud_registered) or raw utlidar",
    )
    p.add_argument(
        "--probe", type=Path, help="JSON list of ground [x,y,z] in odom, with motors disconnected"
    )
    args = p.parse_args()
    rclpy.init()
    node = rclpy.create_node("agentvln_scan_probe" if args.probe else "agentvln_scan_sensors")
    try:
        if args.probe:
            points = json.loads(args.probe.read_text())
            if not points or any(len(pt) != 3 or not all(map(math.isfinite, pt)) for pt in points):
                p.error("Expected nonempty [[x,y,z],...]")
            print(json.dumps(probe(node, points).tolist(), allow_nan=False))
        else:
            if args.source == "pointlio":
                sensors_pointlio(node)
            else:
                sensors(node)
            rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
