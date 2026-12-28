"""Sensor adapter and non-actuating path probe for the SCAN ROS 2 workspace."""

import argparse
import json
import math
import time
from collections import deque
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .scan import NS, nanos, path_message, sample_curve


def cloud_xyz(msg, pose, transform):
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


def sensors(node):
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
            sensors(node)
            rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
