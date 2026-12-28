"""Synthetic ground input for an isolated, planner-only Humble domain."""

import argparse
import os

import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py.point_cloud2 import create_cloud_xyz32
from std_msgs.msg import Header

from agentvln.scan import NS, reference
from agentvln.scan_ros import probe


def main():
    if os.getenv("ROS_LOCALHOST_ONLY") != "1" or os.getenv("ROS_DOMAIN_ID") != "97":
        raise RuntimeError("Run only in the isolated offline test domain (see docs/scan.md)")
    parser = argparse.ArgumentParser()
    parser.add_argument("case", choices=["flat", "up", "down"])
    case = parser.parse_args().case
    direction = {"flat": 0, "up": 1, "down": -1}[case]
    floor = 0.36 if direction < 0 else 0.0
    base = floor + 0.30
    rclpy.init()
    node = rclpy.create_node("synthetic_scan_input")
    try:
        odom = node.create_publisher(Odometry, NS + "odom", 5)
        clouds = node.create_publisher(PointCloud2, NS + "cloud", 1)
        ready = node.create_publisher(Header, NS + "cloud_ready", 1)
        pose = Odometry(child_frame_id="base_link")
        pose.pose.pose.position.z = base
        pose.pose.pose.orientation.w = 1.0
        grid = np.mgrid[-2:3:0.05, -2:2:0.05].reshape(2, -1).T
        steps = np.array([0.55, 0.85, 1.15])
        z = floor + direction * 0.12 * np.searchsorted(steps, grid[:, 0])
        points = np.column_stack((grid, z)).astype(np.float32)
        cloud = create_cloud_xyz32(Header(), points)

        def publish():
            if odom.get_subscription_count() and clouds.get_subscription_count():
                pose.header = Header(frame_id="odom", stamp=node.get_clock().now().to_msg())
                cloud.header = pose.header
                odom.publish(pose)
                clouds.publish(cloud)
                ready.publish(pose.header)

        node.create_timer(0.05, publish)
        goal = [1.65, 0.0, floor + direction * 0.36]
        xyz = probe(node, [goal])
        print("Matched SCAN trajectory", case, xyz[0], "->", xyz[-1])
        np.testing.assert_allclose(xyz[0], [0, 0, base], atol=0.05)
        np.testing.assert_allclose(xyz[-1], [goal[0], 0, goal[2] + 0.30], atol=0.10)
        try:
            reference(xyz, (0, 0, 0), base)
        except ValueError as exc:
            if not direction or "non-level" not in str(exc):
                raise
        else:
            if direction:
                raise AssertionError("Non-level trajectory accepted for flat tracking")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
