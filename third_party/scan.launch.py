"""Planner and closed-loop controller. The Go2 bridge remains the sole motion authority."""

from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    yaml = Path(get_package_share_directory("scan_planner")) / "config/planner.yaml"
    height = ParameterValue(LaunchConfiguration("body_height"), value_type=float)
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "body_height", description="Measured base_link height above flat ground in metres"
            ),
            Node(
                package="scan_planner",
                executable="closed_loop_controller",
                name="scan_tracking",
                namespace="agentvln_scan",
                parameters=[{"max_vx": 0.30, "max_vy": 0.0, "max_vyaw": 0.50, "finish_dist": 0.10}],
                remappings=[("body_pose", "odom")],
            ),
            Node(
                package="scan_planner",
                executable="scan_planner_node",
                name="scan_planner_node",
                output="screen",
                parameters=[
                    str(yaml),
                    {
                        "fsm.navi_mode": 3,
                        "grid_map.frame_id": "odom",
                        "grid_map.body_height": height,
                        "grid_map.sensor_type": "lidar",
                        "grid_map.cloud_is_world": True,
                        "grid_map.need_extrinsic": False,
                        "manager.max_vel": 0.30,
                        "optimization.max_vel": 0.30,
                        "fsm.thresh_replan": 0.15,
                    },
                ],
                remappings=[
                    ("body_pose", "/agentvln_scan/odom"),
                    ("sensor_pose", "/agentvln_scan/sensor_odom"),
                    ("cloud", "/agentvln_scan/cloud"),
                    ("initial_path", "/agentvln_scan/initial_path"),
                    ("planning/bspline", "/agentvln_scan/planning/bspline"),
                    (
                        "planning/go2_execution_frozen",
                        "/agentvln_scan/planning/go2_execution_frozen",
                    ),
                ],
            ),
        ]
    )
