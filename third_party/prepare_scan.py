"""Patch the two pinned source trees before building. No hardware or ROS access."""

import argparse
import hashlib
from pathlib import Path

HASHES = {
    "robot_bridge/navigation.py": (
        "97c2e48a5e62a16d1afc2f95a117a381e84e1e1ea36cc81129648978c82432c6",
        "d080c6b8b8882dd9a72ad0cad6adce6bbb7e613818fecc48868cda9012fae0c0",
    ),
    "src/planner/plan_manage/src/closed_loop_controller.cpp": (
        "1bc1124a643b912ca8a56a66c3e7fe63088cd21fb9ec7f7ef82eb393fe0d0dd0",
        "cecd4a3b7f5bd3c7746c6b1f6ce710594b82a1e2b9b8897d1ab094c32a2a6d13",
    ),
    "src/planner/scan_planner_msgs/CMakeLists.txt": (
        "fde831fa5746fcf8121eec9f960617f5bc8433bdea06cb9683643a1835c10863",
        "8b9ebf96c1a7ba5c94dbf632c1ff53ed821175de5c21cc40256c702a4cba9a69",
    ),
    "src/planner/scan_planner_msgs/msg/Bspline.msg": (
        "60040920d4c09184baa540fad8babbec6b3e4e81c7d80522d4bedd048e162fbc",
        "c068a04828504b8e9e070249b4749ec227ac627304414cb0935d4de734648270",
    ),
    "src/planner/plan_manage/include/plan_manage/scan_replan_fsm.h": (
        "0cde988dc286fd3a9b27a0eb0fc3f1341d7fa6d22dc665bef7140d5e05b0e741",
        "2247e83cf426e79a0ea3621229e1bda16c739d23d0fd845b44e20e636a5276ee",
    ),
    "src/planner/plan_manage/src/scan_replan_fsm.cpp": (
        "d7857481caab76d720961bac7c03946b3fee0c60e2aee1951730be848afa5f58",
        "9652adcfe82f8318a673d922950b67e4f1d87cce71e66a8892cbe30af1536c98",
    ),
    "robot_bridge/trial.py": (
        "55987fc6a2b8b494b487fb9881e07463e124a4d9fe136b70c2b060149f43a3c0",
        "2b633d5f065c002122072c2daf01e9b8c408b7d0cd99023346bea86352e2528b",
    ),
}


def apply(scan, go2, check):
    files = {}
    for name, replacements in {**SCAN, **GO2}.items():
        path = (scan if name in SCAN else go2) / name
        source = path.read_bytes()
        if hashlib.sha256(source).hexdigest() == HASHES[name][1]:
            continue
        if hashlib.sha256(source).hexdigest() != HASHES[name][0]:
            raise SystemExit(f"Unexpected source revision or edits: {path}")
        for old, new in replacements:
            if source.count(old.encode()) != 1:
                raise SystemExit(f"Ambiguous patch: {path}")
            source = source.replace(old.encode(), new.encode())
        if hashlib.sha256(source).hexdigest() != HASHES[name][1]:
            raise SystemExit(f"Invalid patch output: {path}")
        files[path] = source
    msg = scan / "src/planner/scan_planner_msgs/msg/TrackedCommand.msg"
    schema = b"""builtin_interfaces/Time stamp
builtin_interfaces/Time request_stamp
builtin_interfaces/Time start_time
geometry_msgs/Twist velocity
"""
    if msg.exists() and msg.read_bytes() != schema:
        raise SystemExit(f"Unexpected message: {msg}")
    if not msg.exists():
        files[msg] = schema
    for path, source in files.items():
        print("Would update" if check else "Updating", path)
        if not check:
            path.write_bytes(source)


SCAN = {
    "src/planner/plan_manage/src/closed_loop_controller.cpp": [
        (
            "#include <scan_planner_msgs/msg/bspline.hpp>",
            "#include <scan_planner_msgs/msg/bspline.hpp>\n#include <scan_planner_msgs/msg/tracked_command.hpp>",
        ),
        (
            'cmd_vel_pub_ = create_publisher<geometry_msgs::msg::Twist>("cmd_vel", 20);',
            'cmd_vel_pub_ = create_publisher<scan_planner_msgs::msg::TrackedCommand>("tracked_command", 1);',
        ),
        (
            "  void publishStop(",
            "  scan_planner_msgs::msg::TrackedCommand tracked_;\n  void sendCommand(const geometry_msgs::msg::Twist &cmd)\n  {\n    tracked_.stamp = now();\n    tracked_.velocity = cmd;\n    cmd_vel_pub_->publish(tracked_);\n  }\n\n  void publishStop(",
        ),
        ("cmd_vel_pub_->publish(cmd);", "sendCommand(cmd);"),
        ("cmd_vel_pub_->publish(command);", "sendCommand(command);"),
        (
            "rclcpp::Publisher<geometry_msgs::msg::Twist>",
            "rclcpp::Publisher<scan_planner_msgs::msg::TrackedCommand>",
        ),
        (
            "    if (msg->pos_pts.empty()",
            "    tracked_.request_stamp = msg->request_stamp;\n    tracked_.start_time = msg->start_time;\n    receive_traj_ = false;\n    if (msg->emergency) return;\n    if (msg->pos_pts.empty()",
        ),
    ],
    "src/planner/scan_planner_msgs/CMakeLists.txt": [
        ('"msg/DataDisp.msg"', '"msg/DataDisp.msg"\n  "msg/TrackedCommand.msg"')
    ],
    "src/planner/scan_planner_msgs/msg/Bspline.msg": [
        ("int32 order", "builtin_interfaces/Time request_stamp\nbool emergency\nint32 order")
    ],
    "src/planner/plan_manage/include/plan_manage/scan_replan_fsm.h": [
        (
            "double body_height_;",
            "builtin_interfaces::msg::Time request_stamp_;\n    double body_height_;",
        )
    ],
    "src/planner/plan_manage/src/scan_replan_fsm.cpp": [
        (
            "bool success = planGlobalTrajByWaypoints(waypoints);",
            "request_stamp_ = builtin_interfaces::msg::Time();\n"
            "    bool success = planGlobalTrajByWaypoints(waypoints);\n"
            "    if (success) request_stamp_ = msg->header.stamp;",
        ),
        (
            "      bspline_pub_->publish(bspline);",
            "      bspline.request_stamp = request_stamp_;\n      bspline_pub_->publish(bspline);",
        ),
        (
            "\n    bspline_pub_->publish(bspline);",
            "\n    bspline.request_stamp = request_stamp_;\n"
            "    bspline.emergency = true;\n    bspline_pub_->publish(bspline);",
        ),
    ],
}
GO2 = {
    "robot_bridge/navigation.py": [
        (
            "        if self.turning:\n            error =",
            "        if hasattr(self, 'scan_command'):\n            return self.scan_command(now, clear)\n        if self.turning:\n            error =",
        ),
        (
            "        if not (0 <= x <= .30001",
            "        return self.checked_velocity(x,y,w,clear,dist)\n\n    def checked_velocity(self,x,y,w,clear,dist):\n        if not (0 <= x <= .30001",
        ),
        ("return None, 'MPPI 输出异常'", "return None, '速度输出异常'"),
    ],
    "robot_bridge/trial.py": [
        (
            "    live=parser.parse_args().live",
            """    parser.add_argument('--scan',action='store_true')
    args=parser.parse_args()
    live=args.live
    if args.scan and not live:
        parser.error('--scan requires the live bridge')""",
        ),
        (
            "        from navigation import Navigator",
            """        if args.scan:
            from agentvln.scan import ScanNavigator as Navigator
        else:
            from navigation import Navigator""",
        ),
        (
            "        if not self.level: return '机体倾斜或定位异常'\n"
            "        if not self.gate.action and not self.idle and now>=self.gate.rest_until: return '机体未静止'\n"
            "        if now-self.grid>.45: return '雷达过期'\n"
            "        if now-self.camera>.6: return '前摄过期'\n"
            "        if self.gate.action=='nav' and (not self.nav or now-self.grid>.35): return '导航地图过期'",
            "        scan_mode=getattr(self.nav,'planner',None)=='scan'\n"
            "        if not scan_mode and not self.level: return '机体倾斜或定位异常'\n"
            "        if not self.gate.action and not self.idle and now>=self.gate.rest_until: return '机体未静止'\n"
            "        if scan_mode:\n"
            "            if not self.nav.healthy(now): return 'SCAN感知未就绪'\n"
            "        else:\n"
            "            if now-self.grid>.45: return '雷达过期'\n"
            "        if now-self.camera>.6: return '前摄过期'\n"
            "        if self.gate.action=='nav' and not scan_mode and (not self.nav or now-self.grid>.35): return '导航地图过期'",
        ),
        (
            "            self.level=(all(map(math.isfinite,self.pose)) and abs(roll)<.25 and abs(pitch)<.25\n"
            "                        and self.mode in (0,1,2,3))",
            "            scan_mode=getattr(self.nav,'planner',None)=='scan'\n"
            "            self.level=(all(map(math.isfinite,self.pose)) and (scan_mode or (abs(roll)<.25 and abs(pitch)<.25))\n"
            "                        and self.mode in (0,1,2,3))",
        ),
        (
            "        next_send=0\n        try:",
            """        if hasattr(self.nav,'attach'):
            self.nav.attach(node,self.guard)
        next_send=0
        try:""",
        ),
        (
            "state=dict(map_nav=",
            "state=dict(planner=getattr(self.nav,'planner','mppi'),pose=(self.nav.current_pose() if hasattr(self.nav,'current_pose') else None),map_nav=",
        ),
    ],
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scan", type=Path)
    parser.add_argument("go2", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    apply(args.scan, args.go2, args.check)
