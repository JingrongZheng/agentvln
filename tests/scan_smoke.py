"""Stock bridge gate + navigation code. No ROS graph, motors or MPPI weights."""

import asyncio
import sys
import time
from pathlib import Path
from types import SimpleNamespace as Obj
from unittest.mock import Mock, patch

from aiohttp import web
from aiohttp.test_utils import TestServer

from agentvln.backends.go2 import Trial, connect
from agentvln.scan import ScanNavigator
from tests.test_scan import curve, stamp


async def check(checkout):
    sys.path.insert(0, str(checkout / "robot_bridge"))
    from trial import Bridge

    nav = ScanNavigator()
    bridge = Bridge(True, nav)
    bridge.level = bridge.idle = bridge.standing = True
    bridge.clear = ["forward"]
    bridge.brake = Obj(is_alive=lambda: True)
    node = Mock()
    node.count_publishers.return_value = 1
    clock = node.get_clock.return_value.now.return_value
    clock.to_msg.return_value = stamp(1000)
    clock.nanoseconds = 1200
    pub = node.create_publisher.return_value
    pub.get_subscription_count.return_value = 1

    def pose():
        return Obj(pose=Obj(position=Obj(), orientation=Obj()))

    modules = {
        "scan_planner_msgs.msg": Obj(Bspline=curve, TrackedCommand=Obj),
        "geometry_msgs.msg": Obj(PoseStamped=pose),
        "nav_msgs.msg": Obj(Odometry=Obj, Path=lambda: Obj(poses=[], header=Obj())),
        "std_msgs.msg": Obj(Header=Obj),
    }
    app = web.Application()
    app.router.add_get("/trial", bridge.socket)
    async with TestServer(app) as srv:

        def local(uri, **kwargs):
            return connect(uri, port=srv.port, **kwargs)

        with patch.dict(sys.modules, modules), patch("agentvln.backends.go2.connect", local):
            nav.attach(node, bridge.guard)
            odom_cb, command, receive, ready = [
                c.args[2] for c in node.create_subscription.call_args_list
            ]
            now = time.monotonic()
            bridge.state = bridge.camera = bridge.grid = bridge.worker = bridge.services = now
            odom_cb(
                Obj(
                    pose=Obj(
                        pose=Obj(
                            position=Obj(x=0.0, y=0.0, z=0.3),
                            orientation=Obj(x=0.0, y=0.0, z=0.0, w=1.0),
                        )
                    )
                )
            )
            nav.observe(
                dict(
                    x=0.0,
                    y=0.0,
                    height=0.3,
                    yaw=0.0,
                    stamp=now,
                    skew=0,
                    center=[30.0, 30.0],
                    grid=[0] * 3600,
                ),
                now,
            )
            ready(Obj(frame_id="odom", stamp=stamp(1150)))
            client = Trial("scan")
            try:
                await client.start()
                reply = await client.send(
                    "nav", frame=now, forward=1.0, left=0.0, base_z=-0.3, height=0.0
                )
                assert reply["action"] == "nav", reply
                target = pub.publish.call_args.args[0].poses[-1].pose.position
                assert (round(target.x, 3), round(target.y, 3), round(target.z, 3)) == (
                    1.0,
                    0.0,
                    0.0,
                )
                assert nav.step(now + 0.01, bridge.clear)[0] == (0.0, 0.0, 0.0)
                assert nav.tracker is None
                receive(curve())
                cmd = Obj(
                    request_stamp=stamp(999),
                    start_time=stamp(1100),
                    stamp=stamp(1190),
                    velocity=Obj(linear=Obj(x=0.1, y=0.0), angular=Obj(z=0.0)),
                )
                command(cmd)
                assert nav.step(now + 0.03, bridge.clear)[0] == (0, 0, 0)
                cmd.request_stamp = stamp(1000)
                command(cmd)
                # Go2 minimum effective forward speed shaping maps 0.1 -> 0.30 m/s
                assert nav.step(now + 0.04, bridge.clear)[0] == (0.30, 0.0, 0.0)
                # 2D BEV clear=[] must NOT halt 3D SCAN navigation
                assert nav.step(now + 0.05, [])[0] == (0.30, 0.0, 0.0)
                # Stale controller command (>100ms) must halt
                clock.nanoseconds = 200_000_000
                assert nav.step(now + 0.06, bridge.clear)[0] is None
                clock.nanoseconds = 1200
                # Emergency spline must halt
                msg = curve()
                msg.emergency = True
                receive(msg)
                assert nav.step(now + 0.07, bridge.clear)[0] is None
                assert (await client.send("halt"))["action"] is None
            finally:
                await client.close()
    print("SCAN bridge contract OK (synthetic ROS commands)")


if __name__ == "__main__":
    asyncio.run(check(Path(sys.argv[1]).resolve()))
