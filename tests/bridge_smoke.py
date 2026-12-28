"""Optional interoperability test against a local Go2-SkyDive checkout, without ROS."""

import asyncio
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from aiohttp import web
from aiohttp.test_utils import TestServer

from agentvln.backends.go2 import Go2, connect


async def check(checkout):
    sys.path.insert(0, str(checkout / "robot_bridge"))
    from navigation import Navigator
    from trial import Bridge

    nav = Navigator(
        factory=lambda: None, estimator=SimpleNamespace(ready=True, update=lambda *_: (0, 0))
    )
    bridge = Bridge(True, nav)
    # Only mount the request handler on a fresh random loopback port. There is
    # no worker, real odometry, motor interface, ROS node or brake publisher.
    bridge.level = bridge.idle = bridge.standing = True
    bridge.clear = ["forward"]
    bridge.brake = SimpleNamespace(is_alive=lambda: True)
    app = web.Application()
    app.router.add_get("/trial", bridge.socket)
    async with TestServer(app) as srv:

        def local(uri, **kwargs):
            return connect(uri, port=srv.port, **kwargs)

        now = time.monotonic()
        bridge.state = bridge.camera = bridge.grid = bridge.worker = bridge.services = now
        nav.observe(
            dict(x=1.0, y=2.0, yaw=0.0, grid=[0] * 3600, center=[30.0, 30.0], skew=1.0, stamp=now),
            now,
        )
        env = Go2(live=True)
        trial = env.trial
        with patch("agentvln.backends.go2.connect", local):
            try:
                await trial.start()
                assert trial.state["owned"]
                await env.prepare_wait()
                await env.prepare_wait()
                assert not trial.state["resting"]
                reply = await trial.send("nav", frame=now, forward=1.2, left=0.0, height=0.0)
                assert reply["goal"] == [2.2, 2.0]
                await asyncio.sleep(0.11)
                assert trial.state["action"] == "nav"
                await env.prepare_wait()
                assert trial.state["action"] is None and trial.state["resting"]
                rest = bridge.gate.rest_until
                await env.prepare_wait()
                assert bridge.gate.rest_until == rest
                # A forced halt on the same idle bridge reproduces the old bug.
                await env.halt()
                assert bridge.gate.rest_until > rest
            finally:
                await trial.close()
        await asyncio.sleep(0.02)
        assert bridge.gate.owner is None
        print("Go2 bridge smoke passed")


if __name__ == "__main__":
    asyncio.run(check(Path(sys.argv[1]).resolve()))
