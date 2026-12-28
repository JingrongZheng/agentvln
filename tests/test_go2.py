import io
import json
import math
import struct
import subprocess
import time
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx
import numpy as np
from PIL import Image

from agentvln.backends.go2 import Go2, Trial, decode_rgbd, measure
from agentvln.contracts import Call, encode
from agentvln.tools import Tools

K = dict(width=640, height=480, fx=400, fy=400, cx=320, cy=240)


def packet():
    buf = io.BytesIO()
    Image.new("RGB", (640, 480)).save(buf, format="JPEG")
    jpeg = buf.getvalue()
    header = encode(dict(jpeg_bytes=len(jpeg), intrinsics=K, depth="float32-le-m")).encode()
    return (
        struct.pack("<I", len(header)) + header + jpeg + np.ones((480, 640), dtype="<f4").tobytes()
    )


def sensors(stamp):
    def reply(request):
        if request.url.path == "/rgbd":
            return httpx.Response(200, content=packet(), headers={"X-Frame": str(stamp)})
        return httpx.Response(
            200,
            json=dict(
                x=2,
                y=1,
                yaw=math.pi / 2,
                height=0.30,
                stamp=3,
                skew=1,
                grid=[0] * 3600,
                center=[30, 30],
            ),
        )

    return httpx.AsyncClient(base_url="http://test", transport=httpx.MockTransport(reply))


def state(**kwargs):
    return (
        dict(
            profile="go2-v4",
            live=True,
            nav_enabled=True,
            brake=True,
            standing=True,
            takeover=False,
            paused=False,
            fault="",
            clear=["forward"],
            owned=True,
            busy=True,
            seq="seq",
            resting=False,
            action=None,
            reason="已启用",
            goal=None,
        )
        | kwargs
    )


class BridgeTests(unittest.IsolatedAsyncioTestCase):
    def test_alignment_and_projection_match_upstream(self):
        raw = packet()
        with self.assertRaises(ValueError):
            decode_rgbd(raw[:-1])
        _, depth, k = decode_rgbd(raw)
        point = measure(depth, k, 0.30, 342, 328)
        upstream = (
            Path(__file__).resolve().parents[1] / "agentvln/vendor/go2/robot_bridge/providers.js"
        )
        js = """
        const {cameraTransform, measureBox} = require(process.argv[1]);
        const frame = {x:0,y:0,a:0,depth:new Float32Array(640*480).fill(1),
          intrinsics:{fx:400,fy:400,cx:320,cy:240,w:640,h:480},
          bodyFromCamera:cameraTransform({height:.30})};
        console.log(JSON.stringify(measureBox(frame,[342,328],[342,328])));
        """
        ref = json.loads(subprocess.check_output(["node", "-e", js, str(upstream)]))
        for key in ("forward", "left", "height"):
            self.assertAlmostEqual(point[key], ref[key])
        self.assertLess(abs(point["height"]), 0.05)
        self.assertIsNone(measure(np.zeros_like(depth), k, 0.3, 300, 300))

    async def test_read_only_never_opens_trial(self):
        env = Go2()
        with patch("agentvln.backends.go2.connect") as socket:
            async with sensors(time.monotonic()) as env.http:
                obs = await env.observe()
                tools = Tools(env)
                self.assertNotIn("goto_pixel", tools.names)
                self.assertNotIn("step", tools.names)
                hit = await tools.run(
                    Call(
                        "pixel_depth",
                        dict(source=obs.id, view="front", u=320 / 639, v=328 / 479),
                        "d",
                    ),
                    obs,
                )
                self.assertAlmostEqual(hit.data["optical_z_m"], 1.0)
                await env.halt()
            socket.assert_not_called()

    async def test_preserve_frame_expiry_and_lease_changes(self):
        for mode in ("valid", "expired", "changed", "denied"):
            stamp = time.monotonic()
            env = Go2(live=True)
            env.trial = AsyncMock()
            env.trial.send.side_effect = [
                state(),
                state(seq="changed" if mode == "changed" else "seq"),
                state(
                    seq="new", action="nav", reason="更新目标失败" if mode == "denied" else "导航中"
                ),
            ]
            async with sensors(stamp) as env.http:
                obs = await env.observe()
                call = Call(
                    "goto_pixel", dict(source=obs.id, view="front", u=320 / 639, v=328 / 479), "m"
                )
                with patch(
                    "agentvln.backends.go2.time.monotonic",
                    return_value=stamp + (2 if mode == "expired" else 0.3),
                ):
                    result = await Tools(env).run(call, obs)
                if mode in ("valid", "denied"):
                    sent = env.trial.send.await_args
                    self.assertEqual(sent.args, ("nav",))
                    self.assertEqual(sent.kwargs["frame"], stamp)
                    self.assertNotIn("x", sent.kwargs)
                else:
                    self.assertEqual(env.trial.send.await_count, 2)
                self.assertEqual(
                    result.data["status"], "accepted" if mode == "valid" else "rejected"
                )

    async def test_wait_does_not_extend_rest_or_skip_active_halt(self):
        env = Go2(live=True)
        env.trial = AsyncMock()
        env.trial.send.side_effect = [
            state(), state(resting=True), state(action="nav"), state(resting=True), state()
        ]
        tools = Tools(env)
        for _ in range(3):
            await tools.run(Call("wait", {"seconds": 0.1}, "w"), None)
        await tools.run(Call("stop", {}, "s"), None)
        self.assertEqual(
            [c.args[0] for c in env.trial.send.await_args_list],
            ["ping", "ping", "ping", "halt", "halt"],
        )

    async def test_no_arm_on_takeover_or_invalid_state(self):
        for failure in [
            dict(takeover=True),
            dict(brake=False),
            dict(standing=False),
            dict(fault="雷达过期"),
            dict(busy=True),
            dict(profile="old"),
        ]:
            socket = AsyncMock()
            socket.recv.return_value = encode(state(owned=False, busy=False) | failure)
            with patch("agentvln.backends.go2.connect", new=AsyncMock(return_value=socket)):
                with self.assertRaises(RuntimeError):
                    await Trial().start()
            self.assertEqual(socket.send.await_count, 1)
            self.assertEqual(json.loads(socket.send.await_args.args[0])["cmd"], "ping")
            socket.close.assert_awaited()

    async def test_bridge_fails_closed_on_lease_loss(self):
        socket = AsyncMock()
        socket.recv.side_effect = [
            encode(state(owned=False, busy=False)),
            encode(state()),
            encode(state(owned=False, takeover=True)),
        ]
        trial = Trial()
        with patch("agentvln.backends.go2.connect", new=AsyncMock(return_value=socket)):
            await trial.start()
            with self.assertRaises(RuntimeError):
                await trial.send("ping")
            await trial.close()
        commands = [json.loads(c.args[0])["cmd"] for c in socket.send.await_args_list]
        self.assertEqual(commands, ["ping", "arm", "ping"])
        socket.close.assert_awaited()
