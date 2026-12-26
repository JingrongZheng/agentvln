"""CPU-only local simulation. No browser, live robot or external server required."""

import asyncio
import json
import math
from pathlib import Path

from ..contracts import Observation, Result, encode
from .graphics import costmap, render


class SkyDive:
    capabilities = frozenset({"goto_pixel", "goto_region", "step", "pixel_depth", "map"})

    def __init__(self, realtime=False):
        self.mode = "realtime" if realtime else "fixed-clock"
        self.realtime = realtime
        self.steps = 0

    async def __aenter__(self):
        flags = ["--realtime"] if self.realtime else []
        self.proc = await asyncio.create_subprocess_exec(
            "node",
            str(Path(__file__).with_name("sim.js")),
            *flags,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            limit=1 << 20,
        )
        return self

    async def __aexit__(self, *exc):
        self.proc.stdin.close()
        await self.proc.wait()

    async def _send(self, name, args=None):
        self.proc.stdin.write((encode(dict(name=name, args=args)) + "\n").encode())
        await self.proc.stdin.drain()
        line = await asyncio.wait_for(self.proc.stdout.readline(), 5)
        if not line:
            raise RuntimeError("Go2 simulator exited")
        result = json.loads(line)
        if "error" in result:
            raise RuntimeError(result["error"])
        self.steps = result.pop("steps")
        return result

    async def observe(self, four=False):
        s = self.snapshot = await self._send("observe")
        yaw = math.pi / 2 - s["a"]
        motion = dict(action=s["action"], message=s["message"])
        if nav := s.get("navigation"):
            motion.update(goal_xy=[nav["x"], -nav["y"]], id=nav["id"])
        return Observation(
            s["id"],
            s["time"] / 1000,
            dict(x=s["x"], y=-s["y"], yaw=yaw),
            motion,
            (render(s),),
            dict(intrinsics=s["K"], height=s["height"]),
        )

    async def execute(self, call, obs):
        if obs.id != self.snapshot["id"]:
            return Result.rejected("Obsolete observation")
        if call.name == "map":
            s = self.snapshot
            center = (s["x"] * 10 - s["left"], s["y"] * 10 - s["top"])
            return Result(
                dict(status="ok", source=obs.id), (costmap(s["grid"], center, obs.pose["yaw"]),)
            )
        return Result(await self._send(call.name, call.args))

    async def halt(self):
        await self._send("halt")
