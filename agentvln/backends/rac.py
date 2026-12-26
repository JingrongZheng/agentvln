"""RAC-NavBench custom_vln direct protocol. All control uses public primitives."""

import asyncio
import base64
import io
import json
import os

from PIL import Image

from ..contracts import Observation, Picture, Result


async def rpc(name, **arguments):
    # Optional simulator dependency, present in the evaluator process environment.
    from rac_harness.agent_mcp import dispatch

    result = await asyncio.to_thread(
        dispatch,
        {"method": "tools/call", "params": {"name": name, "arguments": arguments}},
        os.environ["SOCIALNAV_AGENT_ENDPOINT"],
        os.environ["SOCIALNAV_AGENT_TOKEN"],
        "vln",
        float(os.environ["SOCIALNAV_AGENT_TIMEOUT_S"]),
    )
    if result.get("isError"):
        raise RuntimeError(result["content"][0]["text"])
    return result["content"]


class RacDirect:
    mode = "direct"
    capabilities = frozenset({"step", "stop"})

    def __init__(self, budget, request=rpc):
        self.request = request
        self.budget = budget
        self.steps = 0
        self.current = None

    async def observe(self, four=False):
        if four:
            raise ValueError("custom_vln is configured with one front view")
        if self.current is None:
            parts = await self.request("observe")
            info = json.loads(parts[0]["text"])
            if int(info["public_step"]) != self.steps:
                raise ValueError("Unexpected simulator step")
            raw = next(p["data"] for p in parts if p["type"] == "image")
            with Image.open(io.BytesIO(base64.b64decode(raw))) as image:
                pic = Picture.from_image("front", image)
            self.current = Observation(
                str(info["observation_id"]),
                float(info["sim_time_s"]),
                {},
                {"public_step": self.steps, "remaining_steps": self.budget - self.steps},
                (pic,),
            )
        return self.current

    async def halt(self):
        # Discrete primitives complete before returning. There is no running goal
        # to cancel, and a STOP would irreversibly finish the episode.
        pass

    async def _step(self, action):
        if self.current is None or self.steps >= self.budget:
            raise RuntimeError("No live observation for action")
        reply = await self.request("step", actions=[action])
        receipt = json.loads(reply[0]["text"])
        self.current = None
        self.steps = self.budget - int(receipt["remaining_public_steps"])
        if receipt["episode_over"] and action != 0 and self.steps != self.budget:
            raise RuntimeError("Unexpected early episode termination")
        return receipt

    async def wait_tick(self):
        receipt = await self._step(4)
        return None if receipt["episode_over"] else await self.observe()

    async def execute(self, call, obs):
        if call.name == "stop":
            receipt = await self._step(0)
            if not receipt["episode_over"]:
                raise RuntimeError("Missing STOP acknowledgement")
            return Result(dict(status="stopped"))
        action = {"forward": 1, "left": 2, "right": 3}[call.args["action"]]
        receipt = await self._step(action)
        return Result(dict(status="step", **receipt))
