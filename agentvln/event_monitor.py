"""A stationary, RGB-only wait tool for simulators with an explicit WAIT action."""

import asyncio
import io
import math
import time

import httpx
import numpy as np
from PIL import Image

from .contracts import Call, Observation, Picture, Result
from .tools import SOURCE, function

FIXED = "No pedestrian is currently blocking the path immediately ahead of the robot."
WAIT = function(
    "wait",
    "Stay still for at most timeout_s simulation seconds. For a visible event give one "
    "short statement that should be true in the CURRENT front RGB when you need to "
    "reconsider. Use [] for a timer. You may be asked to review early. Always check "
    "the new view before moving. A wake-up does not authorize motion.",
    source=SOURCE,
    timeout_s={"type": "number", "minimum": 0.5, "maximum": 20, "multipleOf": 0.5},
    until={
        "type": "array",
        "maxItems": 1,
        "items": {"type": "string", "pattern": r"\S", "maxLength": 240},
    },
)


def front(obs: Observation) -> Picture:
    return next(p for p in obs.views if p.label == "front")


def change_score(reference: Picture, current: Picture) -> float:
    """Mean RGB change in the central half-width, lower two-thirds of the image."""

    def crop(p):
        with Image.open(io.BytesIO(p.jpeg)) as image:
            rgb = image.convert("RGB").resize((96, 72))
            return np.asarray(rgb, dtype=np.float32)[24:, 24:72]

    return float(np.abs(crop(current) - crop(reference)).mean() / 255)


class OneJev:
    """System One HTTP interface. No model weights or remote calls at import time."""

    def __init__(self, client: httpx.AsyncClient):
        self.client = client

    async def __call__(self, reference: Picture, current: Picture, condition: str) -> float:
        payload = {
            "state": {"reference": "<image:1>", "current": "<image:2>"},
            "media": [
                {"type": "image", "data": p.parts()[1]["image_url"]["url"]}
                for p in (reference, current)
            ],
            "questions": {
                "wake": {
                    "type": "noul",
                    "instructions": "Judge the current image only. Use the reference to "
                    "identify the target. " + condition,
                }
            },
        }
        response = await self.client.post("v1/systemone", json=payload)
        response.raise_for_status()
        return response.json()["answers"]["wake"]["noul"]


class EventMonitor:
    """Run inside one native tool call. Only the outer agent can decide to move."""

    schema = WAIT

    def __init__(
        self,
        env,
        trace,
        arm,
        judge=None,
        *,
        hits=2,
        threshold=0.8,
        change_threshold=0.08,
        period_s=1.0,
        judge_timeout_s=5.0,
    ):
        if arm not in {"A", "B", "C", "D"} or (arm in {"C", "D"} and judge is None):
            raise ValueError("Expected A/B or C/D with a semantic judge")
        if (
            type(hits) is not int
            or hits < 1
            or not (0 < threshold <= 1 and 0 < change_threshold <= 1)
        ):
            raise ValueError("Invalid streak or threshold")
        if period_s not in (0.5, 1, 2) or not 0 < judge_timeout_s < math.inf:
            raise ValueError("Invalid polling period or judge timeout")
        self.env, self.trace, self.arm, self.judge = env, trace, arm, judge
        self.hits, self.period_s, self.judge_timeout_s = hits, period_s, judge_timeout_s
        self.threshold = change_threshold if arm == "B" else threshold
        self.frames = 0

    async def __call__(self, call: Call, obs: Observation) -> Result:
        await self.env.halt()
        timeout = call.args["timeout_s"]
        proposed = next(iter(call.args["until"]), None)
        condition = FIXED if self.arm == "C" and proposed else proposed
        active = self.arm != "A" and proposed is not None
        elapsed = 0.0
        last, checks, streak = obs, 0, 0
        seen = {obs.id}
        wait_id = obs.id + "/" + call.id
        self.trace.log(
            "wait_start",
            wait_id=wait_id,
            arm=self.arm,
            timeout_s=timeout,
            source=obs.id,
            proposed=proposed,
            period_s=self.period_s,
            condition=condition if active and self.arm != "B" else None,
            hits=self.hits,
            threshold=self.threshold,
        )

        def finish(reason, score=None):
            return Result(
                dict(
                    status="waited",
                    wait_id=wait_id,
                    reason=reason,
                    elapsed_s=elapsed,
                    observation_id=last.id,
                    timestamp=last.timestamp,
                    condition=condition if active and self.arm != "B" else None,
                    score=score,
                    checks=checks,
                )
            )

        while True:
            # direct mode is paused during inference. Only a simulator step advances time.
            frame = await self.env.wait_tick()
            if frame is None:
                return finish("episode_over")
            if (
                frame.id in seen
                or not math.isfinite(frame.timestamp)
                or frame.timestamp <= last.timestamp
            ):
                return finish("stale_frame")
            last = frame
            seen.add(frame.id)
            self.frames += 1
            elapsed = round(frame.timestamp - obs.timestamp, 6)
            self.trace.log(
                "wait_frame",
                wait_id=wait_id,
                frame=frame.id,
                timestamp=frame.timestamp,
                elapsed_s=elapsed,
                images=self.trace.pictures(f"wait-{self.frames}", [front(frame)]),
            )
            if elapsed >= timeout:
                return finish("timeout")
            if self.arm == "A" and elapsed >= self.period_s:
                return finish("poll")
            if not active:
                continue

            start = time.monotonic()
            checks += 1
            try:
                if self.arm == "B":
                    value = change_score(front(obs), front(frame))
                else:
                    value = await asyncio.wait_for(
                        self.judge(front(obs), front(frame), condition), self.judge_timeout_s
                    )
                if type(value) not in (float, int) or not 0 <= value <= 1:
                    raise ValueError("Invalid probability")
                score = float(value)
            except (httpx.HTTPError, asyncio.TimeoutError, ValueError, KeyError, TypeError) as e:
                self.trace.log(
                    "monitor_error",
                    wait_id=wait_id,
                    frame=frame.id,
                    error=type(e).__name__,
                    ms=1000 * (time.monotonic() - start),
                )
                return finish("monitor_error")
            streak = streak + 1 if score >= self.threshold else 0
            self.trace.log(
                "monitor_check",
                wait_id=wait_id,
                frame=frame.id,
                score=score,
                streak=streak,
                ms=1000 * (time.monotonic() - start),
            )
            if streak >= self.hits:
                return finish("event", score)
