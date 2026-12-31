"""One model decision owns a bounded local program until look, completion or failure."""

from __future__ import annotations

import asyncio
import math
import time
from dataclasses import dataclass
from typing import Protocol

import httpx

from .contracts import Observation, Picture, ProgramBackend, Result
from .event_monitor import front
from .nav_schema import Prefix, nav_schema, targets
from .passage import Passage


class VisualJudge(Protocol):
    async def __call__(self, reference: Picture, current: Picture, condition: str) -> float:
        """Return P(yes) for one proposition using the two supplied RGB frames."""
        ...


@dataclass(frozen=True)
class Program:
    judge: VisualJudge | None = None
    stream: bool = False
    timeout: float = 30
    interval: float = 0.10
    hits: int = 2
    threshold: float = 0.8
    freshness: float = 0.6
    judge_timeout: float = 3

    def __post_init__(self):
        if not (0.5 < self.threshold <= 1 and type(self.hits) is int and self.hits >= 1):
            raise ValueError("Invalid judge threshold or confirmation count")
        if not all(
            math.isfinite(t) and t > 0
            for t in (self.timeout, self.interval, self.freshness, self.judge_timeout)
        ):
            raise ValueError("Expected positive finite program durations")

    def schema(self, tools, *, allow_stop=True):
        if "goto_pixel" not in tools.names or any(
            not callable(getattr(tools.env, key, None))
            for key in ("bind_program", "bind_point", "start_goal", "motion_status")
        ):
            raise ValueError("Programs require enabled goto_pixel and a program-capable backend")
        if not getattr(tools.env, "supports_program", True):
            raise ValueError("Backend configuration does not support programs")
        return nav_schema(
            self.judge is not None and "wait" in tools.names,
            through=callable(getattr(tools.env, "resolve_through", None))
            and "goto_region" not in tools.disabled,
            turn=callable(getattr(tools.env, "start_turn", None)) and "step" not in tools.disabled,
            stop=allow_stop,
        )


class Handoff(Exception):
    """The next decision needs a fresh view. Do not guess or execute the tail."""


class Session:
    def __init__(
        self,
        config: Program,
        schema,
        env: ProgramBackend,
        obs: Observation,
        trace,
        request,
        max_steps,
    ):
        self.config, self.env, self.source = config, env, obs
        self.trace, self.request, self.max_steps = trace, request, max_steps
        self.prefix = Prefix(schema, obs.id)
        self.changed = asyncio.Event()
        self.worker = None
        self.final = False
        self.current = obs
        self.receipts = []
        self.judge_calls = 0
        self.hit_count = 0
        self.anchors = {}
        self.prepared = 0
        self.watching = None
        self.label = self.winner = None
        self.streak = 0
        self.permission = None
        self.evidence = None
        self.index = 0
        self.captured = time.monotonic()
        self.clock_start = None
        self.holding = False
        self.error = None

    def log(self, event, **data):
        self.trace.log("program_" + event, request=self.request, **data)

    def _notify(self):
        self.changed.set()
        if self.worker is None:
            self.worker = asyncio.create_task(self._bounded())

    def feed(self, name, raw):
        if name != "run_nav":
            if self.worker is not None:
                raise ValueError("Tool name changed after program commitment")
            return
        if self.error is not None:
            return
        before = len(self.prefix.steps)
        try:
            self.prefix.feed(raw)
        except (ValueError, RecursionError) as error:
            self.error = str(error)
            if self.worker:
                # Once an earlier statement may have moved, abort the stream immediately.
                # The episode owner cancels the worker and stops motion in its finally.
                raise
            return
        if len(self.prefix.steps) > before:
            self.log("prefix", statements=len(self.prefix.steps))
            self._notify()

    async def finish(self, args):
        try:
            if self.error is not None:
                raise ValueError(self.error)
            self.prefix.finish(args)
        except ValueError as error:
            await self.close()
            await self._hold()
            return Result(dict(status="rejected", reason=str(error), executed=self.receipts))
        self.final = True
        self.log("complete", statements=len(self.prefix.steps))
        self._notify()
        return await self.worker

    async def close(self):
        if self.worker is None:
            return
        if not self.worker.done():
            self.worker.cancel()
            self.log("cancel", executed=self.receipts)
        await asyncio.gather(self.worker, return_exceptions=True)

    async def _bounded(self):
        try:
            reason = await asyncio.wait_for(self._drive(), self.config.timeout)
        except asyncio.TimeoutError:
            reason = "program_timeout"
        except Handoff as error:
            reason = str(error)
        except Exception:
            # In stream mode the model may still be decoding for several seconds.
            # A broken sensor or adapter must stop motion before we wait for that reply.
            await self._hold()
            raise
        if reason not in ("look", "complete", "stop"):
            await self._hold()
        data = dict(
            status="stop_requested" if reason == "stop" else "look",
            reason=reason,
            executed=self.receipts,
            last_frame=self.current.id,
            judge_calls=self.judge_calls,
        )
        images = ()
        if self.evidence:
            data["evidence"] = self.evidence.metadata()
            images = (Picture("HISTORICAL event " + self.evidence.id, front(self.evidence).jpeg),)
        self.log("return", **data)
        return Result(data, images)

    async def _hold(self):
        if not self.holding:
            await getattr(self.env, "prepare_wait", self.env.halt)()
            self.holding = True

    async def _prepare(self):
        # Bind every known candidate, including both sides before the selected move.
        while self.prepared < len(self.prefix.steps):
            step = self.prefix.steps[self.prepared]
            # A box names an entrance, never a floor point in the closed-door frame.
            points = [target for target in targets(step) if isinstance(target, list)]
            for uv in points:
                key = tuple(uv)
                if key not in self.anchors:
                    # A rejected candidate on an unchosen branch cannot veto the winner.
                    self.anchors[key] = await self.env.bind_point(self.source, *uv)
            self.prepared += 1
            if points:
                self.log(
                    "ready",
                    statement=self.prepared,
                    source=self.source.id,
                    points=points,
                    valid=[self.anchors[tuple(p)]["status"] == "ok" for p in points],
                )

    async def _frame(self):
        if self.env.steps >= self.max_steps:
            raise Handoff("step_limit")
        if self.env.mode != "fixed-clock":
            delay = self.captured + self.config.interval - time.monotonic()
            if delay > 0:
                await asyncio.sleep(delay)
        self.captured = time.monotonic()
        obs = await self.env.observe()
        if (
            not math.isfinite(obs.timestamp)
            or obs.timestamp <= self.current.timestamp
            or obs.id == self.current.id
        ):
            raise Handoff("stale_frame")
        self.current = obs
        if self.clock_start is None:
            self.clock_start = obs.timestamp
        if obs.timestamp - self.clock_start >= self.config.timeout:
            raise Handoff("program_timeout")
        if self.env.steps >= self.max_steps:
            raise Handoff("step_limit")
        return obs

    def _watch(self, cases):
        self.watching = cases
        self.label = self.winner = None
        self.streak = 0
        self.log("watch", statement=self.index, cases=cases)

    async def _judge(self, cases):
        obs = self.current
        try:
            # Freeze a single frame across all questions. The judge may serialize locally.
            scores = await asyncio.wait_for(self._scores(obs, cases), self.config.judge_timeout)
        except (
            httpx.HTTPError,
            asyncio.TimeoutError,
            ValueError,
            TypeError,
            KeyError,
            RuntimeError,
        ) as exc:
            raise Handoff("judge_error") from exc
        self.log("check", frame=obs.id, timestamp=obs.timestamp, scores=scores)
        return scores

    async def _check(self):
        if not self.watching or self.winner:
            return
        obs = self.current
        scores = await self._judge(self.watching)
        yes = [k for k, p in scores.items() if p >= self.config.threshold]
        if len(yes) > 1:
            self.evidence = obs
            raise Handoff("conflicting_evidence")
        if not yes or any(
            p > 1 - self.config.threshold + 1e-9 for k, p in scores.items() if k != yes[0]
        ):
            self.label, self.streak = None, 0
            return
        self.streak = self.streak + 1 if self.label == yes[0] else 1
        self.label = yes[0]
        if self.streak >= self.config.hits:
            self.winner = self.label
            self._record_hit(self.winner, self.watching[self.winner])

    def _record_hit(self, key, condition):
        obs = self.evidence = self.current
        self.hit_count += 1
        images = self.trace.pictures(f"{self.request}-event-{self.hit_count}", (front(obs),))
        self.log(
            "hit", frame=obs.id, case=key, timestamp=obs.timestamp, pose=obs.pose, images=images
        )
        self.receipts.append(
            dict(event=key, condition=condition, frame=obs.id, timestamp=obs.timestamp)
        )

    async def _branch(self, condition):
        # A short-lived cue may already have vanished on the next frame.
        if self.current is not self.evidence:
            await self._frame()
        score = (await self._judge({"check": condition}))["check"]
        if score >= self.config.threshold:
            branch = "then"
        elif score <= 1 - self.config.threshold + 1e-9:
            branch = "else"
        else:
            self.evidence = self.current
            raise Handoff("uncertain_check")
        if not self._fresh():
            raise Handoff("stale_check")
        self._record_hit(branch, condition)
        return branch

    async def _scores(self, obs, cases):
        result = {}
        for key, text in cases.items():
            self.judge_calls += 1
            p = await self.config.judge(front(self.source), front(obs), text)
            if type(p) not in (int, float) or not 0 <= p <= 1:
                raise ValueError("Invalid probability")
            result[key] = p
        return result

    async def _take(self, deadline=None):
        if not self.winner:
            await self._hold()
        while not self.winner:
            await self._prepare()
            await self._frame()
            if deadline is not None and self.current.timestamp >= deadline:
                raise Handoff("wait_timeout")
            await self._check()
        key = self.winner
        self.watching = self.winner = None
        return key

    def _stamp(self):
        return self.current.timestamp if self.env.mode == "live" else self.captured

    def _fresh(self):
        return 0 <= time.monotonic() - self._stamp() <= self.config.freshness

    async def _wait(self, condition, timeout=None):
        await self._hold()
        self._watch({"yes": condition})
        if timeout is None:
            await self._take()
        else:
            deadline = self.current.timestamp + timeout if self.env.mode == "fixed-clock" else None
            try:
                await asyncio.wait_for(self._take(deadline), timeout)
            except asyncio.TimeoutError as exc:
                raise Handoff("wait_timeout") from exc
        if not self._fresh():
            raise Handoff("stale_permission")
        self.permission = (condition, self._stamp())

    async def _ground(self, box):
        # Resolve exactly the selected region. The reference and current view have
        # independent timestamps/poses. The backend retains the aligned depth.
        # A fresh, stationary trigger already has aligned depth. No extra poll delay.
        if (
            self.current is not self.evidence
            or self.current.motion.get("action")
            or not self._fresh()
        ):
            await self._frame()
        try:
            passage = await self.env.resolve_through(self.source, self.current, tuple(box))
            if not isinstance(passage, Passage):
                raise Handoff("unresolved_entrance")
            distance = passage.clearance(self.current.pose)
            if not math.isfinite(distance) or distance >= 0:
                raise Handoff("invalid_approach")
        except (KeyError, TypeError, ValueError) as exc:
            raise Handoff("invalid_passage") from exc
        if not self._fresh():
            raise Handoff("stale_geometry")
        self.log(
            "ground",
            statement=self.index,
            source=self.source.id,
            frame=self.current.id,
            region=box,
            clearance=distance,
        )
        return passage

    async def _move(self, target, until=None):
        if self.holding and self.current.motion.get("action"):
            await self._frame()
        while self.current.motion.get("resting"):
            await self._frame()
        if until == "event" and self.winner:
            return
        if self.permission and time.monotonic() - self.permission[1] > self.config.freshness:
            if "check" in self.prefix.steps[self.index - 1]:
                raise Handoff("stale_check")
            await self._wait(self.permission[0])
        passage = None
        if isinstance(target, list):
            bound = self.anchors[tuple(target)]
            if bound["status"] != "ok":
                raise Handoff(bound["reason"])
            command = dict(point=target)
            goal = bound["goal"]
        elif "through" in target:
            passage = await self._ground(target["through"])
            command = target
            goal = passage.goal
        else:
            command = target  # turn
        if self.permission and time.monotonic() - self.permission[1] > self.config.freshness:
            raise Handoff("stale_permission")
        self.permission = None
        if until and until != "event":
            self._watch({"interrupt": until})
        if self.env.steps >= self.max_steps:
            raise Handoff("step_limit")
        self.log("dispatch", statement=self.index, **command, frame=self.current.id)
        self.holding = False
        if "turn" in command:
            ack = await self.env.start_turn(command["turn"])
        else:
            ack = await self.env.start_goal(goal)
        receipt = dict(statement=self.index, **command, status=ack["status"])
        self.receipts.append(receipt)
        self.log("ack", statement=self.index, result=ack)
        if ack["status"] not in ("accepted", "arrived"):
            raise Handoff(ack.get("reason", "goal_rejected"))
        if passage and ack["status"] == "arrived":
            await self._frame()
        while ack["status"] != "arrived":
            await self._prepare()
            obs = await self._frame()
            status = self.env.motion_status(obs)
            self.log("motion", statement=self.index, status=status, **obs.metadata())
            if status not in ("arrived", "moving"):
                receipt["status"] = "blocked"
                raise Handoff("blocked")
            await self._check()
            if status == "arrived":
                break
            if until and self.winner:
                receipt["status"] = "interrupted"
                # A ready branch can replace the approach directly; otherwise hold.
                following = self.prefix.steps[self.index : self.index + 1]
                if until != "event":
                    self.watching = self.winner = None
                if not (
                    until == "event"
                    and following
                    and "choose" in following[0]
                    and "when" not in following[0]
                    and isinstance(following[0]["choose"][self.winner], list)
                ):
                    await self._hold()
                return
        if passage:
            try:
                clearance = passage.clearance(self.current.pose)
            except (KeyError, TypeError, ValueError):
                clearance = math.nan
            if math.isfinite(clearance):
                receipt["clearance_m"] = clearance
            if not math.isfinite(clearance) or clearance < passage.margin:
                receipt["status"] = "incomplete"
                raise Handoff("incomplete_crossing")
        receipt["status"] = "arrived"
        if until != "event":
            self.watching = self.winner = None

    async def _drive(self):
        bound = await self.env.bind_program(self.source)
        if bound["status"] != "bound":
            raise Handoff(bound["reason"])
        while True:
            await self._prepare()
            if self.index == len(self.prefix.steps):
                if self.final:
                    return "complete"
                if self.watching and not self.winner:
                    await self._frame()
                    await self._check()
                else:
                    self.changed.clear()
                    await self.changed.wait()
                continue
            step = self.prefix.steps[self.index]
            self.index += 1
            self.log("statement", statement=self.index, step=step)
            if "look" in step:
                if self.watching:
                    await self._take()
                return "look"
            if "stop" in step:
                return "stop"
            if "watch" in step:
                self._watch(step["watch"])
            elif "wait_until" in step:
                await self._wait(step["wait_until"], step.get("timeout_s"))
            elif "choose" in step or "check" in step:
                if "check" in step:
                    target = step[await self._branch(step["check"])]
                else:
                    key = await self._take()
                    target = step["choose"][key]
                    if "when" in step:
                        await self._wait(step["when"][key])
                if target == {"look": True}:
                    await self._hold()
                    return "look"
                await self._move(target)
            elif "turn" in step:
                await self._move(step)
            else:
                await self._move(step["go"], step.get("until"))
