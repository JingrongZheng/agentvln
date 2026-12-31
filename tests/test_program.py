"""Offline programs, including a real SSE stream that withholds its suffix until motion."""

import asyncio
import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

import httpx
import numpy as np

from agentvln.backends.go2 import Go2
from agentvln.burst import BurstContext
from agentvln.cli import demo_reply, dispatch, parse
from agentvln.contracts import Observation, Picture, Task, encode
from agentvln.history import Memory, Trace
from agentvln.model import Chat
from agentvln.nav_schema import Prefix, nav_schema
from agentvln.program import Program, Session
from agentvln.runtime import run
from agentvln.scan import ScanNavigator
from agentvln.tools import Tools

from .test_burst import review
from .test_go2 import K

WATCH = {"watch": {"L": "enter left", "R": "enter right"}}
CHOICE = {"choose": {"L": [0.25, 0.8], "R": [0.75, 0.8]}}
LOOK = {"look": True}
GO = {"go": [0.5, 0.9]}


class Backend:
    mode = "fixed-clock"
    capabilities = {"goto_pixel", "wait", "continue"}

    def __init__(self):
        self.steps = self.frames = self.halts = 0
        self.started = asyncio.Event()
        self.moves = []
        self.moving = False
        self.blocked = False

    async def observe(self, four=False):
        self.frames += 1
        n = self.frames
        return Observation(
            str(n),
            n / 10,
            dict(x=n),
            dict(action="nav" if self.moving else ""),
            (Picture("front", str(n).encode()),),
        )

    async def halt(self):
        self.halts += 1
        self.moving = False

    async def bind_program(self, obs):
        return {"status": "bound"}

    async def bind_point(self, obs, u, v):
        return dict(status="ok", goal=(obs.id, u, v))

    async def start_goal(self, goal):
        self.steps += 1
        self.moves.append(goal)
        self.started.set()
        self.moving = True
        return {"status": "accepted"}

    def motion_status(self, obs):
        self.moving = False
        return "blocked" if self.blocked else "arrived"


class SlowSSE(httpx.AsyncByteStream):
    def __init__(self, backend, truncate=False):
        self.env = backend
        self.truncate = truncate

    async def __aiter__(self):
        def chunk(fn):
            item = {"index": 0, "function": fn}
            if "name" in fn:
                item["id"] = "stream-test"
            return (
                "data: " + encode({"choices": [{"delta": {"tool_calls": [item]}}]}) + "\n\n"
            ).encode()

        yield chunk(dict(name="run_nav", arguments='{"source":"1","steps":[{"go":[0.5,'))
        await asyncio.sleep(0)
        assert not self.env.moves
        yield chunk(dict(arguments="0.9]},"))
        # The decoder must not wait for the closing tool-call fragment before dispatch.
        await asyncio.wait_for(self.env.started.wait(), 1)
        if not self.truncate:
            yield chunk(dict(arguments='{"look":true}]}'))
            yield b'data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}\n\n'
        yield b"data: [DONE]\n\n"


class ProgramTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.env = Backend()
        self.events = []
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        self.hit = asyncio.Event()

        def record(name, data):
            self.events.append((name, data))
            if name == "program_hit":
                self.hit.set()

        self.trace = Trace(self.path / "trace", record)

    async def session(self, judge=None, max_steps=20, **kw):
        config = Program(judge, **kw)
        s = Session(
            config,
            config.schema(Tools(self.env)),
            self.env,
            await self.env.observe(),
            self.trace,
            "test",
            max_steps,
        )
        self.addAsyncCleanup(s.close)
        return s

    async def play(self, steps, judge=None, **kwargs):
        s = await self.session(judge, **kwargs)
        return await s.finish(dict(source=s.source.id, steps=steps))

    async def stream(self, truncate=False):
        self.bodies = []

        def reply(req):
            self.bodies.append(json.loads(req.content))
            if len(self.bodies) == 1:
                return httpx.Response(200, stream=SlowSSE(self.env, truncate))
            if len(self.bodies) == 2:
                return demo_reply("stop", {}, "stop")
            return demo_reply(*review(True), "review")

        async with httpx.AsyncClient(
            base_url="https://api.deepseek.com/v1/", transport=httpx.MockTransport(reply)
        ) as client:
            return await run(
                Task("go"),
                Chat(client, "demo"),
                Tools(self.env),
                Memory(),
                BurstContext(steps=1),
                self.trace,
                program=Program(stream=True),
            )

    async def test_streaming_motion_precedes_tool_end_and_look_uses_fast(self):
        result = await self.stream()
        self.assertEqual(result["calls"], {"run_nav": 1, "stop": 1})
        self.assertEqual(self.env.moves, [("1", 0.5, 0.9)])
        events = [k for k, v in self.events]
        self.assertLess(events.index("program_dispatch"), events.index("decision"))
        self.assertEqual(
            [b["thinking"]["type"] for b in self.bodies], ["disabled", "disabled", "enabled"]
        )
        first, second = [b["messages"] for b in self.bodies[:2]]
        self.assertEqual(first, second[: len(first)])
        self.assertIn('"observation_id":"3"', second[-1]["content"][0]["text"])
        self.assertEqual(self.env.halts, 1)

    async def test_stream_truncation_cancel_and_stop(self):
        with self.assertRaisesRegex(ValueError, "incomplete"):
            await self.stream(truncate=True)
        self.assertEqual(len(self.env.moves), 1)
        self.assertEqual(self.env.halts, 1)
        self.assertIn("program_cancel", [k for k, v in self.events])

    def test_fragments_and_wrong_source(self):
        raw = encode(dict(source="1", steps=[WATCH, CHOICE, LOOK]))
        p = Prefix(nav_schema(True), "1")
        for i in range(len(raw)):
            p.feed(raw[: i + 1])
        self.assertEqual(p.steps, [WATCH, CHOICE])
        p.finish(json.loads(raw))
        self.assertEqual(p.steps, [WATCH, CHOICE, LOOK])
        p = Prefix(nav_schema(True), "2")
        p.feed(raw)
        self.assertFalse(p.steps)
        with self.assertRaises(ValueError):
            p.finish(json.loads(raw))

    async def test_wait_then_act_then_new_information(self):
        judge = AsyncMock(side_effect=[0.0, 0.85, 0.86, 0.99, 0.99])
        out = await self.play(
            [{"wait_until": "green"}, GO, {"wait_until": "door open"}, LOOK], judge
        )
        self.assertEqual(out.data["reason"], "look")
        self.assertEqual(self.env.moves, [("1", 0.5, 0.9)])
        self.assertEqual(out.images[0].jpeg, b"7")
        self.assertEqual(out.data["executed"][1]["status"], "arrived")
        self.assertEqual(judge.await_count, 5)

    async def test_select_one_branch_only_and_require_current_permission(self):
        judge = AsyncMock(side_effect=[0.1, 0.95, 0.0, 0.9, 0.0, 0.9, 0.95])
        out = await self.play(
            [WATCH, {**CHOICE, "when": {"L": "left clear", "R": "right clear"}}, LOOK], judge
        )
        self.assertEqual(self.env.moves, [("1", 0.75, 0.8)])
        self.assertEqual(out.data["executed"][0]["event"], "R")
        self.assertEqual([c.args[-1] for c in judge.await_args_list[4:]], ["right clear"] * 3)
        self.assertEqual(
            [c.args[1].jpeg for c in judge.await_args_list[:4]], [b"2", b"2", b"3", b"3"]
        )

    async def test_conflict_and_uncertainty_never_guess(self):
        judge = AsyncMock(side_effect=[0, 0, 0.9, 0.5, 0.9, 0.9])
        result = await self.play([WATCH, CHOICE], judge, hits=1)
        self.assertEqual(result.data["reason"], "conflicting_evidence")
        self.assertFalse(self.env.moves)

    async def test_wait_for_visual_decision_has_no_motion(self):
        result = await self.play([{"wait_until": "lift opens"}, LOOK], AsyncMock(return_value=1))
        self.assertEqual(result.data["reason"], "look")
        self.assertEqual(result.data["evidence"]["observation_id"], "3")
        self.assertFalse(self.env.moves)

    async def test_streamed_watch_captures_fact_before_targets_arrive(self):
        judge = AsyncMock(side_effect=[0, 1])
        session = await self.session(judge, hits=1, stream=True)
        session.feed("run_nav", '{"source":"1","steps":[' + encode(WATCH) + ",")

        await asyncio.wait_for(self.hit.wait(), 1)
        self.assertEqual(self.env.moves, [])
        result = await session.finish(
            dict(source="1", steps=[WATCH, {**GO, "until": "event"}, CHOICE, LOOK])
        )
        self.assertEqual(result.data["reason"], "look")
        self.assertEqual(self.env.moves, [("1", 0.75, 0.8)])
        self.assertEqual(judge.await_count, 2)

    async def test_delayed_go_must_recheck_green(self):
        judge = AsyncMock(side_effect=[1, 0, 0, 1])
        session = await self.session(judge, hits=1, stream=True)
        wait = {"wait_until": "green"}
        session.feed("run_nav", '{"source":"1","steps":[' + encode(wait) + ",")

        await asyncio.wait_for(self.hit.wait(), 1)
        session.permission = ("green", time.monotonic() - 1)
        result = await session.finish(dict(source="1", steps=[wait, GO, LOOK]))
        self.assertEqual(judge.await_count, 4)
        self.assertEqual(result.data["reason"], "look")
        self.assertEqual(len(self.env.moves), 1)
        hits = [i for i, (k, v) in enumerate(self.events) if k == "program_hit"]
        self.assertEqual(len(hits), 2)
        self.assertLess(hits[-1], [k for k, v in self.events].index("program_dispatch"))

    async def test_cancel_while_checking_discards_future_action(self):
        entered = asyncio.Event()

        async def judge(*args):
            entered.set()
            await asyncio.Event().wait()

        session = await self.session(judge)
        task = asyncio.create_task(session.finish(dict(source="1", steps=[WATCH, CHOICE])))
        await asyncio.wait_for(entered.wait(), 1)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertTrue(session.worker.done())
        self.assertFalse(self.env.moves)

    async def test_capability_constraints(self):
        with self.assertRaises(ValueError):
            Program().schema(Tools(self.env, disabled=["goto_pixel"]))
        with self.assertRaises(ValueError):
            Program().schema(Tools(Go2(live=True)))
        schema = Program().schema(Tools(self.env))
        self.assertNotIn("wait_until", encode(schema))
        self.assertNotIn("watch", encode(schema))
        schema = Program(AsyncMock()).schema(Tools(self.env, disabled=["wait"]))
        self.assertNotIn("watch", encode(schema))
        self.assertEqual(parse(["run", "go", "--program", "stream"]).context, "event")
        self.assertEqual(parse(["run", "go"]).context, "summary")

    async def test_sensor_failure_halts_before_stream_tail(self):
        session = await self.session(stream=True)
        self.env.observe = AsyncMock(side_effect=RuntimeError("lost camera"))
        session.feed("run_nav", '{"source":"1","steps":[' + encode(GO) + ",")
        with self.assertRaisesRegex(RuntimeError, "lost camera"):
            await asyncio.wait_for(session.worker, 1)
        self.assertEqual(len(self.env.moves), 1)
        self.assertEqual(self.env.halts, 1)
        self.assertFalse(session.final)

    async def test_interrupt_resume(self):
        self.env.motion_status = lambda obs: "moving" if len(self.env.moves) == 1 else "arrived"
        judge = AsyncMock(side_effect=[0.0, 1.0, 0.0, 1.0])
        result = await self.play(
            [{**GO, "until": "light red"}, {"wait_until": "green"}, GO, LOOK], judge, hits=1
        )
        self.assertEqual(self.env.halts, 1)
        self.assertEqual(len(self.env.moves), 2)
        self.assertEqual(result.data["executed"][0]["status"], "interrupted")
        self.assertEqual(result.data["executed"][-1]["status"], "arrived")

    async def test_bad_permissions_and_unavailable_judge(self):
        for p in [float("nan"), True, -1, 2, None]:
            result = await self.play([{"wait_until": "green"}, GO], AsyncMock(return_value=p))
            self.assertEqual(result.data["reason"], "judge_error")
        result = await self.play([{"wait_until": "green"}, GO])
        self.assertEqual(result.data["status"], "rejected")
        self.assertFalse(self.env.moves)

    async def test_bad_program_no_side_effects(self):
        for tail in [
            [{"go": [2, 0]}],
            [{"stop": True}, GO],
            [LOOK, GO],
            [WATCH],
            [WATCH, {"choose": {"R": [0, 0], "X": [1, 1]}}],
            [CHOICE],
            [{"go": [True, 0.5]}],
            [{"go": [0, 0], "until": "event"}],
            [{"shell": "do not execute"}],
        ]:
            with self.subTest(tail=tail):
                result = await self.play([GO, *tail], AsyncMock())
                self.assertEqual(result.data["status"], "rejected")
                self.assertFalse(self.env.moves)

    async def test_timeout_budget_blockage_and_stale_frame(self):
        result = await self.play(
            [{"wait_until": "green"}, GO], AsyncMock(return_value=0), timeout=0.4
        )
        self.assertEqual(result.data["reason"], "program_timeout")
        self.assertFalse(self.env.moves)
        result = await self.play([GO, GO], max_steps=1)
        self.assertEqual(result.data["reason"], "step_limit")
        self.env.blocked = True
        result = await self.play([GO, GO])
        self.assertEqual(result.data["reason"], "blocked")
        obs = await self.env.observe()
        self.env.observe = AsyncMock(return_value=obs)
        result = await self.play([{"wait_until": "green"}, GO], AsyncMock(return_value=1))
        self.assertEqual(result.data["reason"], "stale_frame")
        self.assertEqual(len(self.env.moves), 2)

    async def test_simulator_end_to_end_both_modes(self):
        for mode in ("local", "stream"):
            out = self.path / mode
            result = await dispatch(
                parse(["demo", "--program", mode, "--context", "burst", "--out", str(out)])
            )
            self.assertEqual(result["reason"], "stop")
            self.assertEqual(result["calls"], {"run_nav": 1, "stop": 1})
            events = [json.loads(line) for line in (out / "events.jsonl").read_text().splitlines()]
            self.assertEqual(
                [e["phase"] for e in events if e["event"] == "request"], ["fast", "fast"]
            )
            hits = [e["case"] for e in events if e["event"] == "program_hit"]
            self.assertEqual(hits, ["L", "yes"])
            acks = [e["result"] for e in events if e["event"] == "program_ack"]
            self.assertTrue(acks[-1]["replaced"])
            self.assertAlmostEqual(result["final_pose"]["y"], -7.16, places=2)

    async def test_go2_original_depth_and_expiry(self):
        env = Go2(live=True, planner="scan")
        env.trial = AsyncMock()
        obs = env.obs = Observation("1", time.monotonic(), {}, {}, ())
        env.k, env.depth = K, np.ones((480, 640))
        await env.bind_program(obs)
        env.depth = np.zeros((480, 640))
        goal = (await env.bind_point(obs, 0.5, 0.65))["goal"]
        self.assertEqual(goal["frame"], obs.timestamp)
        self.assertGreater(goal["forward"], 1)
        env.trial.send.return_value = {"seq": "1"}
        with patch("agentvln.backends.go2.time.monotonic", return_value=obs.timestamp + 9):
            result = await env.start_goal(goal)
        self.assertEqual(result["reason"], "Frame expired")
        env.trial.send.assert_awaited_once_with("ping")

    def test_scan_rechecks_current_pose(self):
        nav = ScanNavigator()
        nav.node, nav.pub = Mock(), Mock()
        nav.sensor_t = nav.odom_t = 10.0
        nav.node.count_publishers.return_value = nav.pub.get_subscription_count.return_value = 1
        stamp = nav.node.get_clock.return_value.now.return_value.to_msg.return_value
        stamp.sec, stamp.nanosec = 1, 0
        nav.pose_history.extend([(9, (0, 0, 0.3), (0, 0, 0, 1)), (10, (0, 0, 0.3), (0, 0, 1, 0))])
        reason = nav.submit(dict(frame=9, forward=1, left=0, up=-0.3, program=True), 10)
        self.assertIn("no longer in range", reason)
        nav.pub.publish.assert_not_called()
