"""End-to-end upper-layer tests. No simulator truth is exposed to the model."""

import json
import math
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import AsyncMock

import httpx

from agentvln.backends.sim import SkyDive
from agentvln.cli import demo_reply, dispatch, parse
from agentvln.contracts import Call, Task, encode
from agentvln.history import EventContext, Memory, Trace
from agentvln.model import Chat
from agentvln.passage import Passage
from agentvln.program import Program, Session
from agentvln.runtime import run
from agentvln.tools import Tools

from .test_program import GO, LOOK, WATCH, Backend

BOX = [0.1, 0.2, 0.45, 0.9]
THROUGH = {"through": BOX}
WAIT = {"wait_until": "left door open"}
CHECK = {"check": "person going left", "then": THROUGH, "else": LOOK}
STOP = {"stop": True}
FOOTPRINT = ((-0.32, -0.14), (-0.32, 0.14), (0.32, 0.14), (0.32, -0.14))


class Lobby(Backend):
    """Adapter fixture with a measured entrance at x=1 and a configurable final pose."""

    planner = "rpp"  # The simulation backend can use a different controller than Go2.

    def __init__(self):
        super().__init__()
        self.x = 0.0
        self.yaw = 0.0
        self.arrival = 1.5
        self.resolved = []

    async def observe(self, four=False):
        frame = await super().observe(four)
        return replace(frame, pose=dict(x=self.x, y=0.0, yaw=self.yaw))

    async def resolve_through(self, source, current, region):
        self.resolved.append((source.id, current.id, region))
        return Passage("far_side", (1, 0), (1, 0), FOOTPRINT, 0.05)

    async def start_goal(self, goal):
        if goal == "far_side":
            self.x = self.arrival
        return await super().start_goal(goal)

    async def start_turn(self, degrees):
        self.yaw += math.radians(degrees)
        return await super().start_goal(("turn", degrees))


class EventProgramTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.env = Lobby()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name)
        self.events = []
        self.trace = Trace(self.path / "trace", lambda k, v: self.events.append((k, v)))

    async def play(self, steps, scores=(), **opts):
        self.judge = AsyncMock(side_effect=scores)
        cfg = Program(self.judge, hits=1, **opts)
        source = await self.env.observe()
        s = Session(cfg, cfg.schema(Tools(self.env)), self.env, source, self.trace, "test", 500)
        self.addAsyncCleanup(s.close)
        return await s.finish(dict(source=source.id, steps=steps))

    async def test_sensor_to_stop_in_one_streamed_call(self):
        bodies = []

        def reply(req):
            body = json.loads(req.content)
            bodies.append(body)
            self.assertNotIn("thinking", body)
            tools = [t["function"]["name"] for t in body["tools"]]
            self.assertNotIn("escalate", tools)
            self.assertNotIn("goto_pixel", tools)
            self.assertIn("run_nav", tools)
            steps = [WAIT, {"go": THROUGH}, {"turn": 180}, STOP]
            return demo_reply("run_nav", dict(source="1", steps=steps), "1")

        judge = AsyncMock(side_effect=[0.0, 1.0, 1.0])
        async with httpx.AsyncClient(
            base_url="https://api.deepseek.com/v1/", transport=httpx.MockTransport(reply)
        ) as client:
            result = await run(
                Task("Enter and turn around"),
                Chat(client, "test"),
                Tools(self.env),
                Memory(),
                EventContext(),
                self.trace,
                program=Program(judge, stream=True),
            )
        self.assertEqual(len(bodies), 1)
        self.assertEqual(result["llm_calls"], 1)
        self.assertEqual(result["judge_calls"], 3)
        self.assertEqual(result["summary_requests"], 0)
        self.assertEqual(result["reason"], "stop")
        self.assertEqual(self.env.resolved, [("1", "4", tuple(BOX))])
        self.assertEqual(self.env.moves, ["far_side", ("turn", 180)])
        events = [k for k, _ in self.events]
        self.assertLess(events.index("program_hit"), events.index("program_ground"))
        self.assertLess(events.index("program_ground"), events.index("program_dispatch"))
        receipt = next(v["result"] for k, v in self.events if k == "result")
        self.assertAlmostEqual(receipt["executed"][1]["clearance_m"], 0.18)

    async def test_incomplete_crossing_discards_turn_and_stop(self):
        self.env.arrival = 1.2
        out = await self.play([WAIT, {"go": THROUGH}, {"turn": 180}, STOP], [1])
        self.assertEqual(out.data["reason"], "incomplete_crossing")
        self.assertEqual(out.data["executed"][-1]["status"], "incomplete")
        self.assertLess(out.data["executed"][-1]["clearance_m"], 0)
        self.assertEqual(self.env.moves, ["far_side"])
        self.assertEqual(self.env.halts, 2)  # waiting and incomplete crossing

    def test_rotated_full_footprint(self):
        gate = Passage("far", (1, 0), (1, 0), FOOTPRINT, 0.05)
        self.assertAlmostEqual(gate.clearance(dict(x=1.3, y=2, yaw=0)), -0.02)
        self.assertAlmostEqual(gate.clearance(dict(x=1.3, y=2, yaw=math.pi / 2)), 0.16)

    async def test_unresolved_door_has_no_pixel_fallback(self):
        self.env.resolve_through = AsyncMock(return_value=None)
        out = await self.play([WAIT, {"go": THROUGH}, GO], [1])
        self.assertEqual(out.data["reason"], "unresolved_entrance")
        self.assertFalse(self.env.moves)

    async def test_no_branch_on_unknown_or_timeout(self):
        out = await self.play([CHECK, GO], [0.51])
        self.assertEqual(out.data["reason"], "uncertain_check")
        out = await self.play([{**WAIT, "timeout_s": 0.15}, GO], [0])
        self.assertEqual(out.data["reason"], "wait_timeout")
        self.assertFalse(self.env.moves)

    async def test_check_uses_trigger_evidence_and_look_exits(self):
        out = await self.play([WAIT, CHECK, GO], [1, 0.1])
        self.assertEqual(
            self.judge.await_args_list[0].args[1], self.judge.await_args_list[1].args[1]
        )
        self.assertEqual(out.data["reason"], "look")
        self.assertEqual(out.data["executed"][-1]["event"], "else")
        self.assertFalse(self.env.resolved)
        self.assertFalse(self.env.moves)

    async def test_only_chosen_branch_needs_valid_geometry(self):
        self.env.bind_point = AsyncMock(return_value={"status": "rejected", "reason": "bad depth"})
        choice = {"choose": {"L": THROUGH, "R": [0.8, 0.9]}}
        out = await self.play([WATCH, choice, LOOK], [1, 0])
        self.assertEqual(out.data["reason"], "look")
        self.assertEqual(self.env.moves, ["far_side"])
        self.assertEqual(len(self.env.resolved), 1)

    async def test_context_only_reports_executed_branch_and_last_evidence(self):
        self.env.resolve_through = AsyncMock(return_value=None)
        model = AsyncMock()
        model.model = "test"
        choice = {"choose": {"L": THROUGH, "R": GO["go"]}}
        model.decide.side_effect = [
            Call(
                "run_nav",
                dict(source="1", steps=[WATCH, choice, LOOK]),
                "a",
                dict(prompt_tokens=200, completion_tokens=10),
            ),
            Call("stop", {}, "b", dict(prompt_tokens=300, completion_tokens=5)),
        ]
        judge = AsyncMock(side_effect=[0, 1])
        result = await run(
            Task("follow"),
            model,
            Tools(self.env),
            Memory(),
            EventContext(),
            self.trace,
            program=Program(judge, hits=1),
        )
        self.assertEqual(result["llm_calls"], 2)
        self.assertEqual(result["prompt_tokens"], 500)
        self.assertEqual(result["completion_tokens"], 15)
        messages = model.decide.await_args_list[-1].args[0]
        self.assertNotIn("enter left", encode(messages))
        self.assertNotIn("choose", encode(messages))
        self.assertIn("enter right", encode(messages))
        self.assertIn("HISTORICAL event 2", encode(messages))
        self.assertIn('"observation_id":"4"', messages[-1]["content"][0]["text"])
        self.env.resolve_through.assert_not_awaited()

    async def test_capability_gating_and_invalid_box(self):
        schema = Program().schema(Tools(Backend()))
        names = encode(schema["function"]["parameters"])
        for key in ["check", "through", "turn", "wait_until"]:
            self.assertNotIn(key, names)
        for steps in (
            [GO, {"go": {"through": [0.5, 0.1, 0.4, 0.9]}}],
            [GO, {"check": "open", "then": GO["go"], "else": {"through": [0, 0, 0, 1]}}],
            [GO, {"turn": 720}],
            [GO, STOP, LOOK],
        ):
            self.assertEqual((await self.play(steps)).data["status"], "rejected")
        self.assertFalse(self.env.moves)

    async def test_skydive_turn_with_existing_simulator(self):
        async with SkyDive() as env:
            self.env = env
            initial = (await env.observe()).pose["yaw"]
            out = await self.play([{"turn": 180}, LOOK])
            self.assertEqual(out.data["reason"], "look")
            self.assertAlmostEqual((await env.observe()).pose["yaw"] - initial, math.pi)

    async def test_demo_no_review(self):
        for mode in ("local", "stream"):
            out = self.path / mode
            result = await dispatch(parse(["demo", "--program", mode, "--out", str(out)]))
            self.assertEqual(result["reason"], "stop")
            self.assertEqual(result["summary_requests"], 0)
            self.assertEqual(result["llm_calls"], 2)
            self.assertEqual(result["judge_calls"], 6)
