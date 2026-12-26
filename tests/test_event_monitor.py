import asyncio
import base64
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock

import httpx
from PIL import Image

from agentvln.backends.rac import RacDirect
from agentvln.contracts import Call, Task
from agentvln.event_monitor import FIXED, EventMonitor, OneJev
from agentvln.history import Context, Memory, Trace
from agentvln.runtime import run
from agentvln.tools import Tools

RIGHT = "The path on the right is clear now."


def wait(frame="obs_0", until=(RIGHT,), timeout=4):
    return Call("wait", dict(source=frame, timeout_s=timeout, until=list(until)), "w" + frame)


class ScriptedBridge:
    """The protocol double advances only on WAIT. No external calls or simulated scores."""

    def __init__(self, budget=100):
        self.budget = budget
        self.step = 0
        self.actions = []
        self.ready = False

    async def __call__(self, name, **args):
        if name == "observe":
            self.ready = True
            meta = dict(
                public_step=self.step, sim_time_s=self.step / 10, observation_id=f"obs_{self.step}"
            )
            buffer = io.BytesIO()
            Image.new("RGB", (32, 24), "black" if self.step == 0 else "white").save(buffer, "PNG")
            return [
                {"type": "text", "text": json.dumps(meta)},
                {"type": "image", "data": base64.b64encode(buffer.getvalue()).decode()},
            ]
        if name != "step" or not self.ready:
            raise AssertionError("Each step must follow an observation")
        self.ready = False
        (action,) = args["actions"]
        self.actions.append(action)
        self.step = min(self.step + (5 if action else 0), self.budget)
        remaining = self.budget - self.step
        receipt = dict(remaining_public_steps=remaining, episode_over=not remaining or not action)
        return [{"type": "text", "text": json.dumps(receipt)}]


class MonitorTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def setup_tools(self, arm="D", judge=None, budget=100, **kwargs):
        bridge = ScriptedBridge(budget)
        env = RacDirect(budget, bridge)
        trace = Trace(self.root / arm)
        monitor = EventMonitor(env, trace, arm, judge, **kwargs)
        return Tools(env, wait_tool=monitor), bridge, trace

    async def test_abcd_same_input(self):
        for arm in "ABCD":
            with self.subTest(arm=arm):
                judge = AsyncMock(side_effect=[0.9, 0.2, 0.81, 0.89])
                tools, bridge, trace = self.setup_tools(arm, judge)
                r = await tools.run(wait(), await tools.env.observe())
                self.assertEqual(r.data["reason"], "poll" if arm == "A" else "event")
                self.assertEqual(r.data["elapsed_s"], 1 if arm in "AB" else 2)
                self.assertEqual(bridge.actions, [4] * (2 if arm in "AB" else 4))
                self.assertEqual(judge.await_count, 4 if arm in "CD" else 0)
                if arm in "CD":
                    self.assertEqual(judge.await_args.args[-1], FIXED if arm == "C" else RIGHT)
                    self.assertEqual(r.data["score"], 0.89)
                self.assertEqual(r.data["observation_id"], (await tools.env.observe()).id)

    async def test_main_agent_sleeps_until_one_receipt_and_must_stop_explicitly(self):
        def reply(request):
            payload = json.loads(request.content)
            self.assertEqual(request.url.path, "/v1/systemone")
            self.assertIn(RIGHT, payload["questions"]["wake"]["instructions"])
            self.assertEqual(payload["questions"]["wake"]["type"], "noul")
            self.assertNotEqual(*payload["media"])
            return httpx.Response(200, json={"answers": {"wake": {"noul": 0.91}}})

        async with httpx.AsyncClient(
            base_url="http://fixture", transport=httpx.MockTransport(reply)
        ) as client:
            tools, bridge, trace = self.setup_tools(judge=OneJev(client))
            model = AsyncMock(model="script")
            model.decide.side_effect = [wait(), Call("stop", {}, "s")]
            result = await run(Task("Walk right"), model, tools, Memory(), Context(), trace)
        self.assertEqual(bridge.actions, [4, 4, 0])
        self.assertEqual(result["turns"], 2)
        second = model.decide.await_args.args[0]
        self.assertIn("obs_10", second[-1]["content"][0]["text"])
        messages = [json.loads(m["content"]) for m in second if m["role"] == "tool"]
        self.assertEqual([m["reason"] for m in messages], ["event"])
        rows = [json.loads(line) for line in (trace.path / "events.jsonl").read_text().splitlines()]
        self.assertEqual(sum(r["event"] == "monitor_check" for r in rows), 2)

    async def test_timer_validation_and_timeout_priority(self):
        judge = AsyncMock(return_value=0.99)
        tools, bridge, _ = self.setup_tools(judge=judge)
        obs = await tools.env.observe()
        for call in (wait("stale"), wait(timeout=0.6), wait(until=[" "]), wait(until=["A", "B"])):
            self.assertEqual((await tools.run(call, obs)).data["status"], "rejected")
        self.assertFalse(bridge.actions)
        result = await tools.run(wait(until=[], timeout=1), obs)
        self.assertEqual(result.data["reason"], "timeout")
        judge.assert_not_awaited()
        result = await tools.run(wait("obs_10", timeout=1), await tools.env.observe())
        self.assertEqual(result.data["reason"], "timeout")
        self.assertIsNone(result.data["score"])
        self.assertEqual(judge.await_count, 1)

    async def test_repeated_frame_cannot_confirm_a_hit(self):
        judge = AsyncMock(return_value=0.99)
        tools, _, _ = self.setup_tools(judge=judge)
        obs = await tools.env.observe()
        frame = await tools.env.wait_tick()
        tools.env.wait_tick = AsyncMock(side_effect=[frame, frame])
        result = await tools.run(wait(), obs)
        self.assertEqual(result.data["reason"], "stale_frame")
        self.assertEqual(judge.await_count, 1)

    async def test_budget_does_not_cause_stop_or_extra_request(self):
        tools, bridge, trace = self.setup_tools("A", budget=7)
        model = AsyncMock(model="script")
        model.decide.return_value = wait()
        result = await run(Task("Walk"), model, tools, Memory(), Context(), trace, max_steps=7)
        self.assertEqual(result["reason"], "step_limit")
        self.assertEqual(bridge.actions, [4, 4])
        self.assertEqual(model.decide.await_count, 1)

    async def test_failed_or_hung_judge_yields_control(self):
        async def slow(*_):
            await asyncio.sleep(60)

        judge = AsyncMock(side_effect=[float("nan"), httpx.ConnectError("down")])
        tools, bridge, _ = self.setup_tools(judge=judge, judge_timeout_s=0.05)
        for i in range(3):
            if i == 2:
                judge.side_effect = slow
            obs = await tools.env.observe()
            result = await tools.run(wait(obs.id), obs)
            self.assertEqual(result.data["reason"], "monitor_error")
            self.assertIsNone(result.data["score"])
        self.assertEqual(bridge.actions, [4, 4, 4])

    async def test_cancellation_never_resumes_or_moves(self):
        started = asyncio.Event()

        async def block(*_):
            started.set()
            await asyncio.sleep(60)

        tools, bridge, trace = self.setup_tools(judge=block)
        model = AsyncMock(model="script")
        model.decide.return_value = wait()
        task = asyncio.create_task(run(Task("Go"), model, tools, Memory(), Context(), trace))
        await asyncio.wait_for(started.wait(), 2)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual(bridge.actions, [4])
        self.assertEqual(model.decide.await_count, 1)

    async def test_replay_freezes_first_condition_and_censors_at_end(self):
        import event_experiments as ex

        tools, bridge, trace = self.setup_tools("A")
        trace.log("experiment", arm="A")
        model = AsyncMock(model="script")
        model.decide.side_effect = [
            wait(),
            wait("obs_10", until=["A different condition."]),
            Call("step", {"source": "obs_20", "action": "left"}, "turn"),
            wait("obs_25", until=[]),
            Call("stop", {}, "s"),
        ]
        await run(Task("Go right"), model, tools, Memory(), Context(), trace)
        path = trace.path / "events.jsonl"
        stats = ex.summary(path)
        self.assertEqual((stats["wait_segments"], stats["wait_calls"]), (2, 3))
        self.assertEqual(stats["wait_sim_s"], 3)
        self.assertEqual(stats["eligible_segments"], 1)
        judge = AsyncMock(side_effect=[0.1, 0.1, 0.9, 0.9, 0, 0, 0, 0])
        rows = [r async for r in ex.replay(path, self.root / "out", judge)]
        self.assertEqual([r["reason"] for r in rows], ["event", "event", "censored", "timer_only"])
        self.assertEqual(rows[1]["elapsed_s"], 2)
        self.assertEqual(rows[2]["condition"], RIGHT)
        self.assertEqual(rows[2]["checks"], 4)
        self.assertEqual(bridge.actions, [4, 4, 4, 4, 2, 4, 4, 0])
