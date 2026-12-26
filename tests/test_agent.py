import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock

import httpx

from agentvln.backends.sim import SkyDive
from agentvln.cli import dispatch, parse
from agentvln.contracts import Call, Observation, Picture, Result, Task, Turn, encode
from agentvln.history import Context, Memory, Trace
from agentvln.model import Chat
from agentvln.runtime import run
from agentvln.tools import Tools, function


def obs(i):
    return Observation(f"frame-{i}", i, {}, {}, (Picture("front", b"img"),))


def turn(i):
    return Turn(
        i, obs(i), Call("map", {}, f"call-{i}"), Result({"status": "ok"}, (Picture("map", b"map"),))
    )


class AgentTests(unittest.IsolatedAsyncioTestCase):
    async def test_real_simulator_sse_and_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "demo"
            result = await dispatch(parse(["demo", "--out", str(folder)]))
            events = [
                json.loads(line) for line in (folder / "events.jsonl").read_text().splitlines()
            ]
            self.assertEqual(result["reason"], "stop")
            self.assertEqual(result["turns"], 6)
            self.assertAlmostEqual(result["final_pose"]["y"] + 8.3, 1.14, places=3)
            requests = [e for e in events if e["event"] == "request"]
            self.assertEqual(requests[2]["motion"]["action"], "导航")
            self.assertEqual(requests[-1]["motion"]["message"], "已到达")
            self.assertTrue((folder / "3-result-0.jpg").is_file())
            self.assertEqual(len(set(e["request"] for e in requests)), 6)
            self.assertNotIn("data:image", encode(events))

    async def test_source_bound_nav_retarget_and_wait(self):
        async with SkyDive() as env:
            tools = Tools(env)
            a = await env.observe()
            args = dict(source=a.id, view="front", u=0.5, v=0.9)
            hit = await tools.run(Call("pixel_depth", args, "q"), a)
            ack = await tools.run(Call("goto_pixel", args, "go"), a)
            self.assertEqual(hit.data["world_xyz"][:2], ack.data["goal_xy"])
            self.assertEqual(ack.data["status"], "accepted")
            b = await env.observe()
            self.assertGreater(b.pose["y"], a.pose["y"])
            self.assertLess(b.pose["y"], ack.data["goal_xy"][1])
            self.assertEqual(
                (await tools.run(Call("goto_pixel", args, "x"), b)).data["status"], "rejected"
            )
            region = dict(source=b.id, u0=0.48, u1=0.52, v0=0.83, v1=0.90)
            next_ack = await tools.run(Call("goto_region", region, "next"), b)
            self.assertTrue(next_ack.data["replaced"])
            self.assertGreater(next_ack.data["goal_xy"][1], ack.data["goal_xy"][1])
            await tools.run(Call("wait", {"seconds": 0.1}, "wait"), b)
            c = await env.observe()
            self.assertEqual(c.pose, b.pose)
            self.assertEqual(c.motion["action"], "")

    async def test_realtime_motion_overlaps_thinking(self):
        async with SkyDive(realtime=True) as env:
            tools = Tools(env)
            a = await env.observe()
            call = Call("goto_pixel", dict(source=a.id, view="front", u=0.5, v=0.9), "go")
            await tools.run(call, a)
            await asyncio.sleep(0.32)
            b = await env.observe()
            self.assertGreater(b.pose["y"], a.pose["y"])
            self.assertLess(b.pose["y"] - a.pose["y"], 0.29)

    async def test_registry_hidden_and_invalid_tools(self):
        env = AsyncMock(capabilities={"goto_pixel", "map"})
        tools = Tools(env, disabled=["map"])
        self.assertEqual(tools.names, ["goto_pixel", "stop", "wait"])
        args = dict(source="frame-1", view="front", u=0.5, v=0.9)
        for change in [dict(source="old"), dict(v=2), dict(u=False), dict(view="left"), dict(x=1)]:
            reply = await tools.run(Call("goto_pixel", args | change, "c"), obs(1))
            self.assertEqual(reply.data["status"], "rejected")
        self.assertEqual((await tools.run(Call("map", {}, "x"), obs(1))).data["status"], "rejected")
        env.execute.assert_not_awaited()
        hook = AsyncMock(return_value=Result({"status": "ok"}))
        tools.register(function("read_sensor", "read a sensor"), hook)
        await tools.run(Call("read_sensor", {}, "y"), obs(1))
        hook.assert_awaited_once()
        with self.assertRaises(ValueError):
            tools.register(function("stop", "bad"), hook)

    async def test_cancel_inference_halts_and_cannot_issue_late_move(self):
        env = AsyncMock(capabilities={"step"}, steps=0, mode="test")
        env.observe.return_value = obs(1)
        started = asyncio.Event()

        async def slow(*_):
            started.set()
            await asyncio.sleep(5)
            return Call("step", dict(source="frame-1", action="forward"), "late")

        model = AsyncMock(model="fixture")
        model.decide.side_effect = slow
        with tempfile.TemporaryDirectory() as tmp:
            job = asyncio.create_task(
                run(
                    Task("move"), model, Tools(env), Memory(), Context(), Trace(Path(tmp) / "trace")
                )
            )
            await asyncio.wait_for(started.wait(), 2)
            job.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await job
        env.halt.assert_awaited_once()
        env.execute.assert_not_awaited()

    async def test_summary_commit_preserves_concurrent_tail(self):
        memory = Memory()
        history = Context("summary", 2)
        for i in range(1, 5):
            memory.append(turn(i))
        task = Task("go to the door", (Picture("door", b"ref"),))
        started, release = asyncio.Event(), asyncio.Event()

        async def summarize(messages, schemas):
            self.assertEqual(schemas[0]["function"]["name"], "save_summary")
            self.assertNotIn("frame-3", encode(messages))
            started.set()
            await release.wait()
            return Call("save_summary", {"text": "Two hallways"}, "s")

        model = AsyncMock()
        model.decide.side_effect = summarize
        _, indices = await history.build(task, memory, obs(5), model)
        self.assertEqual(indices, [1, 2, 3, 4])
        await asyncio.wait_for(started.wait(), 1)
        memory.append(turn(5))
        release.set()
        await history.pending
        messages, indices = await history.build(task, memory, obs(6), model)
        self.assertEqual(indices, [3, 4, 5])
        self.assertEqual(history.through, 2)
        self.assertIn("door", encode(messages[1]))
        self.assertIn("Two hallways", encode(messages[2]))
        self.assertIn("CURRENT", encode(messages[-1]))
        self.assertNotIn("frame-2", encode(messages))
        self.assertEqual(
            [m["tool_call_id"] for m in messages if m["role"] == "tool"],
            ["call-3", "call-4", "call-5"],
        )
        await history.close()

    async def test_text_keeps_only_current_camera_and_last_tool_image(self):
        memory = Memory("text")
        for i in range(1, 5):
            memory.append(turn(i))
        messages, indices = await Context("recent", 2).build(Task("go"), memory, obs(5), None)
        self.assertEqual(indices, [3, 4])
        self.assertEqual(encode(messages).count("data:image"), 2)

    async def test_sse_rejects_partial_parallel_or_invalid_json(self):
        for arguments, index, finish in [
            ("{}", 0, None),
            ("{}", 1, "tool_calls"),
            ("{}", 0, "length"),
            ('{"u":1,"u":2}', 0, "tool_calls"),
            ('{"u":NaN}', 0, "tool_calls"),
            ('{"u":1e999}', 0, "tool_calls"),
            ('{"u":', 0, "tool_calls"),
        ]:
            part = {"index": index, "id": "t", "function": {"name": "step", "arguments": arguments}}
            choice = dict(delta={"tool_calls": [part]}, finish_reason=finish)
            line = "data: " + encode(dict(choices=[choice])) + "\n\n"
            transport = httpx.MockTransport(lambda _, line=line: httpx.Response(200, text=line))
            async with httpx.AsyncClient(
                base_url="https://test.invalid", transport=transport
            ) as client:
                with self.assertRaises(ValueError):
                    await Chat(client, "test").decide([], [])
