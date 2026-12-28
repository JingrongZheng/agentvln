import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx

from agentvln.burst import BurstContext
from agentvln.cli import demo_reply, dispatch, parse
from agentvln.contracts import Observation, Picture, Result, Task
from agentvln.history import Memory, Trace
from agentvln.model import Chat
from agentvln.runtime import run
from agentvln.tools import Tools


def review(done=False, keep=()):
    return "review_burst", dict(
        task_completed=done,
        should_continue=not done,
        next_action_plan="" if done else "Find door B",
        updated_memory_summary="Passed A",
        retained_frame_ids=list(keep),
    )


class BurstTests(unittest.IsolatedAsyncioTestCase):
    async def play(self, context, script, limit=20):
        self.sent = []
        self.events = []
        self.memory = Memory()
        script = iter(script)

        def sse(req):
            self.sent.append((json.loads(req.content), len(req.content)))
            return demo_reply(*next(script), str(len(self.sent)))

        frames = iter(range(1, 100))

        async def observe(four):
            i = next(frames)
            return Observation(str(i), i, {"x": i}, {}, (Picture("front", bytes([i]) * 3000),))

        self.env = SimpleNamespace(
            mode="test",
            capabilities={"continue", "stop"},
            steps=0,
            observe=observe,
            halt=AsyncMock(),
            execute=AsyncMock(
                side_effect=lambda call, obs: Result(
                    {"status": "stopped" if call.name == "stop" else "continuing"}
                )
            ),
        )
        with tempfile.TemporaryDirectory() as tmp:
            async with httpx.AsyncClient(
                base_url="https://api.deepseek.com/v1/", transport=httpx.MockTransport(sse)
            ) as client:
                return await run(
                    Task("door B"),
                    Chat(client, "test"),
                    Tools(self.env),
                    self.memory,
                    context,
                    Trace(Path(tmp) / "run", lambda k, v: self.events.append((k, v))),
                    max_turns=limit,
                )

    async def test_wire_prefix_retention_and_terminal_once(self):
        ctx = BurstContext(steps=2)
        result = await self.play(
            ctx,
            [("continue", {}), ("continue", {}), review(keep=["1"]), ("stop", {}), review(True)],
            limit=3,
        )
        self.assertEqual(result["reason"], "stop")
        self.assertEqual(len(self.memory.turns), 3)
        self.assertEqual(self.env.halt.await_count, 1)
        self.assertEqual(
            [a.args[0].name for a in self.env.execute.await_args_list],
            ["continue", "continue", "stop"],
        )
        bodies = [x[0] for x in self.sent]
        self.assertEqual(
            [b["thinking"]["type"] for b in bodies],
            ["disabled", "disabled", "enabled", "disabled", "enabled"],
        )
        a, b, _, c, _ = [x["messages"] for x in bodies]
        self.assertEqual(a, b[: len(a)])
        self.assertIn("Passed A", str(c))
        self.assertIn("Find door B", str(c))
        self.assertIn("RETAINED", str(c))
        self.assertNotIn("continuing", str(c))
        logged = [v for k, v in self.events if k in ("request", "reflect_request")]
        self.assertEqual([v["body_bytes"] for v in logged], [x[1] for x in self.sent])
        self.assertEqual(logged[3]["frames"], ("1", "4"))

    async def test_budget_before_send_preserves_turns(self):
        for trigger, opts in [("bytes", dict(fast_bytes=9000)), ("tokens", dict(fast_tokens=2500))]:
            with self.subTest(trigger=trigger):
                result = await self.play(
                    BurstContext(**opts),
                    [("continue", {}), review(keep=["1"]), ("stop", {}), review(True)],
                )
                self.assertEqual(result["turns"], 2)
                self.assertEqual(
                    [v["trigger"] for k, v in self.events if k == "reflect_request"],
                    [trigger, "stop"],
                )
                for k, v in self.events:
                    if k == "request":
                        self.assertLessEqual(v["body_bytes"], opts.get("fast_bytes", 524288))
                        self.assertLessEqual(v["estimated_tokens"], opts.get("fast_tokens", 16384))

    async def test_impossible_budget_does_not_loop(self):
        result = await self.play(BurstContext(fast_bytes=100), [])
        self.assertEqual(result["reason"], "context_overflow")
        self.assertEqual(self.sent, [])
        result = await self.play(BurstContext(reflect_bytes=100), [("stop", {})])
        self.assertEqual(result["reason"], "context_overflow")
        self.env.execute.assert_not_awaited()
        self.env.halt.assert_awaited_once()

    async def test_rejected_stop_then_escalation(self):
        result = await self.play(
            BurstContext(),
            [
                ("stop", {}),
                review(),
                ("escalate", dict(reason="lost")),
                review(),
                ("stop", {}),
                review(True),
            ],
        )
        self.assertEqual(result["reason"], "stop")
        self.env.execute.assert_awaited_once()
        self.assertEqual(
            [v["trigger"] for k, v in self.events if k == "reflect_request"],
            ["stop", "escalate", "stop"],
        )

    async def test_invalid_review_never_commits(self):
        ctx = BurstContext()
        with self.assertRaisesRegex(ValueError, "unseen"):
            await self.play(ctx, [("stop", {}), review(keep=["fake"])])
        self.assertEqual(ctx.through, 0)
        self.env.execute.assert_not_awaited()

    async def test_simulator(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = await dispatch(
                parse(["demo", "--context", "burst", "--burst-steps", "2", "--out", tmp + "/run"])
            )
            self.assertEqual(result["reason"], "stop")
            self.assertGreaterEqual(result["summary_requests"], 2)
            self.assertAlmostEqual(result["final_pose"]["y"], -7.16)

    async def test_default_twelve_steps_no_background_summary(self):
        ctx = BurstContext()
        result = await self.play(
            ctx, [("continue", {})] * 12 + [review(), ("stop", {}), review(True)]
        )
        self.assertEqual(result["turns"], 13)
        self.assertEqual(
            [v["trigger"] for k, v in self.events if k == "reflect_request"],
            ["burst_limit", "stop"],
        )
        for i in range(1, 12):
            previous = self.sent[i - 1][0]["messages"]
            self.assertEqual(previous, self.sent[i][0]["messages"][: len(previous)])
        self.assertIsNone(ctx.pending)

    async def test_rejected_source_starts_new_cycle(self):
        result = await self.play(
            BurstContext(),
            [("continue", {"source": "obsolete"}), review(), ("stop", {}), review(True)],
        )
        self.assertEqual(result["reason"], "stop")
        self.assertEqual(
            [v["trigger"] for k, v in self.events if k == "reflect_request"], ["rejected", "stop"]
        )
        self.env.execute.assert_awaited_once()

    async def test_review_cannot_execute_a_robot_tool(self):
        with self.assertRaisesRegex(ValueError, "review_burst"):
            await self.play(BurstContext(), [("escalate", {"reason": "lost"}), ("continue", {})])
        self.env.execute.assert_not_awaited()
        self.env.halt.assert_awaited_once()
