import asyncio
import json
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

from agentvln.contracts import Backend, Call, Observation, Picture, Result, Task
from agentvln.feishu import FeishuAgentBridge, FeishuSettings
from agentvln.history import Context, Memory, Trace
from agentvln.runtime import run
from agentvln.tools import Tools, register_help


def make_event(message_id, text, open_id="ou_allowed", age_s=0):
    return SimpleNamespace(
        event=SimpleNamespace(
            sender=SimpleNamespace(
                sender_type="user",
                sender_id=SimpleNamespace(open_id=open_id),
            ),
            message=SimpleNamespace(
                chat_type="p2p",
                message_type="text",
                message_id=message_id,
                content=json.dumps({"text": text}, ensure_ascii=False),
                create_time=str(int((time.time() - age_s) * 1000)),
            ),
        )
    )


class DummyEnv(Backend):
    capabilities = frozenset({"goto_pixel", "step"})
    mode = "dummy"

    def __init__(self, *, slow_turn=False):
        self.steps = 0
        self.halted = 0
        self.slow_turn = slow_turn
        self.turn = 0

    async def observe(self, four=False):
        self.turn += 1
        return Observation(
            id=f"obs-{self.turn}",
            timestamp=float(self.turn),
            views=(Picture("front", b"jpeg"),),
            pose={"x": 0.5 * self.turn, "y": 0.0, "yaw": 0.0},
            motion={"action": "moving" if self.turn > 1 else None},
            calibration={},
        )

    async def execute(self, call: Call, obs: Observation) -> Result:
        if self.slow_turn:
            await asyncio.sleep(5)
        self.steps += 1
        if call.name == "goto_pixel" and call.args["u"] > 0.9:
            return Result.rejected("stale frame")
        return Result({"status": "accepted"})

    async def halt(self):
        self.halted += 1


class ScriptedModel:
    model = "scripted"

    def __init__(self, calls):
        self._calls = list(calls)

    async def decide(self, messages, schemas):
        name, args_fn = self._calls.pop(0)
        content = messages[-1]["content"][0]["text"]
        obs = json.loads(content.removeprefix("CURRENT "))
        args = args_fn(obs["observation_id"]) if callable(args_fn) else args_fn
        return Call(name, args, f"call-{obs['observation_id']}", usage={"prompt_tokens": 10})


class FeishuBridgeTests(unittest.IsolatedAsyncioTestCase):
    async def test_realtime_progress_and_call_for_help(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sent = []
            env = DummyEnv()
            model = ScriptedModel(
                [
                    ("goto_pixel", lambda oid: {"source": oid, "view": "front", "u": 0.5, "v": 0.8}),
                    ("goto_pixel", lambda oid: {"source": oid, "view": "front", "u": 0.95, "v": 0.8}),
                    ("call_for_help", {"message": "单元门关着，请帮忙开一下"}),
                    ("stop", {}),
                ]
            )

            async def run_episode(instruction, observer, send_help):
                tools = Tools(env)
                register_help(tools, send_help)
                res = await run(
                    Task(instruction),
                    model,
                    tools,
                    Memory(),
                    Context(),
                    Trace(root / "trace", on_event=observer),
                    max_turns=10,
                )
                res["trace"] = str(root / "trace")
                return res

            bridge = FeishuAgentBridge(
                allowed_users=frozenset({"ou_allowed"}),
                database=root / "events.sqlite3",
                reply=lambda mid, text: sent.append((mid, text)),
                run_episode=run_episode,
            )
            bridge.start(asyncio.get_running_loop())
            try:
                bridge.receive(make_event("m1", "去楼下拿外卖"))
                await asyncio.sleep(0.05)
                assert bridge._active_task is not None
                await bridge._active_task
            finally:
                await bridge.close()

            texts = [t for _, t in sent]
            self.assertTrue(texts[0].startswith("开始执行：去楼下拿外卖"))
            self.assertTrue(any("[T1] goto_pixel(front, 0.50, 0.80) -> accepted" in t for t in texts))
            self.assertTrue(
                any("[T2] goto_pixel(front, 0.95, 0.80) -> rejected: stale frame" in t for t in texts)
            )
            self.assertIn("[求助] 单元门关着，请帮忙开一下", texts)
            self.assertTrue(any("[T4] stop -> stopped" in t for t in texts))
            self.assertTrue(texts[-1].startswith("任务结束：stop | 共 4 轮"))
            self.assertGreaterEqual(env.halted, 2)  # call_for_help + stop

    async def test_instant_stop_cancels_running_task_and_halts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sent = []
            env = DummyEnv(slow_turn=True)
            model = ScriptedModel(
                [("goto_pixel", lambda oid: {"source": oid, "view": "front", "u": 0.5, "v": 0.8})]
            )

            async def run_episode(instruction, observer, send_help):
                tools = Tools(env)
                register_help(tools, send_help)
                return await run(
                    Task(instruction),
                    model,
                    tools,
                    Memory(),
                    Context(),
                    Trace(root / "trace", on_event=observer),
                    max_turns=10,
                )

            bridge = FeishuAgentBridge(
                allowed_users=frozenset({"ou_allowed"}),
                database=root / "events.sqlite3",
                reply=lambda mid, text: sent.append((mid, text)),
                run_episode=run_episode,
            )
            bridge.start(asyncio.get_running_loop())
            try:
                bridge.receive(make_event("m1", "去大厅"))
                await asyncio.sleep(0.05)
                # Another instruction while running should not override
                bridge.receive(make_event("m2", "去电梯口"))
                await asyncio.sleep(0.02)
                # Explicit stop must immediately cancel and halt
                bridge.receive(make_event("m3", "停"))
                await asyncio.sleep(0.05)
                assert bridge._active_task is not None
                with self.assertRaises(asyncio.CancelledError):
                    await bridge._active_task
            finally:
                await bridge.close()

            self.assertEqual(env.halted, 1)
            texts = [t for _, t in sent]
            self.assertTrue(any("仍在执行中" in t for t in texts))
            self.assertTrue(any("收到停车指令" in t for t in texts))
            self.assertTrue(any("已停车，任务已终止" in t for t in texts))

    async def test_settings_and_allowlist_and_dedup(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env_file = root / "feishu.env"
            env_file.write_text(
                'FEISHU_APP_ID=cli_123\nexport FEISHU_APP_SECRET="sec_456"\n'
                "FEISHU_ALLOWED_OPEN_IDS=ou_1, ou_2\n",
                encoding="utf-8",
            )
            settings = FeishuSettings.load(env_file)
            self.assertEqual(settings.app_id, "cli_123")
            self.assertEqual(settings.app_secret, "sec_456")
            self.assertEqual(settings.allowed_users, frozenset({"ou_1", "ou_2"}))

            sent = []
            bridge = FeishuAgentBridge(
                allowed_users=settings.allowed_users,
                database=root / "events.sqlite3",
                reply=lambda mid, text: sent.append((mid, text)),
                run_episode=lambda *a: None,
            )
            bridge.start(asyncio.get_running_loop())
            try:
                bridge.receive(make_event("m1", "状态", open_id="ou_stranger"))
                bridge.receive(make_event("m2", "状态", open_id="ou_1"))
                bridge.receive(make_event("m2", "状态", open_id="ou_1"))  # duplicate
                await asyncio.sleep(0.05)
            finally:
                await bridge.close()

            self.assertEqual(len(sent), 1)
            self.assertIn("当前空闲", sent[0][1])


if __name__ == "__main__":
    unittest.main()
