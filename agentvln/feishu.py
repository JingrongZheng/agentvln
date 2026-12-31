"""Real-time Feishu bridge for AgentVLN: receive instructions, stream progress, and route help."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sqlite3
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import httpx

from .backends.go2 import Go2
from .backends.sim import SkyDive
from .burst import add_burst_options, make_context
from .contracts import Task
from .history import Memory, Trace
from .model import Chat
from .program_config import add_program_options, configure_program, program_for
from .runtime import run
from .tools import DEFINITIONS, Tools, register_help

LOG = logging.getLogger("agentvln.feishu")
MESSAGE_MAX_AGE_S = 60
STOP_COMMANDS = frozenset({"停", "停止", "急停", "取消", "stop", "cancel", "halt"})
STATUS_COMMANDS = frozenset({"状态", "status"})


def load_env_file(path: Path) -> dict[str, str]:
    env: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        env[key] = value
    return env


@dataclass(frozen=True)
class FeishuSettings:
    app_id: str
    app_secret: str = field(repr=False)
    allowed_users: frozenset[str]

    @classmethod
    def load(cls, path: Path) -> FeishuSettings:
        env = load_env_file(path)
        app_id = env.get("FEISHU_APP_ID", "").strip()
        secret = env.get("FEISHU_APP_SECRET", "").strip()
        users = frozenset(
            x.strip() for x in env.get("FEISHU_ALLOWED_OPEN_IDS", "").split(",") if x.strip()
        )
        if not app_id or not secret or not users:
            raise ValueError(
                "Configure FEISHU_APP_ID, FEISHU_APP_SECRET and FEISHU_ALLOWED_OPEN_IDS"
            )
        return cls(app_id, secret, users)


def format_action(name: str, args: dict) -> str:
    if name == "run_nav" and isinstance(args.get("steps"), list):
        return f"本地导航程序（{len(args['steps'])} 条指令）"
    if name in ("goto_pixel", "pixel_depth"):
        view = args.get("view", "front")
        u, v = args.get("u"), args.get("v")
        if isinstance(u, (int, float)) and isinstance(v, (int, float)):
            return f"{name}({view}, {u:.2f}, {v:.2f})"
    if name == "goto_region":
        vals = [args.get(k) for k in ("u0", "v0", "u1", "v1")]
        if all(isinstance(x, (int, float)) for x in vals):
            return f"goto_region({vals[0]:.2f},{vals[1]:.2f}..{vals[2]:.2f},{vals[3]:.2f})"
    if name == "step" and "action" in args:
        return f"step({args['action']})"
    if name == "wait" and "seconds" in args:
        return f"wait({args['seconds']}s)"
    return name


def format_turn(index: int, req_data: dict, dec_data: dict, res_data: dict) -> str:
    action = format_action(dec_data.get("name", "?"), dec_data.get("args") or {})
    result = res_data.get("result") or {}
    status = result.get("status", "ok")
    reason = result.get("reason")
    outcome = f"{status}: {reason}" if reason else str(status)

    parts = [f"[T{index}] {action} -> {outcome}"]
    if dec_data.get("name") == "run_nav":
        for item in result.get("executed", []):
            if "event" in item:
                verdict = "否" if item["event"] == "else" else "是"
                parts.append(f"{item['condition']} → {verdict}")
            elif "through" in item:
                parts.append(f"穿越 {item['through']} {item['status']}")
            elif "turn" in item:
                parts.append(f"转向 {item['turn']}° {item['status']}")
            elif "point" in item:
                parts.append(f"{item['point']} {item['status']}")
    elapsed = dec_data.get("elapsed_ms")
    if isinstance(elapsed, (int, float)):
        parts.append(f"{int(round(elapsed))}ms")
    pose = req_data.get("pose")
    if isinstance(pose, dict) and "x" in pose and "y" in pose:
        parts.append(f"位姿({pose['x']:.2f}, {pose['y']:.2f})")
    motion = req_data.get("motion")
    if isinstance(motion, dict) and motion.get("action"):
        parts.append(f"运动:{motion['action']}")
    return " | ".join(parts)


class FeishuProgressObserver:
    """Pairs Trace events and emits concise real-time progress lines without blocking."""

    def __init__(self, emit):
        self.emit = emit
        self._requests: dict[str, dict] = {}
        self._decisions: dict[str, dict] = {}
        self.last_turn = 0
        self.last_summary = ""

    def __call__(self, event: str, data: dict):
        req_id = data.get("request")
        if event == "request" and req_id:
            self._requests[req_id] = data
        elif event == "decision" and req_id:
            self._decisions[req_id] = data
        elif event == "result" and req_id:
            req_data = self._requests.pop(req_id, {})
            dec_data = self._decisions.pop(req_id, {})
            index = req_data.get("index", self.last_turn + 1)
            self.last_turn = index
            line = format_turn(index, req_data, dec_data, data)
            self.last_summary = line
            self.emit(line)


def extract_feishu_text(data) -> tuple[str, str] | None:
    """Validate and extract (message_id, text) from a lark_oapi p2 message event."""
    event = data.event
    message = event.message
    sender = event.sender
    if (
        sender.sender_type != "user"
        or message.chat_type != "p2p"
        or message.message_type not in ("text", "post")
        or not message.message_id
    ):
        return None
    try:
        payload = json.loads(message.content)
        if message.message_type == "text":
            text = payload["text"].strip()
        else:
            parts = []
            title = (payload.get("title") or "").strip()
            if title:
                parts.append(title)
            for line in payload.get("content") or []:
                line_parts = [
                    node.get("text", "")
                    for node in (line or [])
                    if isinstance(node, dict) and node.get("tag") == "text"
                ]
                joined = "".join(line_parts).strip()
                if joined:
                    parts.append(joined)
            text = "\n".join(parts).strip()
        age = time.time() - int(message.create_time) / 1000
    except (TypeError, ValueError, KeyError, AttributeError):
        return None
    if age > MESSAGE_MAX_AGE_S or not text or len(text) > 4000:
        return None
    return message.message_id, text


class FeishuAgentBridge:
    """Bridges Feishu private messages to AgentVLN with real-time updates and instant stop."""

    def __init__(
        self,
        *,
        allowed_users: frozenset[str],
        database: Path,
        reply,
        run_episode,
        loop: asyncio.AbstractEventLoop | None = None,
    ):
        self.allowed_users = allowed_users
        self.database = database
        self.reply = reply
        self.run_episode = run_episode
        self.loop = loop
        self._active_task: asyncio.Task | None = None
        self._active_instruction: str = ""
        self._active_observer: FeishuProgressObserver | None = None
        self._send_queue: asyncio.Queue[tuple[str, str]] | None = None
        self._sender_task: asyncio.Task | None = None
        self._stop_requested = False

        self.database.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.database) as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS received (id TEXT PRIMARY KEY, received_at INTEGER NOT NULL)"
            )

    def start(self, loop: asyncio.AbstractEventLoop):
        self.loop = loop
        self._send_queue = asyncio.Queue(maxsize=256)
        self._sender_task = loop.create_task(self._sender_worker())

    async def close(self):
        if self._active_task and not self._active_task.done():
            self._stop_requested = True
            self._active_task.cancel()
            try:
                await self._active_task
            except BaseException:  # noqa: BLE001
                pass
        if self._send_queue is not None:
            await self._send_queue.join()
        if self._sender_task and not self._sender_task.done():
            self._sender_task.cancel()
            try:
                await self._sender_task
            except asyncio.CancelledError:
                pass

    async def _sender_worker(self):
        assert self._send_queue is not None
        while True:
            message_id, text = await self._send_queue.get()
            try:
                await asyncio.to_thread(self.reply, message_id, text)
            except Exception as exc:  # noqa: BLE001
                LOG.warning("Feishu reply failed (%s: %s)", type(exc).__name__, exc)
            finally:
                self._send_queue.task_done()

    def enqueue_reply(self, message_id: str, text: str):
        if self._send_queue is None:
            return
        try:
            self._send_queue.put_nowait((message_id, text))
        except asyncio.QueueFull:
            LOG.warning("Feishu send queue full; dropping progress message")

    def receive(self, data):
        """Thread-safe entry point for lark_oapi EventDispatcherHandler."""
        open_id = getattr(getattr(data.event.sender, "sender_id", None), "open_id", None)
        if open_id not in self.allowed_users:
            LOG.info("Feishu message rejected: sender not in allowlist")
            return
        extracted = extract_feishu_text(data)
        if extracted is None:
            return
        message_id, text = extracted
        now = int(time.time())
        with sqlite3.connect(self.database, timeout=0.25) as conn:
            conn.execute("DELETE FROM received WHERE received_at < ?", (now - 86400,))
            inserted = conn.execute(
                "INSERT OR IGNORE INTO received VALUES (?, ?)", (message_id, now)
            )
            if not inserted.rowcount:
                return
        if self.loop is None:
            raise RuntimeError("FeishuAgentBridge.start(loop) must be called first")
        self.loop.call_soon_threadsafe(self.handle_message, message_id, text)

    def handle_message(self, message_id: str, text: str):
        assert self.loop is not None
        cmd = text.strip().lower()
        if cmd in STOP_COMMANDS:
            if self._active_task and not self._active_task.done():
                self._stop_requested = True
                self._active_task.cancel()
                self.enqueue_reply(message_id, "收到停车指令，正在终止当前任务并停车...")
            else:
                self.enqueue_reply(message_id, "当前没有运行中的任务。")
            return

        if cmd in STATUS_COMMANDS:
            if self._active_task and not self._active_task.done():
                obs = self._active_observer
                turn_info = f"第 {obs.last_turn} 轮" if obs and obs.last_turn else "启动中"
                tail = f"\n最近动作：{obs.last_summary}" if obs and obs.last_summary else ""
                self.enqueue_reply(
                    message_id, f"正在执行：{self._active_instruction}（{turn_info}）{tail}"
                )
            else:
                self.enqueue_reply(message_id, "当前空闲，可直接发送导航指令。")
            return

        if self._active_task and not self._active_task.done():
            obs = self._active_observer
            turn_info = f"第 {obs.last_turn} 轮" if obs and obs.last_turn else "启动中"
            self.enqueue_reply(
                message_id, f"当前任务仍在执行中（{turn_info}），如需终止请发「停」。"
            )
            return

        self._stop_requested = False
        self._active_instruction = text
        observer = FeishuProgressObserver(lambda line: self.enqueue_reply(message_id, line))
        self._active_observer = observer
        self._active_task = self.loop.create_task(self._run_task(message_id, text, observer))

    async def _run_task(self, message_id: str, instruction: str, observer: FeishuProgressObserver):
        self.enqueue_reply(message_id, f"开始执行：{instruction}")

        async def send_help(msg: str):
            # Drain prior progress messages first so Feishu chat stays strictly ordered.
            if self._send_queue is not None:
                await self._send_queue.join()
            await asyncio.to_thread(self.reply, message_id, f"[求助] {msg}")

        try:
            summary = await self.run_episode(instruction, observer, send_help)
            reason = summary.get("reason", "done")
            turns = summary.get("turns", 0)
            steps = summary.get("steps", 0)
            trace_dir = summary.get("trace", "")
            tail = f" | trace={trace_dir}" if trace_dir else ""
            self.enqueue_reply(
                message_id, f"任务结束：{reason} | 共 {turns} 轮，{steps} 步{tail}"
            )
        except asyncio.CancelledError:
            self.enqueue_reply(message_id, "已停车，任务已终止。")
            raise
        except Exception as exc:  # noqa: BLE001
            LOG.exception("Episode failed")
            self.enqueue_reply(message_id, f"任务异常终止（已停车）：{type(exc).__name__}: {exc}")
        finally:
            self._active_instruction = ""
            self._active_observer = None


def parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Path to feishu.env")
    parser.add_argument("--backend", choices=["go2", "skydive"], default="go2")
    parser.add_argument("--planner", choices=["mppi", "scan"], default="mppi")
    parser.add_argument("--live", action="store_true", help="Enable physical Go2 motion")
    parser.add_argument("--realtime", action="store_true", help="Advance SkyDive during inference")
    parser.add_argument("--out", type=Path, default=Path("runs/feishu"))
    parser.add_argument("--memory", choices=["visual", "text", "last"], default="visual")
    parser.add_argument("--context", choices=["full", "recent", "summary", "event", "burst"])
    add_program_options(parser)
    add_burst_options(parser)
    parser.add_argument("--window", type=int, default=5)
    parser.add_argument(
        "--disable", action="append", choices=sorted(DEFINITIONS.keys() - {"stop"}), default=[]
    )
    parser.add_argument("--max-turns", type=int, default=200)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--timeout", type=int, default=60)
    args = parser.parse_args(argv)
    configure_program(parser, args)
    if args.planner == "scan" and not (args.live and args.backend == "go2"):
        parser.error("--planner scan requires --backend go2 --live")
    if args.live and args.backend != "go2":
        parser.error("--live is only valid with --backend go2")
    if args.realtime and args.backend != "skydive":
        parser.error("--realtime is only valid with --backend skydive")
    return args


async def serve(args):
    settings = FeishuSettings.load(args.config)
    endpoint = os.getenv("AGENTVLN_BASE_URL")
    model_name = os.getenv("AGENTVLN_MODEL")
    if not endpoint or not model_name:
        raise SystemExit("Set AGENTVLN_BASE_URL (including /v1) and AGENTVLN_MODEL")
    key = os.getenv("AGENTVLN_API_KEY")
    headers = {"Authorization": "Bearer " + key} if key else {}

    import lark_oapi as lark
    from lark_oapi.api.im.v1 import (
        CreateMessageRequest,
        CreateMessageRequestBody,
        ReplyMessageRequest,
        ReplyMessageRequestBody,
    )

    api = (
        lark.Client.builder()
        .app_id(settings.app_id)
        .app_secret(settings.app_secret)
        .timeout(5)
        .build()
    )

    def reply(message_id: str, text: str):
        body = (
            ReplyMessageRequestBody.builder()
            .msg_type("text")
            .content(json.dumps({"text": text}, ensure_ascii=False))
            .build()
        )
        req = ReplyMessageRequest.builder().message_id(message_id).request_body(body).build()
        resp = api.im.v1.message.reply(req)
        if not resp.success():
            raise RuntimeError(f"Feishu reply rejected (code {resp.code})")

    def notify(user_id: str, text: str):
        body = (
            CreateMessageRequestBody.builder()
            .receive_id(user_id)
            .msg_type("text")
            .content(json.dumps({"text": text}, ensure_ascii=False))
            .build()
        )
        req = CreateMessageRequest.builder().receive_id_type("open_id").request_body(body).build()
        resp = api.im.v1.message.create(req)
        if not resp.success():
            LOG.warning("Feishu startup notice rejected (code %s)", resp.code)

    async with httpx.AsyncClient(
        base_url=endpoint, headers=headers, timeout=args.timeout
    ) as client:
        model = Chat(client, model_name)

        async def run_episode(instruction: str, observer: FeishuProgressObserver, send_help):
            run_dir = args.out / f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
            backend = (
                Go2(args.live, args.planner)
                if args.backend == "go2"
                else SkyDive(args.realtime)
            )
            async with backend as env, program_for(args) as program:
                tools = Tools(env, args.disable)
                register_help(tools, send_help)
                result = await run(
                    Task(instruction),
                    model,
                    tools,
                    Memory(args.memory),
                    make_context(args),
                    Trace(run_dir, on_event=observer),
                    args.max_turns,
                    args.max_steps,
                    args.timeout,
                    program=program,
                )
                result["trace"] = str(run_dir)
                return result

        loop = asyncio.get_running_loop()
        bridge = FeishuAgentBridge(
            allowed_users=settings.allowed_users,
            database=args.config.parent / "agentvln-feishu-events.sqlite3",
            reply=reply,
            run_episode=run_episode,
        )
        bridge.start(loop)

        announced = False
        handler = (
            lark.EventDispatcherHandler.builder("", "")
            .register_p2_im_message_receive_v1(bridge.receive)
            .build()
        )

        class StartupClient(lark.ws.Client):
            async def _connect(self):
                nonlocal announced
                await super()._connect()
                if self._conn is not None and not announced:
                    announced = True
                    banner = (
                        f"AgentVLN 飞书已连接（backend={args.backend}, "
                        f"live={args.live}, planner={args.planner}）"
                    )
                    for uid in sorted(settings.allowed_users):
                        threading.Thread(target=notify, args=(uid, banner), daemon=True).start()

        ws_client = StartupClient(
            settings.app_id,
            settings.app_secret,
            event_handler=handler,
            log_level=lark.LogLevel.WARNING,
        )
        ws_thread = threading.Thread(target=ws_client.start, name="feishu-ws", daemon=True)
        ws_thread.start()
        LOG.info("AgentVLN Feishu bridge started (backend=%s, live=%s)", args.backend, args.live)
        try:
            await asyncio.Future()
        finally:
            await bridge.close()


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse()
    try:
        asyncio.run(serve(args))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
