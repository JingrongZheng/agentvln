"""Loopback adapter for Go2-SkyDive go2-v4. Read-only unless explicitly enabled."""

from __future__ import annotations

import asyncio
import io
import json
import math
import os
import struct
import time
from pathlib import Path

import httpx
import numpy as np
from PIL import Image
from websockets.asyncio.client import connect

from ..contracts import Observation, Picture, Result, encode
from .graphics import costmap


def decode_rgbd(data):
    offset = 4 + struct.unpack_from("<I", data)[0]
    meta = json.loads(data[4:offset])
    k = meta["intrinsics"]
    end = offset + meta["jpeg_bytes"]
    if (
        meta["depth"] != "float32-le-m"
        or (k["width"], k["height"]) != (640, 480)
        or len(data) - end != 4 * 640 * 480
        or not (k["fx"] > 0 and k["fy"] > 0)
        or not all(math.isfinite(k[v]) for v in ("fx", "fy", "cx", "cy"))
    ):
        raise ValueError("Invalid D435 calibration or depth")
    jpeg = data[offset:end]
    with Image.open(io.BytesIO(jpeg)) as image:
        if image.size != (640, 480) or image.format != "JPEG":
            raise ValueError("Misaligned RGB-D")
        image.verify()
    return jpeg, np.frombuffer(data, dtype="<f4", offset=end).reshape(480, 640), k


def load_d435_extrinsics(path: str | Path | None = None) -> tuple[float, float, float]:
    """Return (cam_x_m, cam_z_m, pitch_deg) in base_link from calibration JSON if available."""
    candidates = []
    if path is not None:
        candidates.append(Path(path))
    env_path = os.getenv("AGENTVLN_CALIB_JSON")
    if env_path:
        candidates.append(Path(env_path))
    candidates.append(Path("/onboard/hardware_calibration.json"))
    candidates.append(Path.home() / "agentvln-onboard/hardware_calibration.json")
    for p in candidates:
        if p.is_file():
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                ext = data["d435i"]["extrinsics_base_link_to_optical"]
                t = ext["translation_m"]
                return float(t[0]), float(t[2]), float(ext["pitch_deg"])
            except (KeyError, TypeError, ValueError, OSError):
                continue
    return 0.30, 0.098, -10.4


def measure(depth, k, height, u, v, rx=2, ry=2, *, cam_x=0.30, cam_z=0.098, pitch_deg=-10.4):
    """Port of providers.js measureBox. Choose one real sample near the patch median."""
    x0, y0 = max(0, math.ceil(u - rx)), max(0, math.ceil(v - ry))
    patch = depth[y0 : math.floor(v + ry) + 1, x0 : math.floor(u + rx) + 1]
    j, i = np.nonzero((patch > 0) & np.isfinite(patch))
    if len(i) < 5:
        return None
    z = patch[j, i].astype(float)
    median = np.sort(z)[len(z) // 2]
    i, j = i + x0, j + y0
    best = np.argmin(((i - u) / rx) ** 2 + ((j - v) / ry) ** 2 + ((z - median) / 0.05) ** 2)
    x, y, d = int(i[best]), int(j[best]), float(z[best])
    right, down = (x - k["cx"]) * d / k["fx"], (y - k["cy"]) * d / k["fy"]
    pitch = math.radians(pitch_deg)
    c, s = math.cos(pitch), math.sin(pitch)
    up = cam_z - c * down + s * d
    return dict(
        forward=cam_x + s * down + c * d,
        left=-right,
        up=up,
        base_z=up,
        height=height + up,
        optical_z_m=d,
        pixel=[x, y],
    )


def sample(depth, k, height, args, ground, *, cam_x=0.30, cam_z=0.098, pitch_deg=-10.4):
    def height_ok(point):
        if not point:
            return False
        if ground:
            return abs(point["height"]) <= 0.05
        # 3D mode (SCAN-Planner): allow upstairs/downstairs targets, reject extreme outliers.
        return -1.5 <= point["height"] <= 2.0

    kw = dict(cam_x=cam_x, cam_z=cam_z, pitch_deg=pitch_deg)
    if "u" in args:
        point = measure(depth, k, height, args["u"] * 639, args["v"] * 479, **kw)
        return point if height_ok(point) else None
    x, y = args["u0"] * 639, args["v0"] * 479
    w, h = args["u1"] * 639 - x, args["v1"] * 479 - y
    fractions = (0.15, 0.325, 0.5, 0.675, 0.85)
    for _, a, b in sorted(
        ((a - 0.5) ** 2 + (b - 0.5) ** 2, a, b) for a in fractions for b in fractions
    ):
        if a == b == 0.5:
            rx, ry = [min(30, max(2, int(span / 4 + 0.5))) for span in (w, h)]
        else:
            rx, ry = [min(12, int(span * 0.14 + 0.5)) for span in (w, h)]
            if min(rx, ry) < 2:
                continue
        point = measure(depth, k, height, x + w * a, y + h * b, rx, ry, **kw)
        if height_ok(point):
            return point
    return None


class Trial:
    """Single owner socket. Never reconnect, resume or re-arm after loss of authority."""

    def __init__(self, planner="mppi"):
        self.planner = planner
        self.lock = asyncio.Lock()
        self.state = {}
        self.pump = self.ws = None
        self.last = 0.0

    async def _exchange(self, command, **fields):
        packet = dict(cmd=command, seq=self.state.get("seq"), profile="go2-v4", **fields)
        await self.ws.send(encode(packet))
        state = json.loads(await asyncio.wait_for(self.ws.recv(), 0.18))
        self.state = state
        self.last = time.monotonic()
        actual = state.get("planner", "mppi")
        if actual != self.planner:
            raise RuntimeError(f"Planner mismatch: expected {self.planner}, bridge reports {actual}")
        if not (
            state.get("profile") == "go2-v4"
            and state.get("live") is True
            and state.get("standing") is True
            and state.get("brake") is True
            and state.get("takeover") is False
            and state.get("nav_enabled") is True
            and not state["fault"]
            and state["paused"] is False
            and state["seq"]
            and (state["owned"] if self.pump or command == "arm" else not state["busy"])
        ):
            raise RuntimeError(
                "Go2 control unavailable: " + str(state.get("fault") or state.get("reason"))
            )
        return state

    async def start(self):
        self.ws = await connect(
            "ws://127.0.0.1:4177/trial",
            origin="http://127.0.0.1:4176",
            proxy=None,
            open_timeout=2,
            close_timeout=0.3,
        )
        try:
            await self._exchange("ping")
            await self._exchange("arm")
            self.pump = asyncio.create_task(self._heartbeat())
        except BaseException:
            await self.close()
            raise

    async def _heartbeat(self):
        try:
            while True:
                await asyncio.sleep(0.09)
                await self.send("ping")
        except Exception:
            await self.ws.close()
            raise

    async def send(self, command, *, expected_seq=None, **fields):
        async with self.lock:
            if self.pump.done():
                self.pump.result()
                raise RuntimeError("Go2 heartbeat stopped")
            if expected_seq is not None and self.state["seq"] != expected_seq:
                raise RuntimeError("Lease changed before command dispatch")
            if time.monotonic() - self.last > 0.27:
                raise RuntimeError("Expired Go2 session")
            try:
                return await self._exchange(command, **fields)
            except BaseException:
                await self.ws.close()
                raise

    async def close(self):
        if self.pump:
            self.pump.cancel()
            await asyncio.gather(self.pump, return_exceptions=True)
        if self.ws:
            # trial.py finally locks only this connection's lease. A global 'stop'
            # could interrupt another owner after a manual takeover.
            await self.ws.close()


class Go2:
    def __init__(self, live=False, planner="mppi", continue_delay_s=0.05, calib_path=None):
        self.mode = "live" if live else "read-only"
        self.supports_program = live and planner == "scan"
        self.planner = planner
        self.continue_delay_s = float(continue_delay_s)
        self.cam_x, self.cam_z, self.pitch_deg = load_d435_extrinsics(calib_path)
        self.trial = Trial(planner) if live else None
        self.steps = self.serial = 0
        self.bev = None
        self._last_frame_stamp = -math.inf
        self.capabilities = {"map", "pixel_depth"}
        if live:
            self.capabilities.update(("goto_pixel", "goto_region"))
            # In SCAN mode, disable direct `step` and expose `continue` to keep in-progress motion.
            if planner == "scan":
                self.capabilities.add("continue")
            else:
                self.capabilities.add("step")

    async def __aenter__(self):
        self.http = httpx.AsyncClient(base_url="http://127.0.0.1:4176", trust_env=False, timeout=1)
        return self

    async def __aexit__(self, *exc):
        if self.trial:
            await self.trial.close()
        await self.http.aclose()

    async def observe(self, four=False):
        if self.planner == "scan":
            # Ensure a strictly newer RGB-D frame on subsequent turns (poll briefly if buffered).
            deadline = time.monotonic() + 0.5
            while True:
                rgb = await self.http.get("/rgbd")
                stamp = float(rgb.raise_for_status().headers["X-Frame"])
                if stamp > self._last_frame_stamp or time.monotonic() >= deadline:
                    break
                await asyncio.sleep(0.05)
            jpeg, self.depth, self.k = decode_rgbd(rgb.content)
            if not 0 <= time.monotonic() - stamp <= 0.6:
                raise ValueError("Invalid or stale Go2 RGB-D frame. Run on the bridge host.")
            self._last_frame_stamp = stamp
            # BEV is optional in SCAN mode; do not block navigation if /data is absent or stale.
            d = None
            try:
                bev_resp = await self.http.get("/data")
                if bev_resp.status_code == 200:
                    d = bev_resp.json()
            except Exception:  # noqa: BLE001
                d = None
            self.bev = d
            motion = {"mode": "read-only", "planner": "scan"}
            pose = {k: d[k] for k in ("x", "y", "yaw")} if d and all(k in d for k in ("x", "y", "yaw")) else {"x": 0.0, "y": 0.0, "yaw": 0.0}
            if self.trial:
                if not self.trial.ws:
                    await self.trial.start()
                state = await self.trial.send("ping")
                motion = {key: state.get(key) for key in ("reason", "action", "goal", "resting")}
                motion["planner"] = self.trial.planner
                self.seq = state["seq"]
                if isinstance(state.get("pose"), dict):
                    pose = state["pose"]
                goal = motion.get("goal")
                if isinstance(goal, (list, tuple)) and len(goal) >= 2 and all(k in pose for k in ("x", "y")):
                    motion["remaining_dist_m"] = round(math.hypot(pose["x"] - goal[0], pose["y"] - goal[1]), 3)
            self.serial += 1
            self.obs = Observation(
                f"go2-{self.serial}",
                stamp,
                pose,
                motion,
                (Picture("front", jpeg),),
                dict(intrinsics=self.k, body_height=0.30),
            )
            return self.obs

        rgb, bev = await asyncio.gather(self.http.get("/rgbd"), self.http.get("/data"))
        stamp = float(rgb.raise_for_status().headers["X-Frame"])
        jpeg, self.depth, self.k = decode_rgbd(rgb.content)
        d = self.bev = bev.raise_for_status().json()
        if not (
            all(math.isfinite(d[v]) for v in ("x", "y", "yaw", "stamp", "height"))
            and d["height"] > 0
            and abs(d["skew"]) <= 100
            and len(d["grid"]) == 3600
            and set(d["grid"]) <= {0, 128, 254, 255}
            and len(d["center"]) == 2
            and all(30 <= v < 31 for v in d["center"])
            and 0 <= time.monotonic() - stamp <= 0.6
        ):
            raise ValueError("Invalid or stale Go2 sensor data. Run on the bridge host.")
        motion = {"mode": "read-only"}
        if self.trial:
            if not self.trial.ws:
                await self.trial.start()
            state = await self.trial.send("ping")
            motion = {key: state[key] for key in ("reason", "action", "goal", "resting")}
            motion["planner"] = self.trial.planner
            self.seq = state["seq"]
        self.serial += 1
        self.obs = Observation(
            f"go2-{self.serial}",
            stamp,
            {k: d[k] for k in ("x", "y", "yaw")},
            motion,
            (Picture("front", jpeg),),
            dict(intrinsics=self.k, height=d["height"], map_stamp=d["stamp"], skew_ms=d["skew"]),
        )
        return self.obs

    async def execute(self, call, obs):
        if obs is not self.obs:
            return Result.rejected("Obsolete observation")
        d = self.bev
        if call.name == "map":
            if not d or "grid" not in d:
                return Result.rejected("BEV map unavailable")
            grid = np.asarray(d["grid"]).reshape(60, 60)[::-1]
            center = (d["center"][0], 60 - d["center"][1])
            return Result(dict(status="ok", source=obs.id), (costmap(grid, center, d["yaw"]),))
        if call.name == "continue":
            if not self.trial:
                return Result.rejected("Read only")
            gate = await self.trial.send("ping")
            if self.continue_delay_s > 0:
                await asyncio.sleep(self.continue_delay_s)
            active = gate.get("action") == "nav"
            return Result(
                dict(
                    status="continuing" if active else "idle",
                    action=gate.get("action"),
                    goal=gate.get("goal"),
                    reason=gate.get("reason"),
                )
            )
        if call.name != "step":
            # In SCAN mode, pass full 3D relative coordinates without the flat-ground ±5 cm lock.
            flat_only = call.name != "pixel_depth" and self.planner != "scan"
            body_h = float(d["height"]) if (d and isinstance(d.get("height"), (int, float)) and d["height"] > 0) else 0.30
            p = sample(
                self.depth,
                self.k,
                body_h,
                call.args,
                flat_only,
                cam_x=self.cam_x,
                cam_z=self.cam_z,
                pitch_deg=self.pitch_deg,
            )
            if not p:
                return Result.rejected(
                    "Insufficient valid depth or no floor"
                    if flat_only
                    else "Insufficient valid depth"
                )
            if call.name == "pixel_depth":
                return Result(dict(status="ok", frame="ego forward/left/up, metres", **p))
            if p["forward"] <= 0 or not 0.35 <= math.hypot(p["forward"], p["left"]) <= 2.8:
                return Result.rejected("Choose target 0.35 to 2.8 m ahead")
            cmd = "nav"
            fields = dict(
                frame=obs.timestamp,
                forward=p["forward"],
                left=p["left"],
                up=p["up"],
                base_z=p["base_z"],
                height=p["height"],
            )
        else:
            cmd = {"forward": "forward", "left": "ccw", "right": "cw"}[call.args["action"]]
            fields = {}
        return await self._dispatch(cmd, fields, obs.timestamp)

    async def _dispatch(self, cmd, fields, stamp):
        if not self.trial:
            return Result.rejected("Read only")
        gate = await self.trial.send("ping")
        # SCAN binds pixels to capture-time 6-DoF pose in odom, so static goals tolerate VLM latency.
        max_age = 8.0 if (cmd == "nav" and self.planner == "scan") else (1.5 if cmd == "nav" else 0.6)
        if not 0 <= time.monotonic() - stamp <= max_age:
            return Result.rejected("Frame expired")
        if (
            gate["seq"] != self.seq
            or gate["resting"]
            or gate["action"] not in (None, "nav")
            or (cmd != "nav" and (gate["action"] or cmd not in gate["clear"]))
        ):
            return Result.rejected("Control state changed or direction blocked")
        ack = await self.trial.send(cmd, expected_seq=self.seq, **fields)
        if (
            ack["seq"] == self.seq
            or ack["action"] != cmd
            or (cmd == "nav" and ack["reason"] != "导航中")
        ):
            return Result.rejected(ack["reason"])
        self.steps += 1
        return Result(
            dict(status="accepted", goal_xy=ack.get("goal"), replaced=bool(gate["action"]))
        )

    async def bind_program(self, obs):
        if self.planner != "scan" or not self.trial or obs is not self.obs:
            return {"status": "rejected", "reason": "Need a current live SCAN frame"}
        # Keep exactly one immutable source depth buffer even as the monitor reads new frames.
        self._program_source = (obs, self.depth, self.k)
        return {"status": "bound"}

    async def bind_point(self, obs, u, v):
        source, depth, k = self._program_source
        if obs is not source:
            return {"status": "rejected", "reason": "Wrong program frame"}
        p = sample(depth, k, 0.30, dict(u=u, v=v), False,
                   cam_x=self.cam_x, cam_z=self.cam_z, pitch_deg=self.pitch_deg)
        if not p or p["forward"] <= 0 or not 0.35 <= math.hypot(p["forward"], p["left"]) <= 2.8:
            return {"status": "rejected", "reason": "Invalid depth or target outside 0.35..2.8 m"}
        goal = dict(frame=source.timestamp, forward=p["forward"], left=p["left"],
                    up=p["up"], program=True)
        return {"status": "ok", "goal": goal}

    async def start_goal(self, goal):
        return (await self._dispatch("nav", goal, goal["frame"])).data

    def motion_status(self, obs):
        if obs.motion.get("action") == "nav":
            return "moving"
        return "arrived" if obs.motion.get("reason") in ("已到达", "已到达目标") else "blocked"

    async def prepare_wait(self):
        # go2-v4 restarts its 500 ms rest on every halt, even when idle.
        # Query the current lease instead of using the pre-inference observation.
        if self.trial and (await self.trial.send("ping"))["action"] is not None:
            await self.halt()

    async def halt(self):
        if self.trial and self.trial.pump:
            gate = await self.trial.send("halt")
            if gate["action"]:
                raise RuntimeError("Go2 halt not acknowledged")
