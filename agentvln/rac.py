"""Generate a custom_vln config or run one episode inside RAC-Nav's direct harness."""

import argparse
import asyncio
import json
import os
import re
import sys
import uuid
from pathlib import Path

import httpx

from .backends.rac import RacDirect
from .burst import add_burst_options, make_context
from .contracts import Task
from .event_monitor import EventMonitor, OneJev
from .history import Memory, Trace
from .model import Chat
from .runtime import run
from .tools import Tools


def configuration(arm, directory, model):
    return {
        "task_type": "vln",
        "model": model,
        "harness": "custom_vln",
        "command": [
            sys.executable,
            "-m",
            "agentvln.rac",
            "run",
            "--arm",
            arm,
            "--out",
            str(directory.resolve()),
            "--model",
            model,
        ],
        "execution": "direct",
        "timeout_s": 600,
        "supports_token_usage": False,
        "sensors": {
            "observation_dt_s": 0.1,
            "views": [
                {
                    "name": "front",
                    "width": 640,
                    "height": 360,
                    "hfov_deg": 90,
                    "yaw_deg": 0,
                    "pitch_deg": 0,
                    "depth": False,
                }
            ],
        },
    }


async def episode(args, briefing):
    if (
        os.environ["SOCIALNAV_AGENT_EXECUTION"] != "direct"
        or os.environ["SOCIALNAV_AGENT_TASK"] != "vln"
    ):
        raise ValueError("Requires custom_vln direct")
    match = re.search(r"\((\d+) steps of 0\.1s\)", briefing)
    if not match:
        raise ValueError("Cannot read RAC public step budget")
    budget = int(match[1])
    env = RacDirect(budget)
    trace = Trace(args.out / args.arm / uuid.uuid4().hex)
    print(json.dumps({"agentvln_trace": str(trace.path)}), flush=True)
    key = os.getenv("AGENTVLN_API_KEY")
    headers = {"Authorization": "Bearer " + key} if key else {}

    async def record_size(request):
        trace.log("vlm_upload", body_bytes=len(request.content))

    async with (
        httpx.AsyncClient(
            base_url=os.environ["AGENTVLN_BASE_URL"],
            headers=headers,
            timeout=60,
            event_hooks={"request": [record_size]},
        ) as main,
        httpx.AsyncClient(
            base_url=os.getenv("AGENTVLN_JEV_URL", "http://127.0.0.1:8001"),
            trust_env=False,
            timeout=5,
        ) as local,
    ):
        monitor = EventMonitor(env, trace, args.arm, OneJev(local))
        trace.log("experiment", arm=args.arm, public_steps=budget, clock="paused")
        task = Task(os.environ["SOCIALNAV_AGENT_INSTRUCTION"])
        return await run(
            task,
            Chat(main, args.model),
            Tools(env, wait_tool=monitor),
            Memory(),
            make_context(args),
            trace,
            max_steps=budget,
            max_turns=budget,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["config", "run"])
    parser.add_argument("--arm", choices=list("ABCD"), required=True)
    parser.add_argument("--out", type=Path, default=Path("runs/rac/traces"))
    parser.add_argument("--model", default=os.getenv("AGENTVLN_MODEL"))
    parser.add_argument("--context", choices=["recent", "burst"], default="recent")
    parser.set_defaults(window=5)
    add_burst_options(parser)
    args = parser.parse_args()
    if not args.model:
        parser.error("Set AGENTVLN_MODEL or --model")
    if args.action == "config":
        config = configuration(args.arm, args.out, args.model)
        if args.context == "burst":
            config["command"].extend(["--context", "burst"])
            for key in (
                "burst_steps",
                "fast_bytes",
                "fast_tokens",
                "reflect_bytes",
                "reflect_tokens",
            ):
                config["command"].extend(["--" + key.replace("_", "-"), str(getattr(args, key))])
        print(json.dumps(config, indent=2))
    else:
        print(json.dumps(asyncio.run(episode(args, sys.stdin.read()))))


if __name__ == "__main__":
    main()
