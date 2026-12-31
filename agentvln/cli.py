import argparse
import asyncio
import json
import os
import uuid
from pathlib import Path

import httpx
from PIL import Image

from .backends.go2 import Go2
from .backends.habitat import Habitat
from .backends.sim import SkyDive
from .benchmark import aggregate, episodes
from .burst import add_burst_options, make_context
from .contracts import Call, Picture, Task, encode
from .history import Memory, Trace
from .model import Chat
from .program_config import add_program_options, configure_program, program_for
from .runtime import run
from .tools import DEFINITIONS, Tools


def demo_stream(request):
    """Deterministic SSE fixture. It only sees the same chat request as a remote VLM."""
    body = json.loads(request.content)
    content = body["messages"][-1]["content"][0]["text"]
    if content.startswith("REVIEW "):
        review = json.loads(content.removeprefix("REVIEW "))
        done = review["trigger"] == "stop"
        return demo_reply(
            "review_burst",
            dict(
                task_completed=done,
                should_continue=not done,
                next_action_plan="" if done else "Check progress toward the destination.",
                updated_memory_summary="Navigation goal submitted. Verify arrival.",
                retained_frame_ids=[] if done else [review["latest"]["observation_id"]],
            ),
            review["latest"]["observation_id"],
        )
    obs = json.loads(content.removeprefix("CURRENT "))
    frame = obs["observation_id"]
    if any(t["function"]["name"] == "run_nav" for t in body["tools"]):
        if frame != "sim-1":
            return demo_reply("stop", {}, frame)
        return demo_reply(
            "run_nav",
            dict(
                source=frame,
                steps=[
                    {"watch": {"L": "left cue", "R": "right cue"}},
                    {"go": [0.5, 0.98], "until": "event"},
                    {"choose": {"L": [0.5, 0.90], "R": [0.55, 0.90]}},
                    {"wait_until": "new view available"},
                    {"look": True},
                ],
            ),
            frame,
        )
    pixel = dict(source=frame, view="front", u=0.5, v=0.90)
    if frame == "sim-1":
        name, args = "pixel_depth", pixel
    elif frame == "sim-2":
        name, args = "goto_pixel", pixel
    elif obs["motion"]["action"]:
        name, args = "map", {}
    else:
        name, args = "stop", {}
    return demo_reply(name, args, frame)


def demo_reply(name, args, frame):
    head = {
        "index": 0,
        "id": "call_" + frame,
        "type": "function",
        "function": {"name": name, "arguments": "{"},
    }
    tail = {"index": 0, "function": {"arguments": encode(args)[1:]}}
    chunks = [{"delta": {"tool_calls": [call]}} for call in [head, tail]]
    chunks.append({"delta": {}, "finish_reason": "tool_calls"})
    data = "".join("data: " + encode({"choices": [item]}) + "\n\n" for item in chunks)
    return httpx.Response(200, text=data + "data: [DONE]\n\n")


def positive(text):
    value = int(text)
    if value <= 0:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return value


def parse(argv=None):
    parser = argparse.ArgumentParser(prog="agentvln")
    cmd = parser.add_subparsers(dest="command", required=True)
    demo = cmd.add_parser("demo", help="Go2 simulator with offline streamed function calls")
    demo.add_argument("--context", choices=["recent", "event", "burst"])
    demo.add_argument("--realtime", action="store_true", help="Use the simulator wall clock")
    add_program_options(demo)
    demo.set_defaults(window=5)
    add_burst_options(demo)
    probe = cmd.add_parser("probe", help="Capture one Go2 RGB and BEV, no VLM or control socket")
    single = cmd.add_parser("run", help="Run one navigation task")
    add_program_options(single)
    single.add_argument("instruction")
    single.add_argument("--reference", action="append", type=Path, default=[])
    single.add_argument("--backend", choices=["skydive", "go2"], default="skydive")
    single.add_argument("--planner", choices=["mppi", "scan"], default="mppi")
    single.add_argument("--live", action="store_true", help="Enable physical Go2 motion")
    single.add_argument("--realtime", action="store_true", help="Advance SkyDive during inference")
    bench = cmd.add_parser("bench", help="R2R-CE pilot on Habitat-Sim")
    bench.add_argument("--episodes", type=Path, required=True)
    bench.add_argument(
        "--scenes", type=Path, required=True, help="Directory containing MP3D scene folders"
    )
    bench.add_argument("--split", choices=["dev10", "holdout90", "tern-rand100"], default="dev10")
    bench.add_argument("--limit", type=positive)
    bench.add_argument(
        "--check", action="store_true", help="Only validate episode IDs and scene paths"
    )
    for sub in (demo, probe, single, bench):
        sub.add_argument(
            "--out", type=Path, help="Fresh output directory, default runs/<unique-id>"
        )
    for sub in (single, bench):
        sub.add_argument("--memory", choices=["visual", "text", "last"], default="visual")
        sub.add_argument("--context", choices=["full", "recent", "summary", "event", "burst"])
        add_burst_options(sub)
        sub.add_argument("--window", type=positive, default=5)
        sub.add_argument(
            "--disable", action="append", choices=sorted(DEFINITIONS.keys() - {"stop"}), default=[]
        )
        sub.add_argument("--max-turns", type=positive, default=200)
        sub.add_argument("--max-steps", type=positive, default=500)
        sub.add_argument("--timeout", type=positive, default=60, help="Seconds per VLM decision")
    args = parser.parse_args(argv)
    if args.command != "probe":
        configure_program(parser, args)
    if args.command == "run":
        if args.planner == "scan" and not (args.live and args.backend == "go2"):
            parser.error("--planner scan requires --backend go2 --live")
        if args.live and args.backend != "go2":
            parser.error("--live is only valid with --backend go2")
        if args.realtime and args.backend != "skydive":
            parser.error("--realtime is only valid with --backend skydive")
    args.out = args.out or Path("runs") / uuid.uuid4().hex[:12]
    return args


async def episode(args, task, model, env, directory):
    async with program_for(args) as program:
        return await run(
            task,
            model,
            Tools(env, args.disable),
            Memory(args.memory),
            make_context(args),
            Trace(directory),
            args.max_turns,
            args.max_steps,
            args.timeout,
            program=program,
        )


def select(args):
    cases = []
    for scene, eid, row in episodes(args.episodes, args.split, args.limit):
        glb = args.scenes / scene / (scene + ".glb")
        if not glb.is_file():
            raise FileNotFoundError(glb)
        cases.append((f"{scene}-{eid}", glb, row))
    return cases


async def benchmark(args, model, cases):
    import importlib.util

    if importlib.util.find_spec("habitat_sim") is None:
        raise SystemExit("Install Habitat-Sim in this environment to run bench")
    args.out.mkdir(parents=True, exist_ok=False)
    rows = []
    for name, scene, row in cases:
        record = {"episode": name}
        try:
            async with Habitat(scene, row, args.max_steps) as env:
                task = Task(row["instruction"]["instruction_text"])
                try:
                    result = await episode(args, task, model, env, args.out / name)
                    record.update(result)
                finally:
                    record.update(env.metrics(record.get("reason") == "stop"))
                    (args.out / (name + ".path.json")).write_text(encode(env.trajectory))
        except Exception as error:  # noqa: BLE001 - preserve individual evaluation failures
            record["error"] = f"{type(error).__name__}: {error}"
        rows.append(record)
        print(encode(record), flush=True)
        with (args.out / "metrics.jsonl").open("a") as f:
            f.write(encode(record) + "\n")
        if "error" in record and len(rows) == 1:
            raise SystemExit(
                "First episode failed, check paths, simulator and API before continuing."
            )
    result = aggregate(rows)
    (args.out / "summary.json").write_text(encode(result))
    return result


async def dispatch(args):
    if args.command == "demo":

        async def scripted_judge(reference, current, condition):
            return 0.0 if condition == "right cue" else 1.0

        task = Task("Move forward about 1.2 metres and stop after arrival.")
        async with (
            SkyDive(args.realtime) as env,
            program_for(args, scripted_judge) as program,
            httpx.AsyncClient(
                base_url="http://offline/v1/", transport=httpx.MockTransport(demo_stream)
            ) as client,
        ):
            result = await run(
                task,
                Chat(client, "scripted-sse"),
                Tools(env),
                Memory(),
                make_context(args),
                Trace(args.out),
                max_turns=10,
                program=program,
            )
            result["final_pose"] = (await env.observe()).pose
            return result
    if args.command == "probe":
        async with Go2() as env:
            obs = await env.observe()
            bev = await env.execute(Call("map", {}, "read"), obs)
            trace = Trace(args.out)
            trace.log(
                "probe",
                **obs.metadata(),
                calibration=obs.calibration,
                images=trace.pictures("sensors", obs.views + bev.images),
            )
            return obs.metadata()
    if args.command == "bench":
        cases = select(args)
        if args.check:
            return dict(matched=len(cases), episodes=[case[0] for case in cases])
    endpoint = os.getenv("AGENTVLN_BASE_URL")
    model_name = os.getenv("AGENTVLN_MODEL")
    if not endpoint or not model_name:
        raise SystemExit("Set AGENTVLN_BASE_URL (including /v1) and AGENTVLN_MODEL")
    key = os.getenv("AGENTVLN_API_KEY")
    headers = {"Authorization": "Bearer " + key} if key else {}
    async with httpx.AsyncClient(
        base_url=endpoint, headers=headers, timeout=args.timeout
    ) as client:
        model = Chat(client, model_name)
        if args.command == "bench":
            return await benchmark(args, model, cases)
        refs = []
        for path in args.reference:
            with Image.open(path) as image:
                refs.append(Picture.from_image("User reference", image))
        task = Task(args.instruction, tuple(refs))
        backend = Go2(args.live, args.planner) if args.backend == "go2" else SkyDive(args.realtime)
        async with backend as env:
            return await episode(args, task, model, env, args.out)


def main():
    args = parse()
    result = asyncio.run(dispatch(args))
    if not getattr(args, "check", False):
        result["trace"] = str(args.out)
    print(encode(result))
