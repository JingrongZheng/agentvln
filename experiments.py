"""Small, matched R2R-CE experiments. Only 'run' contacts a language model."""

import argparse
import asyncio
import csv
import json
import math
import os
import shlex
from pathlib import Path
from statistics import mean

import numpy as np

from agentvln.backends.habitat import ANGLES, Habitat
from agentvln.benchmark import aggregate
from agentvln.cli import dispatch, parse, select
from agentvln.contracts import Call, encode
from agentvln.tools import Tools

# Only one dimension changes per arm. R0 is an independent repeat, not a new method.
ARMS = {
    "smoke": {},
    "B0": {},
    "R0": {},
    "M1": {"memory": "text"},
    "M2": {"memory": "last"},
    "C1": {"context": "summary"},
    "C2": {"context": "full"},
    "T1": {"disable": "goto_pixel"},
    "T2": {"disable": "observe4"},
    "T3": {"disable": "map"},
    "T4": {"disable": "pixel_depth"},
}
SPLITS = ["dev10", "holdout90"]


def manifest(split):
    path = Path(__file__).parent / "agentvln" / "splits" / (split + ".csv")
    with path.open() as f:
        return [f"{r['scene_id']}-{r['episode_id']}" for r in csv.DictReader(f)]


def command(group, split, root):
    arm = ARMS[group]
    if group == "smoke" and split != "dev10":
        raise ValueError("Only use dev10 for smoke testing")
    args = [
        "bench",
        "--split",
        split,
        "--episodes",
        os.getenv("EPISODES", "data/val_unseen.json.gz"),
        "--scenes",
        os.getenv("SCENES", "data/mp3d"),
        "--out",
        str(root / split / group),
        "--memory",
        arm.get("memory", "visual"),
        "--context",
        arm.get("context", "recent"),
        "--window",
        "5",
        "--max-steps",
        "500",
        "--max-turns",
        "6" if group == "smoke" else "200",
        "--timeout",
        "60",
        "--disable",
        "wait",
    ]
    if group == "smoke":
        args.extend(["--limit", "1"])
    if "disable" in arm:
        args.extend(["--disable", arm["disable"]])
    return args


async def render(cases, out):
    """Check actual sensors and geodesics, independent of the VLM."""
    out.mkdir(parents=True, exist_ok=False)
    for key, scene, row in cases:
        if not row["instruction"]["instruction_text"].strip():
            raise ValueError(f"{key}: empty instruction")
        async with Habitat(scene, row) as env:
            if not math.isfinite(env.errors[0]):
                raise ValueError(f"{key}: no finite geodesic to goal")
            obs = await env.observe(four=True)
            if [v.label for v in obs.views] != list(ANGLES):
                raise ValueError(f"{key}: unexpected cameras")
            tools = Tools(env, ["wait"])
            result = await tools.run(Call("map", {}, "map"), obs)
            folder = out / key
            folder.mkdir()
            for view in obs.views:
                (folder / (view.label + ".jpg")).write_bytes(view.jpeg)
            (folder / "map.jpg").write_bytes(result.images[0].jpeg)
            checks = {}
            for view, depth in env.depths.items():
                valid = (depth > 0) & (depth < 100) & np.isfinite(depth)
                if depth.shape != (512, 512) or not valid.any():
                    raise ValueError(f"{key}: invalid {view} depth")
                # Query the valid pixel closest to the image centre.
                y, x = np.nonzero(valid)
                i = np.argmin((x - 256) ** 2 + (y - 256) ** 2)
                pixel = dict(source=obs.id, view=view, u=float(x[i]) / 511, v=float(y[i]) / 511)
                hit = await tools.run(Call("pixel_depth", pixel, "depth"), obs)
                if hit.data["status"] != "ok":
                    raise ValueError(f"{key}: {view} pixel_depth rejected")
                checks[view] = dict(valid_ratio=float(valid.mean()), pixel=pixel, **hit.data)
            turn = Call("step", dict(source=obs.id, action="left"), "turn")
            await tools.run(turn, obs)
            new = await env.observe()
            change = math.remainder(new.pose["yaw"] - obs.pose["yaw"], 2 * math.pi)
            if abs(math.degrees(change) - 15) > 0.1 or env.steps != 1 or env.distance > 1e-4:
                raise ValueError(f"{key}: wrong discrete turn or step accounting")
            report = dict(
                episode=key,
                geodesic_m=env.errors[0],
                cameras=checks,
                left_deg=math.degrees(change),
                initial_pose=obs.pose,
            )
            (folder / "check.json").write_text(encode(report))
            print(key, "OK", flush=True)


def read_rows(path, split, group):
    """Require all IDs and keep view of failures separate from perception ablations."""
    rows = {}
    model_names = set()
    config = parse(command(group, split, path.parent.parent))
    expected_tools = (Habitat.capabilities | {"stop", "wait"}) - set(config.disable)
    for line in (path / "metrics.jsonl").read_text().splitlines():
        row = json.loads(line)
        key = row["episode"]
        if key in rows or "error" in row:
            raise ValueError(f"{group}/{key}: duplicate or failed episode, inspect metrics.jsonl")
        events = [json.loads(s) for s in (path / key / "events.jsonl").read_text().splitlines()]
        start = events[0]
        names = {item["function"]["name"] for item in start["tools"]}
        same = all(
            start[k] == getattr(config, k)
            for k in ["memory", "context", "window", "max_turns", "max_steps"]
        )
        if not same or names != expected_tools or events[-1]["event"] != "end":
            raise ValueError(f"{group}/{key}: trace does not match preset")
        first = next(event for event in events if event["event"] == "request")
        row["initial"] = (start["task"], first["pose"], first["calibration"])
        model_names.add(start["model"])
        row["summary_used"] = any(e.get("through", 0) > 0 for e in events)
        row["rejects"] = sum(e.get("result", {}).get("status") == "rejected" for e in events)
        row["seconds"] = events[-1]["t"] - start["t"]
        row["requests"] = row["turns"] + row["summary_requests"]
        rows[key] = row
    if set(rows) != set(manifest(split)) or len(model_names) != 1:
        raise ValueError(f"{group}: incomplete split, extra episodes or inconsistent models")
    return rows, model_names.pop()


def compare(base, arm):
    if base.keys() != arm.keys() or any(base[k]["initial"] != arm[k]["initial"] for k in base):
        raise ValueError(
            "Pairs require identical episode IDs, instructions, start poses and cameras"
        )
    summary = aggregate(list(arm.values()))
    gain = [k for k in base if arm[k]["sr"] > base[k]["sr"]]
    loss = [k for k in base if arm[k]["sr"] < base[k]["sr"]]
    pairs = [
        (base[k], arm[k])
        for k in base
        if base[k]["prompt_tokens"] is not None and arm[k]["prompt_tokens"] is not None
    ]
    return dict(
        **summary,
        wins=len(gain),
        losses=len(loss),
        gained=" ".join(gain),
        lost=" ".join(loss),
        delta_sr_pp=100 * (len(gain) - len(loss)) / len(base),
        delta_spl_pp=summary["spl"] - aggregate(list(base.values()))["spl"],
        token_pairs=len(pairs),
        mean_delta_prompt_tokens=mean(b["prompt_tokens"] - a["prompt_tokens"] for a, b in pairs)
        if pairs
        else None,
        mean_turns=mean(r["turns"] for r in arm.values()),
        mean_steps=mean(r["steps"] for r in arm.values()),
        budget_exits=sum(r["reason"] in ("step_limit", "turn_limit") for r in arm.values()),
        mean_requests=mean(r["requests"] for r in arm.values()),
        mean_seconds=mean(r["seconds"] for r in arm.values()),
        rejected_calls=sum(r["rejects"] for r in arm.values()),
        summary_used_episodes=sum(r["summary_used"] for r in arm.values()),
        missed_stops=sum(r["osr"] and not r["sr"] for r in arm.values()),
        **{
            name + "_episodes": sum(r["calls"].get(name, 0) > 0 for r in arm.values())
            for name in ("goto_pixel", "observe4", "map", "pixel_depth")
        },
    )


def report(directory, split):
    baseline, model = read_rows(directory / "B0", split, "B0")
    output = []
    for group in ARMS:
        if group == "smoke" or not (directory / group).exists():
            continue
        rows, current = read_rows(directory / group, split, group)
        if current != model:
            raise ValueError(f"{group}: different model from B0")
        output.append(dict(arm=group, model=model, **compare(baseline, rows)))
    path = directory / "paired.csv"
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)
    print(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["plan", "check", "render", "run", "report"])
    parser.add_argument("group", choices=ARMS, nargs="?")
    parser.add_argument("--root", type=Path, default=Path("runs/exp"))
    parser.add_argument("--split", choices=SPLITS, default="dev10")
    opts = parser.parse_args()
    if opts.action == "run" and not opts.group:
        parser.error("Choose one preset to run, e.g. run B0")
    if opts.group and opts.action not in {"run", "plan"}:
        parser.error("Only run and plan take a preset")
    if opts.group == "smoke" and opts.split != "dev10":
        parser.error("smoke uses dev10 only")
    directory = opts.root / opts.split
    if opts.action == "plan":
        for group in [opts.group] if opts.group else ARMS:
            if group == "smoke" and opts.split != "dev10":
                continue
            args = command(group, opts.split, opts.root)
            print(group, shlex.join(["python", "-m", "agentvln", *args]))
    elif opts.action == "report":
        report(directory, opts.split)
    else:
        config = parse(command(opts.group or "B0", opts.split, opts.root))
        if opts.action == "render":
            asyncio.run(render(select(config), directory / "render"))
        else:
            config.check = opts.action == "check"
            print(encode(asyncio.run(dispatch(config))))


if __name__ == "__main__":
    main()
