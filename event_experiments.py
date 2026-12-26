"""Audit RAC wait traces or replay a fixed prefix with B/C/D. No simulator imports."""

import argparse
import asyncio
import json
import os
from collections import Counter
from pathlib import Path

import httpx

from agentvln.contracts import Call, Observation, Picture, encode
from agentvln.event_monitor import EventMonitor, OneJev
from agentvln.history import Trace


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def summary(path):
    rows = read_rows(path)
    experiment = next(r for r in rows if r["event"] == "experiment")
    events = Counter(r["event"] for r in rows)
    waits = []
    blocks = list(segments(rows))
    eligible = sum(bool(w["proposed"]) and w["timeout_s"] > 1 for _, w, _ in blocks)
    previous_wait = False
    rechecks = wait_steps = 0
    for row in rows:
        if row["event"] == "request":
            start_step = row["motion"]["public_step"]
        elif row["event"] == "vlm_upload" and previous_wait:
            rechecks += 1
        elif row["event"] == "result":
            result = row["result"]
            if result["status"] == "waited":
                waits.append(result)
                wait_steps += row["steps"] - start_step
            previous_wait = result["status"] == "waited"
    return dict(
        trace=str(path.parent),
        arm=experiment["arm"],
        end=rows[-1]["reason"] if rows[-1]["event"] == "end" else "incomplete",
        requests=events["vlm_upload"],
        request_bytes=sum(r.get("body_bytes", 0) for r in rows),
        wait_segments=len(blocks),
        eligible_segments=eligible,
        recheck_requests=rechecks,
        wait_calls=len(waits),
        proposed=sum(r["event"] == "wait_start" and r["proposed"] is not None for r in rows),
        wake_reasons=dict(Counter(w["reason"] for w in waits)),
        wait_frames=events["wait_frame"],
        checks=events["monitor_check"] + events["monitor_error"],
        check_ms=round(sum(r.get("ms", 0) for r in rows), 2),
        wait_sim_s=round(wait_steps * 0.1, 2),
    )


def segments(rows):
    """Freeze the first proposed condition per consecutive block of executed WAITs."""
    block = None
    for row in rows:
        if row["event"] == "request":
            reference = row
        elif row["event"] == "wait_start" and block is None:
            block = (reference, row, [])
        elif row["event"] == "wait_frame":
            block[2].append(row)
        elif row["event"] == "result" and row["result"]["status"] != "waited" and block:
            yield block
            block = None
    if block:
        yield block


class Playback:
    """Expose only the next recorded frame. No actions after the clip ends."""

    def __init__(self, root, frames):
        self.root, self.frames = root, iter(frames)

    def frame(self, row):
        image = next(pic for pic in row["images"] if pic["label"] == "front")
        file = (self.root / image["file"]).resolve()
        if file.parent != self.root.resolve() or file.suffix != ".jpg":
            raise ValueError("Expected a trace-local JPEG")
        pic = Picture("front", file.read_bytes())
        return Observation(
            row.get("frame") or row["observation_id"], row["timestamp"], {}, {}, (pic,)
        )

    async def halt(self):
        pass

    async def wait_tick(self):
        row = next(self.frames, None)
        return None if row is None else self.frame(row)


async def replay(path, out, judge):
    rows = read_rows(path)
    if rows[0].get("arm") != "A":
        raise ValueError("Use the original periodic A trace for paired replay")
    for reference, start, frames in segments(rows):
        index = str(reference["index"])
        metadata = dict(trace=str(path.parent), start_turn=index, until=start["proposed"])
        if not start["proposed"] or not frames:
            yield dict(**metadata, reason="timer_only" if not start["proposed"] else "no_frames")
            continue
        call = Call(
            "wait",
            dict(source=start["source"], timeout_s=start["timeout_s"], until=[start["proposed"]]),
            index,
        )
        for arm in "BCD":
            env = Playback(path.parent, frames)
            trace = Trace(out / path.parent.name / index / arm)
            monitor = EventMonitor(env, trace, arm, judge)
            result = (await monitor(call, env.frame(reference))).data
            if result["reason"] == "episode_over":
                result["reason"] = "censored"
            yield dict(**metadata, arm=arm, **result)


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["report", "replay"])
    parser.add_argument("root", type=Path, help="RAC traces root, arm or individual trace")
    parser.add_argument("--out", type=Path, default=Path("runs/rac/replay"))
    args = parser.parse_args()
    files = sorted(args.root.rglob("events.jsonl"))
    if not files:
        parser.error("No events.jsonl found")
    if args.action == "report":
        for file in files:
            print(encode(summary(file)))
        return
    async with httpx.AsyncClient(
        base_url=os.getenv("AGENTVLN_JEV_URL", "http://127.0.0.1:8001"), timeout=5, trust_env=False
    ) as client:
        for file in files:
            async for result in replay(file, args.out, OneJev(client)):
                print(encode(result), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
