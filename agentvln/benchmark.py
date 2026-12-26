"""R2R-CE selection and metrics. Never include the evaluator goal in VLM input."""

import csv
import gzip
import json
import math
from pathlib import Path


def episodes(path: Path, split: str, limit=None):
    manifest = Path(__file__).parent / "splits" / (split + ".csv")
    with manifest.open() as f:
        keys = [(r["scene_id"], r["episode_id"]) for r in csv.DictReader(f)][:limit]
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf8") as f:
        rows = json.load(f)["episodes"]
    index = {}
    for row in rows:
        key = (Path(row["scene_id"]).stem, str(row["episode_id"]))
        if key in index:
            raise ValueError(f"Duplicate episode {key}")
        index[key] = row
    missing = [k for k in keys if k not in index]
    if missing:
        raise ValueError(f"Missing {len(missing)} scene/episode pairs, first: {missing[0]}")
    return [(scene, eid, index[scene, eid]) for scene, eid in keys]


def score(errors, distance, stopped, radius=3.0):
    start, end = errors[0], errors[-1]
    if not math.isfinite(start):
        raise ValueError("Unreachable start/goal pair")
    success = int(stopped and end <= radius)
    return dict(
        sr=success,
        osr=int(min(errors) <= radius),
        ne=end if math.isfinite(end) else None,
        spl=success * (start / max(distance, start) if max(distance, start) else 1),
        path_length=distance,
    )


def aggregate(rows):
    measured = [r["ne"] for r in rows if r.get("ne") is not None]
    summary = {
        key: 100 * sum(r.get(key, 0) for r in rows) / len(rows) for key in ("sr", "osr", "spl")
    }
    return dict(
        episodes=len(rows),
        errors=sum("error" in row for row in rows),
        ne_m=sum(measured) / len(measured) if measured else None,
        ne_count=len(measured),
        **summary,
    )
