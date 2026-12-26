import asyncio
import csv
import gzip
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from agentvln.backends.habitat import ANGLES, CENTER, ObservedGrid, increments, project, xyz
from agentvln.benchmark import aggregate, episodes, score
from agentvln.cli import dispatch, parse


class BenchmarkTests(unittest.IsolatedAsyncioTestCase):
    def test_metrics(self):
        row = score([9, 3, 2], 12, True)
        self.assertEqual(row["spl"], 0.75)
        failure = score([9, 3, 2], 12, False)
        self.assertEqual(failure["sr"], 0)
        self.assertEqual(failure["osr"], 1)
        self.assertEqual(score([9, 1, 5], 12, True)["sr"], 0)
        out = aggregate([row, failure, {"error": "broken"}])
        self.assertAlmostEqual(out["sr"], 100 / 3)
        self.assertEqual(out["ne_count"], 2)
        self.assertEqual(out["spl"], 25)

    def test_camera_frame_and_step_length(self):
        p = np.zeros(3)
        for view, expected in [
            ("front", (2, 0)),
            ("right", (0, -2)),
            ("back", (-2, 0)),
            ("left", (0, 2)),
        ]:
            hit = project(p, ANGLES[view], CENTER, CENTER + 160, 2.0)
            np.testing.assert_allclose(xyz(hit), [*expected, 0.0], atol=1e-6)
        curve = list(increments([p, np.array([0.5, 0, 0]), np.array([0.5, 0, -0.6])]))
        self.assertEqual(len(curve), 5)
        self.assertAlmostEqual(curve[-1][1], math.pi / 2)
        np.testing.assert_allclose(curve[-1][0], [0.5, 0, -0.6])

    def test_empty_depth_no_map_leak(self):
        grid = ObservedGrid()
        grid.update(np.zeros(3), 0, np.zeros((512, 512)))
        self.assertEqual(grid.cells, {})
        self.assertTrue(grid.picture([0, 0, 0], 0).jpeg)

    def test_manifest_pairs_not_row_indices(self):
        base = Path(__file__).resolve().parents[1] / "agentvln/splits"

        def keys(split):
            with (base / (split + ".csv")).open() as f:
                return [(scene, int(eid)) for scene, eid in list(csv.reader(f))[1:]]

        full, dev = keys("tern-rand100"), keys("dev10")
        self.assertEqual(len(set(full)), 100)
        self.assertEqual(len({s for s, _ in dev}), 10)
        self.assertTrue(set(dev).issubset(full))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.json.gz"
            rows = []
            for scene, eid in reversed(dev):
                folder = path.parent / scene
                folder.mkdir()
                (folder / (scene + ".glb")).touch()
                rows.append(dict(scene_id=f"mp3d/{scene}/{scene}.glb", episode_id=eid))
            with gzip.open(path, "wt") as f:
                json.dump({"episodes": rows}, f)
            report = asyncio.run(
                dispatch(
                    parse(
                        [
                            "bench",
                            "--episodes",
                            str(path),
                            "--scenes",
                            tmp,
                            "--limit",
                            "2",
                            "--check",
                        ]
                    )
                )
            )
            self.assertEqual(report["episodes"], ["2azQ1b91cZZ-11", "8194nk5LbLH-1148"])
            with self.assertRaises(ValueError):
                episodes(path, "tern-rand100")
