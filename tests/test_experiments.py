import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import numpy as np

import experiments as ex
from agentvln.backends.habitat import ANGLES, Habitat
from agentvln.cli import parse
from agentvln.contracts import Call, Observation, Picture, Result, Task
from agentvln.history import Context, Memory, Trace
from agentvln.runtime import run
from agentvln.tools import Tools


class ExperimentsTest(unittest.IsolatedAsyncioTestCase):
    def test_splits(self):
        dev, hold = [set(ex.manifest(s)) for s in ex.SPLITS]
        self.assertEqual((len(dev), len(hold)), (10, 90))
        self.assertFalse(dev & hold)
        self.assertEqual(dev | hold, set(ex.manifest("tern-rand100")))

    def test_arm_arguments(self):
        for arm in ex.ARMS:
            args = parse(ex.command(arm, "dev10", Path("runs")))
            self.assertIn("wait", args.disable)
            self.assertEqual(args.max_turns, 6 if arm == "smoke" else 200)
            self.assertEqual(args.limit, 1 if arm == "smoke" else None)
            self.assertEqual(args.out, Path("runs/dev10") / arm)
            if arm.startswith("T"):
                self.assertEqual(len(args.disable), 2)
                self.assertIn(args.disable[-1], Habitat.capabilities)
        with self.assertRaises(ValueError):
            ex.command("smoke", "holdout90", Path("runs"))

    async def test_render_without_vlm(self):
        fixture = AsyncMock()
        fixture.__aenter__.return_value = fixture
        fixture.steps = 1
        fixture.distance = 0
        fixture.errors = [4.0]
        fixture.capabilities = Habitat.capabilities
        fixture.depths = {k: np.ones((512, 512)) for k in ANGLES}
        fixture.observe.side_effect = [
            Observation("before", 0, {"yaw": 0}, {}, tuple(Picture(k, b"rgb") for k in ANGLES)),
            Observation("after", 1, {"yaw": np.pi / 12}, {}, ()),
        ]
        fixture.execute = AsyncMock(
            side_effect=[
                Result({"status": "ok"}, (Picture("map", b"map"),)),
                *[Result({"status": "ok", "optical_z_m": 1.0}) for _ in ANGLES],
                Result({"status": "completed"}),
            ]
        )
        cases = [("sample", "scene", {"instruction": {"instruction_text": "Go"}})]
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(ex, "Habitat", return_value=fixture),
        ):
            out = Path(tmp) / "render"
            await ex.render(cases, out)
            checks = json.loads((out / "sample/check.json").read_text())
            self.assertEqual(len(checks["cameras"]), 4)
            self.assertAlmostEqual(checks["left_deg"], 15)

    async def test_report_pairs_by_id_and_fails_on_partial_data(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(ex, "manifest", return_value=["a", "b"]),
        ):
            root = Path(tmp)
            for group, keys in [("B0", ["a", "b"]), ("M1", ["b", "a"])]:
                p = root / group
                config = parse(ex.command(group, "dev10", root))
                for key in keys:
                    env = AsyncMock(
                        capabilities=Habitat.capabilities, steps=0, mode="synchronous-navmesh"
                    )
                    env.observe.return_value = Observation("obs", 0, {"yaw": 1}, {}, ())
                    model = AsyncMock(model="fixture")
                    model.decide.return_value = Call("stop", {}, "stop", {"prompt_tokens": 5})
                    result = await run(
                        Task(key),
                        model,
                        Tools(env, config.disable),
                        Memory(config.memory),
                        Context(),
                        Trace(p / key),
                    )
                    sr = int((key == "a") == (group == "B0"))
                    row = dict(episode=key, ne=5 - 4 * sr, sr=sr, spl=sr, osr=1, **result)
                    with (p / "metrics.jsonl").open("a") as f:
                        f.write(json.dumps(row) + "\n")
            ex.report(root, "dev10")
            with (root / "paired.csv").open() as f:
                row = list(csv.DictReader(f))[1]
            self.assertEqual((row["gained"], row["lost"], row["token_pairs"]), ("b", "a", "2"))
            with (
                patch.object(ex, "manifest", return_value=["a", "b", "c"]),
                self.assertRaises(ValueError),
            ):
                ex.report(root, "dev10")
