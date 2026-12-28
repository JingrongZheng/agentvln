"""Optional TERN-style Habitat-Sim backend. Coordinates in tools: (X, -Z, Y)."""

import itertools
import math
import time

import numpy as np
from PIL import Image

from ..benchmark import score
from ..contracts import Observation, Picture, Result
from .graphics import costmap

ANGLES = dict(front=0.0, right=-math.pi / 2, back=math.pi, left=math.pi / 2)
SIZE, FOCAL, CENTER, HEIGHT = 512, 256.0, 255.5, 1.25


def project(position, angle, u, v, z):
    """Metric optical depth, not ray length. Return Habitat world coordinates."""
    right = (u - CENTER) * z / FOCAL
    return np.array(
        [
            position[0] + z * np.cos(angle) + right * np.sin(angle),
            position[1] + HEIGHT - (v - CENTER) * z / FOCAL,
            position[2] - z * np.sin(angle) + right * np.cos(angle),
        ]
    )


def increments(points, stride=0.25):
    for p, q in itertools.pairwise(points):
        delta = np.asarray(q) - p
        length = float(np.linalg.norm(delta))
        if length < 1e-6:
            continue
        n = math.ceil(length / stride)
        yaw = math.atan2(-delta[2], delta[0])
        for i in range(1, n + 1):
            yield p + delta * (i / n), yaw


def xyz(p):
    return [float(p[0]), -float(p[2]), float(p[1])]


class ObservedGrid:
    """Accumulate measured floor/obstacle endpoints only, never read NavMesh cells."""

    def __init__(self):
        self.cells = {}
        self.level = None

    def update(self, pos, angle, depth):
        if self.level is None or abs(self.level - pos[1]) > 0.45:
            self.level = float(pos[1])
            self.cells.clear()
        v, u = np.mgrid[0:SIZE:4, 0:SIZE:4]
        z = depth[v, u]
        valid = (z > 0) & (z < 6)
        x, h, y = project(pos, angle, u[valid], v[valid], z[valid])
        h = h - pos[1]
        i, j = np.floor(x * 10).astype(int), np.floor(y * 10).astype(int)
        for mask, value in [(abs(h) < 0.10, 0), ((h > 0.12) & (h < 1.6), 254)]:
            self.cells.update(dict.fromkeys(zip(i[mask], j[mask], strict=True), value))

    def picture(self, pos, yaw):
        x, y = float(pos[0]) * 10, float(pos[2]) * 10
        left, top = math.floor(x) - 30, math.floor(y) - 30
        grid = np.array(
            [[self.cells.get((i + left, j + top), 255) for i in range(60)] for j in range(60)]
        )
        for j, i in zip(*np.where(grid == 254), strict=True):
            patch = grid[max(0, j - 2) : j + 3, max(0, i - 2) : i + 3]
            patch[patch == 0] = 128
        return costmap(grid, (x - left, y - top), yaw)


class Habitat:
    mode = "synchronous-navmesh"
    capabilities = frozenset({"step", "observe4", "map", "pixel_depth", "goto_pixel"})

    def __init__(self, scene, episode, max_steps=500):
        self.scene, self.episode, self.max_steps = scene, episode, max_steps
        self.steps = self.serial = 0
        self.grid = ObservedGrid()
        self.trajectory = []
        self.errors = []
        self.distance = 0.0

    async def __aenter__(self):
        import habitat_sim as hs
        from habitat_sim.utils.common import quat_from_coeffs

        self.hs = hs
        cfg = hs.SimulatorConfiguration()
        cfg.scene_id = str(self.scene)
        agent = hs.agent.AgentConfiguration()
        agent.action_space["turn_left"].actuation.amount = 15.0
        agent.action_space["turn_right"].actuation.amount = 15.0
        agent.action_space["move_forward"].actuation.amount = 0.25
        sensors = []
        for view, angle in ANGLES.items():
            for kind, sensor in (("rgb", hs.SensorType.COLOR), ("depth", hs.SensorType.DEPTH)):
                spec = hs.CameraSensorSpec()
                spec.uuid, spec.sensor_type = view + kind, sensor
                spec.resolution = [SIZE, SIZE]
                spec.position = np.array([0.0, HEIGHT, 0.0], dtype=np.float32)
                spec.orientation = np.array([0.0, angle, 0.0], dtype=np.float32)
                spec.hfov = 90
                sensors.append(spec)
        agent.sensor_specifications = sensors
        self.sim = hs.Simulator(hs.Configuration(cfg, [agent]))
        try:
            self.agent = self.sim.get_agent(0)
            self.pf = self.sim.pathfinder
            if not self.pf.is_loaded:
                raise RuntimeError("Scene requires a loaded NavMesh")
            ep = self.episode
            state = hs.AgentState()
            state.position = np.array(ep["start_position"], np.float32)
            state.rotation = quat_from_coeffs(np.array(ep["start_rotation"]))
            self.agent.set_state(state)
            self.goal = np.array(ep["goals"][0]["position"], np.float32)
            self._record()
            return self
        except BaseException:
            self.sim.close()
            raise

    async def __aexit__(self, *exc):
        self.sim.close()

    def _path(self, start, goal):
        path = self.hs.ShortestPath()
        path.requested_start, path.requested_end = start, goal
        if self.pf.find_path(path):
            return list(path.points), float(path.geodesic_distance)
        return [], math.inf

    def _record(self):
        from habitat_sim.utils.common import quat_rotate_vector

        state = self.agent.get_state()
        front = quat_rotate_vector(state.rotation, np.array([0.0, 0.0, -1.0]))
        self.yaw = math.atan2(-front[2], front[0])
        if self.trajectory:
            self.distance += float(np.linalg.norm(state.position - self.pos))
        self.pos = np.array(state.position, copy=True)
        self.trajectory.append(dict(xyz=xyz(self.pos), yaw=self.yaw))
        self.errors.append(self._path(self.pos, self.goal)[1])

    def _frame(self, four=False, label=None):
        data = self.sim.get_sensor_observations()
        views, depths = [], {}
        for view in ANGLES if four else ["front"]:
            depths[view] = data[view + "depth"].copy()
            self.grid.update(self.pos, self.yaw + ANGLES[view], depths[view])
            image = Image.fromarray(data[view + "rgb"][:, :, :3])
            views.append(Picture.from_image(label or view, image))
        return tuple(views), depths

    async def observe(self, four=False):
        self.serial += 1
        views, self.depths = self._frame(four)
        x, y, z = xyz(self.pos)
        self.obs = Observation(
            f"hab-{self.serial}",
            time.monotonic(),
            dict(x=x, y=y, z=z, yaw=self.yaw),
            dict(action="idle", steps_left=self.max_steps - self.steps),
            views,
            dict(size=SIZE, f=FOCAL, center=CENTER, height=HEIGHT, view_yaw=ANGLES),
        )
        return self.obs

    async def execute(self, call, obs):
        if obs is not self.obs:
            return Result.rejected("Obsolete observation")
        args = call.args
        if call.name == "map":
            return Result(
                dict(status="ok", source=obs.id), (self.grid.picture(self.pos, self.yaw),)
            )
        if call.name == "step":
            cmd = {"forward": "move_forward", "left": "turn_left", "right": "turn_right"}
            collided = self.agent.act(cmd[args["action"]])
            self.steps += 1
            self._record()
            return Result(dict(status="completed", collided=bool(collided)))
        key = args["view"]
        u, v = (int(args[k] * (SIZE - 1) + 0.5) for k in ("u", "v"))
        z = float(self.depths[key][v, u])
        if not (0 < z < 100):
            return Result.rejected("No depth")
        point = project(self.pos, self.yaw + ANGLES[key], u, v, z)
        if call.name == "pixel_depth":
            return Result(dict(status="ok", optical_z_m=z, world_xyz=xyz(point)))
        target = np.asarray(self.pf.snap_point(point.astype(np.float32)))
        if not np.isfinite(target).all() or np.linalg.norm(target - point) > 0.30:
            return Result.rejected("Choose visible navigable floor")
        path, distance = self._path(self.pos, target)
        if not path:
            return Result.rejected("Unreachable floor")
        return self._walk(path, distance)

    def _walk(self, path, distance):
        from habitat_sim.utils.common import quat_from_angle_axis

        frames = []
        start, last = self.steps, self.distance
        status = "arrived"
        for point, yaw in increments(path):
            if self.steps >= self.max_steps:
                status = "step_limit"
                break
            state = self.hs.AgentState()
            state.position = point.astype(np.float32)
            state.rotation = quat_from_angle_axis(yaw - math.pi / 2, np.array([0.0, 1.0, 0.0]))
            self.agent.set_state(state)
            self.steps += 1
            self._record()
            if self.distance - last >= 0.499:
                last = self.distance
                label = "En route, front " + str(self.trajectory[-1])
                frames.extend(self._frame(label=label)[0])
        return Result(
            dict(status=status, steps=self.steps - start, planned_m=distance, target=xyz(path[-1])),
            tuple(frames),
        )

    async def halt(self):
        pass  # Synchronous discrete simulator. No outstanding motion.

    def metrics(self, stopped):
        return score(self.errors, self.distance, stopped)
