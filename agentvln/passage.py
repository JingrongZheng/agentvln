"""Optional interface for execution-time grounding of a visible entrance."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol

from .contracts import Observation


@dataclass(frozen=True)
class Passage:
    """An opaque planner goal and the observed threshold in the odometry frame.

    The backend must constrain the path to cross this opening and check free space.
    footprint is the convex hull in base coordinates (+forward, +left), including
    the rear overhang. The normal points to the destination side.
    """

    goal: object
    origin: tuple[float, float]
    normal: tuple[float, float]
    footprint: tuple[tuple[float, float], ...]
    margin: float

    def __post_init__(self):
        if (
            self.goal is None
            or not math.isfinite(self.margin)
            or self.margin < 0
            or len(self.footprint) < 3
            or not all(
                len(p) == 2 and all(math.isfinite(v) for v in p)
                for p in (self.origin, self.normal, *self.footprint)
            )
            or not math.isclose(math.hypot(*self.normal), 1, abs_tol=1e-5)
        ):
            raise ValueError("Invalid passage geometry")

    def clearance(self, pose: dict) -> float:
        """Minimum signed distance of any footprint vertex to the threshold, metres."""
        x, y, yaw = (pose[k] for k in ("x", "y", "yaw"))
        nx, ny = self.normal
        c, s = math.cos(yaw), math.sin(yaw)
        forward, left = nx * c + ny * s, ny * c - nx * s
        center = nx * (x - self.origin[0]) + ny * (y - self.origin[1])
        return center + min(forward * f + left * side for f, side in self.footprint)


class PassageBackend(Protocol):
    async def resolve_through(
        self, source: Observation, current: Observation, region: tuple[float, float, float, float]
    ) -> Passage | None:
        """Associate source ROI with a current opening and plan beyond it, or return None.

        No movement here. Consume the aligned *current* depth/map. Never reuse a
        source pixel on a moved camera, snap to the near side or use hidden state.
        """
        ...


class TurnBackend(Protocol):
    async def start_turn(self, degrees: int) -> dict:
        """Signed degrees, positive left. Same ack and motion_status protocol as start_goal."""
        ...
