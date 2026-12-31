"""One episode owns one backend, one serial decision stream and one active motion."""

from __future__ import annotations

import base64
import io
import json
from dataclasses import dataclass, field
from typing import AbstractSet, Protocol

from PIL import Image


def encode(value) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


@dataclass(frozen=True)
class Picture:
    label: str
    jpeg: bytes

    @classmethod
    def from_image(cls, label: str, image: Image.Image) -> Picture:
        buf = io.BytesIO()
        image.convert("RGB").save(buf, format="JPEG", quality=88)
        return cls(label, buf.getvalue())

    def parts(self) -> list[dict]:
        url = "data:image/jpeg;base64," + base64.b64encode(self.jpeg).decode("ascii")
        return [
            {"type": "text", "text": self.label},
            {"type": "image_url", "image_url": {"url": url}},
        ]


@dataclass(frozen=True)
class Task:
    instruction: str
    references: tuple[Picture, ...] = ()


@dataclass(frozen=True)
class Observation:
    id: str
    timestamp: float
    pose: dict
    motion: dict
    views: tuple[Picture, ...]
    calibration: dict = field(default_factory=dict)

    def metadata(self) -> dict:
        return dict(
            observation_id=self.id,
            timestamp=self.timestamp,
            pose=self.pose,
            motion=self.motion,
            views=[p.label for p in self.views],
        )


@dataclass(frozen=True)
class Call:
    name: str
    args: dict
    id: str
    usage: dict = field(default_factory=dict)
    first_delta_ms: float | None = None

    def message(self) -> dict:
        return {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": self.id,
                    "type": "function",
                    "function": {"name": self.name, "arguments": encode(self.args)},
                }
            ],
        }


@dataclass(frozen=True)
class Result:
    data: dict
    images: tuple[Picture, ...] = ()

    @classmethod
    def rejected(cls, reason: str) -> Result:
        return cls(dict(status="rejected", reason=reason))


@dataclass(frozen=True)
class Turn:
    index: int
    observation: Observation
    call: Call
    result: Result


class Backend(Protocol):
    mode: str
    capabilities: AbstractSet[str]
    steps: int

    async def observe(self, four: bool = False) -> Observation: ...
    async def execute(self, call: Call, obs: Observation) -> Result: ...
    async def halt(self) -> None: ...


class ProgramBackend(Backend, Protocol):
    """Optional adapter. Anchors are opaque local objects never supplied by the model."""

    async def bind_program(self, obs: Observation) -> dict:
        """Freeze the source RGB-D geometry. Return status=bound or rejected."""
        ...

    async def bind_point(self, obs: Observation, u: float, v: float) -> dict:
        """Resolve using the frozen frame, returning status=ok and goal or a rejection."""
        ...

    async def start_goal(self, goal: object) -> dict:
        """Recheck and submit or replace a goal. Report accepted, arrived or rejected."""
        ...

    def motion_status(self, obs: Observation) -> str:
        """Report moving, arrived or blocked for the last accepted goal."""
        ...
