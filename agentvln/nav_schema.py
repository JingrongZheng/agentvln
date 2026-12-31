"""Small declarative navigation programs. No model-supplied Python is evaluated."""

import json
import re

from jsonschema import Draft202012Validator

from .model import _number, _object
from .tools import SOURCE, UNIT, function

LIMIT = 12
POINT = {"type": "array", "items": UNIT, "minItems": 2, "maxItems": 2}
CONDITION = {"type": "string", "minLength": 1, "maxLength": 180, "pattern": r"\S"}


def choices(item):
    return dict(
        type="object",
        minProperties=2,
        maxProperties=4,
        propertyNames={"pattern": "^[a-zA-Z][a-zA-Z0-9_]{0,15}$"},
        additionalProperties=item,
    )


def statement(**fields):
    return dict(type="object", properties=fields, required=list(fields), additionalProperties=False)


def nav_schema(vision, *, through=False, turn=False, stop=False):
    goals = [POINT]
    if through:
        goals.append(
            statement(through={"type": "array", "items": UNIT, "minItems": 4, "maxItems": 4})
        )
    target = {"oneOf": goals} if through else POINT
    look = statement(look={"const": True})
    branch = {"oneOf": [*goals, look]}
    ops = [statement(go=target), look]
    guide = """Send source FIRST, then steps in execution order. Use up to 12 steps.
Each go:[u,v] is visible FLOOR in this single CURRENT front image, even after moving.
Local execution waits for arrival. End with {"look":true} for a fresh model decision.
Only reported outcomes happened. Never click historical frames."""
    if stop:
        ops.append(statement(stop={"const": True}))
        guide += '\nEnd with {"stop":true} only if success is certain after these steps.'
    if turn:
        ops.append(statement(turn={"enum": [-90, -15, 15, 90, 180]}))
        guide += "\nturn is in degrees, positive left. Use 180 to face back."
    if through:
        guide += """
Use {"go":{"through":[u0,v0,u1,v1]}} for a visible entrance box in CURRENT front
(top left to bottom right). The local planner finds a far-side goal at execution
and verifies the whole body has crossed. Do not click a closed door as a floor."""
    if vision:
        ops.extend(
            [
                statement(wait_until=CONDITION),
                statement(
                    wait_until=CONDITION,
                    timeout_s={"type": "number", "exclusiveMinimum": 0, "maximum": 300},
                ),
                statement(go=target, until=CONDITION),
                statement(watch=choices(CONDITION)),
                statement(choose=choices(branch)),
                statement(choose=choices(branch), when=choices(CONDITION)),
                statement(**{"check": CONDITION, "then": branch, "else": branch}),
            ]
        )
        guide += """
Use short visual propositions. wait_until holds until true. Timeout returns control.
For a known destination use [{"wait_until":"walk light is green"},{"go":[0.5,0.8]}].
Use check for a single yes/no decision on the trigger image or latest new frame:
{"check":"left door is open","then":[0.2,0.8],"else":{"look":true}}. Uncertain returns control.
A go with until interrupts on detection or ends on arrival. Subsequent steps run either way.
For mutually exclusive facts use [{"watch":{"L":"staff entering left door","R":"staff entering right door"}},
{"go":[0.5,0.9],"until":"event"},{"choose":{"L":[0.3,0.8],"R":[0.7,0.8]}}].
The common approach is optional. watch remembers one fact even if it disappears.
choose waits for the winner and moves there. Optional when with the same keys requires
a fresh permission for that branch. watch then look waits for evidence without moving."""
        if through:
            guide += """
Example: [{"wait_until":"left lift fully open"},{"go":{"through":[0.1,0.2,0.4,0.9]}}].
Branch targets may also be {"through":[u0,v0,u1,v1]}."""
    return function(
        "run_nav",
        guide,
        source=SOURCE,
        steps={"type": "array", "minItems": 1, "maxItems": LIMIT, "items": {"oneOf": ops}},
    )


def targets(step):
    if "go" in step:
        yield step["go"]
    elif "choose" in step:
        yield from step["choose"].values()
    elif "check" in step:
        yield step["then"]
        yield step["else"]


def validate(steps, validator, final):
    """Every accepted prefix is independently executable. A watch never authorizes motion."""
    keys = None
    approached = False
    if not 1 <= len(steps) <= LIMIT:
        raise ValueError("Invalid program length")
    for i, step in enumerate(steps):
        if not validator.is_valid(step):
            raise ValueError(f"Invalid navigation statement {i + 1}")
        for target in targets(step):
            if isinstance(target, dict) and "through" in target:
                x0, y0, x1, y1 = target["through"]
                if not (x0 < x1 and y0 < y1):
                    raise ValueError("Invalid entrance box")
        if (
            i
            and "wait_until" in steps[i - 1]
            and not step.keys() & {"go", "check", "look", "turn", "stop"}
        ):
            raise ValueError("Expected action, check or look after wait_until")
        if "stop" in step and (i != len(steps) - 1 or keys is not None or not final):
            raise ValueError("stop must end the validated program")
        if "look" in step:
            if i != len(steps) - 1:
                raise ValueError("look must end the program")
            keys = None
        elif "watch" in step and keys is None:
            keys = set(step["watch"])
            approached = False
        elif "choose" in step:
            if keys != set(step["choose"]) or ("when" in step and keys != set(step["when"])):
                raise ValueError("choose and when require exactly the active watch keys")
            keys = None
        elif keys is not None:
            if "go" not in step or step.get("until") != "event" or approached:
                raise ValueError("Expected a common approach until event, choose or look")
            approached = True
        elif "watch" in step or step.get("until") == "event":
            raise ValueError("Missing watch")
    if final and keys:
        raise ValueError("Unconsumed watch")


class Prefix:
    """Only commit delimited JSON statements. The final step waits for tool-call validation."""

    def __init__(self, schema, source):
        self.source = source
        self.validator = Draft202012Validator(
            schema["function"]["parameters"]["properties"]["steps"]["items"]
        )
        self.steps = []
        self.pos = 0
        self.decoder = json.JSONDecoder(
            object_pairs_hook=_object, parse_float=_number, parse_constant=_number
        )

    def feed(self, raw):
        if not self.pos:
            m = re.match(r'\s*\{\s*"source"\s*:\s*', raw)
            if not m:
                return
            try:
                source, end = self.decoder.raw_decode(raw, m.end())
            except json.JSONDecodeError:
                return
            tail = re.match(r'\s*,\s*"steps"\s*:\s*\[', raw[end:])
            if source != self.source or not tail:
                return
            self.pos = end + tail.end()
        while True:
            start = self.pos + len(raw[self.pos :]) - len(raw[self.pos :].lstrip())
            try:
                step, end = self.decoder.raw_decode(raw, start)
            except json.JSONDecodeError:
                return
            delimiter = re.match(r"\s*,", raw[end:])
            if not delimiter:
                return
            validate([*self.steps, step], self.validator, False)
            self.steps.append(step)
            self.pos = end + delimiter.end()

    def finish(self, args):
        if set(args) != {"source", "steps"} or args["source"] != self.source:
            raise ValueError("Expected matching source and steps")
        steps = args["steps"]
        if not isinstance(steps, list) or self.steps != steps[: len(self.steps)]:
            raise ValueError("Inconsistent navigation stream")
        validate(steps, self.validator, True)
        self.steps[:] = steps
