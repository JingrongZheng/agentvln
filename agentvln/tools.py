"""The active registry is both the advertised interface and the execution allowlist."""

import asyncio

from jsonschema import Draft202012Validator

from .contracts import Backend, Call, Observation, Result


def function(name, description, **fields):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": fields,
                "required": list(fields),
                "additionalProperties": False,
            },
        },
    }


SOURCE = {"type": "string", "description": "Copy the CURRENT observation_id exactly."}
UNIT = {"type": "number", "minimum": 0, "maximum": 1}
PIXEL = dict(
    source=SOURCE,
    view={"type": "string", "enum": ["front", "right", "back", "left"]},
    u=UNIT,
    v=UNIT,
)
DEFINITIONS = {
    item["function"]["name"]: item
    for item in [
        function(
            "stop", "Halt motion and permanently finish this instruction at the current pose."
        ),
        function(
            "wait",
            "Halt motion, wait this many seconds, then get a new observation.",
            seconds={"type": "number", "minimum": 0.1, "maximum": 5},
        ),
        function(
            "continue",
            "Keep the current in-progress navigation goal running without halting, then observe again.",
        ),
        function(
            "observe4", "Request four simultaneous RGB views for the next decision. No motion."
        ),
        function(
            "map",
            "Read the observed costmap. Light gray free, dark gray unknown, "
            "orange clearance, black occupied, blue robot and heading. North up.",
        ),
        function("pixel_depth", "Query depth and position at a visible pixel. No motion.", **PIXEL),
        function(
            "goto_pixel",
            "Navigate to a visible FLOOR pixel. An accepted goal is in progress. "
            "A new goal can replace it. Check motion in subsequent observations.",
            **PIXEL,
        ),
        function(
            "goto_region",
            "Select a small floor rectangle in front. Pick a supported ground "
            "sample near its center. Coordinates are normalized.",
            source=SOURCE,
            u0=UNIT,
            v0=UNIT,
            u1=UNIT,
            v1=UNIT,
        ),
        function(
            "step",
            "One short forward step or turn in place. Read the next pose.",
            source=SOURCE,
            action={"type": "string", "enum": ["forward", "left", "right"]},
        ),
    ]
}


class Tools:
    def __init__(self, env: Backend, disabled=(), *, wait_tool=None):
        self.env = env
        self.names = sorted((env.capabilities | {"wait", "stop"}) - set(disabled))
        if "stop" not in self.names:
            raise ValueError("stop is required")
        self.handlers = {}
        definitions = DEFINITIONS.copy()
        if wait_tool is not None and "wait" in self.names:
            definitions["wait"] = wait_tool.schema
            self.handlers["wait"] = wait_tool
        self.schemas = [definitions[n] for n in self.names]
        self.validators = {
            n: Draft202012Validator(definitions[n]["function"]["parameters"]) for n in self.names
        }

        self.disabled = set(disabled)

    def register(self, schema, handler):
        """Attach an async (call, obs) -> Result tool to this episode only."""
        spec = schema["function"]
        name = spec["name"]
        if name in self.disabled:
            return
        if name in DEFINITIONS or name in self.handlers:
            raise ValueError(f"Duplicate tool {name}")
        Draft202012Validator.check_schema(spec["parameters"])
        self.validators[name] = Draft202012Validator(spec["parameters"])
        self.names.append(name)
        self.schemas.append(schema)
        self.handlers[name] = handler

    async def run(self, call: Call, obs: Observation) -> Result:
        name, args = call.name, call.args
        if name not in self.validators:
            return Result.rejected("Unavailable tool")
        error = next(self.validators[name].iter_errors(args), None)
        if error:
            return Result.rejected(error.message[:250])
        if "source" in args and args["source"] != obs.id:
            return Result.rejected("Wrong source. Read the new CURRENT observation.")
        if "view" in args and args["view"] not in {p.label for p in obs.views}:
            return Result.rejected("View unavailable in this observation")
        if name in self.handlers:
            return await self.handlers[name](call, obs)
        if name == "stop" and name in self.env.capabilities:
            # Some benchmarks require an explicit terminal action, distinct from halt.
            return await self.env.execute(call, obs)
        if name == "goto_region" and not (args["u0"] < args["u1"] and args["v0"] < args["v1"]):
            return Result.rejected("Invalid rectangle")
        if name == "stop":
            await self.env.halt()
            return Result({"status": "stopped"})
        if name == "wait":
            await getattr(self.env, "prepare_wait", self.env.halt)()
            await asyncio.sleep(args["seconds"])
            return Result({"status": "waited"})
        if name == "observe4":
            return Result({"status": "observe4_requested"})
        return await self.env.execute(call, obs)


def register_help(tools: Tools, reply_text):
    """Bind a trusted async reply callback for the current Feishu conversation."""
    schema = function(
        "call_for_help",
        "Stop and request human help by text. Verify visually before proceeding.",
        message={"type": "string", "minLength": 1, "maxLength": 300, "pattern": r"\S"},
    )

    async def request_help(call, obs):
        # Never let the model choose a chat, recipient or transport.
        await tools.env.halt()
        await reply_text(call.args["message"].strip())
        return Result({"status": "help_requested"})

    tools.register(schema, request_help)
