"""OpenAI-compatible VLM interface. Only an opted-in program may consume closed statements."""

import json
import math
import time

import httpx

from .contracts import Call


def _object(pairs):
    obj = dict(pairs)
    if len(pairs) != len(obj):
        raise ValueError("Duplicate JSON key")
    return obj


def _number(value):
    x = float(value)
    if not math.isfinite(x):
        raise ValueError("Non-finite JSON number")
    return x


class Chat:
    def __init__(self, client: httpx.AsyncClient, model: str):
        self.client = client
        self.model = model

    def payload(self, messages, tools, phase=None):
        body = dict(
            model=self.model,
            messages=messages,
            tools=tools,
            tool_choice="required",
            parallel_tool_calls=False,
            stream=True,
            stream_options={"include_usage": True},
        )
        if phase and self.client.base_url.host == "api.deepseek.com":
            body["thinking"] = {"type": "enabled" if phase == "reflect" else "disabled"}
        return json.dumps(body, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()

    async def decide(self, messages: list, tools: list) -> Call:
        return await self.send(self.payload(messages, tools))

    async def send(self, payload: bytes, *, on_arguments=None) -> Call:
        start = time.monotonic()
        first = finish = None
        usage = {}
        name = identifier = args = ""
        async with self.client.stream(
            "POST",
            "chat/completions",
            content=payload,
            headers={"Content-Type": "application/json"},
        ) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                event = json.loads(data)
                if "error" in event:
                    raise ValueError("VLM returned a streaming error")
                usage = event.get("usage") or usage
                choices = event.get("choices", [])
                if not choices:
                    continue
                if len(choices) != 1 or finish is not None:
                    raise ValueError("Expected one completed choice")
                choice = choices[0]
                for item in choice.get("delta", {}).get("tool_calls") or []:
                    if item.get("index", 0) != 0 or item.get("type") not in (None, "function"):
                        raise ValueError("Only one function call is allowed")
                    if first is None:
                        first = round((time.monotonic() - start) * 1000, 1)
                    fn = item.get("function") or {}
                    identifier += item.get("id") or ""
                    name += fn.get("name") or ""
                    args += fn.get("arguments") or ""
                    if len(identifier) + len(name) + len(args) > 16384:
                        raise ValueError("Oversized call")
                    if on_arguments is not None:
                        on_arguments(name, args)
                finish = choice.get("finish_reason")
        if finish != "tool_calls" or not identifier or not name:
            raise ValueError("Missing or incomplete native tool call")
        parsed = json.loads(
            args, object_pairs_hook=_object, parse_constant=_number, parse_float=_number
        )
        if not isinstance(parsed, dict):
            raise TypeError("Expected a tool argument object")
        return Call(name, parsed, identifier, usage, first)
