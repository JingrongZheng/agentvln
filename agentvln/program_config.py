"""Shared CLI configuration for SkyDive, Go2 and Feishu."""

import os
from contextlib import asynccontextmanager

import httpx

from .event_monitor import OneJev
from .program import Program


def add_program_options(parser):
    parser.add_argument(
        "--program",
        choices=["off", "local", "stream"],
        default="off",
        help="Execute complete programs or stream committed statements (default context: event)",
    )
    parser.add_argument("--program-timeout", type=float, default=30.0, help="Seconds per program")


def configure_program(parser, args):
    if getattr(args, "program", "off") == "off":
        if args.context == "event":
            parser.error("--context event requires --program local or stream")
        args.context = args.context or (
            "recent" if getattr(args, "command", "") == "demo" else "summary"
        )
        return
    args.context = args.context or "event"
    if args.context == "burst" and getattr(args, "memory", "visual") != "visual":
        parser.error("--context burst requires --memory visual")
    if getattr(args, "backend", None) == "go2" and not (args.live and args.planner == "scan"):
        parser.error("Go2 programs require --live --planner scan")
    if "goto_pixel" in getattr(args, "disable", []):
        parser.error("Programs require goto_pixel")
    try:
        Program(timeout=args.program_timeout)
    except ValueError as exc:
        parser.error(str(exc))


@asynccontextmanager
async def program_for(args, judge=None):
    if getattr(args, "program", "off") == "off":
        yield None
        return
    options = dict(stream=args.program == "stream", timeout=args.program_timeout)
    endpoint = os.getenv("AGENTVLN_JEV_URL")
    if judge is None and endpoint:
        # The vision service has its own client. Never forward cloud VLM credentials.
        async with httpx.AsyncClient(base_url=endpoint, trust_env=False) as client:
            yield Program(OneJev(client), **options)
    else:
        yield Program(judge, **options)
