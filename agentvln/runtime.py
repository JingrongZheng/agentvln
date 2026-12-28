"""The same decision loop drives simulated and physical backends."""

import asyncio
import time
import uuid

from jsonschema import Draft202012Validator

from .burst import ESCALATE, STOP_PROPOSAL, BurstContext
from .contracts import Result, Task, Turn
from .history import Context, Memory, Trace
from .tools import Tools


async def run(
    task: Task,
    model,
    tools: Tools,
    memory: Memory,
    context: Context,
    trace: Trace,
    max_turns=200,
    max_steps=500,
    request_timeout=60.0,
):
    """Use a fresh environment and history per task. Cancel and await before replacing it."""
    env = tools.env
    if memory.turns or context.through or context.pending:
        raise ValueError("An episode requires fresh memory and context")
    burst = context if isinstance(context, BurstContext) else None
    if burst and memory.mode != "visual":
        raise ValueError("Burst requires visual memory for an append-only multimodal prefix")
    schemas = tools.schemas
    if burst:
        schemas = [STOP_PROPOSAL if s["function"]["name"] == "stop" else s for s in schemas]
        schemas.append(ESCALATE)
    paused = False
    session = uuid.uuid4().hex
    counts = {}
    usage = []
    turns = 0
    four = False
    reason = "aborted"
    try:
        trace.log(
            "start",
            session=session,
            task=task.instruction,
            references=trace.pictures("reference", task.references),
            backend=type(env).__name__,
            execution=env.mode,
            request_timeout=request_timeout,
            memory=memory.mode,
            context=context.mode,
            window=context.window,
            tools=schemas,
            model=model.model,
            max_steps=max_steps,
            max_turns=max_turns,
        )
        if burst:
            trace.log(
                "burst_config",
                fast_bytes=burst.fast_bytes,
                fast_tokens=burst.token_budget,
                reflect_bytes=burst.reflect_bytes,
                reflect_tokens=burst.reflect_tokens,
            )
        while turns < max_turns or (burst and burst.trigger == "stop"):
            index = turns + 1
            if env.steps >= max_steps:
                reason = "step_limit"
                break
            obs = await env.observe(four)
            req = f"{session}-{index}"
            info = {}
            if burst:
                if not burst.trigger:
                    packet = burst.fast(model, task, obs, schemas)
                    if packet.overflow:
                        if not burst.segment:
                            trace.log("overflow", phase="fast", limit=packet.overflow)
                            reason = "context_overflow"
                            break
                        burst.trigger = packet.overflow
                if burst.trigger:
                    review = burst.review(model, task, obs)
                    if review.overflow:
                        trace.log("overflow", phase="reflect", limit=review.overflow)
                        reason = "context_overflow"
                        break
                    trace.log(
                        "reflect_request",
                        burst=burst.number,
                        trigger=burst.trigger,
                        frames=review.frames,
                        **obs.metadata(),
                        images=trace.pictures(f"review-{burst.number}", obs.views),
                        body_bytes=len(review.payload),
                        estimated_tokens=review.tokens,
                    )
                    start = time.monotonic()
                    burst.started += 1
                    reply = await asyncio.wait_for(model.send(review.payload), request_timeout)
                    if time.monotonic() - start > request_timeout or (
                        getattr(asyncio.current_task(), "cancelling", lambda: 0)()
                    ):
                        raise TimeoutError("Discarding a late review")
                    burst.usage.append(reply.usage)
                    outcome = burst.commit(reply, obs, review)
                    trace.log(
                        "reflect_result",
                        burst=burst.number - 1,
                        outcome=outcome,
                        args=reply.args,
                        usage=reply.usage,
                        elapsed_ms=round((time.monotonic() - start) * 1000, 1),
                    )
                    if outcome == "stop":
                        if "stop" in env.capabilities:
                            terminal = await tools.run(memory.turns[-1].call, obs)
                            if terminal.data.get("status") != "stopped":
                                raise RuntimeError("Terminal action rejected")
                        reason = "stop"
                        break
                    if outcome == "blocked":
                        reason = "blocked"
                        break
                    # Observe again after Reflect. No stale pixel target can cross this boundary.
                    continue
                history = [t.index for t in burst.segment]
                info = dict(
                    phase="fast",
                    burst=burst.number,
                    body_bytes=len(packet.payload),
                    estimated_tokens=packet.tokens,
                    frames=packet.frames,
                )
            else:
                messages, history = await asyncio.wait_for(
                    context.build(task, memory, obs, model), request_timeout
                )
            trace.log(
                "request",
                request=req,
                index=index,
                **obs.metadata(),
                **info,
                calibration=obs.calibration,
                history=history,
                through=context.through,
                summary=context.summary,
                images=trace.pictures(str(index), obs.views),
            )
            start = time.monotonic()
            decision = model.send(packet.payload) if burst else model.decide(messages, schemas)
            call = await asyncio.wait_for(decision, request_timeout)
            elapsed = round((time.monotonic() - start) * 1000, 1)
            if elapsed > request_timeout * 1000 or (
                getattr(asyncio.current_task(), "cancelling", lambda: 0)()
            ):
                raise TimeoutError("Discarding a late decision")
            trace.log(
                "decision",
                request=req,
                name=call.name,
                args=call.args,
                call_id=call.id,
                usage=call.usage,
                first_delta_ms=call.first_delta_ms,
                elapsed_ms=elapsed,
            )
            turns += 1
            counts[call.name] = counts.get(call.name, 0) + 1
            usage.append(call.usage)
            if burst and call.name == "escalate":
                Draft202012Validator(ESCALATE["function"]["parameters"]).validate(call.args)
                result = Result({"status": "escalated"})
            elif burst and call.name == "stop":
                if call.args:
                    raise ValueError("Invalid stop proposal")
                if not paused:
                    await env.halt()
                    paused = True
                result = Result({"status": "pending_verification"})
            else:
                paused = False
                result = await tools.run(call, obs)
            turn = Turn(index, obs, call, result)
            memory.append(turn)
            if burst:
                burst.record(turn)
            trace.log(
                "result",
                request=req,
                steps=env.steps,
                result=result.data,
                images=trace.pictures(f"{index}-result", result.images),
            )
            four = result.data.get("status") == "observe4_requested"
            if call.name == "stop" and result.data.get("status") == "stopped":
                reason = "stop"
                break
        else:
            reason = "turn_limit"
    finally:
        try:
            if reason != "stop" and not paused:
                await env.halt()
        finally:
            await context.close()
            trace.log(
                "end",
                reason=reason,
                turns=turns,
                steps=env.steps,
                calls=counts,
                summary_requests=context.started,
                summary_usage=context.usage,
            )
    # Do not treat missing service usage or cancelled summaries as zero tokens.
    tokens = [u.get("prompt_tokens") for u in usage + context.usage]
    complete = len(tokens) == turns + context.started and all(isinstance(v, int) for v in tokens)
    return dict(
        reason=reason,
        turns=turns,
        steps=env.steps,
        calls=counts,
        prompt_tokens=sum(tokens) if complete else None,
        summary_requests=context.started,
    )
