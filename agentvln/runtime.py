"""The same decision loop drives simulated and physical backends."""

import asyncio
import time
import uuid

from .contracts import Task, Turn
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
            tools=tools.schemas,
            model=model.model,
            max_steps=max_steps,
            max_turns=max_turns,
        )
        for index in range(1, max_turns + 1):
            if env.steps >= max_steps:
                reason = "step_limit"
                break
            obs = await env.observe(four)
            req = f"{session}-{index}"
            messages, history = await asyncio.wait_for(
                context.build(task, memory, obs, model), request_timeout
            )
            trace.log(
                "request",
                request=req,
                index=index,
                **obs.metadata(),
                calibration=obs.calibration,
                history=history,
                through=context.through,
                summary=context.summary,
                images=trace.pictures(str(index), obs.views),
            )
            start = time.monotonic()
            call = await asyncio.wait_for(model.decide(messages, tools.schemas), request_timeout)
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
            result = await tools.run(call, obs)
            memory.append(Turn(index, obs, call, result))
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
            if reason != "stop":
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
