import asyncio
import json
import sys
import traceback
import uuid
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from typing import Any

from langgraph.prebuilt.tool_node import ToolCallRequest
from pydantic import BaseModel, Field

from .store import GoalRecord, SqliteGoalStore


def on_error(exc: Exception, request: ToolCallRequest) -> str | None:
    error_message = f"`{request.tool_call['name']}` failed with {type(exc).__name__}. Full info: {exc}"
    detail = getattr(exc, "body", None) or getattr(exc, "response", None)
    if detail is not None:
        error_message += f" | status={getattr(exc, 'status_code', '?')} body={detail}"
    print(f"WARNING: Tool failure: {error_message}", file=sys.stderr)
    traceback.print_exception(exc, file=sys.stderr)
    return error_message


class IterationReport(BaseModel):
    summary: str = Field(
        description="Concise summary of actions taken and current findings."
    )
    notify_user: bool = Field(
        default=False,
        description="True if the user should be sent a progress update right now.",
    )
    sleep_seconds: int = Field(
        default=0,
        ge=0,
        description="Seconds to wait before the next check (0 to continue immediately).",
    )


def _extract_report(output: dict[str, Any]) -> IterationReport:
    raw = output.get("structured_response")
    if isinstance(raw, IterationReport):
        return raw
    if isinstance(raw, dict):
        return IterationReport.model_validate(raw)
    return IterationReport(summary="", notify_user=False, sleep_seconds=0)


async def invoke_with_stderr_stream(
    agent: Any,
    input_data: dict[str, Any],
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Stream LLM tokens, reasoning, and tool calls to real stderr, returning final output."""
    out = sys.__stderr__ or sys.stderr
    final_output: dict[str, Any] = {}
    streamed_any_tokens = False
    in_text_stream = False

    def _log(msg: str) -> None:
        nonlocal in_text_stream
        if in_text_stream:
            out.write("\n")
            in_text_stream = False
        out.write(f"{msg}\n")
        out.flush()

    _log("[agent] starting astream_events...")

    async for event in agent.astream_events(input_data, config=config, version="v2"):
        kind = event["event"]

        # 1. Live token streaming (when _stream yields chunks)
        if kind == "on_chat_model_stream":
            chunk = event["data"]["chunk"]
            reasoning = chunk.additional_kwargs.get("reasoning_content")
            if reasoning:
                streamed_any_tokens = True
                if not in_text_stream:
                    out.write("\n[thinking] ")
                    in_text_stream = True
                out.write(reasoning)
                out.flush()

            content = chunk.content
            if isinstance(content, str) and content:
                streamed_any_tokens = True
                if not in_text_stream:
                    out.write("\n[assistant] ")
                    in_text_stream = True
                out.write(content)
                out.flush()
            elif isinstance(content, list):
                for block in content:
                    if isinstance(block, dict):
                        text = block.get("thinking") or block.get("text") or ""
                        if text:
                            streamed_any_tokens = True
                            if not in_text_stream:
                                label = (
                                    "[thinking]"
                                    if "thinking" in block
                                    else "[assistant]"
                                )
                                out.write(f"\n{label} ")
                                in_text_stream = True
                            out.write(text)
                            out.flush()

        # 2. Fallback when model completes without streaming chunks (or logs planned tool calls)
        elif kind == "on_chat_model_end":
            msg = event["data"].get("output")
            if msg is not None:
                if not streamed_any_tokens:
                    reasoning = getattr(msg, "additional_kwargs", {}).get(
                        "reasoning_content"
                    )
                    if reasoning:
                        _log(f"[thinking] {reasoning}")
                    if getattr(msg, "content", None):
                        _log(f"[assistant] {msg.content}")
                tool_calls = getattr(msg, "tool_calls", None)
                if tool_calls:
                    _log(
                        f"[assistant -> tool_calls] {json.dumps(tool_calls, default=str)}"
                    )
            streamed_any_tokens = False

        # 3. Tool execution start & end
        elif kind == "on_tool_start":
            _log(
                f"[tool -> {event['name']}] args={json.dumps(event['data'].get('input'), default=str)}"
            )

        elif kind == "on_tool_end":
            tool_output = event["data"].get("output")
            content = getattr(tool_output, "content", tool_output)
            _log(f"[tool <- {event['name']}] result={content}")

        elif kind == "on_tool_error":
            _log(f"[tool !! {event['name']}] error={event['data'].get('error')}")

        # 4. Capture root graph final state
        elif kind == "on_chain_end" and not event.get("parent_ids"):
            output = event["data"].get("output")
            if isinstance(output, dict):
                final_output = output

    if in_text_stream:
        out.write("\n")
        out.flush()

    return final_output


async def run_goal_loop(
    name: str,
    agent: Any,
    check_goal: Callable[[], Awaitable[bool]],
    notify: Callable[[str], Awaitable[Any]],
    max_iterations: int = 50,
    thread_id: str | None = None,
    store: SqliteGoalStore | None = None,
    now_fn: Callable[[], datetime] = lambda: datetime.now(UTC),
    sleep_fn: Callable[[float], Awaitable[Any]] = asyncio.sleep,
    on_iteration: Callable[[IterationReport], Any] | None = None,
) -> bool:
    tid = thread_id or str(uuid.uuid4())
    record = (
        store.get_or_create(tid, name, now_fn())
        if store is not None
        else GoalRecord(
            thread_id=tid,
            name=name,
            iteration=0,
            next_wake_at=now_fn(),
            status="running",
        )
    )

    if record.status == "completed":
        return True

    config = {
        "configurable": {"thread_id": tid},
        "recursion_limit": 100,
    }

    # On startup/revival, honor any remaining persisted sleep time before running
    remaining = (record.next_wake_at - now_fn()).total_seconds()
    if remaining > 0:
        await sleep_fn(remaining)

    for iteration in range(record.iteration + 1, max_iterations + 1):
        if await check_goal():
            record.status = "completed"
            if store is not None:
                store.save(record)
            await notify(f"Goal complete ({name}).")
            return True

        prompt = (
            f"Goal: {name}\nClose the gap using your tools."
            if iteration == 1
            else f"Iteration {iteration}/{max_iterations}: Continue working toward the goal."
        )

        output = await invoke_with_stderr_stream(
            agent,
            {"messages": [("user", prompt)]},
            config=config,
        )

        report = _extract_report(output)
        if on_iteration is not None:
            on_iteration(report)

        if report.notify_user and report.summary:
            await notify(report.summary)

        # Persist next_wake_at and iteration BEFORE sleeping so a crash mid-sleep recovers cleanly
        record.iteration = iteration
        record.next_wake_at = now_fn() + timedelta(seconds=report.sleep_seconds)
        if store is not None:
            store.save(record)

        if await check_goal():
            record.status = "completed"
            if store is not None:
                store.save(record)
            await notify(f"Goal complete ({name}).")
            return True

        if report.sleep_seconds > 0 and iteration < max_iterations:
            await sleep_fn(report.sleep_seconds)

    record.status = "failed"
    if store is not None:
        store.save(record)
    await notify(f"Goal '{name}' -- Stopped after {max_iterations} iterations.")
    return False
