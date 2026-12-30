import asyncio
import sys
import json
import uuid
from typing import Callable, Awaitable, Any
from pydantic import BaseModel, Field


class IterationReport(BaseModel):
    summary: str = Field(description="Brief summary of what was done or observed in this iteration.")
    notify_user: bool = Field(
        default=False,
        description="Whether to send the summary to the user right now.",
    )
    sleep_seconds: int = Field(
        default=0,
        ge=0,
        description="Seconds to wait before waking up for the next iteration (0 to run immediately).",
    )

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
                                label = "[thinking]" if "thinking" in block else "[assistant]"
                                out.write(f"\n{label} ")
                                in_text_stream = True
                            out.write(text)
                            out.flush()

        # 2. Fallback when model completes without streaming chunks (or logs planned tool calls)
        elif kind == "on_chat_model_end":
            msg = event["data"].get("output")
            if msg is not None:
                if not streamed_any_tokens:
                    reasoning = getattr(msg, "additional_kwargs", {}).get("reasoning_content")
                    if reasoning:
                        _log(f"[thinking] {reasoning}")
                    if getattr(msg, "content", None):
                        _log(f"[assistant] {msg.content}")
                tool_calls = getattr(msg, "tool_calls", None)
                if tool_calls:
                    _log(f"[assistant -> tool_calls] {json.dumps(tool_calls, default=str)}")
            streamed_any_tokens = False

        # 3. Tool execution start & end
        elif kind == "on_tool_start":
            _log(f"[tool -> {event['name']}] args={json.dumps(event['data'].get('input'), default=str)}")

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
    agent,
    check_goal: Callable[[], Awaitable[bool]],
    notify: Callable[[str], Awaitable[Any]],
    sleep_fn = asyncio.sleep,
    on_iteration: Callable[[IterationReport], None] | None = None,
    max_iterations: int = 50,
    thread_id: str | None = None,
    ) -> bool:
    config = {
        "configurable": {"thread_id": thread_id or str(uuid.uuid4())},
        "recursion_limit": 12,
    }
    for iteration in range(1, max_iterations + 1):
        done = await check_goal()
        if done:
            await notify(f"Goal complete ({name}).")
            return True

        await invoke_with_stderr_stream(
            agent,
            {
                "messages": [
                    (
                        "user",
                        f"Loop={name} | Iteration {iteration}/{max_iterations}\n"
                        "Close the gap using your tools.",
                    )
                ]
            },
            config=config,
        )

    await notify(f"Goal '{name}' -- Stopped after {max_iterations} iterations.")
    return False
