import asyncio

import pytest

from delegate.loop import run_goal_loop


async def print_notify(msg: str) -> None:
    print(f"[NOTIFY] {msg}")


@pytest.mark.asyncio
async def test_multi_iteration_tool_call(agent_factory, dummy_counter, tmp_path):
    counter_tool, calls = dummy_counter
    agent = await agent_factory(extra_tools=[counter_tool])
    calls_per_iteration: list[int] = []

    async def check_goal() -> bool:
        return len(calls) >= 2

    assert await run_goal_loop(
        name=(
            "For EACH new iteration, call increment_counter(note='step') once again. "
            "Previous iterations' increments do not count for this iteration. After it returns, call "
            "IterationReport(summary='Advanced counter once', notify_user=false, sleep_seconds=0). "
            "This iteration is finished after one increment."
        ),
        agent=agent,
        check_goal=check_goal,
        notify=print_notify,
        sleep_fn=asyncio.sleep,
        on_iteration=lambda report: calls_per_iteration.append(len(calls)),
        max_iterations=5,
    )

    assert len(calls) == 2
    assert calls_per_iteration == [1, 2]
