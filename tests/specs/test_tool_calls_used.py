import pytest
from looper.loop import run_goal_loop


async def print_notify(msg: str) -> None:
    print(f"[NOTIFY] {msg}")


@pytest.mark.asyncio
async def test_multi_iteration_tool_call(agent, dummy_counter, tmp_path):
    _, calls = dummy_counter

    async def check_goal() -> bool:
        return len(calls) >= 2

    assert await run_goal_loop(
        name="Call increment_counter once per iteration until the counter reaches 2.",
        agent=agent,
        check_goal=check_goal,
        notify=print_notify,
        max_iterations=5,
    )

    assert len(calls) >= 2
