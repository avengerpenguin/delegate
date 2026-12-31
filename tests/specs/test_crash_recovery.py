import asyncio
from datetime import UTC, datetime, timedelta

import pytest
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from delegate.loop import run_goal_loop
from delegate.store import SqliteGoalStore


async def print_notify(msg: str) -> None:
    print(f"[NOTIFY] {msg}")


class FakeClock:
    def __init__(self, start: datetime) -> None:
        self.current = start

    def now(self) -> datetime:
        return self.current

    def advance(self, seconds: float) -> None:
        self.current += timedelta(seconds=seconds)


@pytest.mark.asyncio
async def test_crash_recovery_honors_persisted_wake_time(
    mcp_adapter, llama_model, tmp_path, agent_factory
):
    db_path = tmp_path / "delegate.db"
    build_file = tmp_path / "build_status.txt"
    build_file.write_text("STATUS: BUILDING\n")

    clock = FakeClock(datetime(2026, 12, 30, 12, 0, 0, tzinfo=UTC))
    goal_store = SqliteGoalStore(db_path)
    thread_id = "goal-build-123"

    async def check_goal() -> bool:
        return "STATUS: PASSED" in build_file.read_text()

    # --- RUN 1 (12:00): Agent checks build, asks to sleep 900s, and "crashes" mid-sleep ---
    sleep_started = asyncio.Event()
    recorded_sleeps_run1: list[float] = []

    async def crashing_sleep(seconds: float) -> None:
        recorded_sleeps_run1.append(seconds)
        sleep_started.set()
        await asyncio.sleep(3600)  # Hang until test kills the task

    async with AsyncSqliteSaver.from_conn_string(str(db_path)) as checkpointer:
        agent1 = await agent_factory(checkpointer=checkpointer)
        task1 = asyncio.create_task(
            run_goal_loop(
                name="Check /build_status.txt. If BUILDING, set sleep_seconds=900 and notify_user=False. Finish when PASSED.",
                agent=agent1,
                check_goal=check_goal,
                notify=print_notify,
                store=goal_store,
                thread_id=thread_id,
                now_fn=clock.now,
                sleep_fn=crashing_sleep,
                max_iterations=5,
            )
        )

        # Wait until iteration 1 finishes, persists next_wake_at=12:15, and enters sleep
        sleep_waiter = asyncio.create_task(sleep_started.wait())
        done, _ = await asyncio.wait(
            {task1, sleep_waiter},
            timeout=120,
            return_when=asyncio.FIRST_COMPLETED,
        )
        sleep_waiter.cancel()

        if task1 in done:
            # task1 exited or crashed before entering sleep!
            pytest.fail(f"task1 exited unexpectedly before sleeping: {task1.result()}")
        assert sleep_started.is_set(), "Timed out waiting for agent to enter sleep"

        # Simulate sudden process kill (SIGKILL / task cancellation)
        task1.cancel()
        await asyncio.gather(task1, return_exceptions=True)

    # Verify 12:15 wake time was persisted before the crash
    saved = goal_store.get(thread_id)
    assert saved is not None
    assert saved.next_wake_at == datetime(2026, 12, 30, 12, 15, 0, tzinfo=UTC)

    # --- RUN 2 (12:10): Revived 5 minutes early -> must sleep remaining 300s first ---
    clock.advance(600)  # Now 12:10:00
    recorded_sleeps_run2: list[float] = []

    async def resume_sleep(seconds: float) -> None:
        recorded_sleeps_run2.append(seconds)
        clock.advance(seconds)
        # Build finishes right at 12:15!
        build_file.write_text("STATUS: PASSED\n")

    async with AsyncSqliteSaver.from_conn_string(str(db_path)) as checkpointer:
        agent2 = await agent_factory(checkpointer=checkpointer)
        result = await asyncio.wait_for(
            run_goal_loop(
                name="Check /build_status.txt. If BUILDING, set sleep_seconds=900 and notify_user=False. Finish when PASSED.",
                agent=agent2,
                check_goal=check_goal,
                notify=print_notify,
                store=goal_store,
                thread_id=thread_id,
                now_fn=clock.now,
                sleep_fn=resume_sleep,
                max_iterations=5,
            ),
            timeout=60,
        )

    assert result is True
    # Only slept the remaining 300s (from 12:10 to 12:15), not a full 900s!
    assert recorded_sleeps_run2 == [300.0]
