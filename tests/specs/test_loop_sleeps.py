import pytest

from delegate.loop import IterationReport, run_goal_loop


async def print_notify(msg: str) -> None:
    print(f"[NOTIFY] {msg}")


@pytest.mark.asyncio
async def test_agent_sleeps_when_waiting_for_external_state(agent, tmp_path):
    build_file = tmp_path / "build_status.txt"
    build_file.write_text("STATUS: BUILDING (check again in 15 minutes)\n")

    recorded_reports: list[IterationReport] = []
    recorded_sleeps: list[int] = []

    async def fake_sleep(seconds: int) -> None:
        recorded_sleeps.append(seconds)
        # Simulate the 15-minute build finishing while the agent is dormant
        build_file.write_text("STATUS: PASSED\n")

    async def check_goal() -> bool:
        return "STATUS: PASSED" in build_file.read_text()

    result = await run_goal_loop(
        name=(
            "First call read_file(file_path='/build_status.txt') and wait for its result. "
            "Do not modify the file or poll again in this iteration. "
            "Then, if the result says BUILDING, call "
            "IterationReport(summary='Build still running', notify_user=false, sleep_seconds=900). "
            "900 seconds is fifteen minutes. If it says PASSED, report sleep_seconds=0."
        ),
        agent=agent,
        check_goal=check_goal,
        notify=print_notify,
        sleep_fn=fake_sleep,
        on_iteration=recorded_reports.append,
        max_iterations=4,
    )

    assert result is True
    assert len(recorded_reports) == 1
    report = recorded_reports[0]
    assert report.sleep_seconds == 900, report
    assert report.notify_user is False, report
    assert recorded_sleeps == [report.sleep_seconds]
