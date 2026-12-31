import asyncio

import pytest
from deepagents.backends import FilesystemBackend
from deepagents.middleware.filesystem import FilesystemMiddleware
from langchain.agents import create_agent
from llama_langchain_chatmodel import LlamaChatModel

from delegate.loop import IterationReport, run_goal_loop


async def print_notify(msg: str) -> None:
    print(f"[NOTIFY] {msg}")


@pytest.mark.asyncio
async def test_simple_file_creation(mcp_adapter, agent, tmp_path):
    joke_file = tmp_path / "joke.md"

    assert await run_goal_loop(
        "Use write_file to save a joke about programming in /joke.md, then finish this iteration.",
        agent,
        lambda: asyncio.to_thread(joke_file.exists),
        notify=print_notify,
        sleep_fn=asyncio.sleep,
        max_iterations=3,
    )

    assert len(joke_file.read_text()) > 5


@pytest.mark.asyncio
async def test_multi_iteration_staged_goal(llama_model, tmp_path):
    llama_model.reset()
    agent = create_agent(
        model=LlamaChatModel(llm=llama_model, temperature=0.0),
        middleware=[
            FilesystemMiddleware(
                backend=FilesystemBackend(tmp_path),
                tools=["read_file", "write_file"],
            ),
        ],
        system_prompt=(
            "For EVERY invocation, including when the user says continue, do these steps "
            "in order: 1. Call read_file on /status.txt. 2. Use write_file to create the "
            "file and exact contents requested there. 3. Only after write_file succeeds, "
            "call IterationReport with notify_user=false and sleep_seconds=0. Never call "
            "IterationReport before both file tools, and never read the destination file. "
            "The status file changes between invocations, so read it again every time."
        ),
        response_format=IterationReport,
    )
    instruction_file = tmp_path / "status.txt"
    first_file = tmp_path / "first.txt"
    second_file = tmp_path / "second.txt"
    second_task_released = False
    recorded_reports: list[IterationReport] = []

    instruction_file.write_text(
        'Create /first.txt with exactly the quoted text "one".\n'
    )

    async def check_goal() -> bool:
        nonlocal second_task_released
        if not first_file.exists():
            return False
        assert first_file.read_text() == '"one"'

        if not second_task_released:
            assert not second_file.exists()
            instruction_file.write_text(
                'Create /second.txt with exactly the quoted text "two".\n'
            )
            second_task_released = True
            # The new instruction must be picked up by another agent invocation.
            return False

        return second_file.exists() and second_file.read_text() == '"two"'

    assert await run_goal_loop(
        name=(
            "Each iteration, read /status.txt and use write_file to create the file with "
            "the exact content requested there, then call IterationReport."
        ),
        agent=agent,
        check_goal=check_goal,
        notify=print_notify,
        sleep_fn=asyncio.sleep,
        on_iteration=recorded_reports.append,
        max_iterations=3,
    )

    assert second_task_released
    assert second_file.read_text() == '"two"'
    assert len(recorded_reports) == 2
